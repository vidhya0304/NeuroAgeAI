"""
Strict 5-Fold StratifiedGroupKFold CV Verification inside Train (N=629) + Fixed-Schedule Val (N=134).
Zero Test set access. Zero Val epoch cherry-picking.
Checks whether LogitAdj_MixupMLP, Multi-Seed MLP+SVC Soft Ensemble, and StreamL2_MorphV2
genuinely improve out-of-fold generalization over E37.
"""
import csv
import json
import sys
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, r"D:\NeuroAgeAI\research_optimization")
from investigate_train_val_only import CLASSES, SEED, extract_morph_v2, l2_norm, make_w

ROOT = Path(r"D:\NeuroAgeAI")
DC_MAN = ROOT / "disease_classification" / "manifests"
RES_DIR = ROOT / "research_optimization"
CACHE_NPZ = RES_DIR / "cache" / "enriched_features.npz"


def fit_predict_fixed_mlp(Xtr, ytr, Xeval, tau=0.6, mixup_alpha=0.35, epochs=110, seed=42):
    """Fixed-epoch cosine MLP (no early stopping on eval set -> zero leakage)."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    sc = StandardScaler().fit(Xtr)
    Ztr = sc.transform(Xtr).astype(np.float32)
    Zev = sc.transform(Xeval).astype(np.float32)

    cnt = np.bincount(ytr, minlength=len(CLASSES)).astype(np.float32)
    adj = torch.from_numpy(tau * np.log(np.maximum(cnt / cnt.sum(), 1e-6))).float()

    model = nn.Sequential(
        nn.LayerNorm(Ztr.shape[1]),
        nn.Dropout(0.45),
        nn.Linear(Ztr.shape[1], 256),
        nn.GELU(),
        nn.LayerNorm(256),
        nn.Dropout(0.35),
        nn.Linear(256, len(CLASSES)),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    tx, ty = torch.from_numpy(Ztr), torch.from_numpy(ytr).long()
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(tx))
        for st in range(0, len(tx), 64):
            idx = perm[st:st + 64]
            xb, yb = tx[idx], ty[idx]
            opt.zero_grad()
            lam = float(rng.beta(mixup_alpha, mixup_alpha))
            p2 = torch.randperm(len(xb))
            logits = model(lam * xb + (1.0 - lam) * xb[p2]) + adj
            loss = lam * F.cross_entropy(logits, yb, label_smoothing=0.04) + (1.0 - lam) * F.cross_entropy(logits, yb[p2], label_smoothing=0.04)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        return F.softmax(model(torch.from_numpy(Zev)), dim=1).numpy()


def main():
    z = np.load(CACHE_NPZ, allow_pickle=True)
    y_tr, y_va = z["y_tr"], z["y_va"]
    sub_tr = z["sub_tr"]
    dis_tr, dis_va = z["dis_tr"], z["dis_va"]
    hip_tr, hip_va = z["hippo_tr"], z["hippo_va"]
    ba_tr, ba_va = z["ba_tr"], z["ba_va"]
    mo_tr, mo_va = z["morph_tr"], z["morph_va"]

    mo2_tr = np.stack([extract_morph_v2(np.load(r["processed_path"]).astype(np.float32)) for r in csv.DictReader(open(DC_MAN / "train.csv", encoding="utf-8"))])
    mo2_va = np.stack([extract_morph_v2(np.load(r["processed_path"]).astype(np.float32)) for r in csv.DictReader(open(DC_MAN / "val.csv", encoding="utf-8"))])

    ba_c_tr = np.hstack([l2_norm(ba_tr[:, :138]), l2_norm(ba_tr[:, -2:])])
    ba_c_va = np.hstack([l2_norm(ba_va[:, :138]), l2_norm(ba_va[:, -2:])])

    reps = {
        "E37_orig_1838": (np.hstack([dis_tr, hip_tr, mo_tr, ba_c_tr]), np.hstack([dis_va, hip_va, mo_va, ba_c_va])),
        "StreamL2_MorphV2_NoBA": (np.hstack([l2_norm(dis_tr[:, :128]), l2_norm(dis_tr[:, 128:]), l2_norm(hip_tr), l2_norm(mo2_tr)]), np.hstack([l2_norm(dis_va[:, :128]), l2_norm(dis_va[:, 128:]), l2_norm(hip_va), l2_norm(mo2_va)])),
        "All_RawPlusBASwin_MorphV2": (np.hstack([dis_tr, hip_tr, ba_tr[:, 138:906], mo2_tr, ba_c_tr]), np.hstack([dis_va, hip_va, ba_va[:, 138:906], mo2_va, ba_c_va])),
    }

    sgkf = StratifiedGroupKFold(n_splits=5)
    summary = []
    for rname, (Xtr, Xva) in reps.items():
        # 1) Fixed-epoch LogitAdj Mixup MLP CV + Val
        cv_accs, cv_f1s = [], []
        cv_ens_accs, cv_ens_f1s = [], []
        for tr_i, va_i in sgkf.split(Xtr, y_tr, sub_tr):
            p_mlp = fit_predict_fixed_mlp(Xtr[tr_i], y_tr[tr_i], Xtr[va_i], seed=SEED)
            svc = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=make_w(y_tr[tr_i], "sqrt"), probability=True, random_state=SEED))]).fit(Xtr[tr_i], y_tr[tr_i])
            p_svc = svc.predict_proba(Xtr[va_i])
            p_ens = 0.5 * p_mlp + 0.5 * p_svc
            cv_accs.append(accuracy_score(y_tr[va_i], p_mlp.argmax(1)))
            cv_f1s.append(f1_score(y_tr[va_i], p_mlp.argmax(1), average="macro", zero_division=0))
            cv_ens_accs.append(accuracy_score(y_tr[va_i], p_ens.argmax(1)))
            cv_ens_f1s.append(f1_score(y_tr[va_i], p_ens.argmax(1), average="macro", zero_division=0))

        # Fit on full Train -> Val (Multi-seed fixed-epoch MLP + SVC)
        p_mlp_va = np.mean([fit_predict_fixed_mlp(Xtr, y_tr, Xva, seed=SEED + k) for k in range(3)], axis=0)
        svc_full = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=make_w(y_tr, "sqrt"), probability=True, random_state=SEED))]).fit(Xtr, y_tr)
        p_svc_va = svc_full.predict_proba(Xva)
        p_ens_va = 0.5 * p_mlp_va + 0.5 * p_svc_va

        for tag, ca, cf, pv in [
            ("FixedLogitAdjMLP", np.mean(cv_accs), np.mean(cv_f1s), p_mlp_va),
            ("Blend_50SVC_50MLP", np.mean(cv_ens_accs), np.mean(cv_ens_f1s), p_ens_va),
        ]:
            rec = {
                "rep": rname, "model": tag,
                "train_5fold_cv_acc": round(float(ca), 4),
                "train_5fold_cv_f1": round(float(cf), 4),
                "val_acc": round(float(accuracy_score(y_va, pv.argmax(1))), 4),
                "val_macro_f1": round(float(f1_score(y_va, pv.argmax(1), average="macro", zero_division=0)), 4),
                "val_auc": round(float(roc_auc_score(y_va, pv, multi_class="ovr", average="macro")), 4),
            }
            summary.append(rec)
            print(f"{rname:28s} | {tag:18s} | CV={rec['train_5fold_cv_acc']:.4f}/{rec['train_5fold_cv_f1']:.4f} | Val={rec['val_acc']:.4f} F1={rec['val_macro_f1']:.4f} AUC={rec['val_auc']:.4f}", flush=True)

    with open(RES_DIR / "cv_verify_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
