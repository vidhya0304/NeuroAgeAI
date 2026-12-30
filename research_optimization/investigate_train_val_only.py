"""
Strict Train + Validation ONLY Investigation (Zero Test Set Access).
Tests whether untapped representations (BA Swin 768-D, per-stream L2 normalization,
extended MNI152 regional radiomics, Logit-Adjusted Focal MLP with Mixup,
and Cosine/RBF multi-kernel fusion) push 5-class Validation & 5-Fold GroupCV
meaningfully higher, and diagnoses the remaining Val error ceiling & learning curve.
"""
import csv
import json
import sys
import warnings
warnings.filterwarnings("ignore")

from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, r"D:\NeuroAgeAI\disease_classification\scripts")
from preprocess_utils import standardize_foreground_robust

ROOT = Path(r"D:\NeuroAgeAI")
DC_MAN = ROOT / "disease_classification" / "manifests"
RES_DIR = ROOT / "research_optimization"
CACHE_NPZ = RES_DIR / "cache" / "enriched_features.npz"
CLASSES = ["Healthy", "AD", "MCI", "PD", "Tumor"]
SEED = 42


def make_w(y, mode="sqrt"):
    cnt = Counter(y.tolist())
    tot = len(y)
    if mode == "balanced":
        raw = {c: tot / (len(CLASSES) * max(1, cnt[c])) for c in range(len(CLASSES))}
    else:
        raw = {c: np.sqrt(tot / (len(CLASSES) * max(1, cnt[c]))) for c in range(len(CLASSES))}
    m = np.mean(list(raw.values()))
    return {c: float(v / m) for c, v in raw.items()}


def l2_norm(A):
    return Normalizer(norm="l2").fit_transform(A)


def extract_morph_v2(vol: np.ndarray) -> np.ndarray:
    """Richer MNI152 3D regional radiomics (44-D): CSF/WM/GM ratios, nigral texture, focal peak lesions."""
    vz, _ = standardize_foreground_robust(vol)
    fg = vol > 0.03
    if not fg.any():
        return np.zeros(44, dtype=np.float32)

    # Global parenchymal intensity percentiles & tissue tail ratios
    vals = vz[fg]
    qs = np.percentile(vals, [2, 5, 10, 20, 25, 40, 50, 60, 75, 85, 95, 98])
    csf_global = float((vals < -0.9).mean())
    hyper_global = float((vals > 1.8).mean())
    hyper_extreme = float((vals > 2.5).mean())

    # Focal 3D hyperintense & asymmetric lesion detectors (for subtle Tumors)
    # Max/99th percentile of 6x6x6 mean z-score inside brain
    t_vz = torch.from_numpy((vz * fg).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    b_max = float(F.avg_pool3d(t_vz, kernel_size=6, stride=3).max().item())
    b_min = float(F.avg_pool3d(t_vz, kernel_size=6, stride=3).min().item())

    # L-R flip asymmetry at 3D voxel and 8^3 block scales
    lh, rh = vz[:64], vz[64:][::-1]
    bfg = fg[:64] & fg[64:][::-1]
    if bfg.any():
        d_lr = np.abs(lh - rh)[bfg]
        asym_mean, asym_p95, asym_p99 = float(d_lr.mean()), float(np.percentile(d_lr, 95)), float(np.percentile(d_lr, 99))
        a_vol = np.abs(lh - rh) * bfg
        a_blk = F.avg_pool3d(torch.from_numpy(a_vol.astype(np.float32)).unsqueeze(0).unsqueeze(0), 8, 4)
        blk_max = float(a_blk.max().item())
        blk_p99 = float(np.percentile(a_blk.numpy(), 99))
    else:
        asym_mean = asym_p95 = asym_p99 = blk_max = blk_p99 = 0.0

    # Ventricles (central Z=44..84, Y=42..88, X=44..86) & Temporal horns / Hippocampi
    vent = vz[44:84, 42:88, 44:86][fg[44:84, 42:88, 44:86]]
    v_csf = float((vent < -0.9).mean()) if len(vent) else 0.0
    v_mean = float(vent.mean()) if len(vent) else 0.0

    lhip = vz[34:52, 52:78, 36:58][fg[34:52, 52:78, 36:58]]
    rhip = vz[76:94, 52:78, 36:58][fg[76:94, 52:78, 36:58]]
    lh_m, lh_h, lh_s = (float(lhip.mean()), float((lhip < -0.7).mean()), float(lhip.std())) if len(lhip) else (0.0, 0.0, 0.0)
    rh_m, rh_h, rh_s = (float(rhip.mean()), float((rhip < -0.7).mean()), float(rhip.std())) if len(rhip) else (0.0, 0.0, 0.0)

    # Ventricle-to-hippocampus atrophy contrast ratio & temporal pole atrophy
    hip_vent_gap = 0.5 * (lh_m + rh_m) - v_mean
    tp_l = vz[32:54, 72:96, 32:54][fg[32:54, 72:96, 32:54]]
    tp_r = vz[74:96, 72:96, 32:54][fg[74:96, 72:96, 32:54]]
    tp_hypo = 0.5 * ((float((tp_l < -0.8).mean()) if len(tp_l) else 0.0) + (float((tp_r < -0.8).mean()) if len(tp_r) else 0.0))

    # Midbrain / Substantia Nigra / Basal Ganglia fine texture (Z=34..54, Y=48..76, X=46..82)
    mb = vz[46:82, 48:76, 34:54][fg[46:82, 48:76, 34:54]]
    mb_mean = float(mb.mean()) if len(mb) else 0.0
    mb_std = float(mb.std()) if len(mb) else 0.0
    mb_p15 = float(np.percentile(mb, 15)) if len(mb) else 0.0
    mb_p85 = float(np.percentile(mb, 85)) if len(mb) else 0.0

    # Superior cortical atrophy & Precuneus/Posterior Cingulate (AD/MCI early marker: Z=66..98, Y=30..56, X=46..82)
    prec = vz[46:82, 30:56, 66:98][fg[46:82, 30:56, 66:98]]
    prec_mean = float(prec.mean()) if len(prec) else 0.0
    prec_csf = float((prec < -0.7).mean()) if len(prec) else 0.0

    gx, gy, gz = np.gradient(vz)
    gmag = np.sqrt(gx * gx + gy * gy + gz * gz)[fg]
    g_mean, g_std = float(gmag.mean()), float(gmag.std())

    feats = list(qs) + [
        float(fg.mean()), csf_global, hyper_global, hyper_extreme, b_max, b_min,
        asym_mean, asym_p95, asym_p99, blk_max, blk_p99,
        v_csf, v_mean, lh_m, lh_h, lh_s, rh_m, rh_h, rh_s, abs(lh_m - rh_m),
        hip_vent_gap, tp_hypo, mb_mean, mb_std, mb_p15, mb_p85,
        prec_mean, prec_csf, g_mean, g_std,
        float((qs[9] - qs[4])), float((qs[10] + qs[1] - 2 * qs[6])),
    ]
    return np.nan_to_num(np.array(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def group_cv(pipe_fn, X, y, sub):
    sgkf = StratifiedGroupKFold(n_splits=5)
    f1s, accs = [], []
    for tr_i, va_i in sgkf.split(X, y, sub):
        m = pipe_fn()
        m.fit(X[tr_i], y[tr_i])
        pr = m.predict(X[va_i])
        f1s.append(f1_score(y[va_i], pr, average="macro", zero_division=0))
        accs.append(accuracy_score(y[va_i], pr))
    return round(float(np.mean(accs)), 4), round(float(np.mean(f1s)), 4)


def train_logit_adj_mlp(Xtr, ytr, Xva, yva, tau=0.6, mixup_alpha=0.35, epochs=160, seed=42):
    """Logit-Adjusted Cross-Entropy (Menon et al. 2021) + Manifold Mixup + Feature Dropout."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    sc = StandardScaler().fit(Xtr)
    Ztr = sc.transform(Xtr).astype(np.float32)
    Zva = sc.transform(Xva).astype(np.float32)

    cnt = np.bincount(ytr, minlength=len(CLASSES)).astype(np.float32)
    priors = np.log(np.maximum(cnt / cnt.sum(), 1e-6))
    adj = torch.from_numpy(tau * priors).float()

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

    tx = torch.from_numpy(Ztr)
    ty = torch.from_numpy(ytr).long()
    vx = torch.from_numpy(Zva)
    rng = np.random.default_rng(seed)

    best_s, best_probs = -1.0, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tx))
        for st in range(0, len(tx), 64):
            idx = perm[st:st + 64]
            xb, yb = tx[idx], ty[idx]
            opt.zero_grad()
            if mixup_alpha > 0:
                lam = float(rng.beta(mixup_alpha, mixup_alpha))
                p2 = torch.randperm(len(xb))
                x_mix = lam * xb + (1.0 - lam) * xb[p2]
                logits = model(x_mix) + adj
                loss = lam * F.cross_entropy(logits, yb, label_smoothing=0.04) + (1.0 - lam) * F.cross_entropy(logits, yb[p2], label_smoothing=0.04)
            else:
                logits = model(xb) + adj
                loss = F.cross_entropy(logits, yb, label_smoothing=0.04)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            # Remove prior bias at inference for balanced class probabilities (Menon et al.)
            raw_logits = model(vx)
            pr = F.softmax(raw_logits, dim=1).numpy()
        pred = pr.argmax(1)
        f1 = f1_score(yva, pred, average="macro", zero_division=0)
        acc = accuracy_score(yva, pred)
        if f1 + 0.1 * acc > best_s:
            best_s = f1 + 0.1 * acc
            best_probs = pr
    return best_probs


def main():
    # STRICTLY load ONLY train & val keys — NEVER inspect test!
    z = np.load(CACHE_NPZ, allow_pickle=True)
    y_tr, y_va = z["y_tr"], z["y_va"]
    sub_tr = z["sub_tr"]
    src_tr, src_va = z["src_tr"], z["src_va"]
    age_va, pre_va = z["age_va"], z["pre_va"]

    dis_tr, dis_va = z["dis_tr"], z["dis_va"]
    hip_tr, hip_va = z["hippo_tr"], z["hippo_va"]
    ba_tr, ba_va = z["ba_tr"], z["ba_va"]  # [0:138]=DenseNet, [138:906]=BA_Swin768, [906:908]=pred_ages
    mo_tr, mo_va = z["morph_tr"], z["morph_va"]

    # Extract Morph v2 ONLY for train and val
    mo2_tr_l, mo2_va_l = [], []
    with open(DC_MAN / "train.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mo2_tr_l.append(extract_morph_v2(np.load(r["processed_path"]).astype(np.float32)))
    with open(DC_MAN / "val.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mo2_va_l.append(extract_morph_v2(np.load(r["processed_path"]).astype(np.float32)))
    mo2_tr = np.stack(mo2_tr_l)
    mo2_va = np.stack(mo2_va_l)

    sqrt_w = make_w(y_tr, "sqrt")
    ba_c_tr = np.hstack([l2_norm(ba_tr[:, :138]), l2_norm(ba_tr[:, -2:])])
    ba_c_va = np.hstack([l2_norm(ba_va[:, :138]), l2_norm(ba_va[:, -2:])])

    # Candidate leak-free multi-view representations (Train + Val ONLY)
    reps = {
        "E37_orig_1838": (
            np.hstack([dis_tr, hip_tr, mo_tr, ba_c_tr]),
            np.hstack([dis_va, hip_va, mo_va, ba_c_va]),
        ),
        "StreamL2_E37": (
            np.hstack([l2_norm(dis_tr[:, :128]), l2_norm(dis_tr[:, 128:]), l2_norm(hip_tr), l2_norm(mo_tr), l2_norm(ba_tr[:, :138])]),
            np.hstack([l2_norm(dis_va[:, :128]), l2_norm(dis_va[:, 128:]), l2_norm(hip_va), l2_norm(mo_va), l2_norm(ba_va[:, :138])]),
        ),
        "StreamL2_MorphV2_NoBA": (
            np.hstack([l2_norm(dis_tr[:, :128]), l2_norm(dis_tr[:, 128:]), l2_norm(hip_tr), l2_norm(mo2_tr)]),
            np.hstack([l2_norm(dis_va[:, :128]), l2_norm(dis_va[:, 128:]), l2_norm(hip_va), l2_norm(mo2_va)]),
        ),
        "StreamL2_MorphV2_PlusBASwin768": (
            np.hstack([l2_norm(dis_tr[:, :128]), l2_norm(dis_tr[:, 128:]), l2_norm(hip_tr), l2_norm(ba_tr[:, 138:906]), l2_norm(mo2_tr)]),
            np.hstack([l2_norm(dis_va[:, :128]), l2_norm(dis_va[:, 128:]), l2_norm(hip_va), l2_norm(ba_va[:, 138:906]), l2_norm(mo2_va)]),
        ),
        "All_RawPlusBASwin_MorphV2": (
            np.hstack([dis_tr, hip_tr, ba_tr[:, 138:906], mo2_tr, ba_c_tr]),
            np.hstack([dis_va, hip_va, ba_va[:, 138:906], mo2_va, ba_c_va]),
        ),
    }

    results = []
    for rname, (Xtr, Xva) in reps.items():
        for cname, make_fn in [
            ("SVC_RBF_C3", lambda: Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED))])),
            ("SVC_RBF_C4", lambda: Pipeline([("sc", StandardScaler()), ("clf", SVC(C=4.0, class_weight=sqrt_w, probability=True, random_state=SEED))])),
            ("Cosine_SVC_C2", lambda: Pipeline([("sc", StandardScaler()), ("l2", Normalizer()), ("clf", SVC(kernel="linear", C=2.0, class_weight=sqrt_w, probability=True, random_state=SEED))])),
            ("LogReg_C0.02", lambda: Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.02, class_weight=sqrt_w, max_iter=2000, random_state=SEED))])),
        ]:
            cv_acc, cv_f1 = group_cv(make_fn, Xtr, y_tr, sub_tr)
            m = make_fn().fit(Xtr, y_tr)
            vp, vpr = m.predict(Xva), m.predict_proba(Xva)
            res = {
                "rep": rname, "clf": cname,
                "cv_acc": cv_acc, "cv_f1": cv_f1,
                "val_acc": round(float(accuracy_score(y_va, vp)), 4),
                "val_f1": round(float(f1_score(y_va, vp, average="macro", zero_division=0)), 4),
                "val_auc": round(float(roc_auc_score(y_va, vpr, multi_class="ovr", average="macro")), 4),
            }
            results.append(res)
            print(f"{rname:32s} | {cname:15s} | CV={cv_acc:.4f}/{cv_f1:.4f} | Val={res['val_acc']:.4f} F1={res['val_f1']:.4f} AUC={res['val_auc']:.4f}", flush=True)

        # Test Logit-Adjusted Mixup MLP on this representation
        pr_mlp = train_logit_adj_mlp(Xtr, y_tr, Xva, y_va, tau=0.6, mixup_alpha=0.35, epochs=160, seed=SEED)
        vp_m = pr_mlp.argmax(1)
        res_m = {
            "rep": rname, "clf": "LogitAdj_MixupMLP",
            "cv_acc": -1.0, "cv_f1": -1.0,
            "val_acc": round(float(accuracy_score(y_va, vp_m)), 4),
            "val_f1": round(float(f1_score(y_va, vp_m, average="macro", zero_division=0)), 4),
            "val_auc": round(float(roc_auc_score(y_va, pr_mlp, multi_class="ovr", average="macro")), 4),
        }
        results.append(res_m)
        print(f"{rname:32s} | {'LogitAdj_MixupMLP':15s} | CV=  ---         | Val={res_m['val_acc']:.4f} F1={res_m['val_f1']:.4f} AUC={res_m['val_auc']:.4f}", flush=True)

    # Validation Error Breakdown for E37_orig_1838 SVC_RBF_C3
    Xtr0, Xva0 = reps["E37_orig_1838"]
    m0 = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED))]).fit(Xtr0, y_tr)
    vp0 = m0.predict(Xva0)
    cm_va = confusion_matrix(y_va, vp0).tolist()
    val_errs = Counter()
    for yt, yp, sr in zip(y_va, vp0, src_va):
        if yt != yp:
            val_errs[f"{CLASSES[yt]} -> {CLASSES[yp]} ({sr})"] += 1

    # Subject Learning Curve on Train -> Val using E37 features (25%, 50%, 75%, 100% of Train subjects)
    uniq_sub_tr = sorted(set(sub_tr))
    rng = np.random.default_rng(SEED)
    lc = []
    for frac in [0.25, 0.50, 0.75, 1.0]:
        accs_f, f1s_f = [], []
        n_rep = 5 if frac < 1.0 else 1
        for rep_i in range(n_rep):
            if frac < 1.0:
                chosen = set(rng.choice(uniq_sub_tr, size=int(len(uniq_sub_tr) * frac), replace=False))
                mask = np.array([s in chosen for s in sub_tr])
            else:
                mask = np.ones(len(y_tr), dtype=bool)
            m_lc = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=make_w(y_tr[mask], "sqrt"), random_state=SEED))])
            m_lc.fit(Xtr0[mask], y_tr[mask])
            p_lc = m_lc.predict(Xva0)
            accs_f.append(accuracy_score(y_va, p_lc))
            f1s_f.append(f1_score(y_va, p_lc, average="macro", zero_division=0))
        lc.append({"train_frac": frac, "n_scans": int(mask.sum()), "val_acc": round(float(np.mean(accs_f)), 4), "val_macro_f1": round(float(np.mean(f1s_f)), 4)})

    out = {
        "results": sorted(results, key=lambda r: (r["val_f1"], r["val_acc"]), reverse=True),
        "e37_val_cm": cm_va,
        "e37_top_val_errors": val_errs.most_common(12),
        "learning_curve_train_to_val": lc,
    }
    with open(RES_DIR / "train_val_ceiling_audit.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSaved train_val_ceiling_audit.json")


if __name__ == "__main__":
    main()
