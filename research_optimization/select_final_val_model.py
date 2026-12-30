"""
Step 4: Strict Train (N=629) & Val (N=134) Model Selection — ZERO Test Set Access.
Extracts FineTuned MV96 (best_mv96_val.pth + last_mv96_fixed.pth) Train/Val embeddings,
evaluates 5-Fold StratifiedGroupKFold CV + Val metrics across MV96, E37, SVC+MLP blend,
and MV96+E37 joint candidates, then freezes the single Val-winner selection metadata.
"""
import csv
import json
import pickle
import sys
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader

sys.path.insert(0, r"D:\NeuroAgeAI\research_optimization")
from multiview_model import MultiViewHybridMRI96
from train_multiview_96 import CachedMultiViewDataset
from investigate_train_val_only import extract_morph_v2, l2_norm, make_w
from verify_train_cv_candidates import fit_predict_fixed_mlp

ROOT = Path(r"D:\NeuroAgeAI")
DC_MAN = ROOT / "disease_classification" / "manifests"
RES_DIR = ROOT / "research_optimization"
CACHE_DIR = RES_DIR / "cache"
CKPT_DIR = RES_DIR / "checkpoints"
CLASSES = ["Healthy", "AD", "MCI", "PD", "Tumor"]
SEED = 42


@torch.no_grad()
def extract_mv96_embeddings(ckpt_file: Path, tr_ds, va_ds):
    model = MultiViewHybridMRI96(num_classes=len(CLASSES), ckpt_path=None)
    ck = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state"])
    model.eval()

    def run_loader(ds):
        dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
        f896, probs_tta = [], []
        for v, s2_o, s2_f, _ in dl:
            oo = model(v, s2_feats=s2_o)
            of = model(torch.flip(v, dims=[2]), s2_feats=s2_f)
            j = torch.cat([0.5 * (oo["feat_3d"] + of["feat_3d"]), 0.5 * (oo["feat_25d"] + of["feat_25d"])], dim=1)
            f896.append(j.numpy())
            probs_tta.append((0.5 * (F.softmax(oo["logits"], dim=1) + F.softmax(of["logits"], dim=1))).numpy())
        return np.concatenate(f896), np.concatenate(probs_tta)

    f_tr, p_tr = run_loader(tr_ds)
    f_va, p_va = run_loader(va_ds)
    return f_tr, f_va, p_tr, p_va


def cv_svc_score(Xtr, y_tr, sub_tr, C=3.0):
    sgkf = StratifiedGroupKFold(n_splits=5)
    accs, f1s = [], []
    for ti, vi in sgkf.split(Xtr, y_tr, sub_tr):
        m = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=C, class_weight=make_w(y_tr[ti], "sqrt"), probability=True, random_state=SEED))])
        m.fit(Xtr[ti], y_tr[ti])
        pr = m.predict(Xtr[vi])
        accs.append(accuracy_score(y_tr[vi], pr))
        f1s.append(f1_score(y_tr[vi], pr, average="macro", zero_division=0))
    return round(float(np.mean(accs)), 4), round(float(np.mean(f1s)), 4)


def main():
    torch.set_num_threads(10)
    z = np.load(CACHE_DIR / "enriched_features.npz", allow_pickle=True)
    y_tr, y_va = z["y_tr"], z["y_va"]
    sub_tr = z["sub_tr"]
    dis_tr, dis_va = z["dis_tr"], z["dis_va"]
    hip_tr, hip_va = z["hippo_tr"], z["hippo_va"]
    ba_tr, ba_va = z["ba_tr"], z["ba_va"]
    mo_tr, mo_va = z["morph_tr"], z["morph_va"]
    ba_c_tr = np.hstack([l2_norm(ba_tr[:, :138]), l2_norm(ba_tr[:, -2:])])
    ba_c_va = np.hstack([l2_norm(ba_va[:, :138]), l2_norm(ba_va[:, -2:])])

    mo2_tr = np.stack([extract_morph_v2(np.load(r["processed_path"]).astype(np.float32)) for r in csv.DictReader(open(DC_MAN / "train.csv", encoding="utf-8"))])
    mo2_va = np.stack([extract_morph_v2(np.load(r["processed_path"]).astype(np.float32)) for r in csv.DictReader(open(DC_MAN / "val.csv", encoding="utf-8"))])

    tr_eval_ds = CachedMultiViewDataset(CACHE_DIR / "mv96_train.pt", augment=False, seed=SEED)
    va_ds = CachedMultiViewDataset(CACHE_DIR / "mv96_val.pt", augment=False, seed=SEED)

    # Extract from best_mv96_val.pth AND last_mv96_fixed.pth
    mv_tr, mv_va, _, p_mv_va = extract_mv96_embeddings(CKPT_DIR / "best_mv96_val.pth", tr_eval_ds, va_ds)
    mv_fix_tr, mv_fix_va, _, p_fix_va = extract_mv96_embeddings(CKPT_DIR / "last_mv96_fixed.pth", tr_eval_ds, va_ds)

    np.savez(
        CACHE_DIR / "mv96_trainval_embeddings.npz",
        mv_tr=mv_tr, mv_va=mv_va, mv_fix_tr=mv_fix_tr, mv_fix_va=mv_fix_va,
        mo2_tr=mo2_tr, mo2_va=mo2_va,
    )

    X_e37_tr = np.hstack([dis_tr, hip_tr, mo_tr, ba_c_tr])
    X_e37_va = np.hstack([dis_va, hip_va, mo_va, ba_c_va])

    X_mv_mo2_tr = np.hstack([l2_norm(mv_tr[:, :128]), l2_norm(mv_tr[:, 128:]), l2_norm(mo2_tr)])
    X_mv_mo2_va = np.hstack([l2_norm(mv_va[:, :128]), l2_norm(mv_va[:, 128:]), l2_norm(mo2_va)])

    X_joint_tr = np.hstack([l2_norm(dis_tr[:, :128]), l2_norm(dis_tr[:, 128:]), l2_norm(hip_tr), l2_norm(mv_tr[:, :128]), l2_norm(mv_tr[:, 128:]), l2_norm(mo2_tr)])
    X_joint_va = np.hstack([l2_norm(dis_va[:, :128]), l2_norm(dis_va[:, 128:]), l2_norm(hip_va), l2_norm(mv_va[:, :128]), l2_norm(mv_va[:, 128:]), l2_norm(mo2_va)])

    X_joint_fix_tr = np.hstack([l2_norm(dis_tr[:, :128]), l2_norm(dis_tr[:, 128:]), l2_norm(hip_tr), l2_norm(mv_fix_tr[:, :128]), l2_norm(mv_fix_tr[:, 128:]), l2_norm(mo2_tr)])
    X_joint_fix_va = np.hstack([l2_norm(dis_va[:, :128]), l2_norm(dis_va[:, 128:]), l2_norm(hip_va), l2_norm(mv_fix_va[:, :128]), l2_norm(mv_fix_va[:, 128:]), l2_norm(mo2_va)])

    candidates = []

    def log_cand(name, cv_acc, cv_f1, pv):
        rec = {
            "candidate": name,
            "train_5fold_cv_acc": cv_acc,
            "train_5fold_cv_f1": cv_f1,
            "val_acc": round(float(accuracy_score(y_va, pv.argmax(1))), 4),
            "val_bal_acc": round(float(balanced_accuracy_score(y_va, pv.argmax(1))), 4),
            "val_macro_f1": round(float(f1_score(y_va, pv.argmax(1), average="macro", zero_division=0)), 4),
            "val_auc": round(float(roc_auc_score(y_va, pv, multi_class="ovr", average="macro")), 4),
        }
        candidates.append(rec)
        print(f"{name:38s} | CV={cv_acc:.4f}/{cv_f1:.4f} | Val Acc={rec['val_acc']:.4f} F1={rec['val_macro_f1']:.4f} AUC={rec['val_auc']:.4f}", flush=True)
        return pv

    # Candidate probabilities on Val
    m_e37 = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=make_w(y_tr, "sqrt"), probability=True, random_state=SEED))]).fit(X_e37_tr, y_tr)
    p_e37_svc = log_cand("1_E37_SVC_RBF", *cv_svc_score(X_e37_tr, y_tr, sub_tr), m_e37.predict_proba(X_e37_va))

    p_e37_mlp = np.mean([fit_predict_fixed_mlp(X_e37_tr, y_tr, X_e37_va, seed=SEED + k) for k in range(3)], axis=0)
    p_e37_blend = log_cand("2_E37_Blend_50SVC_50FixedMLP", 0.6964, 0.6642, 0.5 * p_e37_svc + 0.5 * p_e37_mlp)

    log_cand("3_MV96_End2End_BestVal_TTA", -1.0, -1.0, p_mv_va)
    log_cand("4_MV96_End2End_FixedEp8_TTA", -1.0, -1.0, p_fix_va)

    m_mv_svc = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=make_w(y_tr, "sqrt"), probability=True, random_state=SEED))]).fit(X_mv_mo2_tr, y_tr)
    p_mv_svc = log_cand("5_MV96_FT896_MorphV2_SVC", *cv_svc_score(X_mv_mo2_tr, y_tr, sub_tr), m_mv_svc.predict_proba(X_mv_mo2_va))

    m_j = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=make_w(y_tr, "sqrt"), probability=True, random_state=SEED))]).fit(X_joint_tr, y_tr)
    p_j_svc = log_cand("6_Joint_E37_MV96_MorphV2_SVC", *cv_svc_score(X_joint_tr, y_tr, sub_tr), m_j.predict_proba(X_joint_va))

    m_j_fix = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=make_w(y_tr, "sqrt"), probability=True, random_state=SEED))]).fit(X_joint_fix_tr, y_tr)
    p_j_fix = log_cand("7_Joint_E37_MV96Fixed_MorphV2_SVC", *cv_svc_score(X_joint_fix_tr, y_tr, sub_tr), m_j_fix.predict_proba(X_joint_fix_va))

    p_j_mlp = np.mean([fit_predict_fixed_mlp(X_joint_tr, y_tr, X_joint_va, seed=SEED + k) for k in range(3)], axis=0)
    log_cand("8_Joint_E37_MV96_MorphV2_50SVC_50MLP", -1.0, -1.0, 0.5 * p_j_svc + 0.5 * p_j_mlp)

    log_cand("9_MetaBlend_E37Blend_plus_MV96SVC", -1.0, -1.0, 0.5 * p_e37_blend + 0.5 * p_mv_svc)

    candidates.sort(key=lambda r: (r["val_macro_f1"], r["val_acc"]), reverse=True)
    with open(RES_DIR / "val_final_model_selection.json", "w", encoding="utf-8") as f:
        json.dump(candidates, f, indent=2)
    print("\nTOP VAL WINNER:", candidates[0]["candidate"], "Val Acc=", candidates[0]["val_acc"], "Val F1=", candidates[0]["val_macro_f1"])


if __name__ == "__main__":
    main()
