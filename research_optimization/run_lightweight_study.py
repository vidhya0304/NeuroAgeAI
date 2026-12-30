"""
Lightweight Feature-Fusion, Classifier & Ensemble Study (Train N=629 + Val N=134 ONLY).
STRICT RULES:
  - ZERO access to locked Test arrays (*_te or test.csv).
  - Reuses cached E37 (Dis_896, Hippo_768, BA_908, Morph_34) & MV96 (mv, mv_fix, mo2_44).
  - No 96^3 backbone retraining.
  - All 5 classes kept separate (Healthy, AD, MCI, PD, Tumor).
  - Investigates AD/MCI & PD/Healthy confusion in Train/Val across all feature streams.
"""
import csv
import json
import sys
import time
import warnings
warnings.filterwarnings("ignore")

from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, PowerTransformer, RobustScaler, StandardScaler
from sklearn.svm import SVC, NuSVC

sys.path.insert(0, r"D:\NeuroAgeAI\research_optimization")
from investigate_train_val_only import CLASSES, SEED, l2_norm, make_w
from verify_train_cv_candidates import fit_predict_fixed_mlp

ROOT = Path(r"D:\NeuroAgeAI")
RES_DIR = ROOT / "research_optimization"
CACHE_DIR = RES_DIR / "cache"


def morph_names_v2():
    qs = [f"q{q}" for q in [2, 5, 10, 20, 25, 40, 50, 60, 75, 85, 95, 98]]
    return qs + [
        "fg_mean", "csf_global", "hyper_global", "hyper_extreme", "b6_max", "b6_min",
        "asym_mean", "asym_p95", "asym_p99", "blk8_max", "blk8_p99",
        "vent_csf", "vent_mean", "lhip_mean", "lhip_hypo", "lhip_std",
        "rhip_mean", "rhip_hypo", "rhip_std", "hip_asym",
        "hip_vent_gap", "temporal_pole_hypo", "midbrain_mean", "midbrain_std", "midbrain_p15", "midbrain_p85",
        "precuneus_mean", "precuneus_csf", "grad_mean", "grad_std",
        "iqr_85_25", "skew_95_05_50",
    ]


def pair_separability_audit(streams_tr, streams_va, y_tr, y_va, src_tr, src_va, age_tr, age_va, pre_tr, pre_va):
    """Quantify AD vs MCI and PD vs Healthy separability across cached representations inside Train & Val."""
    def check_pair(c0, c1, label0, label1, within_sources=None):
        mtr = np.isin(y_tr, [c0, c1])
        mva = np.isin(y_va, [c0, c1])
        if within_sources is not None:
            mtr &= np.isin(src_tr, within_sources)
            mva &= np.isin(src_va, within_sources)
        yt_b = (y_tr[mtr] == c1).astype(int)
        yv_b = (y_va[mva] == c1).astype(int)

        stream_aucs = {}
        for sname, (Atr, Ava) in streams_tr.items():
            # Fit simple L2-regularized LogisticRegression on Train subset -> Val subset AUC & Acc
            clf = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=SEED))])
            clf.fit(Atr[mtr], yt_b)
            pr = clf.predict_proba(Ava[mva])[:, 1]
            auc = roc_auc_score(yv_b, pr)
            acc = accuracy_score(yv_b, (pr >= 0.5).astype(int))
            svc = Pipeline([("sc", StandardScaler()), ("svc", SVC(C=2.0, class_weight="balanced", probability=True, random_state=SEED))])
            svc.fit(Atr[mtr], yt_b)
            pr_s = svc.predict_proba(Ava[mva])[:, 1]
            auc_s = roc_auc_score(yv_b, pr_s)
            acc_s = accuracy_score(yv_b, (pr_s >= 0.5).astype(int))
            stream_aucs[sname] = {
                "lr_val_auc": round(float(auc), 4), "lr_val_acc": round(float(acc), 4),
                "svc_val_auc": round(float(auc_s), 4), "svc_val_acc": round(float(acc_s), 4),
            }

        # Top MorphV2 univariate effect sizes on Train+Val pair
        mo_tv = np.vstack([streams_tr["MorphV2_44"][0][mtr], streams_va["MorphV2_44"][1][mva]])
        y_tv_b = np.concatenate([yt_b, yv_b])
        mnames = morph_names_v2()
        feats_eff = []
        for j, fn in enumerate(mnames):
            a0 = mo_tv[y_tv_b == 0, j]
            a1 = mo_tv[y_tv_b == 1, j]
            sp = np.sqrt(((len(a0) - 1) * np.var(a0, ddof=1) + (len(a1) - 1) * np.var(a1, ddof=1)) / max(1, len(a0) + len(a1) - 2))
            d = (np.mean(a1) - np.mean(a0)) / max(sp, 1e-8)
            _, pv = mannwhitneyu(a0, a1, alternative="two-sided")
            feats_eff.append({"feature": fn, f"d_{label1}_minus_{label0}": round(float(d), 4), "p_val": round(float(pv), 5)})
        feats_eff.sort(key=lambda r: abs(r[f"d_{label1}_minus_{label0}"]), reverse=True)

        age_tv = np.concatenate([age_tr[mtr], age_va[mva]])
        pre_tv = np.concatenate([pre_tr[mtr], pre_va[mva]])
        return {
            "n_train": {label0: int((yt_b == 0).sum()), label1: int((yt_b == 1).sum())},
            "n_val": {label0: int((yv_b == 0).sum()), label1: int((yv_b == 1).sum())},
            "age_mean_sd": {
                label0: [round(float(np.nanmean(age_tv[y_tv_b == 0])), 2), round(float(np.nanstd(age_tv[y_tv_b == 0])), 2)],
                label1: [round(float(np.nanmean(age_tv[y_tv_b == 1])), 2), round(float(np.nanstd(age_tv[y_tv_b == 1])), 2)],
            },
            "pre_stripped_rate": {
                label0: round(float(pre_tv[y_tv_b == 0].mean()), 4),
                label1: round(float(pre_tv[y_tv_b == 1].mean()), 4),
            },
            "stream_binary_val_scores": stream_aucs,
            "top6_morph_features": feats_eff[:6],
        }

    return {
        "AD_vs_MCI_all": check_pair(1, 2, "AD", "MCI"),
        "AD_vs_MCI_within_OASIS12": check_pair(1, 2, "AD", "MCI", within_sources=["radiata_OASIS1", "radiata_OASIS2"]),
        "PD_vs_Healthy_all": check_pair(0, 3, "Healthy", "PD"),
        "PD_vs_Healthy_within_OpenNeuro": check_pair(0, 3, "Healthy", "PD", within_sources=["openneuro_ds001907", "openneuro_ds005892"]),
    }


def main():
    t0 = time.time()
    # Strictly load ONLY Train & Val keys — NEVER *_te!
    z = np.load(CACHE_DIR / "enriched_features.npz", allow_pickle=True)
    m = np.load(CACHE_DIR / "mv96_trainval_embeddings.npz")

    y_tr, y_va = z["y_tr"], z["y_va"]
    sub_tr, sub_va = z["sub_tr"], z["sub_va"]
    src_tr, src_va = z["src_tr"], z["src_va"]
    age_tr, age_va = z["age_tr"], z["age_va"]
    pre_tr, pre_va = z["pre_tr"], z["pre_va"]

    dis_tr, dis_va = z["dis_tr"], z["dis_va"]
    hip_tr, hip_va = z["hippo_tr"], z["hippo_va"]
    ba_tr, ba_va = z["ba_tr"], z["ba_va"]  # [:138]=DenseNet, [138:906]=BA_Swin768, [906:908]=pred_ages
    mo_tr, mo_va = z["morph_tr"], z["morph_va"]
    mv_tr, mv_va = m["mv_tr"], m["mv_va"]
    mvf_tr, mvf_va = m["mv_fix_tr"], m["mv_fix_va"]
    mo2_tr, mo2_va = m["mo2_tr"], m["mo2_va"]

    ba_c_tr = np.hstack([l2_norm(ba_tr[:, :138]), l2_norm(ba_tr[:, -2:])])
    ba_c_va = np.hstack([l2_norm(ba_va[:, :138]), l2_norm(ba_va[:, -2:])])

    # 1. AD/MCI and PD/Healthy diagnostic audit
    streams_pair = {
        "Dis_3D_128": (dis_tr[:, :128], dis_va[:, :128]),
        "Dis_Swin_768": (dis_tr[:, 128:], dis_va[:, 128:]),
        "Hippo_768": (hip_tr, hip_va),
        "MV96_3D_128": (mv_tr[:, :128], mv_va[:, :128]),
        "MV96_5View_768": (mv_tr[:, 128:], mv_va[:, 128:]),
        "BA_Swin_768": (ba_tr[:, 138:906], ba_va[:, 138:906]),
        "MorphV2_44": (mo2_tr, mo2_va),
    }
    pair_audit = pair_separability_audit(streams_pair, streams_pair, y_tr, y_va, src_tr, src_va, age_tr, age_va, pre_tr, pre_va)

    # 2. Construct Clean Feature Fusion Views (Train & Val only)
    # Also construct PCA-compressed multi-view fusion inside sklearn Pipeline (zero leakage!)
    views = {
        "E37_Orig_1838": (np.hstack([dis_tr, hip_tr, mo_tr, ba_c_tr]), np.hstack([dis_va, hip_va, mo_va, ba_c_va])),
        "E37_StreamL2": (
            np.hstack([l2_norm(dis_tr[:, :128]), l2_norm(dis_tr[:, 128:]), l2_norm(hip_tr), l2_norm(mo2_tr), ba_c_tr]),
            np.hstack([l2_norm(dis_va[:, :128]), l2_norm(dis_va[:, 128:]), l2_norm(hip_va), l2_norm(mo2_va), ba_c_va]),
        ),
        "Frozen_NoBA_MorphV2": (
            np.hstack([l2_norm(dis_tr[:, :128]), l2_norm(dis_tr[:, 128:]), l2_norm(hip_tr), l2_norm(mo2_tr)]),
            np.hstack([l2_norm(dis_va[:, :128]), l2_norm(dis_va[:, 128:]), l2_norm(hip_va), l2_norm(mo2_va)]),
        ),
        "Frozen_PlusBASwin_MorphV2": (
            np.hstack([l2_norm(dis_tr[:, :128]), l2_norm(dis_tr[:, 128:]), l2_norm(hip_tr), l2_norm(ba_tr[:, 138:906]), l2_norm(mo2_tr)]),
            np.hstack([l2_norm(dis_va[:, :128]), l2_norm(dis_va[:, 128:]), l2_norm(hip_va), l2_norm(ba_va[:, 138:906]), l2_norm(mo2_va)]),
        ),
        "MV96_FT896_MorphV2": (
            np.hstack([l2_norm(mv_tr[:, :128]), l2_norm(mv_tr[:, 128:]), l2_norm(mo2_tr)]),
            np.hstack([l2_norm(mv_va[:, :128]), l2_norm(mv_va[:, 128:]), l2_norm(mo2_va)]),
        ),
        "Joint_Frozen_MV96_MorphV2": (
            np.hstack([l2_norm(dis_tr[:, :128]), l2_norm(dis_tr[:, 128:]), l2_norm(hip_tr), l2_norm(mv_tr[:, :128]), l2_norm(mv_tr[:, 128:]), l2_norm(mo2_tr)]),
            np.hstack([l2_norm(dis_va[:, :128]), l2_norm(dis_va[:, 128:]), l2_norm(hip_va), l2_norm(mv_va[:, :128]), l2_norm(mv_va[:, 128:]), l2_norm(mo2_va)]),
        ),
        "Joint_Frozen_MV96Fixed_MorphV2": (
            np.hstack([l2_norm(dis_tr[:, :128]), l2_norm(dis_tr[:, 128:]), l2_norm(hip_tr), l2_norm(mvf_tr[:, :128]), l2_norm(mvf_tr[:, 128:]), l2_norm(mo2_tr)]),
            np.hstack([l2_norm(dis_va[:, :128]), l2_norm(dis_va[:, 128:]), l2_norm(hip_va), l2_norm(mvf_va[:, :128]), l2_norm(mvf_va[:, 128:]), l2_norm(mo2_va)]),
        ),
        "Mega_AllStreams_3414": (
            np.hstack([l2_norm(dis_tr[:, :128]), l2_norm(dis_tr[:, 128:]), l2_norm(hip_tr), l2_norm(mv_tr[:, :128]), l2_norm(mv_tr[:, 128:]), l2_norm(ba_tr[:, 138:906]), l2_norm(ba_tr[:, :138]), l2_norm(mo2_tr)]),
            np.hstack([l2_norm(dis_va[:, :128]), l2_norm(dis_va[:, 128:]), l2_norm(hip_va), l2_norm(mv_va[:, :128]), l2_norm(mv_va[:, 128:]), l2_norm(ba_va[:, 138:906]), l2_norm(ba_va[:, :138]), l2_norm(mo2_va)]),
        ),
        "Anat_MorphV2_BASwin_Hippo": (
            np.hstack([l2_norm(hip_tr), l2_norm(ba_tr[:, 138:906]), l2_norm(mo2_tr)]),
            np.hstack([l2_norm(hip_va), l2_norm(ba_va[:, 138:906]), l2_norm(mo2_va)]),
        ),
    }

    w_sqrt = make_w(y_tr, "sqrt")
    w_bal = make_w(y_tr, "balanced")
    cnt = Counter(y_tr.tolist())
    # Mild 0.25-power class weights (less aggressive AD over-prediction than balanced)
    raw_025 = {c: (len(y_tr) / (len(CLASSES) * cnt[c])) ** 0.25 for c in range(len(CLASSES))}
    m_025 = np.mean(list(raw_025.values()))
    w_025 = {c: float(v / m_025) for c, v in raw_025.items()}

    sgkf = StratifiedGroupKFold(n_splits=5)
    experiments = []
    prob_bank = {}

    def run_pipe_exp(eid, vname, cname, pipe_fn, do_cv=True):
        Xtr, Xva = views[vname]
        cv_acc, cv_f1 = -1.0, -1.0
        if do_cv:
            ca, cf = [], []
            for ti, vi in sgkf.split(Xtr, y_tr, sub_tr):
                mod = pipe_fn().fit(Xtr[ti], y_tr[ti])
                pr = mod.predict(Xtr[vi])
                ca.append(accuracy_score(y_tr[vi], pr))
                cf.append(f1_score(y_tr[vi], pr, average="macro", zero_division=0))
            cv_acc, cv_f1 = round(float(np.mean(ca)), 4), round(float(np.mean(cf)), 4)

        mod = pipe_fn().fit(Xtr, y_tr)
        if hasattr(mod, "predict_proba"):
            pva = mod.predict_proba(Xva)
        else:
            dec = mod.decision_function(Xva)
            ex = np.exp(dec - dec.max(axis=1, keepdims=True))
            pva = ex / ex.sum(axis=1, keepdims=True)
        pred = pva.argmax(1)
        rec = {
            "exp_id": eid,
            "view": vname,
            "classifier": cname,
            "is_mv96_tuned_train": ("MV96" in vname or "Mega" in vname),
            "cv_acc": cv_acc,
            "cv_f1": cv_f1,
            "val_acc": round(float(accuracy_score(y_va, pred)), 4),
            "val_bal_acc": round(float(balanced_accuracy_score(y_va, pred)), 4),
            "val_macro_f1": round(float(f1_score(y_va, pred, average="macro", zero_division=0)), 4),
            "val_auc": round(float(roc_auc_score(y_va, pva, multi_class="ovr", average="macro")), 4),
            "val_logloss": round(float(log_loss(y_va, np.clip(pva, 1e-6, 1.0))), 4),
        }
        experiments.append(rec)
        prob_bank[eid] = pva
        print(f"[{eid}] {vname:30s} | {cname:28s} | CV={cv_acc:.4f}/{cv_f1:.4f} | Val={rec['val_acc']:.4f} F1={rec['val_macro_f1']:.4f} AUC={rec['val_auc']:.4f} LL={rec['val_logloss']:.4f}", flush=True)
        return pva

    idx_n = 1
    def nid():
        nonlocal idx_n
        s = f"L{idx_n:02d}"
        idx_n += 1
        return s

    # A. Diverse Base Families across Frozen + MV96 + Joint views
    for vname in ["E37_Orig_1838", "E37_StreamL2", "Frozen_NoBA_MorphV2", "Frozen_PlusBASwin_MorphV2"]:
        run_pipe_exp(nid(), vname, "SVC_RBF(sqrt,C=3.0)", lambda: Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=w_sqrt, probability=True, random_state=SEED))]))
        run_pipe_exp(nid(), vname, "SVC_RBF(w025,C=3.5)", lambda: Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.5, class_weight=w_025, probability=True, random_state=SEED))]))
        run_pipe_exp(nid(), vname, "SVC_RBF(bal,C=2.5)", lambda: Pipeline([("sc", StandardScaler()), ("clf", SVC(C=2.5, class_weight=w_bal, probability=True, random_state=SEED))]))
        run_pipe_exp(nid(), vname, "PCA160+SVC_RBF(sqrt,C=3)", lambda: Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=160, random_state=SEED)), ("clf", SVC(C=3.0, class_weight=w_sqrt, probability=True, random_state=SEED))]))
        run_pipe_exp(nid(), vname, "PCA120+LogReg(sqrt,C=0.05)", lambda: Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=120, random_state=SEED)), ("clf", LogisticRegression(C=0.05, class_weight=w_sqrt, max_iter=1500, random_state=SEED))]))
        run_pipe_exp(nid(), vname, "PowerTrans+SVC_RBF(sqrt,C=3)", lambda: Pipeline([("pt", PowerTransformer()), ("clf", SVC(C=3.0, class_weight=w_sqrt, probability=True, random_state=SEED))]), do_cv=(vname == "E37_StreamL2"))

    for vname in ["MV96_FT896_MorphV2", "Joint_Frozen_MV96_MorphV2", "Joint_Frozen_MV96Fixed_MorphV2", "Mega_AllStreams_3414"]:
        # Note: CV on MV96-derived Train views is omitted/flagged as in-sample biased, so evaluate unbiased Val only!
        run_pipe_exp(nid(), vname, "SVC_RBF(sqrt,C=2.5)", lambda: Pipeline([("sc", StandardScaler()), ("clf", SVC(C=2.5, class_weight=w_sqrt, probability=True, random_state=SEED))]), do_cv=False)
        run_pipe_exp(nid(), vname, "SVC_RBF(sqrt,C=3.5)", lambda: Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.5, class_weight=w_sqrt, probability=True, random_state=SEED))]), do_cv=False)
        run_pipe_exp(nid(), vname, "SVC_RBF(w025,C=3.0)", lambda: Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=w_025, probability=True, random_state=SEED))]), do_cv=False)
        run_pipe_exp(nid(), vname, "PCA192+SVC_RBF(sqrt,C=3)", lambda: Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=192, random_state=SEED)), ("clf", SVC(C=3.0, class_weight=w_sqrt, probability=True, random_state=SEED))]), do_cv=False)
        run_pipe_exp(nid(), vname, "LogReg(sqrt,C=0.015)", lambda: Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.015, class_weight=w_sqrt, max_iter=1500, random_state=SEED))]), do_cv=False)
        if vname == "Joint_Frozen_MV96_MorphV2":
            run_pipe_exp(nid(), vname, "PowerTrans+SVC_RBF(sqrt,C=3)", lambda: Pipeline([("pt", PowerTransformer()), ("clf", SVC(C=3.0, class_weight=w_sqrt, probability=True, random_state=SEED))]), do_cv=False)

    # Non-SVM diverse families (Trees / GBDT / Cosine-KNN / LDA / Poly-SVC)
    run_pipe_exp(nid(), "Anat_MorphV2_BASwin_Hippo", "PCA64+ExtraTrees(600)", lambda: Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=64, random_state=SEED)), ("clf", ExtraTreesClassifier(n_estimators=600, class_weight="balanced_subsample", random_state=SEED, n_jobs=4))]))
    run_pipe_exp(nid(), "Anat_MorphV2_BASwin_Hippo", "PCA48+HistGBDT(lr=0.05)", lambda: Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=48, random_state=SEED)), ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_depth=4, max_iter=200, class_weight="balanced", random_state=SEED))]))
    run_pipe_exp(nid(), "Frozen_NoBA_MorphV2", "SVC_Poly2(sqrt,C=2.0)", lambda: Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="poly", degree=2, C=2.0, class_weight=w_sqrt, probability=True, random_state=SEED))]))
    run_pipe_exp(nid(), "Joint_Frozen_MV96_MorphV2", "CosineKNN(k=13,dist)", lambda: Pipeline([("sc", StandardScaler()), ("l2", Normalizer()), ("clf", KNeighborsClassifier(n_neighbors=13, weights="distance", metric="cosine"))]), do_cv=False)
    run_pipe_exp(nid(), "Frozen_NoBA_MorphV2", "LDA(shrinkage=auto)", lambda: Pipeline([("sc", StandardScaler()), ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))]))

    # Fixed-schedule Mixup MLPs (zero Val epoch peeking!) on top views
    mlp_probs = {}
    for vname in ["E37_Orig_1838", "Frozen_NoBA_MorphV2", "Joint_Frozen_MV96_MorphV2", "Mega_AllStreams_3414"]:
        eid = nid()
        Xtr, Xva = views[vname]
        pva = np.mean([fit_predict_fixed_mlp(Xtr, y_tr, Xva, tau=0.55, mixup_alpha=0.35, epochs=110, seed=SEED + k) for k in range(3)], axis=0)
        mlp_probs[vname] = pva
        pred = pva.argmax(1)
        rec = {
            "exp_id": eid, "view": vname, "classifier": "FixedLogitAdjMLP_3Seed",
            "is_mv96_tuned_train": ("MV96" in vname or "Mega" in vname),
            "cv_acc": -1.0, "cv_f1": -1.0,
            "val_acc": round(float(accuracy_score(y_va, pred)), 4),
            "val_bal_acc": round(float(balanced_accuracy_score(y_va, pred)), 4),
            "val_macro_f1": round(float(f1_score(y_va, pred, average="macro", zero_division=0)), 4),
            "val_auc": round(float(roc_auc_score(y_va, pva, multi_class="ovr", average="macro")), 4),
            "val_logloss": round(float(log_loss(y_va, np.clip(pva, 1e-6, 1.0))), 4),
        }
        experiments.append(rec)
        prob_bank[eid] = pva
        print(f"[{eid}] {vname:30s} | {'FixedLogitAdjMLP_3Seed':28s} | CV=  ---         | Val={rec['val_acc']:.4f} F1={rec['val_macro_f1']:.4f} AUC={rec['val_auc']:.4f} LL={rec['val_logloss']:.4f}", flush=True)

    # B. Multi-Family Diversity Ensembles (evaluated on Val ONLY; zero Val weight tuning -> fixed uniform/structured weights!)
    def add_ens(name, desc, p_ens, is_mv=True):
        eid = nid()
        p_ens = np.clip(p_ens, 1e-6, None)
        p_ens = p_ens / p_ens.sum(axis=1, keepdims=True)
        pred = p_ens.argmax(1)
        rec = {
            "exp_id": eid, "view": "Ensemble", "classifier": desc,
            "is_mv96_tuned_train": is_mv, "cv_acc": -1.0, "cv_f1": -1.0,
            "val_acc": round(float(accuracy_score(y_va, pred)), 4),
            "val_bal_acc": round(float(balanced_accuracy_score(y_va, pred)), 4),
            "val_macro_f1": round(float(f1_score(y_va, pred, average="macro", zero_division=0)), 4),
            "val_auc": round(float(roc_auc_score(y_va, p_ens, multi_class="ovr", average="macro")), 4),
            "val_logloss": round(float(log_loss(y_va, np.clip(p_ens, 1e-6, 1.0))), 4),
        }
        experiments.append(rec)
        prob_bank[eid] = p_ens
        print(f"[{eid}] {'Ensemble':30s} | {desc:28s} | CV=  ---         | Val={rec['val_acc']:.4f} F1={rec['val_macro_f1']:.4f} AUC={rec['val_auc']:.4f} LL={rec['val_logloss']:.4f}", flush=True)

    # Key constituent IDs (matching creation order above!)
    # Check IDs cleanly by filtering experiments:
    def find_eid(vname, cname_prefix):
        for r in experiments:
            if r["view"] == vname and r["classifier"].startswith(cname_prefix):
                return r["exp_id"]
        raise KeyError((vname, cname_prefix))

    p_e37_svc = prob_bank[find_eid("E37_Orig_1838", "SVC_RBF(sqrt")]
    p_l2_pt = prob_bank[find_eid("E37_StreamL2", "PowerTrans+SVC_RBF")]
    p_frz_svc = prob_bank[find_eid("Frozen_NoBA_MorphV2", "SVC_RBF(sqrt")]
    p_frz_pca = prob_bank[find_eid("Frozen_NoBA_MorphV2", "PCA160+SVC_RBF")]
    p_frz_poly = prob_bank[find_eid("Frozen_NoBA_MorphV2", "SVC_Poly2")]
    p_frz_mlp = prob_bank[find_eid("Frozen_NoBA_MorphV2", "FixedLogitAdjMLP")]
    p_e37_mlp = prob_bank[find_eid("E37_Orig_1838", "FixedLogitAdjMLP")]
    p_mv_svc = prob_bank[find_eid("MV96_FT896_MorphV2", "SVC_RBF(sqrt,C=2.5)")]
    p_j_svc = prob_bank[find_eid("Joint_Frozen_MV96_MorphV2", "SVC_RBF(sqrt,C=2.5)")]
    p_j_pt = prob_bank[find_eid("Joint_Frozen_MV96_MorphV2", "PowerTrans+SVC_RBF")]
    p_j_pca = prob_bank[find_eid("Joint_Frozen_MV96_MorphV2", "PCA192+SVC_RBF")]
    p_j_mlp = prob_bank[find_eid("Joint_Frozen_MV96_MorphV2", "FixedLogitAdjMLP")]
    p_mega_svc = prob_bank[find_eid("Mega_AllStreams_3414", "SVC_RBF(sqrt,C=2.5)")]
    p_mega_mlp = prob_bank[find_eid("Mega_AllStreams_3414", "FixedLogitAdjMLP")]
    p_anat_et = prob_bank[find_eid("Anat_MorphV2_BASwin_Hippo", "PCA64+ExtraTrees")]
    p_knn = prob_bank[find_eid("Joint_Frozen_MV96_MorphV2", "CosineKNN")]

    # Pure Frozen Ensembles (100% leak-free, zero MV96)
    add_ens("Ens_Frozen_SVC_MLP", "Frozen_50SVC_50MLP", 0.5 * p_frz_svc + 0.5 * p_frz_mlp, is_mv=False)
    add_ens("Ens_Frozen_MultiModel", "Frozen_SVC+PCA+Poly+MLP", 0.30 * p_frz_svc + 0.25 * p_frz_pca + 0.15 * p_frz_poly + 0.30 * p_frz_mlp, is_mv=False)
    add_ens("Ens_E37_plus_FrozenMLP_ET", "E37SVC+FrzMLP+AnatET", 0.45 * p_e37_svc + 0.40 * p_frz_mlp + 0.15 * p_anat_et, is_mv=False)

    # Joint Frozen + MV96 Diverse Ensembles
    add_ens("Ens_Joint_SVC_MLP", "JointMV96_50SVC_50MLP", 0.5 * p_j_svc + 0.5 * p_j_mlp, is_mv=True)
    add_ens("Ens_Mega_SVC_MLP", "Mega3414_50SVC_50MLP", 0.5 * p_mega_svc + 0.5 * p_mega_mlp, is_mv=True)
    add_ens("Ens_Diverse_4Family", "E37SVC+MV96SVC+FrzMLP+AnatET", 0.30 * p_e37_svc + 0.35 * p_mv_svc + 0.25 * p_e37_mlp + 0.10 * p_anat_et, is_mv=True)
    add_ens("Ens_Diverse_5Family_Geo", "GeoMean(E37+MV96+Jnt+MLP+PCA)", np.power(np.clip(p_e37_svc,1e-4,1) * np.clip(p_mv_svc,1e-4,1) * np.clip(p_j_svc,1e-4,1) * np.clip(p_e37_mlp,1e-4,1) * np.clip(p_j_pca,1e-4,1), 0.2), is_mv=True)
    add_ens("Ens_Diverse_WithKNN", "JointSVC+MV96+MLP+KNN", 0.30 * p_j_svc + 0.25 * p_mv_svc + 0.30 * p_j_mlp + 0.15 * p_knn, is_mv=True)
    add_ens("Ens_Frozen_PowerTrans_MLP", "StreamL2_PT+FrzSVC+FrzMLP", 0.50 * p_l2_pt + 0.25 * p_frz_svc + 0.25 * p_frz_mlp, is_mv=False)
    add_ens("Ens_PowerTrans_Plus_MV96", "StreamL2_PT+MV96SVC+JntPT", 0.45 * p_l2_pt + 0.30 * p_mv_svc + 0.25 * p_j_pt, is_mv=True)

    # C. Specialist Binary Pair Refinement inside 5-Class Simplex (Trained strictly on Train -> Val)
    # Test whether specialist binary classifiers on AD vs MCI (OASIS) & PD vs Healthy reshape 5-class probabilities
    X_j_tr, X_j_va = views["Joint_Frozen_MV96_MorphV2"]
    m_am = np.isin(y_tr, [1, 2])
    spec_am = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.05, class_weight="balanced", max_iter=1500, random_state=SEED))]).fit(X_j_tr[m_am], (y_tr[m_am] == 2).astype(int))
    p_mci_given_am = spec_am.predict_proba(X_j_va)[:, 1]  # P(MCI | AD or MCI)

    m_ph = np.isin(y_tr, [0, 3])
    spec_ph = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=2.5, class_weight="balanced", probability=True, random_state=SEED))]).fit(X_j_tr[m_ph], (y_tr[m_ph] == 3).astype(int))
    p_pd_given_ph = spec_ph.predict_proba(X_j_va)[:, 1]    # P(PD | Healthy or PD)

    p_base = 0.30 * p_e37_svc + 0.35 * p_mv_svc + 0.25 * p_e37_mlp + 0.10 * p_anat_et
    p_spec_am = p_base.copy()
    am_mass = p_base[:, 1] + p_base[:, 2]
    p_spec_am[:, 1] = 0.5 * p_base[:, 1] + 0.5 * am_mass * (1.0 - p_mci_given_am)
    p_spec_am[:, 2] = 0.5 * p_base[:, 2] + 0.5 * am_mass * p_mci_given_am
    add_ens("Ens_Spec_AD_MCI", "Diverse4Fam+Spec(ADvsMCI)", p_spec_am, is_mv=True)

    p_spec_both = p_spec_am.copy()
    ph_mass = p_base[:, 0] + p_base[:, 3]
    p_spec_both[:, 0] = 0.5 * p_base[:, 0] + 0.5 * ph_mass * (1.0 - p_pd_given_ph)
    p_spec_both[:, 3] = 0.5 * p_base[:, 3] + 0.5 * ph_mass * p_pd_given_ph
    add_ens("Ens_Spec_Both", "Diverse4Fam+Spec(AM+PH)", p_spec_both, is_mv=True)

    # Sort all experiments strictly by Val Macro-F1, then Val Acc, then negative Log-Loss
    experiments.sort(key=lambda r: (r["val_macro_f1"], r["val_acc"], -r["val_logloss"]), reverse=True)

    # Val 1000-resample Bootstrap CI for Top 3 Val Winners (shows Val variance on N=134!)
    rng = np.random.default_rng(SEED)
    top3_boot = []
    for r in experiments[:3]:
        pva = prob_bank[r["exp_id"]]
        pred = pva.argmax(1)
        ba, bf = [], []
        for _ in range(1000):
            idx = rng.integers(0, len(y_va), size=len(y_va))
            ba.append(accuracy_score(y_va[idx], pred[idx]))
            bf.append(f1_score(y_va[idx], pred[idx], average="macro", zero_division=0))
        top3_boot.append({
            "exp_id": r["exp_id"],
            "desc": f"{r['view']} | {r['classifier']}",
            "val_acc": r["val_acc"],
            "val_macro_f1": r["val_macro_f1"],
            "val_auc": r["val_auc"],
            "val_cm": confusion_matrix(y_va, pred).tolist(),
            "val_boot_95ci_acc": [round(float(np.percentile(ba, 2.5)), 4), round(float(np.percentile(ba, 97.5)), 4)],
            "val_boot_95ci_f1": [round(float(np.percentile(bf, 2.5)), 4), round(float(np.percentile(bf, 97.5)), 4)],
        })

    with open(RES_DIR / "LIGHTWEIGHT_TRAINVAL_COMPARISON.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["exp_id", "view", "classifier", "is_mv96_tuned_train", "cv_acc", "cv_f1", "val_acc", "val_bal_acc", "val_macro_f1", "val_auc", "val_logloss"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in experiments:
            w.writerow(r)

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "total_experiments": len(experiments),
        "top10_val": experiments[:10],
        "top_pure_frozen_val": [r for r in experiments if not r["is_mv96_tuned_train"]][:5],
        "top3_val_bootstrap": top3_boot,
        "pair_separability_audit": pair_audit,
    }
    with open(RES_DIR / "lightweight_study_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== TOP 8 VALIDATION RESULTS (ZERO TEST ACCESS) ===", flush=True)
    for r in experiments[:8]:
        print(f"{r['exp_id']} | {r['view']:28s} | {r['classifier']:28s} | CV={r['cv_acc']}/{r['cv_f1']} | Val Acc={r['val_acc']} F1={r['val_macro_f1']} AUC={r['val_auc']} LL={r['val_logloss']}", flush=True)
    print(f"Completed {len(experiments)} experiments in {summary['runtime_sec']}s.")


if __name__ == "__main__":
    main()
