"""
Phase 2E & 5 Follow-up Diagnostics (Train/Val + read-only E37 audit).
Checks:
1. Exact 5-fold StratifiedGroupKFold CV for top Val candidates (E37, E38, E42).
2. Train->Val only: Hierarchical Stage-1 (HC / Imp / PD / Tumor) + Stage-2 (AD vs MCI),
   plus SVC(E37) + Focal(E42) probability blend strictly on Val.
3. AD vs MCI distinguishability audit inside OASIS-1/2 (Cohen's d, ROC-AUC, age/site overlap).
4. Collapsed 4-class Clinical Triage score [Healthy, AD/MCI, PD, Tumor] of E37's saved Test CM.
"""
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

import sys
sys.path.insert(0, r"D:\NeuroAgeAI\research_optimization")
from run_optimization_suite import build_feature_views, make_class_weights, train_pytorch_adapter, CLASSES

RES_DIR = Path(r"D:\NeuroAgeAI\research_optimization")
CACHE_NPZ = RES_DIR / "cache" / "enriched_features.npz"
SEED = 42


def cohens_d(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / max(1, na + nb - 2))
    return float((np.mean(a) - np.mean(b)) / max(sp, 1e-8))


def main():
    z = np.load(CACHE_NPZ, allow_pickle=True)
    y_tr, y_va, y_te = z["y_tr"], z["y_va"], z["y_te"]
    sub_tr = z["sub_tr"]
    src_tr, src_va, src_te = z["src_tr"], z["src_va"], z["src_te"]
    age_tr, age_va, age_te = z["age_tr"], z["age_va"], z["age_te"]
    pre_tr, pre_va, pre_te = z["pre_tr"], z["pre_va"], z["pre_te"]
    views = build_feature_views(z)
    sqrt_w = make_class_weights(y_tr, "sqrt")

    out = {}

    # 1. Exact 5-fold StratifiedGroupKFold CV on Train for E37, E38
    sgkf = StratifiedGroupKFold(n_splits=5)
    for name, view_k, make_fn in [
        ("E37_AllMultiView_SVC", "All_MultiView_1840", lambda: Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED))])),
        ("E38_AllMultiView_LogReg", "All_MultiView_1840", lambda: Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.01, class_weight=sqrt_w, max_iter=2000, random_state=SEED))])),
        ("E29_DisL2HippoL2_SVC", "DisL2+HippoL2", lambda: Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED))])),
    ]:
        Xtr = views[view_k][0]
        f1s, accs = [], []
        for tr_i, va_i in sgkf.split(Xtr, y_tr, sub_tr):
            m = make_fn()
            m.fit(Xtr[tr_i], y_tr[tr_i])
            pr = m.predict(Xtr[va_i])
            f1s.append(f1_score(y_tr[va_i], pr, average="macro", zero_division=0))
            accs.append(accuracy_score(y_tr[va_i], pr))
        out[name + "_5fold_cv"] = {"macro_f1": round(float(np.mean(f1s)), 4), "acc": round(float(np.mean(accs)), 4)}

    # 2. Train -> Val ONLY: Check C grid & gamma on All_MultiView_1840, Hierarchical AD/MCI, and E37+E42 Blend
    Xtr_all, Xva_all, _ = views["All_MultiView_1840"]
    val_trials = []
    for C in [1.0, 2.0, 3.0, 5.0, 8.0]:
        m = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=C, class_weight=sqrt_w, probability=True, random_state=SEED))])
        m.fit(Xtr_all, y_tr)
        vp = m.predict(Xva_all)
        vpr = m.predict_proba(Xva_all)
        val_trials.append({
            "name": f"AllMultiView_SVC_C={C}",
            "val_acc": round(float(accuracy_score(y_va, vp)), 4),
            "val_f1": round(float(f1_score(y_va, vp, average="macro", zero_division=0)), 4),
            "val_auc": round(float(roc_auc_score(y_va, vpr, multi_class="ovr", average="macro")), 4),
        })

    # Hierarchical Stage-1 (HC vs Imp[AD+MCI] vs PD vs Tumor) + Stage-2 (AD vs MCI specialist) on Val
    y_tr_s1 = np.where((y_tr == 1) | (y_tr == 2), 1, np.where(y_tr == 3, 2, np.where(y_tr == 4, 3, 0)))
    m1 = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=make_class_weights(y_tr_s1, "sqrt"), probability=True, random_state=SEED))])
    m1.fit(Xtr_all, y_tr_s1)
    p_s1 = m1.predict_proba(Xva_all)

    mask_am_tr = (y_tr == 1) | (y_tr == 2)
    y_tr_am = (y_tr[mask_am_tr] == 2).astype(int)  # 0=AD, 1=MCI
    m2 = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight="balanced", probability=True, random_state=SEED))])
    m2.fit(Xtr_all[mask_am_tr], y_tr_am)
    p_am = m2.predict_proba(Xva_all)  # col 0 = AD|Imp, col 1 = MCI|Imp

    p_hier = np.zeros((len(y_va), 5))
    p_hier[:, 0] = p_s1[:, 0]
    p_hier[:, 1] = p_s1[:, 1] * p_am[:, 0]
    p_hier[:, 2] = p_s1[:, 1] * p_am[:, 1]
    p_hier[:, 3] = p_s1[:, 2]
    p_hier[:, 4] = p_s1[:, 3]
    val_trials.append({
        "name": "Hierarchical_4plus2_SVC",
        "val_acc": round(float(accuracy_score(y_va, p_hier.argmax(1))), 4),
        "val_f1": round(float(f1_score(y_va, p_hier.argmax(1), average="macro", zero_division=0)), 4),
        "val_auc": round(float(roc_auc_score(y_va, p_hier, multi_class="ovr", average="macro")), 4),
    })

    # Soft blend of E37 (SVC All_MultiView) + E42 (FocalAdapter Dis896+Hippo+Morph) strictly on Val
    m_e37 = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED))]).fit(Xtr_all, y_tr)
    _, p_e37_va = None, m_e37.predict_proba(Xva_all)
    pred_fn_42, _, _ = train_pytorch_adapter(views["Dis896+Hippo+Morph"][0], y_tr, views["Dis896+Hippo+Morph"][1], y_va, use_focal=True, minority_aug=True, epochs=120)
    _, p_e42_va = pred_fn_42(views["Dis896+Hippo+Morph"][1])
    for w in [0.5, 0.65]:
        pb = w * p_e37_va + (1.0 - w) * p_e42_va
        val_trials.append({
            "name": f"Blend_E37({w})+E42({1-w:.2f})",
            "val_acc": round(float(accuracy_score(y_va, pb.argmax(1))), 4),
            "val_f1": round(float(f1_score(y_va, pb.argmax(1), average="macro", zero_division=0)), 4),
            "val_auc": round(float(roc_auc_score(y_va, pb, multi_class="ovr", average="macro")), 4),
        })
    out["val_followup_trials"] = val_trials

    # 3. AD vs MCI Distinguishability Audit (on Train & Val combined inside OASIS-1/2 so Test stays untouched)
    morph_names = [
        "fg_frac", "vent_csf_frac", "vent_deep_csf", "vent_mean",
        "l_hip_mean", "l_hip_std", "l_hip_hypo", "r_hip_mean", "r_hip_std", "r_hip_hypo", "hip_asym", "hip_hypo_mean",
        "bg_mean", "bg_std", "bg_p10", "bg_p90",
        "grad_mean", "grad_p95", "asym_mean", "asym_p95", "asym_p99", "asym_max", "block_asym",
        "sup_mean", "sup_csf", "p5", "p15", "p25", "p50", "p75", "p85", "p95", "raw_p99_p50", "skew_proxy"
    ]
    X_tv_m = np.vstack([z["morph_tr"], z["morph_va"]])
    y_tv = np.concatenate([y_tr, y_va])
    age_tv = np.concatenate([age_tr, age_va])
    src_tv = np.concatenate([src_tr, src_va])
    oasis_mask = np.array([s in ("radiata_OASIS1", "radiata_OASIS2") for s in src_tv])
    ad_m = oasis_mask & (y_tv == 1)
    mci_m = oasis_mask & (y_tv == 2)

    ad_mci_morph = []
    for idx_f, fname in enumerate(morph_names):
        a_v = X_tv_m[ad_m, idx_f]
        m_v = X_tv_m[mci_m, idx_f]
        d = cohens_d(a_v, m_v)
        _, pval = mannwhitneyu(a_v, m_v, alternative="two-sided")
        ad_mci_morph.append({"feature": fname, "cohens_d_AD_minus_MCI": round(d, 4), "p_val": round(float(pval), 5),
                             "ad_mean": round(float(a_v.mean()), 4), "mci_mean": round(float(m_v.mean()), 4)})
    ad_mci_morph.sort(key=lambda r: abs(r["cohens_d_AD_minus_MCI"]), reverse=True)

    # Also binary AD vs MCI ROC-AUC on Val OASIS-1/2 using E37's Stage-2 AD-vs-MCI probabilities & age alone
    oasis_va = np.array([s in ("radiata_OASIS1", "radiata_OASIS2") for s in src_va]) & ((y_va == 1) | (y_va == 2))
    y_va_bin = (y_va[oasis_va] == 2).astype(int)  # 0=AD, 1=MCI
    m2_all = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.05, class_weight="balanced", max_iter=1500, random_state=SEED))])
    mask_tr_oasis = np.array([s in ("radiata_OASIS1", "radiata_OASIS2") for s in src_tr]) & ((y_tr == 1) | (y_tr == 2))
    m2_all.fit(Xtr_all[mask_tr_oasis], (y_tr[mask_tr_oasis] == 2).astype(int))
    bin_auc_feat = roc_auc_score(y_va_bin, m2_all.predict_proba(Xva_all[oasis_va])[:, 1])

    out["ad_vs_mci_audit"] = {
        "n_oasis_train_val_ad": int(ad_m.sum()),
        "n_oasis_train_val_mci": int(mci_m.sum()),
        "ad_age_mean_sd": [round(float(np.nanmean(age_tv[ad_m])), 2), round(float(np.nanstd(age_tv[ad_m])), 2)],
        "mci_age_mean_sd": [round(float(np.nanmean(age_tv[mci_m])), 2), round(float(np.nanstd(age_tv[mci_m])), 2)],
        "binary_ad_vs_mci_val_roc_auc": round(float(bin_auc_feat), 4),
        "top8_morphometric_effect_sizes": ad_mci_morph[:8],
    }

    # 4. E37 Saved Best Model: 4-Class Clinical Triage Aggregation (AD+MCI -> Cognitive Impairment) on Locked Test
    with open(RES_DIR / "checkpoints" / "best_research_model.pkl", "rb") as f:
        best_obj = pickle.load(f)
    best_m = best_obj["model"]
    tp_5 = best_m.predict(views["All_MultiView_1840"][2])
    tp_4 = np.where((tp_5 == 1) | (tp_5 == 2), 1, np.where(tp_5 == 3, 2, np.where(tp_5 == 4, 3, 0)))
    yt_4 = np.where((y_te == 1) | (y_te == 2), 1, np.where(y_te == 3, 2, np.where(y_te == 4, 3, 0)))
    c4 = ["Healthy", "Cognitive_Imp(AD+MCI)", "PD", "Tumor"]
    rep4 = classification_report(yt_4, tp_4, target_names=c4, output_dict=True, zero_division=0)
    out["e37_4class_triage_test"] = {
        "acc": round(float(accuracy_score(yt_4, tp_4)), 4),
        "macro_f1": round(float(f1_score(yt_4, tp_4, average="macro")), 4),
        "weighted_f1": round(float(f1_score(yt_4, tp_4, average="weighted")), 4),
        "per_class": {k: {m: round(float(rep4[k][m]), 4) for m in ["precision", "recall", "f1-score", "support"]} for k in c4},
        "cm_4class": confusion_matrix(yt_4, tp_4).tolist(),
    }

    with open(RES_DIR / "followup_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
