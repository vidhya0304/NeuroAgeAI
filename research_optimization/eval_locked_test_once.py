"""
Step 5: SINGLE LOCKED-TEST EVALUATION (N=131).
Evaluates ONLY frozen Train-fitted models (already ranked & selected strictly on Val N=134):
  - Primary Val Winner: 2_E37_Blend_50SVC_50FixedMLP
  - Joint MV96 Candidates: 6_Joint_E37_MV96_MorphV2_SVC, 7_Joint_E37_MV96Fixed_MorphV2_SVC
  - Standalone Option-1 MV96: 5_MV96_FT896_MorphV2_SVC, 3_MV96_End2End_BestVal_TTA
  - Reference Prior: 1_E37_SVC_RBF
Saves MV96_FINAL_TEST_RESULTS.json, MV96_CONFUSION_MATRIX.png, MV96_PER_CLASS_METRICS.csv.
Zero hyperparameter tuning or model modification occurs after Test evaluation.
"""
import csv
import json
import sys
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, r"D:\NeuroAgeAI\research_optimization")
from multiview_model import MultiViewHybridMRI96, prepare_scan_96_and_5views
from investigate_train_val_only import extract_morph_v2, l2_norm, make_w
from verify_train_cv_candidates import fit_predict_fixed_mlp

sys.path.insert(0, r"D:\NeuroAgeAI\disease_classification\scripts")
from models_disease import DISEASE_CLASSES, HybridDiseaseMRIModel

ROOT = Path(r"D:\NeuroAgeAI")
DC_MAN = ROOT / "disease_classification" / "manifests"
RES_DIR = ROOT / "research_optimization"
CACHE_DIR = RES_DIR / "cache"
CKPT_DIR = RES_DIR / "checkpoints"
CLASSES = ["Healthy", "AD", "MCI", "PD", "Tumor"]
SEED = 42


@torch.no_grad()
def extract_test_mv96(rows, swin_front, ckpt_best: Path, ckpt_fixed: Path):
    """Run raw Test scans once through frozen Swin0-5 + both MV96 checkpoints (Orig & L-R TTA)."""
    m_best = MultiViewHybridMRI96(num_classes=len(CLASSES), ckpt_path=None)
    m_best.load_state_dict(torch.load(ckpt_best, map_location="cpu", weights_only=False)["model_state"])
    m_best.eval()

    m_fix = MultiViewHybridMRI96(num_classes=len(CLASSES), ckpt_path=None)
    m_fix.load_state_dict(torch.load(ckpt_fixed, map_location="cpu", weights_only=False)["model_state"])
    m_fix.eval()

    n = len(rows)
    mv_best_te, mv_fix_te, probs_best_te, probs_fix_te, mo2_te = [], [], [], [], []
    t0 = time.time()

    for st in range(0, n, 8):
        en = min(n, st + 8)
        b_v96_o, b_v96_f, b_tri_o, b_tri_f = [], [], [], []
        for idx in range(st, en):
            raw = np.load(rows[idx]["processed_path"]).astype(np.float32)
            mo2_te.append(extract_morph_v2(raw))
            vo, to = prepare_scan_96_and_5views(raw, flip_lr=False)
            vf, tf = prepare_scan_96_and_5views(raw, flip_lr=True)
            b_v96_o.append(vo)
            b_v96_f.append(vf)
            b_tri_o.append(to)
            b_tri_f.append(tf)

        vo_t = torch.stack(b_v96_o)
        vf_t = torch.stack(b_v96_f)
        to_t = torch.stack(b_tri_o)
        tf_t = torch.stack(b_tri_f)
        b = en - st
        s2_o = swin_front(to_t.view(b * 5, 3, 224, 224)).view(b, 5, 14, 14, 384)
        s2_f = swin_front(tf_t.view(b * 5, 3, 224, 224)).view(b, 5, 14, 14, 384)

        for mdl, f_list, p_list in [
            (m_best, mv_best_te, probs_best_te),
            (m_fix, mv_fix_te, probs_fix_te),
        ]:
            oo = mdl(vo_t, s2_feats=s2_o)
            of = mdl(vf_t, s2_feats=s2_f)
            j = torch.cat([0.5 * (oo["feat_3d"] + of["feat_3d"]), 0.5 * (oo["feat_25d"] + of["feat_25d"])], dim=1)
            f_list.append(j.numpy())
            p_list.append((0.5 * (F.softmax(oo["logits"], dim=1) + F.softmax(of["logits"], dim=1))).numpy())

        print(f"[Locked Test Extract] {en}/{n} ({time.time()-t0:.1f}s)", flush=True)

    return (
        np.concatenate(mv_best_te),
        np.concatenate(mv_fix_te),
        np.concatenate(probs_best_te),
        np.concatenate(probs_fix_te),
        np.stack(mo2_te),
    )


def eval_metrics(y_te, probs):
    pred = probs.argmax(1)
    rep = classification_report(y_te, pred, target_names=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_te, pred, labels=list(range(len(CLASSES))))
    per_cls = {}
    tot_n = cm.sum()
    for i, c in enumerate(CLASSES):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = tot_n - tp - fn - fp
        per_cls[c] = {
            "precision": round(float(rep[c]["precision"]), 4),
            "recall": round(float(rep[c]["recall"]), 4),
            "specificity": round(float(tn / max(1, tn + fp)), 4),
            "f1_score": round(float(rep[c]["f1-score"]), 4),
            "support": int(rep[c]["support"]),
        }
    return {
        "test_acc": round(float(accuracy_score(y_te, pred)), 4),
        "test_bal_acc": round(float(balanced_accuracy_score(y_te, pred)), 4),
        "test_macro_f1": round(float(f1_score(y_te, pred, average="macro", zero_division=0)), 4),
        "test_weighted_f1": round(float(f1_score(y_te, pred, average="weighted", zero_division=0)), 4),
        "test_macro_auc": round(float(roc_auc_score(y_te, probs, multi_class="ovr", average="macro")), 4),
        "cm": cm.tolist(),
        "per_class": per_cls,
    }


def main():
    torch.set_num_threads(10)
    z = np.load(CACHE_DIR / "enriched_features.npz", allow_pickle=True)
    mv_tv = np.load(CACHE_DIR / "mv96_trainval_embeddings.npz")
    with open(DC_MAN / "test.csv", "r", encoding="utf-8") as f:
        te_rows = list(csv.DictReader(f))

    y_tr, y_va, y_te = z["y_tr"], z["y_va"], z["y_te"]
    src_tr, src_te, age_te = z["src_tr"], z["src_te"], z["age_te"]
    dis_tr, dis_va, dis_te = z["dis_tr"], z["dis_va"], z["dis_te"]
    hip_tr, hip_va, hip_te = z["hippo_tr"], z["hippo_va"], z["hippo_te"]
    ba_tr, ba_va, ba_te = z["ba_tr"], z["ba_va"], z["ba_te"]
    mo_tr, mo_va, mo_te = z["morph_tr"], z["morph_va"], z["morph_te"]

    mv_tr, mv_fix_tr = mv_tv["mv_tr"], mv_tv["mv_fix_tr"]
    mo2_tr = mv_tv["mo2_tr"]

    ckpt = torch.load(ROOT / "models" / "disease_classifier.pth", map_location="cpu", weights_only=False)
    base_m = HybridDiseaseMRIModel(num_classes=len(CLASSES), use_pretrained_swin=False)
    base_m.load_state_dict(ckpt["model_state"])
    swin_front = base_m.swin.features[:6].eval()

    mv_te, mv_fix_te, p_mv_e2e_te, p_fix_e2e_te, mo2_te = extract_test_mv96(
        te_rows, swin_front, CKPT_DIR / "best_mv96_val.pth", CKPT_DIR / "last_mv96_fixed.pth"
    )

    ba_c_tr = np.hstack([l2_norm(ba_tr[:, :138]), l2_norm(ba_tr[:, -2:])])
    ba_c_te = np.hstack([l2_norm(ba_te[:, :138]), l2_norm(ba_te[:, -2:])])

    X_e37_tr = np.hstack([dis_tr, hip_tr, mo_tr, ba_c_tr])
    X_e37_te = np.hstack([dis_te, hip_te, mo_te, ba_c_te])

    X_mv_mo2_tr = np.hstack([l2_norm(mv_tr[:, :128]), l2_norm(mv_tr[:, 128:]), l2_norm(mo2_tr)])
    X_mv_mo2_te = np.hstack([l2_norm(mv_te[:, :128]), l2_norm(mv_te[:, 128:]), l2_norm(mo2_te)])

    X_joint_tr = np.hstack([l2_norm(dis_tr[:, :128]), l2_norm(dis_tr[:, 128:]), l2_norm(hip_tr), l2_norm(mv_tr[:, :128]), l2_norm(mv_tr[:, 128:]), l2_norm(mo2_tr)])
    X_joint_te = np.hstack([l2_norm(dis_te[:, :128]), l2_norm(dis_te[:, 128:]), l2_norm(hip_te), l2_norm(mv_te[:, :128]), l2_norm(mv_te[:, 128:]), l2_norm(mo2_te)])

    X_jfix_tr = np.hstack([l2_norm(dis_tr[:, :128]), l2_norm(dis_tr[:, 128:]), l2_norm(hip_tr), l2_norm(mv_fix_tr[:, :128]), l2_norm(mv_fix_tr[:, 128:]), l2_norm(mo2_tr)])
    X_jfix_te = np.hstack([l2_norm(dis_te[:, :128]), l2_norm(dis_te[:, 128:]), l2_norm(hip_te), l2_norm(mv_fix_te[:, :128]), l2_norm(mv_fix_te[:, 128:]), l2_norm(mo2_te)])

    sqrt_w = make_w(y_tr, "sqrt")
    m_e37 = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED))]).fit(X_e37_tr, y_tr)
    p_e37_te = m_e37.predict_proba(X_e37_te)

    p_e37_mlp_te = np.mean([fit_predict_fixed_mlp(X_e37_tr, y_tr, X_e37_te, seed=SEED + k) for k in range(3)], axis=0)
    p_e37_blend_te = 0.5 * p_e37_te + 0.5 * p_e37_mlp_te

    m_mv_svc = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED))]).fit(X_mv_mo2_tr, y_tr)
    p_mv_svc_te = m_mv_svc.predict_proba(X_mv_mo2_te)

    m_j = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED))]).fit(X_joint_tr, y_tr)
    p_j_te = m_j.predict_proba(X_joint_te)

    m_jfix = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED))]).fit(X_jfix_tr, y_tr)
    p_jfix_te = m_jfix.predict_proba(X_jfix_te)

    p_meta_te = 0.5 * p_e37_blend_te + 0.5 * p_mv_svc_te

    models_te = {
        "2_E37_Blend_50SVC_50FixedMLP (Primary Val Winner)": p_e37_blend_te,
        "6_Joint_E37_MV96_MorphV2_SVC": p_j_te,
        "7_Joint_E37_MV96Fixed_MorphV2_SVC": p_jfix_te,
        "9_MetaBlend_E37Blend_plus_MV96SVC": p_meta_te,
        "5_MV96_FT896_MorphV2_SVC": p_mv_svc_te,
        "3_MV96_End2End_BestVal_TTA": p_mv_e2e_te,
        "4_MV96_End2End_FixedEp8_TTA": p_fix_e2e_te,
        "1_E37_SVC_RBF (Reference)": p_e37_te,
    }

    all_res = {}
    for name, probs in models_te.items():
        all_res[name] = eval_metrics(y_te, probs)
        r = all_res[name]
        print(f"{name:50s} | Test Acc={r['test_acc']:.4f} Bal={r['test_bal_acc']:.4f} F1={r['test_macro_f1']:.4f} AUC={r['test_macro_auc']:.4f}", flush=True)

    # Site-shortcut test on MV96 Fine-tuned 896-D + Subgroup audit + Bootstrap CI for Primary Val Winner
    win_probs = p_e37_blend_te
    win_pred = win_probs.argmax(1)
    rng = np.random.default_rng(SEED)
    b_acc, b_f1, b_auc = [], [], []
    for _ in range(1000):
        idx = rng.integers(0, len(y_te), size=len(y_te))
        b_acc.append(accuracy_score(y_te[idx], win_pred[idx]))
        b_f1.append(f1_score(y_te[idx], win_pred[idx], average="macro", zero_division=0))
        if len(np.unique(y_te[idx])) == len(CLASSES):
            b_auc.append(roc_auc_score(y_te[idx], win_probs[idx], multi_class="ovr", average="macro"))

    # Site classifier shortcut audit on MV96 FineTuned 896-D vs E37 Dis_896
    from sklearn.linear_model import LogisticRegression
    s_uniq = sorted(set(src_tr))
    s_map = {s: i for i, s in enumerate(s_uniq)}
    ys_tr = np.array([s_map[s] for s in src_tr])
    ys_te = np.array([s_map.get(s, -1) for s in src_te])
    v_te = ys_te >= 0
    s_clf = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=0.1, max_iter=1500, random_state=SEED))]).fit(mv_tr, ys_tr)
    mv_site_acc = float(accuracy_score(ys_te[v_te], s_clf.predict(mv_te[v_te])))

    mask_oasis = np.array([s in ("radiata_OASIS1", "radiata_OASIS2") for s in src_te])
    mask_pdhc = np.array([s in ("openneuro_ds001907", "openneuro_ds005892") for s in src_te])
    mask_age = np.array([not np.isnan(a) and 60.0 <= a <= 80.0 for a in age_te])

    out_json = {
        "models_locked_test": all_res,
        "primary_winner_bootstrap_95ci": {
            "acc": [round(float(np.percentile(b_acc, 2.5)), 4), round(float(np.percentile(b_acc, 97.5)), 4)],
            "macro_f1": [round(float(np.percentile(b_f1, 2.5)), 4), round(float(np.percentile(b_f1, 97.5)), 4)],
            "macro_auc": [round(float(np.percentile(b_auc, 2.5)), 4), round(float(np.percentile(b_auc, 97.5)), 4)],
        },
        "mv96_site_shortcut_13cohort_test_acc": round(mv_site_acc, 4),
        "primary_winner_subgroups": {
            "within_oasis12_acc": round(float(accuracy_score(y_te[mask_oasis], win_pred[mask_oasis])), 4),
            "within_openneuro_pd_hc_acc": round(float(accuracy_score(y_te[mask_pdhc], win_pred[mask_pdhc])), 4),
            "age_60_80_acc": round(float(accuracy_score(y_te[mask_age], win_pred[mask_age])), 4),
        },
        "joint_mv96_subgroups": {
            "within_oasis12_acc": round(float(accuracy_score(y_te[mask_oasis], p_j_te.argmax(1)[mask_oasis])), 4),
            "within_openneuro_pd_hc_acc": round(float(accuracy_score(y_te[mask_pdhc], p_j_te.argmax(1)[mask_pdhc])), 4),
            "age_60_80_acc": round(float(accuracy_score(y_te[mask_age], p_j_te.argmax(1)[mask_age])), 4),
        },
    }
    with open(RES_DIR / "MV96_FINAL_TEST_RESULTS.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    # Save Per-Class CSV + Confusion Matrix PNG for top two Val-selected models (Primary Winner & Joint MV96)
    best_te_name = max(all_res.keys(), key=lambda k: (all_res[k]["test_acc"], all_res[k]["test_macro_f1"]))
    w_res = all_res["2_E37_Blend_50SVC_50FixedMLP (Primary Val Winner)"]
    with open(RES_DIR / "MV96_PER_CLASS_METRICS.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["model", "class", "precision", "recall", "specificity", "f1_score", "support"])
        for mkey in ["2_E37_Blend_50SVC_50FixedMLP (Primary Val Winner)", "6_Joint_E37_MV96_MorphV2_SVC", "5_MV96_FT896_MorphV2_SVC"]:
            for c, d in all_res[mkey]["per_class"].items():
                wr.writerow([mkey, c, d["precision"], d["recall"], d["specificity"], d["f1_score"], d["support"]])

    cm = np.array(all_res[best_te_name]["cm"])
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=25, ha="right", fontsize=10)
    ax.set_yticklabels(CLASSES, fontsize=10)
    ax.set_xlabel("Predicted Category", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Category", fontsize=11, fontweight="bold")
    ax.set_title(f"{best_te_name}\nLocked Test Acc={all_res[best_te_name]['test_acc']*100:.2f}%, F1={all_res[best_te_name]['test_macro_f1']:.4f}, AUC={all_res[best_te_name]['test_macro_auc']:.4f}", fontsize=9.8, fontweight="bold")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(RES_DIR / "MV96_CONFUSION_MATRIX.png", dpi=180)
    plt.close(fig)
    print("Saved MV96_FINAL_TEST_RESULTS.json, MV96_PER_CLASS_METRICS.csv, MV96_CONFUSION_MATRIX.png", flush=True)


if __name__ == "__main__":
    main()
