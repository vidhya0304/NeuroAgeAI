"""
FINAL LOCKED-TEST EVALUATION (SINGLE RUN, ZERO TUNING) FOR:
  1. Primary Val Winner (L12): E37_StreamL2 + PowerTransformer + SVC_RBF(sqrt, C=3.0)
  2. Secondary Comparison (L61): GeoMean(E37_SVC + MV96_SVC + Joint_SVC + E37_3SeedMLP + Joint_PCA192_SVC)

Strict rules:
  - Uses Train (N=629) fitted models only; evaluates Locked Test (N=131) exactly once.
  - Keeps all 5 classes separate: Healthy, AD, MCI, PD, Tumor.
  - Saves L12_FINAL_LOCKED_TEST_RESULTS.json, L12_PER_CLASS_METRICS.csv,
    L12_CONFUSION_MATRIX.png, and checkpoints/l12_streaml2_powertrans_svc.pkl.
"""
import csv
import json
import pickle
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
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, r"D:\NeuroAgeAI\research_optimization")
from multiview_model import MultiViewHybridMRI96, prepare_scan_96_and_5views
from investigate_train_val_only import CLASSES, SEED, extract_morph_v2, l2_norm, make_w
from verify_train_cv_candidates import fit_predict_fixed_mlp

sys.path.insert(0, r"D:\NeuroAgeAI\disease_classification\scripts")
from models_disease import HybridDiseaseMRIModel

ROOT = Path(r"D:\NeuroAgeAI")
DC_MAN = ROOT / "disease_classification" / "manifests"
RES_DIR = ROOT / "research_optimization"
CACHE_DIR = RES_DIR / "cache"
CKPT_DIR = RES_DIR / "checkpoints"


@torch.no_grad()
def extract_test_mv96_and_mo2(rows, swin_front, ckpt_best: Path):
    m_best = MultiViewHybridMRI96(num_classes=len(CLASSES), ckpt_path=None)
    m_best.load_state_dict(torch.load(ckpt_best, map_location="cpu", weights_only=False)["model_state"])
    m_best.eval()

    n = len(rows)
    mv_te_list, mo2_te_list = [], []
    t0 = time.time()
    for st in range(0, n, 8):
        en = min(n, st + 8)
        b_v96_o, b_v96_f, b_tri_o, b_tri_f = [], [], [], []
        for idx in range(st, en):
            raw = np.load(rows[idx]["processed_path"]).astype(np.float32)
            mo2_te_list.append(extract_morph_v2(raw))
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

        oo = m_best(vo_t, s2_feats=s2_o)
        of = m_best(vf_t, s2_feats=s2_f)
        j = torch.cat([0.5 * (oo["feat_3d"] + of["feat_3d"]), 0.5 * (oo["feat_25d"] + of["feat_25d"])], dim=1)
        mv_te_list.append(j.numpy())
        print(f"[Locked Test Extract] {en}/{n} ({time.time()-t0:.1f}s)", flush=True)

    return np.concatenate(mv_te_list), np.stack(mo2_te_list)


def full_eval_with_ci(y_te, probs, seed=SEED):
    pred = probs.argmax(1)
    n_te = len(y_te)
    n_correct = int((pred == y_te).sum())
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

    # 1,000-resample Bootstrap 95% CI
    rng = np.random.default_rng(seed)
    b_acc, b_bal, b_f1, b_wf1, b_auc = [], [], [], [], []
    for _ in range(1000):
        idx = rng.integers(0, n_te, size=n_te)
        yt_b, yp_b = y_te[idx], pred[idx]
        b_acc.append(accuracy_score(yt_b, yp_b))
        b_bal.append(balanced_accuracy_score(yt_b, yp_b))
        b_f1.append(f1_score(yt_b, yp_b, average="macro", zero_division=0))
        b_wf1.append(f1_score(yt_b, yp_b, average="weighted", zero_division=0))
        if len(np.unique(yt_b)) == len(CLASSES):
            b_auc.append(roc_auc_score(yt_b, probs[idx], multi_class="ovr", average="macro"))

    return {
        "correct": n_correct,
        "total": int(n_te),
        "test_acc": round(float(n_correct / n_te), 4),
        "test_bal_acc": round(float(balanced_accuracy_score(y_te, pred)), 4),
        "test_macro_f1": round(float(f1_score(y_te, pred, average="macro", zero_division=0)), 4),
        "test_weighted_f1": round(float(f1_score(y_te, pred, average="weighted", zero_division=0)), 4),
        "test_macro_auc": round(float(roc_auc_score(y_te, probs, multi_class="ovr", average="macro")), 4),
        "test_logloss": round(float(log_loss(y_te, np.clip(probs, 1e-6, 1.0))), 4),
        "bootstrap_95ci": {
            "acc": [round(float(np.percentile(b_acc, 2.5)), 4), round(float(np.percentile(b_acc, 97.5)), 4)],
            "bal_acc": [round(float(np.percentile(b_bal, 2.5)), 4), round(float(np.percentile(b_bal, 97.5)), 4)],
            "macro_f1": [round(float(np.percentile(b_f1, 2.5)), 4), round(float(np.percentile(b_f1, 97.5)), 4)],
            "weighted_f1": [round(float(np.percentile(b_wf1, 2.5)), 4), round(float(np.percentile(b_wf1, 97.5)), 4)],
            "macro_auc": [round(float(np.percentile(b_auc, 2.5)), 4), round(float(np.percentile(b_auc, 97.5)), 4)],
        },
        "cm": cm.tolist(),
        "per_class": per_cls,
    }


def main():
    torch.set_num_threads(10)
    z = np.load(CACHE_DIR / "enriched_features.npz", allow_pickle=True)
    mv_tv = np.load(CACHE_DIR / "mv96_trainval_embeddings.npz")
    with open(DC_MAN / "test.csv", "r", encoding="utf-8") as f:
        te_rows = list(csv.DictReader(f))

    y_tr, y_te = z["y_tr"], z["y_te"]
    src_te, age_te = z["src_te"], z["age_te"]
    dis_tr, dis_te = z["dis_tr"], z["dis_te"]
    hip_tr, hip_te = z["hippo_tr"], z["hippo_te"]
    ba_tr, ba_te = z["ba_tr"], z["ba_te"]
    mo_tr, mo_te = z["morph_tr"], z["morph_te"]

    mv_tr = mv_tv["mv_tr"]
    mo2_tr = mv_tv["mo2_tr"]

    ckpt = torch.load(ROOT / "models" / "disease_classifier.pth", map_location="cpu", weights_only=False)
    base_m = HybridDiseaseMRIModel(num_classes=len(CLASSES), use_pretrained_swin=False)
    base_m.load_state_dict(ckpt["model_state"])
    swin_front = base_m.swin.features[:6].eval()

    mv_te, mo2_te = extract_test_mv96_and_mo2(te_rows, swin_front, CKPT_DIR / "best_mv96_val.pth")

    ba_c_tr = np.hstack([l2_norm(ba_tr[:, :138]), l2_norm(ba_tr[:, -2:])])
    ba_c_te = np.hstack([l2_norm(ba_te[:, :138]), l2_norm(ba_te[:, -2:])])

    # Exact L12 representation: E37_StreamL2
    X_l12_tr = np.hstack([l2_norm(dis_tr[:, :128]), l2_norm(dis_tr[:, 128:]), l2_norm(hip_tr), l2_norm(mo2_tr), ba_c_tr])
    X_l12_te = np.hstack([l2_norm(dis_te[:, :128]), l2_norm(dis_te[:, 128:]), l2_norm(hip_te), l2_norm(mo2_te), ba_c_te])

    w_sqrt = make_w(y_tr, "sqrt")
    l12_pipe = Pipeline([
        ("pt", PowerTransformer()),
        ("clf", SVC(C=3.0, class_weight=w_sqrt, probability=True, random_state=SEED)),
    ])
    l12_pipe.fit(X_l12_tr, y_tr)
    p_l12_te = l12_pipe.predict_proba(X_l12_te)

    # Save frozen L12 model artifact strictly inside research_optimization/checkpoints/
    with open(CKPT_DIR / "l12_streaml2_powertrans_svc.pkl", "wb") as f:
        pickle.dump({"name": "L12_E37_StreamL2_PowerTrans_SVC_RBF_C3", "model": l12_pipe}, f)

    # Exact L61 secondary comparison: GeoMean(E37_Orig_SVC + MV96_FT_SVC + Joint_MV96_SVC + E37_3SeedMLP + Joint_PCA192_SVC)
    X_e37_tr = np.hstack([dis_tr, hip_tr, mo_tr, ba_c_tr])
    X_e37_te = np.hstack([dis_te, hip_te, mo_te, ba_c_te])

    X_mv_tr = np.hstack([l2_norm(mv_tr[:, :128]), l2_norm(mv_tr[:, 128:]), l2_norm(mo2_tr)])
    X_mv_te = np.hstack([l2_norm(mv_te[:, :128]), l2_norm(mv_te[:, 128:]), l2_norm(mo2_te)])

    X_j_tr = np.hstack([l2_norm(dis_tr[:, :128]), l2_norm(dis_tr[:, 128:]), l2_norm(hip_tr), l2_norm(mv_tr[:, :128]), l2_norm(mv_tr[:, 128:]), l2_norm(mo2_tr)])
    X_j_te = np.hstack([l2_norm(dis_te[:, :128]), l2_norm(dis_te[:, 128:]), l2_norm(hip_te), l2_norm(mv_te[:, :128]), l2_norm(mv_te[:, 128:]), l2_norm(mo2_te)])

    p_e37_svc = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=w_sqrt, probability=True, random_state=SEED))]).fit(X_e37_tr, y_tr).predict_proba(X_e37_te)
    p_mv_svc = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=2.5, class_weight=w_sqrt, probability=True, random_state=SEED))]).fit(X_mv_tr, y_tr).predict_proba(X_mv_te)
    p_j_svc = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=2.5, class_weight=w_sqrt, probability=True, random_state=SEED))]).fit(X_j_tr, y_tr).predict_proba(X_j_te)
    p_j_pca = Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=192, random_state=SEED)), ("clf", SVC(C=3.0, class_weight=w_sqrt, probability=True, random_state=SEED))]).fit(X_j_tr, y_tr).predict_proba(X_j_te)
    p_e37_mlp = np.mean([fit_predict_fixed_mlp(X_e37_tr, y_tr, X_e37_te, tau=0.55, mixup_alpha=0.35, epochs=110, seed=SEED + k) for k in range(3)], axis=0)

    p_l61_te = np.power(
        np.clip(p_e37_svc, 1e-4, 1.0)
        * np.clip(p_mv_svc, 1e-4, 1.0)
        * np.clip(p_j_svc, 1e-4, 1.0)
        * np.clip(p_e37_mlp, 1e-4, 1.0)
        * np.clip(p_j_pca, 1e-4, 1.0),
        0.2,
    )
    p_l61_te = p_l61_te / p_l61_te.sum(axis=1, keepdims=True)

    res_l12 = full_eval_with_ci(y_te, p_l12_te)
    res_l61 = full_eval_with_ci(y_te, p_l61_te)

    # Subgroup generalization on Test for L12 & L61
    mask_oasis = np.array([s in ("radiata_OASIS1", "radiata_OASIS2") for s in src_te])
    mask_pdhc = np.array([s in ("openneuro_ds001907", "openneuro_ds005892") for s in src_te])
    mask_age = np.array([not np.isnan(a) and 60.0 <= a <= 80.0 for a in age_te])

    out = {
        "L12_Primary_Val_Winner": res_l12,
        "L61_Secondary_GeoMean": res_l61,
        "L12_subgroups": {
            "within_oasis12_acc": round(float(accuracy_score(y_te[mask_oasis], p_l12_te.argmax(1)[mask_oasis])), 4),
            "within_openneuro_pd_hc_acc": round(float(accuracy_score(y_te[mask_pdhc], p_l12_te.argmax(1)[mask_pdhc])), 4),
            "age_60_80_acc": round(float(accuracy_score(y_te[mask_age], p_l12_te.argmax(1)[mask_age])), 4),
        },
        "L61_subgroups": {
            "within_oasis12_acc": round(float(accuracy_score(y_te[mask_oasis], p_l61_te.argmax(1)[mask_oasis])), 4),
            "within_openneuro_pd_hc_acc": round(float(accuracy_score(y_te[mask_pdhc], p_l61_te.argmax(1)[mask_pdhc])), 4),
            "age_60_80_acc": round(float(accuracy_score(y_te[mask_age], p_l61_te.argmax(1)[mask_age])), 4),
        },
    }
    with open(RES_DIR / "L12_FINAL_LOCKED_TEST_RESULTS.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    with open(RES_DIR / "L12_PER_CLASS_METRICS.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["model", "class", "precision", "recall", "specificity", "f1_score", "support"])
        for tag, rdict in [("L12_E37_StreamL2_PowerTrans_SVC", res_l12), ("L61_GeoMean_Ensemble", res_l61)]:
            for c, d in rdict["per_class"].items():
                wr.writerow([tag, c, d["precision"], d["recall"], d["specificity"], d["f1_score"], d["support"]])

    cm = np.array(res_l12["cm"])
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=25, ha="right", fontsize=10)
    ax.set_yticklabels(CLASSES, fontsize=10)
    ax.set_xlabel("Predicted Category", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Category", fontsize=11, fontweight="bold")
    ax.set_title(
        f"L12: E37_StreamL2 + PowerTrans + SVC_RBF\nLocked Test={res_l12['correct']}/131 ({res_l12['test_acc']*100:.2f}%), Macro-F1={res_l12['test_macro_f1']:.4f}, AUC={res_l12['test_macro_auc']:.4f}",
        fontsize=9.8, fontweight="bold",
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(RES_DIR / "L12_CONFUSION_MATRIX.png", dpi=180)
    plt.close(fig)

    print("\n=== FINAL LOCKED TEST RESULTS (N=131) ===", flush=True)
    print(f"L12: {res_l12['correct']}/131 = {res_l12['test_acc']*100:.2f}% | BalAcc={res_l12['test_bal_acc']:.4f} | MacroF1={res_l12['test_macro_f1']:.4f} | WeightedF1={res_l12['test_weighted_f1']:.4f} | AUC={res_l12['test_macro_auc']:.4f}", flush=True)
    print(f"L61: {res_l61['correct']}/131 = {res_l61['test_acc']*100:.2f}% | BalAcc={res_l61['test_bal_acc']:.4f} | MacroF1={res_l61['test_macro_f1']:.4f} | WeightedF1={res_l61['test_weighted_f1']:.4f} | AUC={res_l61['test_macro_auc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
