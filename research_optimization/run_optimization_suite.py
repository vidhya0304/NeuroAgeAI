"""
Phases 2-5 Controlled Optimization & Generalization Suite for NeuroAgeAI Disease Screening.
Strictly selects models & hyperparameters using Train (N=629) & Validation (N=134) ONLY.
Evaluates frozen final candidates ONCE on the locked Test set (N=131).
Saves all outputs strictly inside D:/NeuroAgeAI/research_optimization/.
"""
import csv
import json
import warnings
warnings.filterwarnings("ignore")

from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC, SVC

ROOT = Path(r"D:\NeuroAgeAI")
RES_DIR = ROOT / "research_optimization"
CACHE_NPZ = RES_DIR / "cache" / "enriched_features.npz"
CKPT_DIR = RES_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["Healthy", "AD", "MCI", "PD", "Tumor"]
SEED = 42


def set_seed(s=SEED):
    np.random.seed(s)
    torch.manual_seed(s)


def make_class_weights(y, mode="sqrt"):
    cnt = Counter(y.tolist())
    tot = len(y)
    if mode == "balanced":
        return {c: tot / (len(CLASSES) * max(1, cnt[c])) for c in range(len(CLASSES))}
    elif mode == "sqrt":
        return {c: float(np.sqrt(tot / (len(CLASSES) * max(1, cnt[c])))) for c in range(len(CLASSES))}
    elif mode == "ad_boost":
        w = {c: float(np.sqrt(tot / (len(CLASSES) * max(1, cnt[c])))) for c in range(len(CLASSES))}
        w[1] *= 1.35  # boost AD minority penalty inside Train only
        return w
    return None


def sample_weights_from_dict(y, wdict):
    if wdict is None:
        return np.ones(len(y), dtype=np.float32)
    return np.array([wdict[int(yi)] for yi in y], dtype=np.float32)


def metrics_dict(y_true, y_pred, probs=None):
    out = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    if probs is not None:
        try:
            out["macro_auc"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
        except Exception:
            out["macro_auc"] = float("nan")
    else:
        out["macro_auc"] = float("nan")
    return out


class FocalAdapterMLP(nn.Module):
    """Lightweight residual MLP trained on frozen Train embeddings with Focal Loss + Mixup/noise."""
    def __init__(self, in_dim: int, hid: int = 192, drop: float = 0.45):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(drop),
            nn.Linear(in_dim, hid),
            nn.GELU(),
            nn.Dropout(drop * 0.7),
            nn.Linear(hid, len(CLASSES)),
        )

    def forward(self, x):
        return self.net(x)


def train_pytorch_adapter(X_tr, y_tr, X_va, y_va, use_focal=True, minority_aug=True, epochs=120, seed=42):
    set_seed(seed)
    sc = StandardScaler().fit(X_tr)
    Ztr = sc.transform(X_tr).astype(np.float32)
    Zva = sc.transform(X_va).astype(np.float32)

    # Train-only mild Gaussian jitter oversampling for minority classes (AD, PD)
    if minority_aug:
        rng = np.random.default_rng(seed)
        extra_x, extra_y = [Ztr], [y_tr]
        for cls_idx, n_aug in [(1, 60), (3, 30)]:  # AD and PD only inside Train
            idx_c = np.where(y_tr == cls_idx)[0]
            picks = rng.choice(idx_c, size=n_aug, replace=True)
            noise = rng.normal(0.0, 0.12, size=(n_aug, Ztr.shape[1])).astype(np.float32)
            extra_x.append(Ztr[picks] + noise)
            extra_y.append(np.full(n_aug, cls_idx, dtype=y_tr.dtype))
        Ztr_aug = np.vstack(extra_x)
        ytr_aug = np.concatenate(extra_y)
    else:
        Ztr_aug, ytr_aug = Ztr, y_tr

    wdict = make_class_weights(y_tr, "sqrt")
    cw = torch.tensor([wdict[i] for i in range(len(CLASSES))], dtype=torch.float32)

    model = FocalAdapterMLP(Ztr.shape[1], hid=192, drop=0.45)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    tx = torch.from_numpy(Ztr_aug)
    ty = torch.from_numpy(ytr_aug).long()
    vx = torch.from_numpy(Zva)

    best_score, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tx))
        for st in range(0, len(tx), 64):
            idx = perm[st:st + 64]
            xb, yb = tx[idx], ty[idx]
            opt.zero_grad()
            logits = model(xb)
            ce = F.cross_entropy(logits, yb, weight=cw, reduction="none", label_smoothing=0.05)
            if use_focal:
                pt = torch.exp(-F.cross_entropy(logits, yb, reduction="none"))
                loss = (((1.0 - pt) ** 2.0) * ce).mean()
            else:
                loss = ce.mean()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = F.softmax(model(vx), dim=1).numpy()
        vpred = vp.argmax(1)
        vf1 = f1_score(y_va, vpred, average="macro", zero_division=0)
        vacc = accuracy_score(y_va, vpred)
        sc_val = vf1 + 0.1 * vacc
        if sc_val > best_score:
            best_score = sc_val
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    def predict_fn(X):
        Zs = torch.from_numpy(sc.transform(X).astype(np.float32))
        with torch.no_grad():
            pr = F.softmax(model(Zs), dim=1).numpy()
        return pr.argmax(1), pr

    return predict_fn, best_state, sc


def l2_stream_norm(X1, X2):
    n1 = Normalizer(norm="l2").fit_transform(X1)
    n2 = Normalizer(norm="l2").fit_transform(X2)
    return np.hstack([n1, n2])


def build_feature_views(z):
    dis_tr, dis_va, dis_te = z["dis_tr"], z["dis_va"], z["dis_te"]
    ba_tr, ba_va, ba_te = z["ba_tr"], z["ba_va"], z["ba_te"]
    hip_tr, hip_va, hip_te = z["hippo_tr"], z["hippo_va"], z["hippo_te"]
    mo_tr, mo_va, mo_te = z["morph_tr"], z["morph_va"], z["morph_te"]

    # Stream-balanced L2 versions
    dis_l2_tr = l2_stream_norm(dis_tr[:, :128], dis_tr[:, 128:])
    dis_l2_va = l2_stream_norm(dis_va[:, :128], dis_va[:, 128:])
    dis_l2_te = l2_stream_norm(dis_te[:, :128], dis_te[:, 128:])

    # BrainAge compact summary (pred ages 2-D + DenseNet 138-D L2)
    ba_c_tr = l2_stream_norm(ba_tr[:, :138], ba_tr[:, -2:])
    ba_c_va = l2_stream_norm(ba_va[:, :138], ba_va[:, -2:])
    ba_c_te = l2_stream_norm(ba_te[:, :138], ba_te[:, -2:])

    views = {
        "Dis_896": (dis_tr, dis_va, dis_te),
        "Dis_3D_128": (dis_tr[:, :128], dis_va[:, :128], dis_te[:, :128]),
        "Dis_25D_768": (dis_tr[:, 128:], dis_va[:, 128:], dis_te[:, 128:]),
        "Dis_StreamL2_896": (dis_l2_tr, dis_l2_va, dis_l2_te),
        "Dis896+Morph34": (np.hstack([dis_tr, mo_tr]), np.hstack([dis_va, mo_va]), np.hstack([dis_te, mo_te])),
        "DisL2+Morph34": (np.hstack([dis_l2_tr, mo_tr]), np.hstack([dis_l2_va, mo_va]), np.hstack([dis_l2_te, mo_te])),
        "Dis896+Hippo768": (np.hstack([dis_tr, hip_tr]), np.hstack([dis_va, hip_va]), np.hstack([dis_te, hip_te])),
        "DisL2+HippoL2": (
            l2_stream_norm(dis_tr, hip_tr),
            l2_stream_norm(dis_va, hip_va),
            l2_stream_norm(dis_te, hip_te),
        ),
        "Dis896+Hippo+Morph": (
            np.hstack([dis_tr, hip_tr, mo_tr]),
            np.hstack([dis_va, hip_va, mo_va]),
            np.hstack([dis_te, hip_te, mo_te]),
        ),
        "Dis896+BA_PredAges2": (np.hstack([dis_tr, ba_tr[:, -2:]]), np.hstack([dis_va, ba_va[:, -2:]]), np.hstack([dis_te, ba_te[:, -2:]])),
        "Dis896+BA_Dense140": (np.hstack([dis_tr, ba_c_tr]), np.hstack([dis_va, ba_c_va]), np.hstack([dis_te, ba_c_te])),
        "All_MultiView_1840": (
            np.hstack([dis_tr, hip_tr, mo_tr, ba_c_tr]),
            np.hstack([dis_va, hip_va, mo_va, ba_c_va]),
            np.hstack([dis_te, hip_te, mo_te, ba_c_te]),
        ),
    }
    return views


def group_cv_score(pipe_fn, X_tr, y_tr, sub_tr):
    sgkf = StratifiedGroupKFold(n_splits=5)
    f1s, accs = [], []
    for tr_i, va_i in sgkf.split(X_tr, y_tr, sub_tr):
        m = pipe_fn()
        m.fit(X_tr[tr_i], y_tr[tr_i])
        pr = m.predict(X_tr[va_i])
        f1s.append(f1_score(y_tr[va_i], pr, average="macro", zero_division=0))
        accs.append(accuracy_score(y_tr[va_i], pr))
    return float(np.mean(f1s)), float(np.mean(accs))


def main():
    set_seed(SEED)
    z = np.load(CACHE_NPZ, allow_pickle=False)
    y_tr, y_va, y_te = z["y_tr"], z["y_va"], z["y_te"]
    sub_tr, sub_va, sub_te = z["sub_tr"], z["sub_va"], z["sub_te"]
    src_tr, src_va, src_te = z["src_tr"], z["src_va"], z["src_te"]
    age_tr, age_va, age_te = z["age_tr"], z["age_va"], z["age_te"]

    views = build_feature_views(z)
    sqrt_w = make_class_weights(y_tr, "sqrt")
    bal_w = make_class_weights(y_tr, "balanced")
    adb_w = make_class_weights(y_tr, "ad_boost")

    experiments = []

    def eval_sklearn(exp_id, feat_name, model_name, make_fn, Xtr, Xva, Xte, compute_cv=True):
        m = make_fn()
        m.fit(Xtr, y_tr)
        vp = m.predict(Xva)
        vprob = m.predict_proba(Xva) if hasattr(m, "predict_proba") else None
        vm = metrics_dict(y_va, vp, vprob)
        cv_f1, cv_acc = group_cv_score(make_fn, Xtr, y_tr, sub_tr) if compute_cv else (np.nan, np.nan)
        experiments.append({
            "exp_id": exp_id,
            "feature_set": feat_name,
            "classifier": model_name,
            "train_cv_macro_f1": round(cv_f1, 4) if not np.isnan(cv_f1) else "",
            "train_cv_acc": round(cv_acc, 4) if not np.isnan(cv_acc) else "",
            "val_acc": round(vm["acc"], 4),
            "val_bal_acc": round(vm["bal_acc"], 4),
            "val_macro_f1": round(vm["macro_f1"], 4),
            "val_weighted_f1": round(vm["weighted_f1"], 4),
            "val_macro_auc": round(vm["macro_auc"], 4),
            "_model_obj": m,
            "_Xte": Xte,
            "_Xva": Xva,
        })
        print(f"[{exp_id}] {feat_name:20s} | {model_name:32s} | CV_F1={cv_f1 if not np.isnan(cv_f1) else -1:.4f} | Val Acc={vm['acc']:.4f} F1={vm['macro_f1']:.4f} AUC={vm['macro_auc']:.4f}", flush=True)

    # 1. Baseline reproduction
    Xtr, Xva, Xte = views["Dis_896"]
    eval_sklearn("E01", "Dis_896", "LogReg(sqrt,C=0.003) [Baseline]",
                 lambda: Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.003, class_weight=sqrt_w, max_iter=1500, random_state=SEED))]),
                 Xtr, Xva, Xte)

    # 2. Classifier family exploration on Dis_896 (strictly Train->Val)
    for idx, (lbl, fn) in enumerate([
        ("LogReg(bal,C=0.01)", lambda: Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.01, class_weight="balanced", max_iter=1500, random_state=SEED))])),
        ("LogReg(sqrt,C=0.03)", lambda: Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.03, class_weight=sqrt_w, max_iter=1500, random_state=SEED))])),
        ("LinearSVC_Calib(sqrt,C=0.01)", lambda: Pipeline([("sc", StandardScaler()), ("clf", CalibratedClassifierCV(LinearSVC(C=0.01, class_weight=sqrt_w, random_state=SEED, max_iter=3000), cv=3))])),
        ("SVC_RBF(sqrt,C=2.0)", lambda: Pipeline([("sc", StandardScaler()), ("clf", SVC(C=2.0, class_weight=sqrt_w, probability=True, random_state=SEED))])),
        ("SVC_RBF(sqrt,C=3.0)", lambda: Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED))])),
        ("SVC_RBF(bal,C=3.0)", lambda: Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight="balanced", probability=True, random_state=SEED))])),
        ("SVC_RBF(ad_boost,C=3.0)", lambda: Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=adb_w, probability=True, random_state=SEED))])),
        ("SVC_RBF_Calib(sqrt,C=3.0)", lambda: Pipeline([("sc", StandardScaler()), ("clf", CalibratedClassifierCV(SVC(C=3.0, class_weight=sqrt_w, random_state=SEED), cv=3))])),
        ("RandomForest(bal,300)", lambda: RandomForestClassifier(n_estimators=300, max_depth=12, class_weight="balanced_subsample", random_state=SEED, n_jobs=4)),
        ("ExtraTrees(bal,400)", lambda: ExtraTreesClassifier(n_estimators=400, class_weight="balanced_subsample", random_state=SEED, n_jobs=4)),
        ("HistGBDT(lr=0.05,max_d=4)", lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=2.0, random_state=SEED)),
        ("MLP(256-64,alpha=1.0)", lambda: Pipeline([("sc", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(256, 64), alpha=1.0, max_iter=300, early_stopping=True, random_state=SEED))])),
        ("PCA64+SVC_RBF(sqrt,C=3.0)", lambda: Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=64, random_state=SEED)), ("clf", SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED))])),
        ("PCA128+SVC_RBF(sqrt,C=3.0)", lambda: Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=128, random_state=SEED)), ("clf", SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED))])),
        ("SelectK200+SVC_RBF(sqrt,C=3.0)", lambda: Pipeline([("sc", StandardScaler()), ("sel", SelectKBest(f_classif, k=200)), ("clf", SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED))])),
    ], start=2):
        eval_sklearn(f"E{idx:02d}", "Dis_896", lbl, fn, Xtr, Xva, Xte, compute_cv=(idx <= 12))

    # 3. Feature View Ablations (3D-only, 2.5D-only, StreamL2, Morphometric, Hippocampal, BrainAge)
    next_id = 17
    for fname in ["Dis_3D_128", "Dis_25D_768", "Dis_StreamL2_896", "Dis896+Morph34", "DisL2+Morph34",
                  "Dis896+Hippo768", "DisL2+HippoL2", "Dis896+Hippo+Morph", "Dis896+BA_PredAges2",
                  "Dis896+BA_Dense140", "All_MultiView_1840"]:
        fx_tr, fx_va, fx_te = views[fname]
        for cname, cfn in [
            ("SVC_RBF(sqrt,C=3.0)", lambda: Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED))])),
            ("LogReg(sqrt,C=0.01)", lambda: Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.01, class_weight=sqrt_w, max_iter=1500, random_state=SEED))])),
        ]:
            eval_sklearn(f"E{next_id:02d}", fname, cname, cfn, fx_tr, fx_va, fx_te, compute_cv=False)
            next_id += 1

    # 4. PyTorch Focal Loss + Minority Augmentation Adapters
    for fname, focal, maug, tag in [
        ("Dis_896", True, True, "FocalAdapter(gamma=2,MinAug)"),
        ("Dis_896", False, True, "WeightedCEAdapter(MinAug)"),
        ("Dis896+Morph34", True, True, "FocalAdapter(gamma=2,MinAug)"),
        ("Dis896+Hippo+Morph", True, True, "FocalAdapter(gamma=2,MinAug)"),
    ]:
        fx_tr, fx_va, fx_te = views[fname]
        pred_fn, st_dict, sc_obj = train_pytorch_adapter(fx_tr, y_tr, fx_va, y_va, use_focal=focal, minority_aug=maug, seed=SEED)
        vp, vprob = pred_fn(fx_va)
        vm = metrics_dict(y_va, vp, vprob)
        experiments.append({
            "exp_id": f"E{next_id:02d}",
            "feature_set": fname,
            "classifier": tag,
            "train_cv_macro_f1": "",
            "train_cv_acc": "",
            "val_acc": round(vm["acc"], 4),
            "val_bal_acc": round(vm["bal_acc"], 4),
            "val_macro_f1": round(vm["macro_f1"], 4),
            "val_weighted_f1": round(vm["weighted_f1"], 4),
            "val_macro_auc": round(vm["macro_auc"], 4),
            "_pred_fn": pred_fn,
            "_Xte": fx_te,
            "_Xva": fx_va,
        })
        print(f"[E{next_id:02d}] {fname:20s} | {tag:32s} | Val Acc={vm['acc']:.4f} F1={vm['macro_f1']:.4f} AUC={vm['macro_auc']:.4f}", flush=True)
        next_id += 1

    # 5. Ensembles on Dis_896 & MultiView (Voting + Stacking)
    eval_sklearn(
        f"E{next_id:02d}", "Dis_896", "SoftVote(SVC+LogReg+MLP)",
        lambda: Pipeline([("sc", StandardScaler()), ("clf", VotingClassifier([
            ("svc", SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED)),
            ("lr", LogisticRegression(C=0.01, class_weight=sqrt_w, max_iter=1500, random_state=SEED)),
            ("mlp", MLPClassifier(hidden_layer_sizes=(192,), alpha=1.5, max_iter=300, early_stopping=True, random_state=SEED)),
        ], voting="soft", weights=[2, 1, 1]))]),
        Xtr, Xva, Xte, compute_cv=True
    )
    next_id += 1

    eval_sklearn(
        f"E{next_id:02d}", "Dis896+Morph34", "SoftVote(SVC+LogReg+ET)",
        lambda: Pipeline([("sc", StandardScaler()), ("clf", VotingClassifier([
            ("svc", SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED)),
            ("lr", LogisticRegression(C=0.01, class_weight=sqrt_w, max_iter=1500, random_state=SEED)),
            ("et", ExtraTreesClassifier(n_estimators=400, class_weight="balanced_subsample", random_state=SEED, n_jobs=4)),
        ], voting="soft", weights=[2, 1, 1]))]),
        *views["Dis896+Morph34"], compute_cv=True
    )
    next_id += 1

    eval_sklearn(
        f"E{next_id:02d}", "Dis_896", "Stacking(SVC+LR+ET->LR)",
        lambda: Pipeline([("sc", StandardScaler()), ("clf", StackingClassifier([
            ("svc", SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED)),
            ("lr", LogisticRegression(C=0.01, class_weight=sqrt_w, max_iter=1500, random_state=SEED)),
            ("et", ExtraTreesClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=SEED, n_jobs=4)),
        ], final_estimator=LogisticRegression(C=0.1, class_weight=sqrt_w, random_state=SEED), cv=5))]),
        Xtr, Xva, Xte, compute_cv=False
    )

    # Sort all experiments strictly by Validation Macro-F1 (primary), then Validation Acc (secondary)
    experiments.sort(key=lambda r: (r["val_macro_f1"], r["val_acc"]), reverse=True)

    # Save EXPERIMENT_COMPARISON.csv (Val metrics for all, Test metrics ONLY for Baseline + Top-3 Val-selected!)
    csv_cols = [
        "exp_id", "feature_set", "classifier",
        "train_cv_macro_f1", "train_cv_acc",
        "val_acc", "val_bal_acc", "val_macro_f1", "val_weighted_f1", "val_macro_auc",
        "test_acc", "test_bal_acc", "test_macro_f1", "test_weighted_f1", "test_macro_auc",
    ]

    # Single Locked-Test Evaluation ONLY for Baseline (E01) + Top-3 Val-Selected Candidates
    eval_ids = {"E01"} | {r["exp_id"] for r in experiments[:3]}
    best_exp = experiments[0]
    best_test_preds, best_test_probs = None, None

    for r in experiments:
        if r["exp_id"] in eval_ids:
            if "_model_obj" in r:
                tp = r["_model_obj"].predict(r["_Xte"])
                tprob = r["_model_obj"].predict_proba(r["_Xte"]) if hasattr(r["_model_obj"], "predict_proba") else None
            else:
                tp, tprob = r["_pred_fn"](r["_Xte"])
            tm = metrics_dict(y_te, tp, tprob)
            r["test_acc"] = round(tm["acc"], 4)
            r["test_bal_acc"] = round(tm["bal_acc"], 4)
            r["test_macro_f1"] = round(tm["macro_f1"], 4)
            r["test_weighted_f1"] = round(tm["weighted_f1"], 4)
            r["test_macro_auc"] = round(tm["macro_auc"], 4)
            if r["exp_id"] == best_exp["exp_id"]:
                best_test_preds, best_test_probs = tp, tprob
        else:
            for k in ["test_acc", "test_bal_acc", "test_macro_f1", "test_weighted_f1", "test_macro_auc"]:
                r[k] = ""

    with open(RES_DIR / "EXPERIMENT_COMPARISON.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in experiments:
            w.writerow({k: r[k] for k in csv_cols})

    # Per-class test metrics + confusion matrix for Val-Selected Best Model
    rep = classification_report(y_te, best_test_preds, target_names=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_te, best_test_preds, labels=list(range(len(CLASSES))))
    with open(RES_DIR / "PER_CLASS_METRICS.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "specificity", "f1_score", "support"])
        tot_n = cm.sum()
        for i, c in enumerate(CLASSES):
            tp_i = cm[i, i]
            fn_i = cm[i, :].sum() - tp_i
            fp_i = cm[:, i].sum() - tp_i
            tn_i = tot_n - tp_i - fn_i - fp_i
            spec = tn_i / max(1, tn_i + fp_i)
            w.writerow([c, round(rep[c]["precision"], 4), round(rep[c]["recall"], 4), round(spec, 4), round(rep[c]["f1-score"], 4), int(rep[c]["support"])])

    # Plot Confusion Matrix PNG cleanly
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=25, ha="right", fontsize=10)
    ax.set_yticklabels(CLASSES, fontsize=10)
    ax.set_xlabel("Predicted Category", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Category", fontsize=11, fontweight="bold")
    ax.set_title(f"Val-Selected Best: {best_exp['feature_set']} | {best_exp['classifier']}\nTest Acc={best_exp['test_acc']*100:.2f}%, Macro-F1={best_exp['test_macro_f1']:.4f}, AUC={best_exp['test_macro_auc']:.4f}", fontsize=10.5, fontweight="bold")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(RES_DIR / "CONFUSION_MATRIX.png", dpi=180)
    plt.close(fig)

    # Save best model checkpoint strictly inside research_optimization/checkpoints/
    if "_model_obj" in best_exp:
        import pickle
        with open(CKPT_DIR / "best_research_model.pkl", "wb") as f:
            pickle.dump({"exp": {k: best_exp[k] for k in csv_cols}, "model": best_exp["_model_obj"]}, f)

    # Phase 5: Generalization, Bootstrap 95% CI, Site-Confounding & Site-Held-Out Audit
    rng = np.random.default_rng(SEED)
    boot_acc, boot_f1, boot_auc = [], [], []
    n_te = len(y_te)
    for _ in range(1000):
        idx = rng.integers(0, n_te, size=n_te)
        yt_b, yp_b = y_te[idx], best_test_preds[idx]
        boot_acc.append(accuracy_score(yt_b, yp_b))
        boot_f1.append(f1_score(yt_b, yp_b, average="macro", zero_division=0))
        if best_test_probs is not None and len(np.unique(yt_b)) == len(CLASSES):
            boot_auc.append(roc_auc_score(yt_b, best_test_probs[idx], multi_class="ovr", average="macro"))

    # Site classifier shortcut test on Dis_896 embeddings
    srcs_uniq = sorted(set(src_tr))
    s_map = {s: i for i, s in enumerate(srcs_uniq)}
    ys_tr = np.array([s_map[s] for s in src_tr])
    ys_te = np.array([s_map.get(s, -1) for s in src_te])
    valid_te = ys_te >= 0
    site_clf = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.1, max_iter=1500, random_state=SEED))])
    site_clf.fit(views["Dis_896"][0], ys_tr)
    site_acc = accuracy_score(ys_te[valid_te], site_clf.predict(views["Dis_896"][2][valid_te]))

    # Within-source & Age-band breakdown on Best Test Preds
    mask_oasis = np.array([s in ("radiata_OASIS1", "radiata_OASIS2") for s in src_te])
    mask_on_pd = np.array([s in ("openneuro_ds001907", "openneuro_ds005892") for s in src_te])
    mask_age60_80 = np.array([not np.isnan(a) and 60.0 <= a <= 80.0 for a in age_te])

    # Baseline predictions for exact delta comparison
    base_exp = [r for r in experiments if r["exp_id"] == "E01"][0]
    base_preds = base_exp["_model_obj"].predict(base_exp["_Xte"])

    gen_summary = {
        "best_exp": {k: best_exp[k] for k in csv_cols},
        "baseline_exp": {k: base_exp[k] for k in csv_cols},
        "top3_val": [{k: r[k] for k in csv_cols} for r in experiments[:3]],
        "bootstrap_95ci": {
            "acc": [round(float(np.percentile(boot_acc, 2.5)), 4), round(float(np.percentile(boot_acc, 97.5)), 4)],
            "macro_f1": [round(float(np.percentile(boot_f1, 2.5)), 4), round(float(np.percentile(boot_f1, 97.5)), 4)],
            "macro_auc": [round(float(np.percentile(boot_auc, 2.5)), 4), round(float(np.percentile(boot_auc, 97.5)), 4)] if boot_auc else None,
        },
        "site_shortcut_13cohort_test_acc": round(float(site_acc), 4),
        "subgroups": {
            "within_oasis12_n": int(mask_oasis.sum()),
            "within_oasis12_best_acc": round(float(accuracy_score(y_te[mask_oasis], best_test_preds[mask_oasis])), 4),
            "within_oasis12_base_acc": round(float(accuracy_score(y_te[mask_oasis], base_preds[mask_oasis])), 4),
            "within_openneuro_pd_hc_n": int(mask_on_pd.sum()),
            "within_openneuro_pd_hc_best_acc": round(float(accuracy_score(y_te[mask_on_pd], best_test_preds[mask_on_pd])), 4),
            "within_openneuro_pd_hc_base_acc": round(float(accuracy_score(y_te[mask_on_pd], base_preds[mask_on_pd])), 4),
            "age_60_80_n": int(mask_age60_80.sum()),
            "age_60_80_best_acc": round(float(accuracy_score(y_te[mask_age60_80], best_test_preds[mask_age60_80])), 4),
            "age_60_80_base_acc": round(float(accuracy_score(y_te[mask_age60_80], base_preds[mask_age60_80])), 4),
        },
        "cm_best": cm.tolist(),
    }

    # Additional Site-Held-Out Test strictly within Train (Hold out one PD site ds001907 or ds004392 and evaluate!)
    # Example: train on OASIS2 + OpenNeuro without OASIS1 -> eval OASIS1; train without ds001907 -> eval ds001907
    site_heldout = {}
    for hold_src in ["radiata_OASIS1", "openneuro_ds001907"]:
        mtr = np.array([s != hold_src for s in src_tr])
        mte_val = np.array([s == hold_src for s in src_va])
        if mte_val.sum() > 0:
            sc_h = StandardScaler().fit(views["Dis_896"][0][mtr])
            clf_h = SVC(C=3.0, class_weight=sqrt_w, probability=True, random_state=SEED).fit(sc_h.transform(views["Dis_896"][0][mtr]), y_tr[mtr])
            hp = clf_h.predict(sc_h.transform(views["Dis_896"][1][mte_val]))
            site_heldout[hold_src] = {"n_val": int(mte_val.sum()), "acc": round(float(accuracy_score(y_va[mte_val], hp)), 4), "classes_present": dict(Counter(CLASSES[i] for i in y_va[mte_val]))}
    gen_summary["site_heldout_val"] = site_heldout

    with open(RES_DIR / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(gen_summary, f, indent=2)

    print("\n=== TOP 5 VAL-SELECTED EXPERIMENTS ===")
    for r in experiments[:5]:
        print(r["exp_id"], r["feature_set"], r["classifier"], "Val F1=", r["val_macro_f1"], "Val Acc=", r["val_acc"], "Test Acc=", r["test_acc"], "Test F1=", r["test_macro_f1"])
    print("Saved summary_metrics.json, EXPERIMENT_COMPARISON.csv, PER_CLASS_METRICS.csv, CONFUSION_MATRIX.png", flush=True)


if __name__ == "__main__":
    main()
