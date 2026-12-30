"""
Phase 2: Export Exact 5_MV96_FT896_MorphV2_SVC Classifier Artifact (Zero Retraining, Zero Test Access).
Reproduces the exact Train-fitted pipeline from select_final_val_model.py / eval_locked_test_once.py:
  - Features: [L2(mv_tr[:, :128]), L2(mv_tr[:, 128:]), L2(mo2_tr)] -> 940-D
  - Weights: mean-normalized inverse-sqrt class weights computed on Train (N=629)
  - Classifier: Pipeline([('sc', StandardScaler()), ('clf', SVC(C=3.0, kernel='rbf', class_weight=sqrt_w, probability=True, random_state=42))])
  - Verified strictly on Validation (N=134) against val_final_model_selection.json (0.7313 Acc, 0.6992 Macro-F1, 0.9410 AUC).
"""
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, r"D:\NeuroAgeAI\research_optimization")
from investigate_train_val_only import CLASSES, SEED, l2_norm, make_w

ROOT = Path(r"D:\NeuroAgeAI")
RES_DIR = ROOT / "research_optimization"
CACHE_DIR = RES_DIR / "cache"
OUT_PKL = RES_DIR / "mv96_ft896_morphv2_svc.pkl"
OUT_META = RES_DIR / "mv96_ft896_morphv2_svc_meta.json"


def main():
    z = np.load(CACHE_DIR / "enriched_features.npz", allow_pickle=True)
    m = np.load(CACHE_DIR / "mv96_trainval_embeddings.npz")

    # Strictly Train & Val ONLY — NEVER access Test!
    y_tr, y_va = z["y_tr"], z["y_va"]
    mv_tr, mv_va = m["mv_tr"], m["mv_va"]
    mo2_tr, mo2_va = m["mo2_tr"], m["mo2_va"]

    X_tr = np.hstack([l2_norm(mv_tr[:, :128]), l2_norm(mv_tr[:, 128:]), l2_norm(mo2_tr)])
    X_va = np.hstack([l2_norm(mv_va[:, :128]), l2_norm(mv_va[:, 128:]), l2_norm(mo2_va)])
    assert X_tr.shape == (629, 940), f"Unexpected X_tr shape: {X_tr.shape}"
    assert X_va.shape == (134, 940), f"Unexpected X_va shape: {X_va.shape}"

    w_sqrt = make_w(y_tr, "sqrt")
    pipe = Pipeline([
        ("sc", StandardScaler()),
        ("clf", SVC(C=3.0, kernel="rbf", gamma="scale", class_weight=w_sqrt, probability=True, random_state=SEED)),
    ])
    pipe.fit(X_tr, y_tr)

    # Verify exact reproduction on Validation (N=134)
    p_va = pipe.predict_proba(X_va)
    pred_va = p_va.argmax(1)
    val_acc = round(float(accuracy_score(y_va, pred_va)), 4)
    val_f1 = round(float(f1_score(y_va, pred_va, average="macro", zero_division=0)), 4)
    val_auc = round(float(roc_auc_score(y_va, p_va, multi_class="ovr", average="macro")), 4)

    assert val_acc == 0.7313 and val_f1 == 0.6992 and val_auc == 0.9410, (
        f"Reproduction mismatch! Got Acc={val_acc}, F1={val_f1}, AUC={val_auc}"
    )

    payload = {
        "model_name": "5_MV96_FT896_MorphV2_SVC",
        "pipeline": pipe,
        "classes": list(CLASSES),
        "feature_dim": 940,
        "stream_dims": {"mv96_3d": 128, "mv96_25d_attn": 768, "morph_v2": 44},
        "normalization": "per-stream L2 before StandardScaler",
        "svc_params": {"kernel": "rbf", "C": 3.0, "gamma": "scale", "class_weight": w_sqrt, "probability": True, "random_state": SEED},
        "train_n": int(len(y_tr)),
        "val_verification": {"n": int(len(y_va)), "val_acc": val_acc, "val_macro_f1": val_f1, "val_auc": val_auc},
    }
    with open(OUT_PKL, "wb") as f:
        pickle.dump(payload, f)

    sha = hashlib.sha256(OUT_PKL.read_bytes()).hexdigest()
    meta = {
        "artifact_path": str(OUT_PKL),
        "size_bytes": OUT_PKL.stat().st_size,
        "sha256": sha,
        "model_name": payload["model_name"],
        "classes": payload["classes"],
        "feature_dim": payload["feature_dim"],
        "stream_dims": payload["stream_dims"],
        "svc_params": payload["svc_params"],
        "train_n": payload["train_n"],
        "val_verification": payload["val_verification"],
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
