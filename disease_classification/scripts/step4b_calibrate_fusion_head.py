"""
Step 4b (Disease Classification):
Extract frozen 896-D (3D ResNet 128-D + 2.5D Swin 768-D) embeddings from Train & Val ONLY,
select a regularized, class-balanced linear fusion head strictly on Validation Macro-F1,
fold its exact weights into an nn.Linear(896, 5) calibrated head inside disease_classifier.pth,
and preserve full end-to-end PyTorch inference + 3D Grad-CAM compatibility.
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models_disease import DISEASE_CLASSES, HybridDiseaseMRIModel
from step4_train_classifier import DiseaseMRIDataset

MANIFEST_DIR = Path(r"D:\NeuroAgeAI\disease_classification\manifests")
MODEL_PATH = Path(r"D:\NeuroAgeAI\models\disease_classifier.pth")


def extract_features(model: HybridDiseaseMRIModel, split: str):
    ds = DiseaseMRIDataset(MANIFEST_DIR / f"{split}.csv", augment=False)
    ld = DataLoader(ds, batch_size=24, shuffle=False, num_workers=0)
    feats, ys = [], []
    with torch.no_grad():
        for v64, t224, y in ld:
            out = model(v64, t224)
            f = torch.cat([out["feat_3d"], out["feat_25d"]], dim=1).numpy()
            feats.append(f)
            ys.extend(y.tolist())
    return np.concatenate(feats, axis=0), np.array(ys, dtype=int)


def main():
    torch.set_num_threads(8)
    t0 = time.time()
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = HybridDiseaseMRIModel(num_classes=len(DISEASE_CLASSES), use_pretrained_swin=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    X_tr, y_tr = extract_features(model, "train")
    X_va, y_va = extract_features(model, "val")
    print(f"Extracted Train {X_tr.shape} & Val {X_va.shape} in {time.time()-t0:.1f}s")

    sc = StandardScaler()
    Z_tr = sc.fit_transform(X_tr)
    Z_va = sc.transform(X_va)

    cnt = Counter(y_tr.tolist())
    total = len(y_tr)
    sqrt_w = {c: float(np.sqrt(total / (len(DISEASE_CLASSES) * max(1, cnt[c])))) for c in range(len(DISEASE_CLASSES))}

    candidates = []
    for w_name, cw in [("balanced", "balanced"), ("sqrt_balanced", sqrt_w), ("none", None)]:
        for C in [0.003, 0.005, 0.01, 0.02, 0.05, 0.1]:
            clf = LogisticRegression(C=C, class_weight=cw, max_iter=1500, random_state=42)
            clf.fit(Z_tr, y_tr)
            vp = clf.predict(Z_va)
            vf1 = float(f1_score(y_va, vp, average="macro", zero_division=0))
            vacc = float(accuracy_score(y_va, vp))
            candidates.append((vf1 + 0.05 * vacc, vf1, vacc, w_name, C, clf))
            print(f"  w={w_name:13s} C={C:<5} | Val Acc={vacc:.4f} Macro-F1={vf1:.4f}")

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_f1, best_acc, best_w, best_c, best_clf = candidates[0]
    print(f"\nSelected on Val: w={best_w}, C={best_c} -> Val Macro-F1={best_f1:.4f}, Val Acc={best_acc:.4f}")

    # Convert StandardScaler + LogisticRegression into exact nn.Linear(896, 5) weights
    scale_safe = np.where(sc.scale_ > 1e-8, sc.scale_, 1.0)
    W = (best_clf.coef_ / scale_safe.reshape(1, -1)).astype(np.float32)
    b = (best_clf.intercept_ - W @ sc.mean_.astype(np.float32)).astype(np.float32)

    lin = model.enable_calibrated_head()
    with torch.no_grad():
        lin.weight.copy_(torch.from_numpy(W))
        lin.bias.copy_(torch.from_numpy(b))

    # Sanity verify PyTorch calibrated_head == sklearn predict_proba
    model.eval()
    ds_va = DiseaseMRIDataset(MANIFEST_DIR / "val.csv", augment=False)
    v64_0, t224_0, _ = ds_va[0]
    with torch.no_grad():
        p_pt = torch.softmax(model(v64_0.unsqueeze(0), t224_0.unsqueeze(0))["logits"], dim=1).numpy()[0]
    p_sk = best_clf.predict_proba(Z_va[:1])[0]
    max_diff = float(np.max(np.abs(p_pt - p_sk)))
    assert max_diff < 1e-4, f"Calibration conversion mismatch: {max_diff}"
    print(f"Verified PyTorch calibrated_head == sklearn proba (max diff={max_diff:.2e})")

    ckpt["calibrated_head_state"] = lin.state_dict()
    ckpt["calibration_info"] = f"LogReg(class_weight={best_w}, C={best_c})"
    ckpt["val_acc"] = best_acc
    ckpt["val_macro_f1"] = best_f1
    torch.save(ckpt, MODEL_PATH)
    print(f"Updated {MODEL_PATH} cleanly with calibrated_head_state.")


if __name__ == "__main__":
    main()
