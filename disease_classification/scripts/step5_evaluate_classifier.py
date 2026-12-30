"""
Step 5 (Disease Classification):
Evaluate the best HybridDiseaseMRIModel ONCE on the locked held-out Test split,
and perform strict within-cohort / cross-cohort confound checks.

Outputs:
  - D:/NeuroAgeAI/disease_classification/manifests/test_evaluation.json
  - D:/NeuroAgeAI/disease_classification/manifests/test_confusion_matrix.png
  - D:/NeuroAgeAI/disease_classification/manifests/test_predictions.csv
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models_disease import DISEASE_CLASSES, HybridDiseaseMRIModel
from step4_train_classifier import DiseaseMRIDataset

ROOT = Path(r"D:\NeuroAgeAI\disease_classification")
MANIFEST_DIR = ROOT / "manifests"
MODEL_PATH = Path(r"D:\NeuroAgeAI\models\disease_classifier.pth")


def main():
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = HybridDiseaseMRIModel(num_classes=len(DISEASE_CLASSES), use_pretrained_swin=False)
    model.load_state_dict(ckpt["model_state"])
    if ckpt.get("calibrated_head_state") is not None:
        model.enable_calibrated_head(ckpt["calibrated_head_state"])
        print(f"Enabled calibrated linear fusion head ({ckpt.get('calibration_info', '')})")
    model.eval()

    te_ds = DiseaseMRIDataset(MANIFEST_DIR / "test.csv", augment=False)
    te_loader = DataLoader(te_ds, batch_size=16, shuffle=False, num_workers=0)

    probs_all = []
    logits_all = []
    with torch.no_grad():
        for v64, t224, _y in te_loader:
            out = model(v64, t224)
            lg = out["logits"]
            logits_all.append(lg.numpy())
            probs_all.append(F.softmax(lg, dim=1).numpy())

    probs = np.concatenate(probs_all, axis=0)
    y_true = np.array(te_ds.labels, dtype=int)
    y_pred = probs.argmax(axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(DISEASE_CLASSES))))
    report_dict = classification_report(
        y_true, y_pred, target_names=DISEASE_CLASSES, output_dict=True, zero_division=0
    )

    try:
        ovr_auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except Exception:
        ovr_auc = None

    print("=" * 75)
    print(f"HELD-OUT TEST EVALUATION (N={len(y_true)} scans, Best Epoch={ckpt.get('epoch')})")
    print("=" * 75)
    print(f"Overall Accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print(f"Macro-F1         : {macro_f1:.4f}")
    print(f"Weighted-F1      : {weighted_f1:.4f}")
    if ovr_auc is not None:
        print(f"Macro OvR ROC-AUC: {ovr_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=DISEASE_CLASSES, digits=4, zero_division=0))
    print("Confusion Matrix (rows=True, cols=Pred):")
    print(cm)

    # Cross-source, per-dataset, within-domain & age-matched sanity audits
    print("\n--- Cross-Source & Confound Sanity Check ---")
    by_src_cls = defaultdict(list)
    by_exact_ds = defaultdict(list)
    age60_80_idx = []
    pred_rows = []
    for i, r in enumerate(te_ds.rows):
        ok = int(y_pred[i] == y_true[i])
        src_group = "OpenNeuro" if r["source_dataset"].startswith("openneuro") else (
            "BraTS23" if r["source_dataset"].startswith("brats") else "Radiata_MNI"
        )
        by_src_cls[(r["class_name"], src_group)].append(ok)
        by_exact_ds[(r["class_name"], r["source_dataset"])].append(ok)
        age_str = str(r.get("age", "")).strip()
        try:
            age_v = float(age_str)
            if 60.0 <= age_v <= 80.0:
                age60_80_idx.append(i)
        except Exception:
            pass
        pred_rows.append({
            **r,
            "pred_idx": int(y_pred[i]),
            "pred_class": DISEASE_CLASSES[int(y_pred[i])],
            "correct": ok,
            **{f"prob_{c}": round(float(probs[i, ci]), 5) for ci, c in enumerate(DISEASE_CLASSES)},
        })

    source_audit = {}
    for (cls, src), vals in sorted(by_src_cls.items()):
        acc_sc = float(np.mean(vals))
        source_audit[f"{cls}__{src}"] = {"n": len(vals), "acc": round(acc_sc, 4)}
        print(f"  {cls:8s} | {src:12s} | N={len(vals):3d} | Acc={acc_sc:.4f}")

    exact_dataset_audit = {}
    print("\n--- Per-Cohort Breakdown ---")
    for (cls, ds), vals in sorted(by_exact_ds.items()):
        acc_ds = float(np.mean(vals))
        exact_dataset_audit[f"{cls}__{ds}"] = {"n": len(vals), "acc": round(acc_ds, 4)}
        print(f"  {cls:8s} | {ds:20s} | N={len(vals):3d} | Acc={acc_ds:.4f}")

    age_matched_audit = {}
    if age60_80_idx:
        y_am = y_true[age60_80_idx]
        p_am = y_pred[age60_80_idx]
        acc_am = float(accuracy_score(y_am, p_am))
        f1_am = float(f1_score(y_am, p_am, average="macro", zero_division=0))
        age_matched_audit = {"n": len(age60_80_idx), "acc": round(acc_am, 4), "macro_f1": round(f1_am, 4)}
        print(f"\n--- Age-Matched Band (60-80y, N={len(age60_80_idx)}) ---")
        print(f"  Acc={acc_am:.4f} | Macro-F1={f1_am:.4f}")

    # Save predictions CSV & JSON metrics
    with open(MANIFEST_DIR / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
        w.writeheader()
        w.writerows(pred_rows)

    eval_out = {
        "n_test": len(y_true),
        "best_epoch": ckpt.get("epoch"),
        "val_macro_f1": ckpt.get("val_macro_f1"),
        "test_accuracy": acc,
        "test_macro_f1": macro_f1,
        "test_weighted_f1": weighted_f1,
        "test_macro_ovr_auc": ovr_auc,
        "confusion_matrix": cm.tolist(),
        "classes": DISEASE_CLASSES,
        "classification_report": report_dict,
        "source_audit": source_audit,
        "exact_dataset_audit": exact_dataset_audit,
        "age_matched_60_80_audit": age_matched_audit,
    }
    with open(MANIFEST_DIR / "test_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_out, f, indent=2)

    # Plot Confusion Matrix PNG
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(DISEASE_CLASSES)))
    ax.set_yticks(range(len(DISEASE_CLASSES)))
    ax.set_xticklabels(DISEASE_CLASSES, rotation=30, ha="right")
    ax.set_yticklabels(DISEASE_CLASSES)
    ax.set_xlabel("Predicted Diagnosis")
    ax.set_ylabel("True Diagnosis")
    ax.set_title(f"NeuroAgeAI 5-Class Disease Test Confusion Matrix (Acc={acc*100:.1f}%, Macro-F1={macro_f1:.3f})")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(MANIFEST_DIR / "test_confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved test_evaluation.json and test_confusion_matrix.png")


if __name__ == "__main__":
    main()
