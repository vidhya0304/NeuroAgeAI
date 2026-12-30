"""
Step 6: Automated End-to-End Verification for NeuroAgeAI Disease Classification
& App Integration (verifies zero manual preprocessing needed for raw NIfTI uploads).
"""
import ast
import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

APP_DIR = Path(r"D:\NeuroAgeAI\app")
TEST_CSV = Path(r"D:\NeuroAgeAI\disease_classification\manifests\test.csv")
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(Path(r"D:\NeuroAgeAI\disease_classification\scripts")))

import app_pdf_report as apr
from disease_inference import (
    load_disease_assets,
    predict_disease_from_nifti_bytes,
    predict_disease_from_npy_bytes,
    list_sample_test_niftis,
    create_disease_gradcam_figure,
)

print("=" * 80)
print("NEUROAGEAI DISEASE SCREENING END-TO-END VERIFICATION")
print("=" * 80)

# 1. AST & import check
with open(APP_DIR / "app_pdf_report.py", "r", encoding="utf-8") as f:
    ast.parse(f.read())
assert apr.DISEASE_MODULE_AVAILABLE, "DISEASE_MODULE_AVAILABLE is False!"
print("[PASS] 1. app_pdf_report.py AST + disease module import check passed.")

# 2. Load cached assets
assets = load_disease_assets()
model, classes, tmpl, ckpt = assets
assert classes == ["Healthy", "AD", "MCI", "PD", "Tumor"], f"Unexpected classes: {classes}"
assert tmpl.shape == (128, 128, 128)
print(f"[PASS] 2. Disease model & MNI template loaded ({ckpt.get('calibration_info')}).")

# 3. Pick 1 unseen TEST raw NIfTI from each key scenario (whole-head PD, whole-head Tumor, skull-stripped BraTS, skull-stripped OASIS Healthy/MCI)
with open(TEST_CSV, "r", encoding="utf-8") as f:
    te_rows = list(csv.DictReader(f))

probes = [
    ("Whole-head PD (ds004392)", next(r for r in te_rows if r["source_dataset"] == "openneuro_ds004392"), True),
    ("Whole-head Tumor (ds004717)", next(r for r in te_rows if r["source_dataset"] == "openneuro_ds004717"), True),
    ("Pre-stripped Tumor (BraTS23)", next(r for r in te_rows if r["source_dataset"].startswith("brats23")), False),
    ("Pre-stripped OASIS Healthy", next(r for r in te_rows if r["source_dataset"] == "radiata_OASIS1" and r["class_name"] == "Healthy"), False),
]

for label, row, expect_whole_head in probes:
    raw_p = Path(row["local_path"])
    raw_bytes = raw_p.read_bytes()
    res = predict_disease_from_nifti_bytes(
        raw_bytes,
        raw_p.name,
        preloaded_assets=assets,
        compute_cam=True,
    )
    probs = res["probabilities"]
    assert abs(sum(probs.values()) - 1.0) < 1e-4, f"Probabilities don't sum to 1: {probs}"
    assert res["whole_head_detected"] == expect_whole_head, (
        f"Whole-head detection mismatch for {label}: got {res['whole_head_detected']}, expected {expect_whole_head}"
    )
    assert res["cam_128"] is not None and float(res["cam_128"].max()) > 0.05, f"Empty Grad-CAM for {label}"
    fig = create_disease_gradcam_figure(res["aligned_128"], res["cam_128"], res["predicted_class"])
    plt.close(fig)
    print(
        f"[PASS] 3. {label:30s} | True={row['class_name']:7s} | Pred={res['predicted_class']:7s} "
        f"({res['confidence']*100:5.1f}%) | whole_head={res['whole_head_detected']} | CAM_max={res['cam_128'].max():.2f}"
    )

# 4. Harmonized .npy test + unharmonized Brain-Age IXI090.npy rejection + sample test list
harm_row = next(r for r in te_rows if r["source_dataset"] == "openneuro_ds004717")
harm_bytes = Path(harm_row["processed_path"]).read_bytes()
res_harm = predict_disease_from_npy_bytes(harm_bytes, Path(harm_row["processed_path"]).name, preloaded_assets=assets, compute_cam=True)
assert res_harm["cam_128"] is not None and float(res_harm["cam_128"].max()) > 0.05
print(f"[PASS] 4a. Harmonized .npy upload verified: True={harm_row['class_name']} | Pred={res_harm['predicted_class']} ({res_harm['confidence']*100:.1f}%)")

ixi090_p = Path(r"D:\NeuroAgeAI\processed_dataset_3D\IXI090.npy")
if ixi090_p.exists():
    try:
        predict_disease_from_npy_bytes(ixi090_p.read_bytes(), "IXI090.npy", preloaded_assets=assets)
        raise AssertionError("Should reject headerless Brain-Age IXI090.npy cleanly")
    except ValueError as ve:
        assert "processed_dataset_3D" in str(ve)
        print("[PASS] 4b. Unharmonized Brain-Age .npy (IXI090.npy) clean guidance error verified.")

samples = list_sample_test_niftis()
assert len(samples) >= 5, f"Expected sample test NIfTIs, got {len(samples)}"
print(f"[PASS] 4c. Built-in Held-Out Test NIfTI selector verified ({len(samples)} unseen test scans).")

print("\nALL DISEASE END-TO-END VERIFICATION CHECKS PASSED SUCCESSFULLY!")
