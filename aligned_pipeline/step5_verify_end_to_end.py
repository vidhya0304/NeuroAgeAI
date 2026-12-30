"""
Step 5: Comprehensive end-to-end verification of the aligned NeuroAgeAI pipeline
and app_pdf_report.py integration.
"""
import os
import sys
import ast
import hashlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = r"D:\NeuroAgeAI"
APP_DIR = os.path.join(ROOT, "app")
SPLIT_DIR = os.path.join(ROOT, "processed_dataset_3D", "splits")
FEAT_DIR = os.path.join(ROOT, "features_aligned")
MRI_DIR = os.path.join(ROOT, "processed_dataset_3D")

sys.path.insert(0, APP_DIR)
import app_pdf_report
from app_pdf_report import (
    load_model,
    load_split_metadata,
    get_subject_features,
    predict_brain_age,
    predict_brain_age_from_volume,
    validate_mri_for_auxiliary,
    generate_pdf_report,
    describe_bag,
)
from gradcam_engine import compute_genuine_3d_gradcam


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


print("=" * 80)
print("NEUROAGEAI ALIGNED PIPELINE & APP INTEGRATION VERIFICATION")
print("=" * 80)

# 1. Syntax check on app_pdf_report.py
with open(os.path.join(APP_DIR, "app_pdf_report.py"), "r", encoding="utf-8") as f:
    ast.parse(f.read())
print("[PASS] 1. app_pdf_report.py AST syntax check passed.")

# 2. Data-feature alignment check across all 3 splits
split_specs = [
    ("train", "train_aligned.csv", 2727),
    ("val", "validation_aligned.csv", 584),
    ("test", "test_aligned.csv", 585),
]
all_split_ids = {}
for prefix, csv_name, expected_n in split_specs:
    df = pd.read_csv(os.path.join(SPLIT_DIR, csv_name))
    dense = np.load(os.path.join(FEAT_DIR, f"{prefix}_densenet_features.npy"))
    swin = np.load(os.path.join(FEAT_DIR, f"{prefix}_swin_features.npy"))
    ages = np.load(os.path.join(FEAT_DIR, f"{prefix}_ages.npy"))
    sids = np.load(os.path.join(FEAT_DIR, f"{prefix}_subject_ids.npy"), allow_pickle=False)

    assert len(df) == expected_n == len(dense) == len(swin) == len(ages) == len(sids)
    assert dense.shape == (expected_n, 138)
    assert swin.shape == (expected_n, 768)
    assert np.all(np.isfinite(dense)) and np.all(np.isfinite(swin))
    assert df["subject_id"].astype(str).tolist() == sids.tolist()
    assert np.allclose(df["age_years"].values.astype(np.float32), ages, atol=1e-5)
    all_split_ids[prefix] = set(df["subject_id"].str.lower())

assert len(all_split_ids["train"] & all_split_ids["val"]) == 0
assert len(all_split_ids["train"] & all_split_ids["test"]) == 0
assert len(all_split_ids["val"] & all_split_ids["test"]) == 0
print("[PASS] 2. 100% row-for-row data-feature alignment verified (2727 / 584 / 585, 0 overlap).")

# 3. Verify legacy checkpoints remain untouched
expected_legacy_primary = "27722ffb3b19e408b42cf142d682b5f915aae5463864d48e8cadb916b5e7b0b5"
expected_aux = "81ecdd7a5ef851289fde714a55c74460dd6107bcd7e1d223c6c74177a99dbdd9"
assert sha256_file(os.path.join(ROOT, "models", "improved_hybrid_brain_age_model.pth")) == expected_legacy_primary
assert sha256_file(os.path.join(ROOT, "results", "spatial_explainability_auxiliary", "auxiliary_spatial_cnn.pth")) == expected_aux
print("[PASS] 3. Legacy checkpoints and auxiliary Grad-CAM checkpoint preserved (SHA-256 unchanged).")

# 4. Test Benchmark Subjects via App Integration
metadata = load_split_metadata()
assert len(metadata) == 3896, f"Expected 3896 subjects in metadata, got {len(metadata)}"

for sid in ["IXI002", "PEDS012"]:
    feat_vec, info = get_subject_features(sid, metadata)
    pred_from_feat = predict_brain_age(feat_vec)

    vol = np.load(os.path.join(MRI_DIR, f"{sid}.npy"))
    pred_live, dense_p, swin_p = predict_brain_age_from_volume(vol)
    assert abs(pred_from_feat - pred_live) < 1e-4, f"Mismatch for {sid}: {pred_from_feat} vs {pred_live}"

    cam_3d, aux_pred, grad_norm = compute_genuine_3d_gradcam(vol, device="cpu")
    assert grad_norm > 0.01

    age_true = float(info["age"])
    bag = pred_live - age_true
    res = {
        "subject_id": sid,
        "chronological_age": age_true,
        "age_source": f"Dataset CSV ({info['split']} split)",
        "primary_brain_age": pred_live,
        "primary_bag": bag,
        "primary_direction": describe_bag(bag),
        "aux_brain_age": aux_pred,
        "aux_bag": aux_pred - age_true,
        "brain_age": pred_live,
        "bag": bag,
        "direction": describe_bag(bag),
        "split": info["split"],
        "is_external": False,
    }
    pdf_bytes = generate_pdf_report(res, volume=vol, uploaded_filename=f"{sid}.npy")
    assert len(pdf_bytes) > 10000
    print(f"[PASS] 4. Benchmark {sid:8s} | True={age_true:5.2f}y | Aligned Hybrid={pred_live:5.2f}y (BAG={bag:+5.2f}y) | Aux={aux_pred:5.2f}y | PDF={len(pdf_bytes):,}B")

# 5. Test External MRI Upload (unrecognized ID + scaled NIfTI intensity invariance)
ext_id = "external_patient_test_999"
assert get_subject_features(ext_id, metadata) is None
vol_ixi = np.load(os.path.join(MRI_DIR, "IXI002.npy"))
vol_nifti_sim = (vol_ixi * 3000.0 + 150.0).astype(np.float32)  # arbitrary clinical scanner scale

pred_ext_base, _, _ = predict_brain_age_from_volume(vol_ixi)
pred_ext_scaled, _, _ = predict_brain_age_from_volume(vol_nifti_sim)
assert abs(pred_ext_base - pred_ext_scaled) < 1e-3, f"Scale sensitivity bug: {pred_ext_base} vs {pred_ext_scaled}"

# Test distinct subject yields distinct prediction (not static 38.60!)
vol_peds = np.load(os.path.join(MRI_DIR, "PEDS012.npy"))
pred_peds_ext, _, _ = predict_brain_age_from_volume(vol_peds)
assert abs(pred_ext_base - pred_peds_ext) > 5.0, "External predictions should differ strongly between adult and child MRIs!"

ext_res = {
    "subject_id": ext_id,
    "chronological_age": 35.80,
    "age_source": "Manually entered by user",
    "primary_brain_age": pred_ext_scaled,
    "primary_bag": pred_ext_scaled - 35.80,
    "primary_direction": describe_bag(pred_ext_scaled - 35.80),
    "aux_brain_age": 63.08,
    "aux_bag": 63.08 - 35.80,
    "brain_age": pred_ext_scaled,
    "bag": pred_ext_scaled - 35.80,
    "direction": describe_bag(pred_ext_scaled - 35.80),
    "split": "external",
    "is_external": True,
}
pdf_ext = generate_pdf_report(ext_res, volume=vol_nifti_sim, uploaded_filename=f"{ext_id}.nii.gz")
assert len(pdf_ext) > 10000
print(f"[PASS] 5. External Upload Test | IXI-like scaled={pred_ext_scaled:.2f}y | PEDS-like={pred_peds_ext:.2f}y | PDF={len(pdf_ext):,}B")

# 6. Invalid input rejection check
for bad_name, bad_arr in [
    ("2D image", np.zeros((128, 128), dtype=np.float32)),
    ("Blank 3D", np.zeros((64, 64, 64), dtype=np.float32)),
    ("NaN 3D", np.where(np.arange(48**3).reshape(48,48,48) == 0, np.nan, np.random.rand(48,48,48).astype(np.float32))),
]:
    try:
        validate_mri_for_auxiliary(bad_arr)
        raise AssertionError(f"Failed to reject {bad_name}")
    except ValueError:
        pass
print("[PASS] 6. Invalid MRI input rejection verified (2D, blank, NaN).")
print("\nALL END-TO-END VERIFICATION CHECKS PASSED SUCCESSFULLY!")
