"""
Step 6: Read-only comprehensive audit of legacy vs. aligned NeuroAgeAI pipelines,
held-out test metrics across age groups and source datasets, and unseen MRI checks.
"""
import os
import json
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import sys
sys.path.insert(0, r"D:\NeuroAgeAI\aligned_pipeline")
from models_def import AlignedHybridRegressor

ROOT = r"D:\NeuroAgeAI"
SPLIT_DIR = os.path.join(ROOT, "processed_dataset_3D", "splits")
OLD_FEAT = os.path.join(ROOT, "features")
NEW_FEAT = os.path.join(ROOT, "features_aligned")
MODEL_DIR = os.path.join(ROOT, "models")

print("=" * 80)
print("1. LEGACY PIPELINE VS ALIGNED PIPELINE AUDIT")
print("=" * 80)

for label, fn, pref in [
    ("Train", "train_clean.csv", "train"),
    ("Val", "validation_clean.csv", "val"),
    ("Test", "test_clean.csv", "test"),
]:
    df_old = pd.read_csv(os.path.join(SPLIT_DIR, fn))
    sw_old = np.load(os.path.join(OLD_FEAT, f"{pref}_features.npy"))
    dn_old = np.load(os.path.join(OLD_FEAT, f"{pref}_densenet_features.npy"))
    ag_old = np.load(os.path.join(OLD_FEAT, f"{pref}_ages.npy"))
    df_valid = df_old.dropna(subset=["age_years"]).reset_index(drop=True)
    csv_ag = df_valid["age_years"].values.astype(np.float32)
    diff_mean = float(np.mean(np.abs(csv_ag - ag_old))) if len(csv_ag) == len(ag_old) else -1.0
    print(f"LEGACY {label:5s} | CSV rows={len(df_old)} (NaN={df_old['age_years'].isna().sum()}) | Swin={sw_old.shape} | Dense={dn_old.shape} | CSV-vs-saved-ages mean abs diff={diff_mean:.4f} yr")

for label, fn, pref in [
    ("Train", "train_aligned.csv", "train"),
    ("Val", "validation_aligned.csv", "val"),
    ("Test", "test_aligned.csv", "test"),
]:
    df_new = pd.read_csv(os.path.join(SPLIT_DIR, fn))
    sw_new = np.load(os.path.join(NEW_FEAT, f"{pref}_swin_features.npy"))
    dn_new = np.load(os.path.join(NEW_FEAT, f"{pref}_densenet_features.npy"))
    ag_new = np.load(os.path.join(NEW_FEAT, f"{pref}_ages.npy"))
    ids_new = np.load(os.path.join(NEW_FEAT, f"{pref}_subject_ids.npy"), allow_pickle=False)
    id_match = df_new["subject_id"].astype(str).tolist() == ids_new.tolist()
    age_diff = float(np.max(np.abs(df_new["age_years"].values.astype(np.float32) - ag_new)))
    print(f"ALIGNED {label:4s} | CSV rows={len(df_new)} (NaN={df_new['age_years'].isna().sum()}) | Swin={sw_new.shape} | Dense={dn_new.shape} | ID exact={id_match} | max age diff={age_diff:.2e}")

print("\nCheckpoints in models/:")
for fn in sorted(os.listdir(MODEL_DIR)):
    p = os.path.join(MODEL_DIR, fn)
    sz_mb = os.path.getsize(p) / (1024 ** 2)
    print(f"  {fn:45s} | {sz_mb:6.2f} MB")

print("\n" + "=" * 80)
print("2. ALIGNED TEST SET (N=585) DETAILED PERFORMANCE BREAKDOWN")
print("=" * 80)

test_df = pd.read_csv(os.path.join(SPLIT_DIR, "test_aligned.csv"))
te_d = np.load(os.path.join(NEW_FEAT, "test_densenet_features.npy"))
te_s = np.load(os.path.join(NEW_FEAT, "test_swin_features.npy"))
te_y = np.load(os.path.join(NEW_FEAT, "test_ages.npy"))

ckpt = torch.load(os.path.join(MODEL_DIR, "aligned_hybrid_brain_age_model.pth"), map_location="cpu", weights_only=False)
X_te = np.concatenate([te_d, te_s], axis=1).astype(np.float32)
X_te_sc = (X_te - ckpt["scaler_mean"]) / ckpt["scaler_scale"]

model = AlignedHybridRegressor(input_dim=int(ckpt["input_features"]))
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
with torch.no_grad():
    preds = model(torch.from_numpy(X_te_sc)).numpy()

errs = preds - te_y
abs_errs = np.abs(errs)
r_val, p_val = pearsonr(te_y, preds)

print(f"Overall Test (N={len(te_y)}):")
print(f"  MAE              : {mean_absolute_error(te_y, preds):.4f} years")
print(f"  Median Abs Error : {np.median(abs_errs):.4f} years")
print(f"  95th % Abs Error : {np.percentile(abs_errs, 95):.4f} years")
print(f"  RMSE             : {np.sqrt(mean_squared_error(te_y, preds)):.4f} years")
print(f"  R2               : {r2_score(te_y, preds):.4f}")
print(f"  Pearson r        : {r_val:.4f} (p={p_val:.2e})")
print(f"  Mean Bias        : {np.mean(errs):+.4f} years")

test_df["pred_age"] = preds
test_df["error"] = errs
test_df["abs_error"] = abs_errs

print("\nBy Age Group:")
bins = [(-1.0, 5.0, "0-5 yrs (Infant/Toddler)"), (5.0, 18.0, "5-18 yrs (Child/Adolescent)"), (18.0, 40.0, "18-40 yrs (Young Adult)"), (40.0, 65.0, "40-65 yrs (Middle Age)"), (65.0, 120.0, "65+ yrs (Older Adult)")]
for lo, hi, lbl in bins:
    sub = test_df[(test_df["age_years"] >= lo) & (test_df["age_years"] < hi)]
    if len(sub) > 0:
        mae_g = mean_absolute_error(sub["age_years"], sub["pred_age"])
        rmse_g = np.sqrt(mean_squared_error(sub["age_years"], sub["pred_age"]))
        bias_g = float(sub["error"].mean())
        print(f"  {lbl:28s} | n={len(sub):3d} | MAE={mae_g:5.2f} | RMSE={rmse_g:5.2f} | Bias={bias_g:+5.2f}")

print("\nBy Source Dataset / Cohort (Held-Out Test Split):")
for ds, grp in test_df.groupby("dataset"):
    mae_d = mean_absolute_error(grp["age_years"], grp["pred_age"])
    rmse_d = np.sqrt(mean_squared_error(grp["age_years"], grp["pred_age"]))
    bias_d = float(grp["error"].mean())
    print(f"  {ds:24s} | n={len(grp):3d} | age={grp['age_years'].min():5.2f}-{grp['age_years'].max():5.2f} | MAE={mae_d:5.2f} | RMSE={rmse_d:5.2f} | Bias={bias_d:+5.2f}")

# Check dataset/ folder for any external validation datasets
ext_dir = os.path.join(ROOT, "dataset")
print("\nContents of D:/NeuroAgeAI/dataset/:", os.listdir(ext_dir) if os.path.exists(ext_dir) else "Missing")
if os.path.exists(ext_dir):
    for root, dirs, files in os.walk(ext_dir):
        if files:
            print(" ", root, "->", len(files), "files")
            break
