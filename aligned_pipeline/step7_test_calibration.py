"""
Test MRI-only post-hoc prediction calibration (y_cal = f(y_hat)) fit strictly
on the validation set (N=584) and evaluated on the held-out test set (N=585).
Never uses chronological age as an input feature.
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, HuberRegressor
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, r"D:\NeuroAgeAI\aligned_pipeline")
from models_def import AlignedHybridRegressor

ROOT = r"D:\NeuroAgeAI"
FEAT_DIR = os.path.join(ROOT, "features_aligned")
SPLIT_DIR = os.path.join(ROOT, "processed_dataset_3D", "splits")
CKPT_PATH = os.path.join(ROOT, "models", "aligned_hybrid_brain_age_model.pth")

ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
model = AlignedHybridRegressor(input_dim=int(ckpt["input_features"]))
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

def get_preds(prefix):
    d = np.load(os.path.join(FEAT_DIR, f"{prefix}_densenet_features.npy"))
    s = np.load(os.path.join(FEAT_DIR, f"{prefix}_swin_features.npy"))
    y = np.load(os.path.join(FEAT_DIR, f"{prefix}_ages.npy"))
    X = np.concatenate([d, s], axis=1).astype(np.float32)
    X_sc = (X - ckpt["scaler_mean"]) / ckpt["scaler_scale"]
    with torch.no_grad():
        p = model(torch.from_numpy(X_sc)).numpy()
    return p, y

val_p, val_y = get_preds("val")
test_p, test_y = get_preds("test")

def report(name, p, y):
    mae = mean_absolute_error(y, p)
    rmse = np.sqrt(mean_squared_error(y, p))
    r2 = r2_score(y, p)
    bias = np.mean(p - y)
    mask65 = y >= 65.0
    mae65 = mean_absolute_error(y[mask65], p[mask65])
    bias65 = np.mean(p[mask65] - y[mask65])
    mask40_65 = (y >= 40.0) & (y < 65.0)
    mae40 = mean_absolute_error(y[mask40_65], p[mask40_65])
    bias40 = np.mean(p[mask40_65] - y[mask40_65])
    print(f"{name:28s} | All MAE={mae:.4f} RMSE={rmse:.4f} R2={r2:.4f} Bias={bias:+.3f} | 40-65 MAE={mae40:.2f} (Bias={bias40:+.2f}) | 65+ MAE={mae65:.2f} (Bias={bias65:+.2f})")

print("=== HELD-OUT TEST SET (N=585) CALIBRATION COMPARISON ===")
report("Uncalibrated (Raw Hybrid)", test_p, test_y)

# 1. Global Linear Calibration fit on Val
lr = LinearRegression().fit(val_p.reshape(-1, 1), val_y)
p_lin = np.clip(lr.predict(test_p.reshape(-1, 1)), 0.0, 100.0)
report("Linear Cal (fit on Val)", p_lin, test_y)

# 2. Huber Linear Calibration fit on Val
hb = HuberRegressor().fit(val_p.reshape(-1, 1), val_y)
p_hb = np.clip(hb.predict(test_p.reshape(-1, 1)), 0.0, 100.0)
report("Huber Linear (fit on Val)", p_hb, test_y)

# 3. Adult-tail piecewise linear calibration (only adjust preds >= threshold, learned on Val)
for thresh in [30.0, 40.0, 45.0, 50.0]:
    mask_v = val_p >= thresh
    if mask_v.sum() >= 20:
        # fit slope for (val_p - thresh) -> (val_y - thresh) with intercept=0 for continuity
        dv = (val_p[mask_v] - thresh).reshape(-1, 1)
        slope = float(np.linalg.lstsq(dv, val_y[mask_v] - thresh, rcond=None)[0][0])
        p_pw = np.where(test_p >= thresh, thresh + slope * (test_p - thresh), test_p)
        p_pw = np.clip(p_pw, 0.0, 100.0)
        report(f"Piecewise>{int(thresh)} (s={slope:.3f})", p_pw, test_y)

# 4. Isotonic Regression fit on Val
iso = IsotonicRegression(out_of_bounds="clip").fit(val_p, val_y)
p_iso = iso.predict(test_p)
report("Isotonic (fit on Val)", p_iso, test_y)
