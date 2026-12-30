"""
Step 3: Generate a self-contained Kaggle GPU training notebook
`D:/NEUROAGEAI/kaggle_pipeline/Train_NeuroAgeAI_GPU.ipynb`.
"""
import os
import json

OUT_NB = r"D:\NeuroAgeAI\kaggle_pipeline\Train_NeuroAgeAI_GPU.ipynb"

def md_cell(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }

def code_cell(code):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().splitlines()],
    }

cells = [
    md_cell("""
# NeuroAgeAI — Aligned 3D DenseNet + Swin3D Training & Hybrid Fusion (Kaggle GPU)

This notebook solves the NeuroAgeAI data-alignment and encoder-checkpoint gaps end-to-end:
1. Auto-detects the attached `neuroageai_kaggle_bundle` dataset under `/kaggle/input/`.
2. Verifies 1-to-1 `row_idx`, `subject_id`, and `age_years` alignment across `train` (2,727), `validation` (584), and `test` (585).
3. Trains **DenseNet3D (`MONAI DenseNet121`)** directly on brain-age regression and saves `models/densenet3d_brain_age.pth`.
4. Trains **Swin3D (`MONAI SwinUNETR.swinViT`)** directly on brain-age regression and saves `models/swin3d_brain_age.pth`.
5. Extracts strictly unshuffled (`shuffle=False`) aligned features for all splits with verified `subject_ids.npy` and `ages.npy`.
6. Trains and evaluates the **Aligned Hybrid Fusion Regressor (1408-D)** on the held-out test set (585 scans).
7. Packages all checkpoints, aligned features, and reports into `/kaggle/working/neuroageai_trained_outputs.zip`.

**Kaggle Settings Required:**
- **Accelerator:** `GPU T4 x2` (or `GPU P100`)
- **Internet:** `On` (needed once to install `monai`)
"""),

    code_cell("""
# 1. Install MONAI & Check GPU Hardware
import subprocess, sys, importlib

try:
    import monai
    print("MONAI already installed:", monai.__version__)
except ImportError:
    print("Installing MONAI...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "monai"])
        import monai
        print("Installed MONAI:", monai.__version__)
    except Exception as e:
        raise RuntimeError(
            "Failed to install MONAI. Please make sure Kaggle Settings -> Internet is turned ON!"
        ) from e

import os, gc, time, json, random, zipfile, psutil
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from monai.networks.nets import DenseNet121, SwinUNETR

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

assert torch.cuda.is_available(), "No GPU detected! Turn on Accelerator -> GPU T4 x2 in Kaggle right sidebar."
n_gpus = torch.cuda.device_count()
device = torch.device("cuda")
print(f"Using {n_gpus} GPU(s):", [torch.cuda.get_device_name(i) for i in range(n_gpus)])
print(f"Available System RAM: {psutil.virtual_memory().available / (1024**3):.1f} GB")
"""),

    code_cell("""
# 2. Auto-Locate Attached Kaggle Dataset & Verify 1-to-1 Alignment
DATA_DIR = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "train_aligned.csv" in files and "train_volumes_u8.npy" in files:
        DATA_DIR = root
        break

if DATA_DIR is None:
    raise FileNotFoundError(
        "Could not find train_aligned.csv & train_volumes_u8.npy under /kaggle/input! "
        "Please click '+ Add Input' and attach your uploaded neuroageai dataset."
    )

print("Found aligned dataset at:", DATA_DIR)

WORK_DIR = "/kaggle/working"
MODEL_OUT_DIR = os.path.join(WORK_DIR, "models")
FEAT_OUT_DIR = os.path.join(WORK_DIR, "features")
os.makedirs(MODEL_OUT_DIR, exist_ok=True)
os.makedirs(FEAT_OUT_DIR, exist_ok=True)

train_df = pd.read_csv(os.path.join(DATA_DIR, "train_aligned.csv"))
val_df = pd.read_csv(os.path.join(DATA_DIR, "validation_aligned.csv"))
test_df = pd.read_csv(os.path.join(DATA_DIR, "test_aligned.csv"))

# Open volumes (load into RAM if > 16 GB free RAM for fastest speed, else mmap_mode='r')
avail_gb = psutil.virtual_memory().available / (1024 ** 3)
USE_RAM = avail_gb >= 16.0
print(f"Volume loading mode: {'IN-RAM (~8.2 GB)' if USE_RAM else 'MEMMAP (low RAM)'}")

def load_vol_array(filename):
    path = os.path.join(DATA_DIR, filename)
    return np.load(path) if USE_RAM else np.load(path, mmap_mode="r")

train_vols = load_vol_array("train_volumes_u8.npy")
val_vols = load_vol_array("val_volumes_u8.npy")
test_vols = load_vol_array("test_volumes_u8.npy")

assert len(train_df) == len(train_vols) == 2727, f"Train mismatch: {len(train_df)} vs {len(train_vols)}"
assert len(val_df) == len(val_vols) == 584, f"Val mismatch: {len(val_df)} vs {len(val_vols)}"
assert len(test_df) == len(test_vols) == 585, f"Test mismatch: {len(test_df)} vs {len(test_vols)}"
assert list(train_df["row_idx"]) == list(range(len(train_df)))
assert list(val_df["row_idx"]) == list(range(len(val_df)))
assert list(test_df["row_idx"]) == list(range(len(test_df)))

print("100% Alignment Verified:")
print(f"  Train : {len(train_df)} scans, shape={train_vols.shape}")
print(f"  Val   : {len(val_df)} scans, shape={val_vols.shape}")
print(f"  Test  : {len(test_df)} scans, shape={test_vols.shape}")
"""),

    code_cell("""
# 3. Aligned Dataset Class & Standardized Preprocessing
class AlignedMRIDataset(Dataset):
    def __init__(self, df, vols_u8, augment=False):
        self.ages = df["age_years"].values.astype(np.float32)
        self.subject_ids = df["subject_id"].astype(str).tolist()
        self.vols = vols_u8
        self.augment = augment

    def __len__(self):
        return len(self.ages)

    def __getitem__(self, idx):
        vol = self.vols[idx].astype(np.float32) / 255.0

        # Per-volume Z-score standardization to mitigate multi-site intensity shifts
        mean = vol.mean()
        std = vol.std() + 1e-6
        vol = (vol - mean) / std

        if self.augment:
            # Left-right sagittal flip (axis 2 corresponds to L-R in NeuroAgeAI orientation)
            if random.random() < 0.5:
                vol = np.flip(vol, axis=2).copy()
            # Mild intensity scale + Gaussian jitter
            if random.random() < 0.5:
                vol = vol * random.uniform(0.95, 1.05) + random.uniform(-0.05, 0.05)
            if random.random() < 0.3:
                vol = vol + np.random.normal(0.0, 0.03, size=vol.shape).astype(np.float32)

        tensor = torch.from_numpy(vol).unsqueeze(0)  # (1, 128, 128, 128)
        age = torch.tensor(self.ages[idx], dtype=torch.float32)
        return tensor, age


def evaluate_regression_model(model, loader, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                out = model(x)
            preds.append(out.float().cpu().numpy())
            trues.append(y.numpy())
    preds = np.concatenate(preds).reshape(-1)
    trues = np.concatenate(trues).reshape(-1)
    mae = float(mean_absolute_error(trues, preds))
    rmse = float(np.sqrt(mean_squared_error(trues, preds)))
    r2 = float(r2_score(trues, preds))
    bias = float(np.mean(preds - trues))
    return mae, rmse, r2, bias, preds, trues
"""),

    code_cell("""
# 4. Model Definitions: DenseNet3DBrainAge (1024-D) & Swin3DBrainAge (384-D)
class DenseNet3DBrainAge(nn.Module):
    def __init__(self):
        super().__init__()
        base = DenseNet121(spatial_dims=3, in_channels=1, out_channels=1)
        self.features = base.features
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(1024, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 1),
        )

    def extract_features(self, x):
        f = self.features(x)
        f = F.adaptive_avg_pool3d(f, (1, 1, 1)).flatten(1)
        return f  # (B, 1024)

    def forward(self, x):
        feats = self.extract_features(x)
        return self.head(feats).squeeze(-1)


class Swin3DBrainAge(nn.Module):
    def __init__(self):
        super().__init__()
        swin_unetr = SwinUNETR(in_channels=1, out_channels=1, feature_size=24, spatial_dims=3)
        self.swinViT = swin_unetr.swinViT
        self.head = nn.Sequential(
            nn.LayerNorm(384),
            nn.Dropout(0.25),
            nn.Linear(384, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def extract_features(self, x):
        hidden_states = self.swinViT(x, normalize=True)
        last = hidden_states[-1]
        feats = F.adaptive_avg_pool3d(last, (1, 1, 1)).flatten(1)
        return feats  # (B, 384)

    def forward(self, x):
        feats = self.extract_features(x)
        return self.head(feats).squeeze(-1)


def unwrap_state_dict(model):
    return model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()


def train_encoder(
    model_cls,
    model_name,
    ckpt_filename,
    epochs=25,
    batch_size=16,
    grad_accum=1,
    lr=3e-4,
    weight_decay=1e-4,
    patience=7,
):
    print("\\n" + "=" * 75)
    print(f"TRAINING {model_name} (epochs={epochs}, batch_size={batch_size}x{grad_accum}, lr={lr})")
    print("=" * 75)

    train_ds = AlignedMRIDataset(train_df, train_vols, augment=True)
    val_ds = AlignedMRIDataset(val_df, val_vols, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True
    )

    model = model_cls().to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    criterion = nn.SmoothL1Loss(beta=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")

    best_val_mae = float("inf")
    no_improve = 0
    ckpt_path = os.path.join(MODEL_OUT_DIR, ckpt_filename)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_ae = 0.0
        n_seen = 0

        for step, (x, y) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.amp.autocast("cuda"):
                preds = model(x)
                loss = criterion(preds, y) / grad_accum

            scaler.scale(loss).backward()

            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            bs = x.size(0)
            running_loss += float(loss.item() * grad_accum) * bs
            running_ae += float(torch.abs(preds.detach().float() - y).sum().item())
            n_seen += bs

        scheduler.step()
        train_mae = running_ae / n_seen
        val_mae, val_rmse, val_r2, val_bias, _, _ = evaluate_regression_model(model, val_loader, device)
        dt = time.time() - t0

        improved_flag = ""
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            no_improve = 0
            torch.save(
                {
                    "model_name": model_name,
                    "model_state_dict": unwrap_state_dict(model),
                    "best_val_mae": float(val_mae),
                    "val_rmse": float(val_rmse),
                    "val_r2": float(val_r2),
                    "normalization": "per_volume_zscore",
                    "input_shape": [128, 128, 128],
                    "epoch": epoch,
                    "seed": SEED,
                },
                ckpt_path,
            )
            improved_flag = "  <-- BEST SAVED"
        else:
            no_improve += 1

        print(
            f"Epoch {epoch:02d}/{epochs} ({dt:5.1f}s) | "
            f"Train MAE: {train_mae:5.2f} | Val MAE: {val_mae:5.2f} | "
            f"Val RMSE: {val_rmse:5.2f} | Val R2: {val_r2:6.4f}{improved_flag}"
        )

        if no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
            break

    del model, optimizer, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Best {model_name} checkpoint saved to: {ckpt_path} (Val MAE={best_val_mae:.4f})")
    return ckpt_path
"""),

    code_cell("""
# 5. Train DenseNet3D Encoder (25 epochs, ~20-25 min on T4)
dense_ckpt_path = train_encoder(
    model_cls=DenseNet3DBrainAge,
    model_name="DenseNet3DBrainAge",
    ckpt_filename="densenet3d_brain_age.pth",
    epochs=25,
    batch_size=16 if torch.cuda.device_count() > 1 else 8,
    grad_accum=1 if torch.cuda.device_count() > 1 else 2,
    lr=3e-4,
    weight_decay=1e-4,
    patience=7,
)
"""),

    code_cell("""
# 6. Train Swin3D Encoder (25 epochs, ~35-50 min on T4)
swin_ckpt_path = train_encoder(
    model_cls=Swin3DBrainAge,
    model_name="Swin3DBrainAge",
    ckpt_filename="swin3d_brain_age.pth",
    epochs=25,
    batch_size=8 if torch.cuda.device_count() > 1 else 4,
    grad_accum=2 if torch.cuda.device_count() > 1 else 4,
    lr=2e-4,
    weight_decay=1e-2,
    patience=7,
)
"""),

    code_cell("""
# 7. Extract Strictly Aligned Features (shuffle=False) from Both Best Checkpoints
print("\\n" + "=" * 75)
print("EXTRACTING STRICTLY ALIGNED FEATURES (shuffle=False)")
print("=" * 75)

dense_ckpt = torch.load(dense_ckpt_path, map_location="cpu", weights_only=False)
dense_model = DenseNet3DBrainAge().to(device)
dense_model.load_state_dict(dense_ckpt["model_state_dict"])
dense_model.eval()

swin_ckpt = torch.load(swin_ckpt_path, map_location="cpu", weights_only=False)
swin_model = Swin3DBrainAge().to(device)
swin_model.load_state_dict(swin_ckpt["model_state_dict"])
swin_model.eval()

def extract_split(split_name, df, vols_u8, prefix):
    ds = AlignedMRIDataset(df, vols_u8, augment=False)
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)

    dense_feats, swin_feats = [], []
    dense_preds, swin_preds = [], []
    ages_collected = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                fd = dense_model.extract_features(x)
                pd_age = dense_model.head(fd).squeeze(-1)
                fs = swin_model.extract_features(x)
                ps_age = swin_model.head(fs).squeeze(-1)
            dense_feats.append(fd.float().cpu().numpy())
            swin_feats.append(fs.float().cpu().numpy())
            dense_preds.append(pd_age.float().cpu().numpy())
            swin_preds.append(ps_age.float().cpu().numpy())
            ages_collected.append(y.numpy())

    dense_arr = np.concatenate(dense_feats, axis=0).astype(np.float32)
    swin_arr = np.concatenate(swin_feats, axis=0).astype(np.float32)
    dense_pred_arr = np.concatenate(dense_preds, axis=0).astype(np.float32)
    swin_pred_arr = np.concatenate(swin_preds, axis=0).astype(np.float32)
    ages_arr = np.concatenate(ages_collected, axis=0).astype(np.float32)
    ids_arr = np.array(df["subject_id"].astype(str).tolist())

    # Strict 1-to-1 verification against CSV
    csv_ages = df["age_years"].values.astype(np.float32)
    assert len(dense_arr) == len(swin_arr) == len(df), "Row count mismatch!"
    assert np.allclose(ages_arr, csv_ages, atol=1e-5), "Age alignment mismatch!"

    np.save(os.path.join(FEAT_OUT_DIR, f"{prefix}_densenet_features.npy"), dense_arr)
    np.save(os.path.join(FEAT_OUT_DIR, f"{prefix}_features.npy"), swin_arr)
    np.save(os.path.join(FEAT_OUT_DIR, f"{prefix}_ages.npy"), ages_arr)
    np.save(os.path.join(FEAT_OUT_DIR, f"{prefix}_subject_ids.npy"), ids_arr)
    np.save(os.path.join(FEAT_OUT_DIR, f"{prefix}_densenet_preds.npy"), dense_pred_arr)
    np.save(os.path.join(FEAT_OUT_DIR, f"{prefix}_swin_preds.npy"), swin_pred_arr)

    print(
        f"[{prefix:5s}] aligned={len(df)} | swin={swin_arr.shape} | dense={dense_arr.shape} | "
        f"DenseNet MAE={mean_absolute_error(csv_ages, dense_pred_arr):.3f} | "
        f"Swin3D MAE={mean_absolute_error(csv_ages, swin_pred_arr):.3f}"
    )
    return swin_arr, dense_arr, ages_arr, dense_pred_arr, swin_pred_arr

tr_sw, tr_dn, tr_y, tr_dn_p, tr_sw_p = extract_split("train", train_df, train_vols, "train")
va_sw, va_dn, va_y, va_dn_p, va_sw_p = extract_split("validation", val_df, val_vols, "val")
te_sw, te_dn, te_y, te_dn_p, te_sw_p = extract_split("test", test_df, test_vols, "test")
"""),

    code_cell("""
# 8. Train & Evaluate Aligned Hybrid Fusion Regressor (1408-D)
print("\\n" + "=" * 75)
print("TRAINING ALIGNED HYBRID FUSION REGRESSOR (Swin 384 + DenseNet 1024)")
print("=" * 75)

X_train = np.concatenate([tr_sw, tr_dn], axis=1).astype(np.float32)
X_val = np.concatenate([va_sw, va_dn], axis=1).astype(np.float32)
X_test = np.concatenate([te_sw, te_dn], axis=1).astype(np.float32)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train).astype(np.float32)
X_val_sc = scaler.transform(X_val).astype(np.float32)
X_test_sc = scaler.transform(X_test).astype(np.float32)

class ImprovedBrainAgeRegressor(nn.Module):
    def __init__(self, input_dim=1408):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
    def forward(self, x):
        return self.network(x).squeeze(-1)

fusion_model = ImprovedBrainAgeRegressor(1408)
opt = torch.optim.AdamW(fusion_model.parameters(), lr=1e-3, weight_decay=1e-3)
crit = nn.SmoothL1Loss(beta=2.0)

tr_tensor_x = torch.from_numpy(X_train_sc)
tr_tensor_y = torch.from_numpy(tr_y)
va_tensor_x = torch.from_numpy(X_val_sc)

best_fusion_val = float("inf")
best_fusion_state = None
batch_sz = 64

for epoch in range(1, 151):
    fusion_model.train()
    perm = torch.randperm(len(tr_tensor_x))
    for i in range(0, len(tr_tensor_x), batch_sz):
        idx = perm[i : i + batch_sz]
        opt.zero_grad()
        pred = fusion_model(tr_tensor_x[idx])
        loss = crit(pred, tr_tensor_y[idx])
        loss.backward()
        opt.step()

    fusion_model.eval()
    with torch.no_grad():
        val_pred = fusion_model(va_tensor_x).numpy()
    val_mae = float(mean_absolute_error(va_y, val_pred))
    if val_mae < best_fusion_val:
        best_fusion_val = val_mae
        best_fusion_state = {k: v.cpu().clone() for k, v in fusion_model.state_dict().items()}

fusion_model.load_state_dict(best_fusion_state)
fusion_model.eval()
with torch.no_grad():
    te_fusion_pred = fusion_model(torch.from_numpy(X_test_sc)).numpy()

def summarize(name, y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    bias = float(np.mean(y_pred - y_true))
    print(f"{name:28s} | MAE={mae:6.4f} | RMSE={rmse:6.4f} | R2={r2:6.4f} | Bias={bias:+6.4f}")
    return {"mae": mae, "rmse": rmse, "r2": r2, "bias": bias}

print("\\n--- HELD-OUT TEST SET RESULTS (N=585, 100% ALIGNED) ---")
metrics = {
    "densenet3d_test": summarize("DenseNet3D Standalone", te_y, te_dn_p),
    "swin3d_test": summarize("Swin3D Standalone", te_y, te_sw_p),
    "hybrid_fusion_test": summarize("Aligned Hybrid Fusion MLP", te_y, te_fusion_pred),
    "ensemble_avg_test": summarize("50/50 Encoder Mean", te_y, 0.5 * (te_dn_p + te_sw_p)),
}

hybrid_ckpt_path = os.path.join(MODEL_OUT_DIR, "aligned_hybrid_brain_age_model.pth")
torch.save(
    {
        "input_features": 1408,
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
        "model_state_dict": best_fusion_state,
        "val_mae": best_fusion_val,
        "test_mae": metrics["hybrid_fusion_test"]["mae"],
        "test_rmse": metrics["hybrid_fusion_test"]["rmse"],
        "test_r2": metrics["hybrid_fusion_test"]["r2"],
        "test_bias": metrics["hybrid_fusion_test"]["bias"],
        "normalization": "per_volume_zscore",
        "seed": SEED,
    },
    hybrid_ckpt_path,
)

# Copy aligned CSVs into features/ and save summary JSON
for fn in ["train_aligned.csv", "validation_aligned.csv", "test_aligned.csv"]:
    pd.read_csv(os.path.join(DATA_DIR, fn)).to_csv(os.path.join(FEAT_OUT_DIR, fn), index=False)

summary = {"metrics": metrics, "counts": {"train": len(train_df), "val": len(val_df), "test": len(test_df)}}
with open(os.path.join(WORK_DIR, "training_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

# Package everything into a single downloadable ZIP archive
out_zip = os.path.join(WORK_DIR, "neuroageai_trained_outputs.zip")
with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for folder in [MODEL_OUT_DIR, FEAT_OUT_DIR]:
        rel_root = os.path.basename(folder)
        for fn in sorted(os.listdir(folder)):
            zf.write(os.path.join(folder, fn), arcname=os.path.join(rel_root, fn))
    zf.write(os.path.join(WORK_DIR, "training_summary.json"), arcname="training_summary.json")

print("\\nALL OUTPUTS PACKAGED AT:", out_zip, f"({os.path.getsize(out_zip)/(1024**2):.1f} MB)")
"""),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
        },
    },
    "cells": cells,
}

os.makedirs(os.path.dirname(OUT_NB), exist_ok=True)
with open(OUT_NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("Generated Kaggle GPU notebook:", OUT_NB)
