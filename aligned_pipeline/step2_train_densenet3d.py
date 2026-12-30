"""
Step 2 (Choice B): Train CompactDenseNet3DBrainAge on aligned 48^3 3D MRI volumes.
Saves best validation MAE checkpoint to: D:/NeuroAgeAI/models/aligned_densenet3d_brain_age.pth
"""
import os
import sys
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, r"D:\NeuroAgeAI\aligned_pipeline")
from models_def import CompactDenseNet3DBrainAge

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(12)

ROOT = r"D:\NeuroAgeAI"
CACHE_DIR = os.path.join(ROOT, "aligned_pipeline", "cache")
MODEL_PATH = os.path.join(ROOT, "models", "aligned_densenet3d_brain_age.pth")
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)


class Vol48Dataset(Dataset):
    def __init__(self, vols: np.ndarray, ages: np.ndarray, augment: bool = False):
        self.vols = vols
        self.ages = ages
        self.augment = augment

    def __len__(self):
        return len(self.ages)

    def __getitem__(self, idx):
        v = self.vols[idx].copy()
        if self.augment:
            # Left-right sagittal flip (axis 2)
            if random.random() < 0.5:
                v = np.flip(v, axis=2).copy()
            # Mild intensity scale/shift
            if random.random() < 0.5:
                v = v * random.uniform(0.95, 1.05) + random.uniform(-0.05, 0.05)
        return torch.from_numpy(v).unsqueeze(0), torch.tensor(self.ages[idx], dtype=torch.float32)


def evaluate(model, loader):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            preds.append(out.numpy())
            trues.append(y.numpy())
    p = np.concatenate(preds)
    t = np.concatenate(trues)
    mae = float(mean_absolute_error(t, p))
    rmse = float(np.sqrt(mean_squared_error(t, p)))
    r2 = float(r2_score(t, p))
    bias = float(np.mean(p - t))
    return mae, rmse, r2, bias


def main():
    print("=" * 75)
    print("STEP 2: TRAINING COMPACT 3D DENSENET (48x48x48)")
    print("=" * 75)

    train_vols = np.load(os.path.join(CACHE_DIR, "train_vol48.npy"))
    train_ages = np.load(os.path.join(CACHE_DIR, "train_ages.npy"))
    val_vols = np.load(os.path.join(CACHE_DIR, "val_vol48.npy"))
    val_ages = np.load(os.path.join(CACHE_DIR, "val_ages.npy"))

    assert len(train_vols) == len(train_ages) == 2727
    assert len(val_vols) == len(val_ages) == 584

    train_loader = DataLoader(Vol48Dataset(train_vols, train_ages, augment=True), batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(Vol48Dataset(val_vols, val_ages, augment=False), batch_size=32, shuffle=False, num_workers=0)

    model = CompactDenseNet3DBrainAge()
    criterion = nn.SmoothL1Loss(beta=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 10
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_mae = float("inf")
    patience = 4
    no_improve = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        ae_sum = 0.0
        n_seen = 0

        for step, (x, y) in enumerate(train_loader, 1):
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            ae_sum += float(torch.abs(pred.detach() - y).sum().item())
            n_seen += x.size(0)

            if step % 50 == 0 or step == len(train_loader):
                print(f"  Epoch {epoch:02d} step {step:03d}/{len(train_loader)} | running train MAE: {ae_sum / n_seen:.2f} | elapsed: {time.time() - t0:.1f}s")

        scheduler.step()
        train_mae = ae_sum / n_seen
        val_mae, val_rmse, val_r2, val_bias = evaluate(model, val_loader)
        dt = time.time() - t0

        tag = ""
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            no_improve = 0
            torch.save(
                {
                    "model_name": "CompactDenseNet3DBrainAge",
                    "model_state_dict": model.state_dict(),
                    "best_val_mae": val_mae,
                    "val_rmse": val_rmse,
                    "val_r2": val_r2,
                    "val_bias": val_bias,
                    "input_shape": [48, 48, 48],
                    "feature_dim": CompactDenseNet3DBrainAge.FEATURE_DIM,
                    "normalization": "per_volume_zscore",
                    "epoch": epoch,
                    "seed": SEED,
                },
                MODEL_PATH,
            )
            tag = " <-- BEST SAVED"
        else:
            no_improve += 1

        print(f"Epoch {epoch:02d}/{epochs} ({dt:.1f}s) | Train MAE: {train_mae:.2f} | Val MAE: {val_mae:.2f} | Val RMSE: {val_rmse:.2f} | Val R2: {val_r2:.4f}{tag}")

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    print(f"\nFinished DenseNet3D training. Best Val MAE = {best_val_mae:.4f} yrs | Saved: {MODEL_PATH}")


if __name__ == "__main__":
    main()
