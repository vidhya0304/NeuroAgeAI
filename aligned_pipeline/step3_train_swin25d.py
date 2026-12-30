"""
Step 3 (Choice B): Fine-tune Swin25DBrainAge (Stage 4 + Head) on aligned 2.5D Tri-Planar (3x128x128) slices.
Saves best validation MAE checkpoint to: D:/NeuroAgeAI/models/aligned_swin25d_brain_age.pth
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
from models_def import Swin25DBrainAge

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(12)

ROOT = r"D:\NeuroAgeAI"
CACHE_DIR = os.path.join(ROOT, "aligned_pipeline", "cache")
MODEL_PATH = os.path.join(ROOT, "models", "aligned_swin25d_brain_age.pth")
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)


class TriPlanarDataset(Dataset):
    def __init__(self, imgs: np.ndarray, ages: np.ndarray, augment: bool = False):
        self.imgs = imgs
        self.ages = ages
        self.augment = augment

    def __len__(self):
        return len(self.ages)

    def __getitem__(self, idx):
        img = self.imgs[idx].copy()
        if self.augment:
            if random.random() < 0.5:
                img = np.flip(img, axis=2).copy()  # horizontal flip
            if random.random() < 0.5:
                img = img * random.uniform(0.95, 1.05) + random.uniform(-0.05, 0.05)
        return torch.from_numpy(img), torch.tensor(self.ages[idx], dtype=torch.float32)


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
    print("STEP 3: FINE-TUNING PRETRAINED 2.5D SWIN-TINY (STAGE 4 + HEAD)")
    print("=" * 75)

    train_imgs = np.load(os.path.join(CACHE_DIR, "train_tri2d.npy"))
    train_ages = np.load(os.path.join(CACHE_DIR, "train_ages.npy"))
    val_imgs = np.load(os.path.join(CACHE_DIR, "val_tri2d.npy"))
    val_ages = np.load(os.path.join(CACHE_DIR, "val_ages.npy"))

    assert len(train_imgs) == len(train_ages) == 2727
    assert len(val_imgs) == len(val_ages) == 584

    train_loader = DataLoader(TriPlanarDataset(train_imgs, train_ages, augment=True), batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(TriPlanarDataset(val_imgs, val_ages, augment=False), batch_size=32, shuffle=False, num_workers=0)

    model = Swin25DBrainAge(pretrained=True)
    model.set_finetune_stage4_only()

    criterion = nn.SmoothL1Loss(beta=2.0)
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.features[6:].parameters()) + list(model.norm.parameters()), "lr": 1e-4},
            {"params": model.head.parameters(), "lr": 5e-4},
        ],
        weight_decay=1e-2,
    )
    epochs = 8
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_mae = float("inf")
    start_epoch = 1
    patience = 4
    no_improve = 0

    if os.path.exists(MODEL_PATH):
        ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        best_val_mae = float(ckpt.get("best_val_mae", float("inf")))
        saved_epoch = int(ckpt.get("epoch", 0))
        start_epoch = saved_epoch + 1
        for _ in range(saved_epoch):
            scheduler.step()
        print(f"Resuming Swin-Tiny from saved Epoch {saved_epoch}/{epochs} (Best Val MAE: {best_val_mae:.4f}) -> starting Epoch {start_epoch}")

    for epoch in range(start_epoch, epochs + 1):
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
                    "model_name": "Swin25DBrainAge",
                    "model_state_dict": model.state_dict(),
                    "best_val_mae": val_mae,
                    "val_rmse": val_rmse,
                    "val_r2": val_r2,
                    "val_bias": val_bias,
                    "input_shape": [3, 128, 128],
                    "feature_dim": Swin25DBrainAge.FEATURE_DIM,
                    "normalization": "triplanar_zscore_imagenet",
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

    print(f"\nFinished Swin-Tiny 2.5D training. Best Val MAE = {best_val_mae:.4f} yrs | Saved: {MODEL_PATH}")


if __name__ == "__main__":
    main()
