"""
Step 4 (Disease Classification):
Train HybridDiseaseMRIModel (3D ResNet 64^3 + 2.5D Tri-Planar Swin-Tiny 224^2)
on the strictly subject-disjoint harmonized splits.

Features:
- Smoothed inverse-sqrt class weights + label smoothing (0.05)
- On-the-fly 3D MRI data augmentation on cached (128^3) volumes:
  * Random L-R sagittal flip (p=0.5)
  * Random slice-position/shift jitter (+-3 voxels) & mild 3D gamma/brightness jitter
- Joint cross-entropy loss: L_joint + 0.35 * L_aux3d (keeps 3D Grad-CAM branch sharp!)
- CosineAnnealingLR + early stopping on Validation Macro-F1
- Saves best checkpoint to D:/NeuroAgeAI/models/disease_classifier.pth
"""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models_disease import DISEASE_CLASSES, HybridDiseaseMRIModel
from preprocess_utils import IMAGENET_MEAN, IMAGENET_STD, standardize_foreground_robust

ROOT = Path(r"D:\NeuroAgeAI\disease_classification")
MANIFEST_DIR = ROOT / "manifests"
MODEL_OUT = Path(r"D:\NeuroAgeAI\models\disease_classifier.pth")
TRAIN_LOG = MANIFEST_DIR / "training_history.json"


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


class DiseaseMRIDataset(Dataset):
    def __init__(self, csv_path: Path, augment: bool = False):
        with open(csv_path, "r", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.augment = augment
        self.labels = []
        self.vol64_base = []   # (64, 64, 64) float16 foreground-Z-scored once at init
        self.vol2d_base = []   # (128, 128, 128) float16 [0..1] foreground-normalized once at init
        self.cached_items = [] # populated when augment=False for zero-overhead val/test

        for r in self.rows:
            raw_128 = np.load(r["processed_path"]).astype(np.float32)
            y = int(r["class_idx"])
            self.labels.append(y)
            vol_z, vol_2d = standardize_foreground_robust(raw_128)
            v64 = F.interpolate(
                torch.from_numpy(vol_z).unsqueeze(0).unsqueeze(0),
                size=(64, 64, 64),
                mode="trilinear",
                align_corners=False,
            )[0, 0].numpy()

            if self.augment:
                self.vol64_base.append(v64.astype(np.float16))
                self.vol2d_base.append(vol_2d.astype(np.float16))
            else:
                ax = np.rot90(vol_2d[:, :, 64], k=1)
                co = np.rot90(vol_2d[:, 64, :], k=1)
                sg = np.rot90(vol_2d[64, :, :], k=1)
                tri = np.stack([ax, co, sg], axis=0).astype(np.float32)
                tri_224 = F.interpolate(
                    torch.from_numpy(tri).unsqueeze(0),
                    size=(224, 224),
                    mode="bilinear",
                    align_corners=False,
                )[0].numpy()
                tri_224 = ((tri_224 - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
                self.cached_items.append((
                    torch.from_numpy(v64.astype(np.float32)).unsqueeze(0),
                    torch.from_numpy(tri_224),
                    torch.tensor(y, dtype=torch.long),
                ))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        if not self.augment:
            return self.cached_items[idx]

        v64 = self.vol64_base[idx].astype(np.float32)
        v2d = self.vol2d_base[idx].astype(np.float32)
        y = self.labels[idx]
        rng = np.random

        # Coherent Left-Right flip along RAS X-axis
        do_flip = rng.random() < 0.5
        if do_flip:
            v64 = v64[::-1, :, :].copy()
            v2d = v2d[::-1, :, :].copy()

        # Small 3D spatial jitter on 64^3 tensor (+-2 voxels) + intensity jitter
        dx, dy, dz = rng.randint(-2, 3, size=3)
        if dx != 0 or dy != 0 or dz != 0:
            v64 = np.roll(v64, shift=(int(dx), int(dy), int(dz)), axis=(0, 1, 2))
        fg64 = v64 > -2.0
        if fg64.any():
            gain = float(rng.uniform(0.92, 1.08))
            bias = float(rng.uniform(-0.08, 0.08))
            noise = rng.normal(0.0, 0.04, size=v64.shape).astype(np.float32)
            v64 = np.where(fg64, v64 * gain + bias + noise, -2.5).astype(np.float32)

        # Matching slice-index jitter (+-2 voxels) + mild gamma/gain on 2D slices
        sx = 64 + int(rng.randint(-2, 3))
        sy = 64 + int(rng.randint(-2, 3))
        sz = 64 + int(rng.randint(-2, 3))
        ax = np.rot90(v2d[:, :, sz], k=1)
        co = np.rot90(v2d[:, sy, :], k=1)
        sg = np.rot90(v2d[sx, :, :], k=1)
        tri = np.stack([ax, co, sg], axis=0).astype(np.float32)
        fg2d = tri > 0.03
        if fg2d.any():
            gamma = float(rng.uniform(0.90, 1.12))
            tri = np.where(fg2d, np.clip(tri ** gamma, 0.05, 1.0), 0.0).astype(np.float32)
        tri_224 = F.interpolate(
            torch.from_numpy(tri).unsqueeze(0),
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )[0].numpy()
        tri_224 = ((tri_224 - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)

        return torch.from_numpy(v64).unsqueeze(0), torch.from_numpy(tri_224), torch.tensor(y, dtype=torch.long)


def evaluate_loader(model: nn.Module, loader: DataLoader, criterion: nn.Module):
    model.eval()
    all_y, all_p = [], []
    tot_loss = 0.0
    n = 0
    with torch.no_grad():
        for v64, t224, y in loader:
            out = model(v64, t224)
            loss = criterion(out["logits"], y)
            tot_loss += float(loss.item()) * len(y)
            n += len(y)
            all_y.extend(y.tolist())
            all_p.extend(out["logits"].argmax(dim=1).tolist())
    acc = float(accuracy_score(all_y, all_p))
    mf1 = float(f1_score(all_y, all_p, average="macro", zero_division=0))
    return tot_loss / max(1, n), acc, mf1


def main():
    set_seed(42)
    torch.set_num_threads(8)

    tr_ds = DiseaseMRIDataset(MANIFEST_DIR / "train.csv", augment=True)
    va_ds = DiseaseMRIDataset(MANIFEST_DIR / "val.csv", augment=False)
    print(f"Loaded datasets -> Train: {len(tr_ds)}, Val: {len(va_ds)}")

    # Smoothed inverse-sqrt class weights
    cnt = Counter(tr_ds.labels)
    total = len(tr_ds)
    raw_w = [np.sqrt(total / (len(DISEASE_CLASSES) * max(1, cnt[c]))) for c in range(len(DISEASE_CLASSES))]
    mean_w = float(np.mean(raw_w))
    cls_weights = torch.tensor([w / mean_w for w in raw_w], dtype=torch.float32)
    print("Class counts (train):", {DISEASE_CLASSES[c]: cnt[c] for c in range(len(DISEASE_CLASSES))})
    print("Class weights        :", [round(float(x), 3) for x in cls_weights])

    tr_loader = DataLoader(tr_ds, batch_size=24, shuffle=True, num_workers=0, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=24, shuffle=False, num_workers=0)

    model = HybridDiseaseMRIModel(num_classes=len(DISEASE_CLASSES), use_pretrained_swin=True)
    start_epoch = 1
    best_f1 = -1.0
    best_epoch = -1
    if MODEL_OUT.exists():
        try:
            prev = torch.load(MODEL_OUT, map_location="cpu", weights_only=False)
            model.load_state_dict(prev["model_state"])
            start_epoch = int(prev.get("epoch", 0)) + 1
            best_epoch = int(prev.get("epoch", -1))
            best_f1 = float(prev.get("val_macro_f1", 0.0)) + 0.05 * float(prev.get("val_acc", 0.0))
            print(f"Resumed warm-start from {MODEL_OUT} (epoch={best_epoch}, Val Macro-F1={prev.get('val_macro_f1'):.4f}, Val Acc={prev.get('val_acc'):.4f})")
        except Exception as e:
            print("Warm-start skipped:", e)

    # Freeze early Swin patch-embed & stages 0-2 so high-level stage 3 + full 3D 64^3 ResNet train fast on CPU without overfitting
    for i in range(6):
        for p in model.swin.features[i].parameters():
            p.requires_grad = False

    swin_params = [p for p in model.swin.parameters() if p.requires_grad]
    other_params = (
        list(model.branch3d.parameters())
        + list(model.fusion_head.parameters())
        + list(model.aux_3d_head.parameters())
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": 4e-4, "weight_decay": 1e-4},
            {"params": swin_params, "lr": 1e-4, "weight_decay": 1e-4},
        ]
    )
    epochs = 18
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    for _ in range(1, start_epoch):
        scheduler.step()
    criterion = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=0.05)

    patience = 5
    no_imp = 0
    history = []

    print("=" * 75)
    print("TRAINING HYBRID 3D + 2.5D SWIN MULTI-DISEASE MRI CLASSIFIER")
    print("=" * 75)

    for ep in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        n_tr = 0
        tr_y, tr_p = [], []
        for b_idx, (v64, t224, y) in enumerate(tr_loader):
            optimizer.zero_grad()
            out = model(v64, t224)
            loss_main = criterion(out["logits"], y)
            loss_3d = criterion(out["logits_3d"], y)
            loss = loss_main + 0.35 * loss_3d
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            tr_loss += float(loss_main.item()) * len(y)
            n_tr += len(y)
            tr_y.extend(y.tolist())
            tr_p.extend(out["logits"].argmax(dim=1).tolist())

        scheduler.step()
        tr_acc = float(accuracy_score(tr_y, tr_p))
        tr_f1 = float(f1_score(tr_y, tr_p, average="macro", zero_division=0))
        va_loss, va_acc, va_f1 = evaluate_loader(model, va_loader, criterion)
        dt = time.time() - t0

        rec = {
            "epoch": ep,
            "train_loss": round(tr_loss / max(1, n_tr), 4),
            "train_acc": round(tr_acc, 4),
            "train_macro_f1": round(tr_f1, 4),
            "val_loss": round(va_loss, 4),
            "val_acc": round(va_acc, 4),
            "val_macro_f1": round(va_f1, 4),
            "sec": round(dt, 1),
        }
        history.append(rec)
        print(
            f"Epoch {ep:02d}/{epochs} ({dt:5.1f}s) | "
            f"TrLoss={rec['train_loss']:.4f} TrAcc={tr_acc:.3f} TrF1={tr_f1:.3f} | "
            f"VaLoss={rec['val_loss']:.4f} VaAcc={va_acc:.3f} VaF1={va_f1:.3f}"
        )

        # Save best model on Validation Macro-F1 (tie-break: val_acc)
        score = va_f1 + 0.05 * va_acc
        if score > best_f1:
            best_f1 = score
            best_epoch = ep
            no_imp = 0
            MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": DISEASE_CLASSES,
                    "epoch": ep,
                    "val_acc": va_acc,
                    "val_macro_f1": va_f1,
                    "val_loss": va_loss,
                    "class_counts_train": {DISEASE_CLASSES[c]: cnt[c] for c in range(len(DISEASE_CLASSES))},
                },
                MODEL_OUT,
            )
            print(f"  -> Saved new best checkpoint (Val Macro-F1={va_f1:.4f}, Val Acc={va_acc:.4f}) -> {MODEL_OUT}")
        else:
            no_imp += 1
            if no_imp >= patience and ep >= 10:
                print(f"Early stopping at epoch {ep} (no improvement for {patience} epochs).")
                break

    with open(TRAIN_LOG, "w", encoding="utf-8") as f:
        json.dump({"best_epoch": best_epoch, "history": history}, f, indent=2)
    print(f"\nTraining complete! Best epoch={best_epoch}, log={TRAIN_LOG}")


if __name__ == "__main__":
    main()
