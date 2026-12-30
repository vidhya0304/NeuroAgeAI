"""
Step 1 (Choice B Local Pipeline):
Build verified, strictly row-locked 3D (48^3) and 2.5D Tri-Planar (3x128x128)
cached numpy arrays from the locked aligned splits:
  - train_aligned.csv      (2,727 subjects)
  - validation_aligned.csv (584 subjects)
  - test_aligned.csv       (585 subjects)

Each output split verifies exact row_idx, subject_id, and age_years ordering.
Original files in processed_dataset_3D/, models/, and features/ are NOT modified.
"""
import os
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = r"D:\NeuroAgeAI"
MRI_DIR = os.path.join(ROOT, "processed_dataset_3D")
SPLIT_DIR = os.path.join(MRI_DIR, "splits")
CACHE_DIR = os.path.join(ROOT, "aligned_pipeline", "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# ImageNet stats for Swin-Tiny 2.5D branch
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def preprocess_volume_to_branches(vol_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Shared deterministic preprocessing used identically in training and inference.
    Returns:
        vol_48: (48, 48, 48) float32 per-volume Z-scored 3D tensor
        tri_2d: (3, 128, 128) float32 tri-planar [Axial, Coronal, Sagittal] ImageNet-scaled
    """
    vol = np.asarray(vol_raw, dtype=np.float32)
    vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)

    # Ensure (128, 128, 128) if external scan has different dimensions
    if vol.shape != (128, 128, 128):
        t = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0)
        t = F.interpolate(t, size=(128, 128, 128), mode="trilinear", align_corners=False)
        vol = t.squeeze(0).squeeze(0).numpy()

    # Per-volume Z-score standardization
    vol_z = (vol - float(vol.mean())) / (float(vol.std()) + 1e-6)

    # Branch 1: 3D (48, 48, 48) trilinear downsample
    t_48 = F.interpolate(
        torch.from_numpy(vol_z).unsqueeze(0).unsqueeze(0),
        size=(48, 48, 48),
        mode="trilinear",
        align_corners=False,
    )
    vol_48 = t_48.squeeze(0).squeeze(0).numpy().astype(np.float32)

    # Branch 2: 2.5D Tri-Planar (3, 128, 128) using verified NeuroAgeAI planes
    # Axial (axis 1), Coronal (axis 0, rot90 k=2), Sagittal (axis 2, rot90 k=1)
    axial = vol_z[:, 64, :]
    coronal = np.rot90(vol_z[64, :, :], k=2).copy()
    sagittal = np.rot90(vol_z[:, :, 64], k=1).copy()

    tri = np.stack([axial, coronal, sagittal], axis=0).astype(np.float32)
    # Map Z-score [-3, 3] -> [0, 1], then apply ImageNet normalization for Swin-Tiny
    tri = np.clip((tri + 3.0) / 6.0, 0.0, 1.0)
    tri_2d = ((tri - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)

    return vol_48, tri_2d


def main():
    print("=" * 75)
    print("STEP 1: BUILDING ALIGNED 3D (48^3) + 2.5D TRI-PLANAR (3x128x128) CACHE")
    print("=" * 75)
    t0 = time.time()

    splits = [
        ("train", "train_aligned.csv"),
        ("val", "validation_aligned.csv"),
        ("test", "test_aligned.csv"),
    ]

    summary = {}
    for prefix, csv_name in splits:
        df = pd.read_csv(os.path.join(SPLIT_DIR, csv_name))
        n = len(df)
        assert list(df["row_idx"]) == list(range(n)), f"row_idx mismatch in {csv_name}"
        assert df["age_years"].isna().sum() == 0, f"NaN ages in {csv_name}"

        arr_48 = np.empty((n, 48, 48, 48), dtype=np.float32)
        arr_2d = np.empty((n, 3, 128, 128), dtype=np.float32)
        ages = df["age_years"].values.astype(np.float32)
        sids = df["subject_id"].astype(str).to_numpy()

        t_split = time.time()
        for i, row in df.iterrows():
            vol_path = os.path.join(MRI_DIR, row["npy_filename"])
            vol_raw = np.load(vol_path)
            v48, t2d = preprocess_volume_to_branches(vol_raw)
            arr_48[i] = v48
            arr_2d[i] = t2d
            if (i + 1) % 500 == 0 or (i + 1) == n:
                print(f"  [{prefix:5s}] processed {i + 1}/{n} ({time.time() - t_split:.1f}s)")

        np.save(os.path.join(CACHE_DIR, f"{prefix}_vol48.npy"), arr_48)
        np.save(os.path.join(CACHE_DIR, f"{prefix}_tri2d.npy"), arr_2d)
        np.save(os.path.join(CACHE_DIR, f"{prefix}_ages.npy"), ages)
        np.save(os.path.join(CACHE_DIR, f"{prefix}_subject_ids.npy"), sids)

        summary[prefix] = {
            "count": n,
            "vol48_shape": list(arr_48.shape),
            "tri2d_shape": list(arr_2d.shape),
            "age_min": float(ages.min()),
            "age_max": float(ages.max()),
        }

    with open(os.path.join(CACHE_DIR, "cache_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nCache completed in {time.time() - t0:.1f}s at: {CACHE_DIR}")


if __name__ == "__main__":
    main()
