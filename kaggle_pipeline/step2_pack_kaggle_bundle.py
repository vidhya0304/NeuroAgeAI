"""
Step 2: Pack the 3,896 aligned (128, 128, 128) MRI scans into a compact,
memory-mappable Kaggle upload bundle (~3.1 GB ZIP, ~8.2 GB unpacked on Kaggle).

Every row i in <split>_volumes_u8.npy corresponds 1-to-1 with row i in <split>_aligned.csv.
Original files in processed_dataset_3D/ are NEVER modified.
"""
import os
import json
import time
import shutil
import zipfile
import numpy as np
import pandas as pd

ROOT = r"D:\NeuroAgeAI"
MRI_DIR = os.path.join(ROOT, "processed_dataset_3D")
MANIFEST_DIR = os.path.join(ROOT, "kaggle_pipeline", "manifests")
WORK_DIR = os.path.join(ROOT, "kaggle_pipeline", "bundle_staging")
OUT_DIR = os.path.join(ROOT, "kaggle_pipeline")
ZIP_PATH = os.path.join(OUT_DIR, "neuroageai_kaggle_bundle.zip")

os.makedirs(WORK_DIR, exist_ok=True)

SPLITS = [
    ("train", "train_aligned.csv", "train_volumes_u8.npy"),
    ("validation", "validation_aligned.csv", "val_volumes_u8.npy"),
    ("test", "test_aligned.csv", "test_volumes_u8.npy"),
]

print("=" * 75)
print("NEUROAGEAI STEP 2: PACKING COMPACT ALIGNED KAGGLE BUNDLE")
print("=" * 75)
t_start = time.time()

meta = {
    "encoding": "uint8_minmax_0_255",
    "decode_formula": "vol.astype(np.float32) / 255.0",
    "volume_shape": [128, 128, 128],
    "splits": {},
}

staged_files = []

for split_name, csv_name, npy_name in SPLITS:
    csv_src = os.path.join(MANIFEST_DIR, csv_name)
    csv_dst = os.path.join(WORK_DIR, csv_name)
    shutil.copy2(csv_src, csv_dst)
    staged_files.append((csv_dst, csv_name))

    df = pd.read_csv(csv_src)
    n = len(df)
    out_npy = os.path.join(WORK_DIR, npy_name)

    print(f"\nPacking {split_name} ({n} volumes -> {npy_name})...")
    mm = np.lib.format.open_memmap(
        out_npy, mode="w+", dtype=np.uint8, shape=(n, 128, 128, 128)
    )

    for idx, row in df.iterrows():
        assert int(row["row_idx"]) == idx, f"Row index mismatch at {idx}"
        vol = np.load(os.path.join(MRI_DIR, row["npy_filename"]))
        mm[idx] = np.clip(np.round(vol * 255.0), 0.0, 255.0).astype(np.uint8)
        if (idx + 1) % 500 == 0 or (idx + 1) == n:
            print(f"  packed {idx + 1}/{n}")

    mm.flush()
    del mm

    # Verify spot check on first and last row
    mm_chk = np.load(out_npy, mmap_mode="r")
    assert mm_chk.shape == (n, 128, 128, 128), f"Shape mismatch: {mm_chk.shape}"
    assert int(mm_chk[0].max()) > 0 and int(mm_chk[-1].max()) > 0
    del mm_chk

    staged_files.append((out_npy, npy_name))
    meta["splits"][split_name] = {
        "count": n,
        "manifest": csv_name,
        "volumes": npy_name,
        "age_min": float(df["age_years"].min()),
        "age_max": float(df["age_years"].max()),
        "age_mean": float(df["age_years"].mean()),
    }

meta_path = os.path.join(WORK_DIR, "bundle_metadata.json")
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
staged_files.append((meta_path, "bundle_metadata.json"))

print(f"\nCompressing bundle into {ZIP_PATH} (ZIP_DEFLATED level=1)...")
with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
    for src_path, arc_name in staged_files:
        sz_mb = os.path.getsize(src_path) / (1024 ** 2)
        print(f"  adding {arc_name} ({sz_mb:.1f} MB)...")
        zf.write(src_path, arcname=arc_name)

zip_gb = os.path.getsize(ZIP_PATH) / (1024 ** 3)
print(f"\nCleaning up temporary staging directory {WORK_DIR}...")
shutil.rmtree(WORK_DIR)

elapsed = time.time() - t_start
print("=" * 75)
print(f"BUNDLE READY: {ZIP_PATH}")
print(f"Final ZIP Size: {zip_gb:.2f} GB | Total time: {elapsed / 60:.1f} min")
print("=" * 75)
