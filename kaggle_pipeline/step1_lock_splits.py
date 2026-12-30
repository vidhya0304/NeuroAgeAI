"""
Step 1: Audit all 3,896 MRI volumes and create strictly locked, aligned split manifests.
Does NOT modify existing CSVs, feature files, models, or .npy MRI volumes.
"""
import os
import json
import numpy as np
import pandas as pd

ROOT = r"D:\NeuroAgeAI"
MRI_DIR = os.path.join(ROOT, "processed_dataset_3D")
SPLIT_DIR = os.path.join(MRI_DIR, "splits")
OUT_DIR = os.path.join(ROOT, "kaggle_pipeline", "manifests")
os.makedirs(OUT_DIR, exist_ok=True)

SPLIT_MAP = [
    ("train", "train_clean.csv", "train_aligned.csv"),
    ("validation", "validation_clean.csv", "validation_aligned.csv"),
    ("test", "test_clean.csv", "test_aligned.csv"),
]

print("=" * 75)
print("NEUROAGEAI STEP 1: LOCKING ALIGNED SPLITS & AUDITING ALL MRI VOLUMES")
print("=" * 75)

split_dfs = {}
excluded_rows = []
global_min = float("inf")
global_max = float("-inf")
shape_errors = []
nan_vol_errors = []
zero_std_errors = []

for split_name, src_csv, dst_csv in SPLIT_MAP:
    src_path = os.path.join(SPLIT_DIR, src_csv)
    df = pd.read_csv(src_path)
    df["subject_id"] = df["subject_id"].astype(str).str.strip()
    df["age_years"] = pd.to_numeric(df["age_years"], errors="coerce")

    valid_mask = df["age_years"].notna() & np.isfinite(df["age_years"])
    bad_df = df[~valid_mask].copy()
    for _, r in bad_df.iterrows():
        excluded_rows.append({
            "split": split_name,
            "subject_id": r["subject_id"],
            "dataset": r.get("dataset", ""),
            "reason": "missing_or_nonfinite_age"
        })

    clean_df = df[valid_mask].reset_index(drop=True).copy()

    # Verify duplicate IDs within split
    dups = clean_df["subject_id"].str.lower().duplicated().sum()
    if dups > 0:
        raise ValueError(f"Duplicate subject IDs found in {split_name}: {dups}")

    # Verify every .npy file exists and is valid
    vol_shapes = []
    vol_mins = []
    vol_maxs = []
    vol_stds = []

    for i, row in clean_df.iterrows():
        sid = row["subject_id"]
        npy_path = os.path.join(MRI_DIR, f"{sid}.npy")
        if not os.path.isfile(npy_path):
            raise FileNotFoundError(f"Missing MRI volume: {npy_path}")

        vol = np.load(npy_path)
        if vol.shape != (128, 128, 128):
            shape_errors.append((split_name, sid, vol.shape))
        if not np.all(np.isfinite(vol)):
            nan_vol_errors.append((split_name, sid))
        vmin = float(np.min(vol))
        vmax = float(np.max(vol))
        vstd = float(np.std(vol))
        if vstd < 1e-6:
            zero_std_errors.append((split_name, sid, vstd))

        global_min = min(global_min, vmin)
        global_max = max(global_max, vmax)
        vol_shapes.append(str(vol.shape))
        vol_mins.append(round(vmin, 6))
        vol_maxs.append(round(vmax, 6))
        vol_stds.append(round(vstd, 6))

    clean_df.insert(0, "row_idx", np.arange(len(clean_df), dtype=np.int64))
    clean_df["split"] = split_name
    clean_df["npy_filename"] = clean_df["subject_id"] + ".npy"

    # Save in both splits/ (for local reference) and kaggle_pipeline/manifests/
    out_local = os.path.join(SPLIT_DIR, dst_csv)
    out_kaggle = os.path.join(OUT_DIR, dst_csv)
    clean_df.to_csv(out_local, index=False)
    clean_df.to_csv(out_kaggle, index=False)
    split_dfs[split_name] = clean_df

    print(
        f"[{split_name:10s}] raw={len(df)} -> aligned={len(clean_df)} "
        f"| age range: {clean_df['age_years'].min():.2f}–{clean_df['age_years'].max():.2f} yrs "
        f"| saved: {dst_csv}"
    )

# Cross-split leakage check
tr_ids = set(split_dfs["train"]["subject_id"].str.lower())
va_ids = set(split_dfs["validation"]["subject_id"].str.lower())
te_ids = set(split_dfs["test"]["subject_id"].str.lower())

assert len(tr_ids & va_ids) == 0, f"Train-Val overlap: {tr_ids & va_ids}"
assert len(tr_ids & te_ids) == 0, f"Train-Test overlap: {tr_ids & te_ids}"
assert len(va_ids & te_ids) == 0, f"Val-Test overlap: {va_ids & te_ids}"

summary = {
    "train_count": len(split_dfs["train"]),
    "validation_count": len(split_dfs["validation"]),
    "test_count": len(split_dfs["test"]),
    "total_aligned": sum(len(d) for d in split_dfs.values()),
    "excluded_rows": excluded_rows,
    "cross_split_overlap": 0,
    "global_intensity_min": global_min,
    "global_intensity_max": global_max,
    "shape_errors": shape_errors,
    "nan_vol_errors": nan_vol_errors,
    "zero_std_errors": zero_std_errors,
}

with open(os.path.join(OUT_DIR, "alignment_audit_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\n--- AUDIT SUMMARY ---")
print(f"Total aligned scans: {summary['total_aligned']} (Train={summary['train_count']}, Val={summary['validation_count']}, Test={summary['test_count']})")
print(f"Excluded rows: {excluded_rows}")
print(f"Cross-split subject overlap: 0")
print(f"Global intensity range across all {summary['total_aligned']} scans: [{global_min:.6f}, {global_max:.6f}]")
print(f"Shape errors: {len(shape_errors)} | NaN/Inf volume errors: {len(nan_vol_errors)} | Zero-std errors: {len(zero_std_errors)}")
