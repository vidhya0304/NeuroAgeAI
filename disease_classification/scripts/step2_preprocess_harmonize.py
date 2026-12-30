"""
Step 2 (Disease Classification):
1. Build canonical MNI healthy T1w template (128^3) from 25 radiata-ai Healthy scans.
2. Run deepbet brain extraction on all whole-head OpenNeuro scans (already_skull_stripped == 0).
3. Canonicalize (RAS), tight-crop, bias-field correct, foreground scale, and affine-align
   all scans into a unified (128, 128, 128) float16 space.
4. Generate processed_manifest.csv and a 5-class visual QA montage.
"""
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess_utils import (
    affine_align_to_template,
    load_canonical_nifti,
    run_deepbet_on_file,
    tight_crop_bias_correct,
)

ROOT = Path(r"D:\NeuroAgeAI\disease_classification")
MANIFEST_DIR = ROOT / "manifests"
BRAIN_DIR = ROOT / "brain_extracted"
PROC_DIR = ROOT / "processed"
BRAIN_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

MODEL_TMPL_PATH = Path(r"D:\NeuroAgeAI\models\disease_mni_template_128.npy")
TMPL_PATH = MANIFEST_DIR / "mni_healthy_template_128.npy"


def build_or_load_template(rows: list[dict]) -> np.ndarray:
    if TMPL_PATH.exists():
        tmpl = np.load(TMPL_PATH).astype(np.float32)
        print(f"Loaded existing MNI healthy template: {TMPL_PATH} shape={tmpl.shape}")
        return tmpl

    ref_rows = [
        r for r in rows
        if r["class_name"] == "Healthy" and r["source_dataset"] in ("radiata_OASIS1", "radiata_IXI", "radiata_DLBS")
    ][:25]
    assert len(ref_rows) >= 10, f"Too few radiata healthy scans to build template: {len(ref_rows)}"
    acc = np.zeros((128, 128, 128), dtype=np.float64)
    used = 0
    for r in ref_rows:
        try:
            arr, zooms = load_canonical_nifti(r["local_path"])
            vol = tight_crop_bias_correct(arr, zooms, out_size=128)
            if (vol > 0.03).mean() > 0.12:
                acc += vol
                used += 1
        except Exception as e:
            print("Template skip:", r["sample_id"], e)
    tmpl = (acc / max(1, used)).astype(np.float32)
    np.save(TMPL_PATH, tmpl)
    MODEL_TMPL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(MODEL_TMPL_PATH, tmpl)
    print(f"Built MNI healthy template from {used} scans -> {TMPL_PATH}")
    return tmpl


def extract_whole_head_scans(rows: list[dict]):
    todo_in, todo_out = [], []
    for r in rows:
        if int(r["already_skull_stripped"]) == 1:
            continue
        out_p = BRAIN_DIR / f"{r['sample_id']}_brain.nii.gz"
        if out_p.exists() and out_p.stat().st_size > 20000:
            continue
        todo_in.append(r["local_path"])
        todo_out.append(str(out_p))

    print(f"Whole-head scans needing deepbet extraction: {len(todo_in)}")
    if not todo_in:
        return

    from deepbet import run_bet
    t0 = time.time()
    chunk = 20
    for i in range(0, len(todo_in), chunk):
        bi = todo_in[i : i + chunk]
        bo = todo_out[i : i + chunk]
        try:
            run_bet(bi, bo, threshold=0.5, n_dilate=0, no_gpu=True)
        except Exception as e:
            print(f"  Batch {i} fallback per-file ({e})")
            for p_in, p_out in zip(bi, bo):
                try:
                    run_deepbet_on_file(p_in, p_out)
                except Exception as e2:
                    print("   deepbet failed:", p_in, e2)
        done = min(i + chunk, len(todo_in))
        print(f"  deepbet progress: {done}/{len(todo_in)} ({time.time()-t0:.1f}s)")


def process_one(row: dict, tmpl: np.ndarray) -> tuple[str, bool, str, dict]:
    sid = row["sample_id"]
    out_npy = PROC_DIR / f"{sid}.npy"
    already_ss = int(row["already_skull_stripped"]) == 1
    in_path = Path(row["local_path"]) if already_ss else (BRAIN_DIR / f"{sid}_brain.nii.gz")

    if not in_path.exists():
        return sid, False, f"missing_input:{in_path}", {}

    if out_npy.exists() and out_npy.stat().st_size > 100000:
        return sid, True, "cached", {**row, "processed_path": str(out_npy)}

    try:
        arr, zooms = load_canonical_nifti(in_path)
        vol = tight_crop_bias_correct(arr, zooms, out_size=128)
        fg_frac = float((vol > 0.04).mean())
        if fg_frac < 0.08 or fg_frac > 0.45:
            return sid, False, f"bad_fg_frac:{fg_frac:.3f}", {}
        steps = 25 if already_ss else 70
        aligned = affine_align_to_template(vol, tmpl, steps=steps)
        fg_after = float((aligned > 0.04).mean())
        if fg_after < 0.08:
            return sid, False, f"bad_aligned_fg:{fg_after:.3f}", {}
        np.save(out_npy, aligned.astype(np.float16))
        return sid, True, "ok", {**row, "processed_path": str(out_npy)}
    except Exception as e:
        return sid, False, str(e), {}


def save_qa_montage(proc_rows: list[dict]):
    classes = ["Healthy", "AD", "MCI", "PD", "Tumor"]
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(5, 3, figsize=(9, 14), facecolor="black")
    for r, cls in enumerate(classes):
        sub = [x for x in proc_rows if x["class_name"] == cls]
        picks = rng.choice(len(sub), size=min(3, len(sub)), replace=False) if sub else []
        for c in range(3):
            axes[r, c].axis("off")
            if c < len(picks):
                row = sub[int(picks[c])]
                v = np.load(row["processed_path"]).astype(np.float32)
                sl = np.rot90(v[:, :, 64], k=1)
                axes[r, c].imshow(sl, cmap="gray", vmin=0.0, vmax=1.0)
                axes[r, c].set_title(f"{cls}: {row['source_dataset']}", color="white", fontsize=8)
    plt.tight_layout()
    qa_p = MANIFEST_DIR / "harmonized_qa_grid.png"
    plt.savefig(qa_p, dpi=120, facecolor="black")
    plt.close(fig)
    print(f"Saved 5-class QA montage: {qa_p}")


def main():
    torch.set_num_threads(2)
    raw_csv = MANIFEST_DIR / "raw_manifest.csv"
    with open(raw_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"Loaded raw_manifest.csv: {len(rows)} scans")

    tmpl = build_or_load_template(rows)
    extract_whole_head_scans(rows)

    t0 = time.time()
    kept_rows = []
    fails = []
    # Parallel harmonization across 4 CPU workers
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(process_one, r, tmpl) for r in rows]
        for idx, fut in enumerate(as_completed(futs), 1):
            sid, ok, msg, prow = fut.result()
            if ok:
                kept_rows.append(prow)
            else:
                fails.append((sid, msg))
            if idx % 100 == 0 or idx == len(rows):
                print(f"  Harmonize progress: {idx}/{len(rows)} (ok={len(kept_rows)}, fail={len(fails)}, elapsed={time.time()-t0:.1f}s)")

    kept_rows.sort(key=lambda x: x["sample_id"])
    out_csv = MANIFEST_DIR / "processed_manifest.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(kept_rows[0].keys()))
        writer.writeheader()
        writer.writerows(kept_rows)

    from collections import Counter
    print("\nProcessed class distribution:")
    for cls in ["Healthy", "AD", "MCI", "PD", "Tumor"]:
        sub = [x for x in kept_rows if x["class_name"] == cls]
        print(f"  {cls:8s}: {len(sub):4d} scans | {dict(Counter(x['source_dataset'] for x in sub))}")
    if fails:
        print(f"\nSkipped/failed ({len(fails)}): {fails[:15]}")
    save_qa_montage(kept_rows)


if __name__ == "__main__":
    main()
