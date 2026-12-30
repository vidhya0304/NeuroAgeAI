"""
Phase 2 Feature Extraction (Read-Only on existing checkpoints & processed .npy scans).
Builds D:/NeuroAgeAI/research_optimization/cache/enriched_features.npz containing:
  - dis_896: Existing Disease3D (128-D) + Disease Swin (768-D) embeddings
  - ba_908:  Harmonized Brain-Age DenseNet (138-D) + Swin (768-D) + pred_dn + pred_sw
  - hippo_768: Mean-pooled bilateral off-center hippocampal/basal-ganglia Swin embeddings (768-D)
  - morph_34: Anatomical MNI152-RAS ROI volumetric/asymmetry/ventricular descriptors (34-D)
  - labels, subject_uids, source_datasets, ages, pre_stripped for each split (train/val/test)
"""
import csv
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\NeuroAgeAI\disease_classification\scripts")
from models_disease import DISEASE_CLASSES, HybridDiseaseMRIModel
from preprocess_utils import IMAGENET_MEAN, IMAGENET_STD, standardize_foreground_robust

ROOT = Path(r"D:\NeuroAgeAI")
DC_MAN = ROOT / "disease_classification" / "manifests"
RES_DIR = ROOT / "research_optimization"
CACHE_DIR = RES_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_NPZ = CACHE_DIR / "enriched_features.npz"
BASE_SCRATCH = Path(r"C:\Users\ruchi\.gemini\antigravity\brain\15f7bf6a-2d78-4a33-8302-2b0c7e09b6c9\scratch\fusion_cache.npz")


def extract_morphometric_features(vol_128: np.ndarray) -> np.ndarray:
    """Compute anatomical MNI152-space structural descriptors (34-D)."""
    vol_z, vol_2d = standardize_foreground_robust(vol_128)
    fg = vol_128 > 0.03
    if not fg.any():
        return np.zeros(34, dtype=np.float32)

    fg_frac = float(fg.mean())
    vals_z = vol_z[fg]
    # Ventricular / central CSF hypointensity box (ventricles expand in AD/MCI/aging)
    vent_box = vol_z[44:84, 42:88, 44:86]
    vent_fg = fg[44:84, 42:88, 44:86]
    vent_csf_frac = float((vent_box[vent_fg] < -0.9).mean()) if vent_fg.any() else 0.0
    vent_deep_csf = float((vent_box[vent_fg] < -1.3).mean()) if vent_fg.any() else 0.0
    vent_mean = float(vent_box[vent_fg].mean()) if vent_fg.any() else 0.0

    # Left & Right temporal / hippocampal ROIs (X: 34..52 and 76..94, Y: 52..78, Z: 36..58)
    l_hip = vol_z[34:52, 52:78, 36:58]
    l_fg = fg[34:52, 52:78, 36:58]
    r_hip = vol_z[76:94, 52:78, 36:58]
    r_fg = fg[76:94, 52:78, 36:58]
    l_mean = float(l_hip[l_fg].mean()) if l_fg.any() else 0.0
    l_std = float(l_hip[l_fg].std()) if l_fg.any() else 0.0
    l_hypo = float((l_hip[l_fg] < -0.7).mean()) if l_fg.any() else 0.0
    r_mean = float(r_hip[r_fg].mean()) if r_fg.any() else 0.0
    r_std = float(r_hip[r_fg].std()) if r_fg.any() else 0.0
    r_hypo = float((r_hip[r_fg] < -0.7).mean()) if r_fg.any() else 0.0
    hip_asym = abs(l_mean - r_mean)
    hip_hypo_mean = 0.5 * (l_hypo + r_hypo)

    # Basal ganglia / midbrain substantia nigra region (PD subtle cues)
    bg = vol_z[46:82, 50:78, 38:56]
    bg_fg = fg[46:82, 50:78, 38:56]
    bg_mean = float(bg[bg_fg].mean()) if bg_fg.any() else 0.0
    bg_std = float(bg[bg_fg].std()) if bg_fg.any() else 0.0
    bg_p10 = float(np.percentile(bg[bg_fg], 10)) if bg_fg.any() else 0.0
    bg_p90 = float(np.percentile(bg[bg_fg], 90)) if bg_fg.any() else 0.0

    # Cortical outer shell vs inner core ratio (general cortical atrophy)
    gx, gy, gz = np.gradient(vol_z)
    grad_mag = np.sqrt(gx * gx + gy * gy + gz * gz)
    grad_mean = float(grad_mag[fg].mean())
    grad_p95 = float(np.percentile(grad_mag[fg], 95))

    # Bilateral hemispheric asymmetry (focal tumors create huge L-R asymmetry!)
    left_half = vol_z[:64, :, :]
    right_half = vol_z[64:, :, :][::-1, :, :]
    both_fg = fg[:64, :, :] & fg[64:, :, :][::-1, :, :]
    if both_fg.any():
        diff_lr = np.abs(left_half - right_half)[both_fg]
        asym_mean = float(diff_lr.mean())
        asym_p95 = float(np.percentile(diff_lr, 95))
        asym_p99 = float(np.percentile(diff_lr, 99))
        asym_max = float(diff_lr.max())
        # Localized peak lesion contrast: max 8x8x8 block z-deviation & L-R diff
        asym_vol = np.abs(left_half - right_half) * both_fg
        block_asym = F.avg_pool3d(
            torch.from_numpy(asym_vol).unsqueeze(0).unsqueeze(0), kernel_size=8, stride=4
        ).max().item()
    else:
        asym_mean = asym_p95 = asym_p99 = asym_max = block_asym = 0.0

    # Superior cortical atrophy box (Z: 74..104)
    sup = vol_z[36:92, 36:92, 74:104]
    sup_fg = fg[36:92, 36:92, 74:104]
    sup_mean = float(sup[sup_fg].mean()) if sup_fg.any() else 0.0
    sup_csf = float((sup[sup_fg] < -0.7).mean()) if sup_fg.any() else 0.0

    # Global foreground distribution shape & extrema
    p5, p15, p25, p50, p75, p85, p95 = np.percentile(vals_z, [5, 15, 25, 50, 75, 85, 95])
    vals_raw = vol_128[fg]
    raw_p99_p50 = float(np.percentile(vals_raw, 99) / max(np.percentile(vals_raw, 50), 1e-4))
    skew_proxy = float((p95 + p5 - 2 * p50) / max(p95 - p5, 1e-4))
    iqr = float(p75 - p25)

    feats = np.array([
        fg_frac, vent_csf_frac, vent_deep_csf, vent_mean,
        l_mean, l_std, l_hypo, r_mean, r_std, r_hypo, hip_asym, hip_hypo_mean,
        bg_mean, bg_std, bg_p10, bg_p90,
        grad_mean, grad_p95,
        asym_mean, asym_p95, asym_p99, asym_max, float(block_asym),
        sup_mean, sup_csf,
        float(p5), float(p15), float(p25), float(p50), float(p75), float(p85), float(p95),
        raw_p99_p50, skew_proxy,
    ], dtype=np.float32)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def make_offcenter_triplanar(vol_2d: np.ndarray, mode: str) -> torch.Tensor:
    """Create off-center tri-planar slices targeting bilateral hippocampi, temporal horns, & midbrain."""
    if mode == "left_hippo":
        ax = np.rot90(vol_2d[:, :, 50], k=1)   # Inferior temporal / basal ganglia Z=50
        co = np.rot90(vol_2d[:, 72, :], k=1)   # Anterior/hippocampal coronal Y=72
        sg = np.rot90(vol_2d[46, :, :], k=1)   # Left hippocampus / insula X=46
    else:  # right_hippo
        ax = np.rot90(vol_2d[:, :, 74], k=1)   # Dorsal parietal/frontal cortex Z=74
        co = np.rot90(vol_2d[:, 52, :], k=1)   # Posterior temporal/precuneus Y=52
        sg = np.rot90(vol_2d[82, :, :], k=1)   # Right hippocampus / insula X=82
    tri = np.stack([ax, co, sg], axis=0).astype(np.float32)
    tri_t = F.interpolate(torch.from_numpy(tri).unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False)[0].numpy()
    return torch.from_numpy(((tri_t - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32))


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    base = np.load(BASE_SCRATCH)

    ckpt = torch.load(ROOT / "models" / "disease_classifier.pth", map_location="cpu", weights_only=False)
    dis_m = HybridDiseaseMRIModel(num_classes=len(DISEASE_CLASSES), use_pretrained_swin=False)
    dis_m.load_state_dict(ckpt["model_state"])
    dis_m.eval()

    out_dict = {}
    for sp, tag in [("train", "tr"), ("val", "va"), ("test", "te")]:
        out_dict[f"dis_{tag}"] = base[f"Xd_{tag}"]
        out_dict[f"ba_{tag}"] = base[f"Xb_{tag}"]
        out_dict[f"y_{tag}"] = base[f"y_{tag}"]

        with open(DC_MAN / f"{sp}.csv", "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        out_dict[f"sub_{tag}"] = np.array([r["subject_uid"] for r in rows])
        out_dict[f"src_{tag}"] = np.array([r["source_dataset"] for r in rows])
        out_dict[f"pre_{tag}"] = np.array([int(r["already_skull_stripped"]) for r in rows], dtype=np.int32)
        ages = []
        for r in rows:
            try:
                ages.append(float(r["age"]))
            except Exception:
                ages.append(np.nan)
        out_dict[f"age_{tag}"] = np.array(ages, dtype=np.float32)

        morph_list, t_left, t_right = [], [], []
        for r in rows:
            vol = np.load(r["processed_path"]).astype(np.float32)
            morph_list.append(extract_morphometric_features(vol))
            _, vol_2d = standardize_foreground_robust(vol)
            t_left.append(make_offcenter_triplanar(vol_2d, "left_hippo"))
            t_right.append(make_offcenter_triplanar(vol_2d, "right_hippo"))

        tl_t = torch.stack(t_left)
        tr_t = torch.stack(t_right)
        hippo_feats = []
        with torch.no_grad():
            for st in range(0, len(rows), 24):
                fl = dis_m.swin(tl_t[st:st + 24]).numpy()
                fr = dis_m.swin(tr_t[st:st + 24]).numpy()
                hippo_feats.append(0.5 * (fl + fr))
        out_dict[f"hippo_{tag}"] = np.concatenate(hippo_feats, axis=0).astype(np.float32)
        out_dict[f"morph_{tag}"] = np.stack(morph_list).astype(np.float32)
        print(f"Extracted {sp}: morph={out_dict[f'morph_{tag}'].shape}, hippo={out_dict[f'hippo_{tag}'].shape} ({time.time()-t0:.1f}s)", flush=True)

    np.savez(OUT_NPZ, **out_dict)
    print(f"Saved {OUT_NPZ} successfully in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
