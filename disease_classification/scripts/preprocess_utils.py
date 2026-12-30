"""
Shared deterministic 3D T1w MRI preprocessing & harmonization for NeuroAgeAI Disease Classification.
Used identically during dataset caching, offline evaluation, and live Streamlit inference.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def load_canonical_nifti(path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load NIfTI in canonical RAS orientation and return (volume_float32, voxel_zooms_3)."""
    img = nib.as_closest_canonical(nib.load(str(path)))
    arr = img.get_fdata(dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[..., 0]
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.maximum(arr, 0.0)
    zooms = np.asarray(img.header.get_zooms()[:3], dtype=np.float32)
    zooms = np.where(zooms > 0.05, zooms, 1.0).astype(np.float32)
    return arr, zooms


def is_likely_whole_head(arr: np.ndarray, zooms: Optional[np.ndarray] = None) -> bool:
    """
    Detect whole-head (non-skull-stripped) MRI scans reliably across both edge-touching
    and zero-padded/defaced clinical NIfTI scans:
      1) Uncropped outer-border / inferior neck energy, OR
      2) Tight-foreground bounding-box inferior fill + physical brain extent
         (isolated brain MRI fits within ~158x199x165 mm; whole head with skull/neck exceeds it).
    """
    if arr.size == 0 or float(arr.max()) <= 0.0:
        return False
    nz_pos = arr[arr > 0]
    p99 = float(np.percentile(nz_pos, 99.0)) if nz_pos.size > 0 else float(arr.max())
    thr = max(float(arr.max()) * 0.03, p99 * 0.05)
    nz = arr > thr
    if not np.any(nz):
        return False

    nz_frac = float(nz.mean())
    inf_frac = float(nz[:, :, : max(2, arr.shape[2] // 20)].mean())
    shell = (
        float(nz[0, :, :].mean())
        + float(nz[-1, :, :].mean())
        + float(nz[:, 0, :].mean())
        + float(nz[:, -1, :].mean())
    ) / 4.0
    if (inf_frac > 0.05) or (shell > 0.03) or (nz_frac > 0.42):
        return True

    coords = np.argwhere(nz)
    mn = coords.min(axis=0)
    mx = coords.max(axis=0) + 1
    sub = nz[mn[0] : mx[0], mn[1] : mx[1], mn[2] : mx[2]]
    inf_sub = float(sub[:, :, : max(2, sub.shape[2] // 15)].mean())
    if inf_sub > 0.14:
        return True

    if zooms is not None and len(zooms) >= 3:
        phys = (mx - mn).astype(np.float32) * np.asarray(zooms[:3], dtype=np.float32)
        if float(phys[2]) > 166.0 or float(phys[1]) > 199.0 or float(phys[0]) > 158.0:
            return True

    return False


def run_deepbet_on_file(in_path: str | Path, out_path: str | Path) -> Path:
    """Run deepbet CPU brain extraction on a NIfTI file."""
    from deepbet import run_bet

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run_bet([str(in_path)], [str(out_path)], threshold=0.5, n_dilate=0, no_gpu=True)
    return out_path


def run_deepbet_on_array(arr: np.ndarray, affine: Optional[np.ndarray], tmp_dir: Path, tag: str = "upload") -> Tuple[np.ndarray, np.ndarray]:
    """Run deepbet cleanly on an in-memory NIfTI array via temporary canonical NIfTI."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    if affine is None:
        affine = np.eye(4, dtype=np.float32)
    in_p = tmp_dir / f"{tag}_raw.nii.gz"
    out_p = tmp_dir / f"{tag}_brain.nii.gz"
    nib.save(nib.Nifti1Image(arr.astype(np.float32), affine), str(in_p))
    run_deepbet_on_file(in_p, out_p)
    b_arr, b_zooms = load_canonical_nifti(out_p)
    try:
        in_p.unlink(missing_ok=True)
        out_p.unlink(missing_ok=True)
    except Exception:
        pass
    return b_arr, b_zooms


def tight_crop_bias_correct(arr: np.ndarray, zooms: np.ndarray, out_size: int = 128) -> np.ndarray:
    """
    Tight-crop foreground brain bounding box, resample proportionally to physical zooms
    inside an isotropic (out_size^3) cube, run 3D Gaussian bias-field correction, and
    normalize foreground [p0.5, p99.5] -> [0.08, 1.0] with exact 0.0 background.
    """
    arr = np.maximum(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0).astype(np.float32)
    mx_val = float(arr.max())
    if mx_val <= 1e-8:
        return np.zeros((out_size, out_size, out_size), dtype=np.float32)

    nz_pos = arr[arr > 0]
    p99_raw = float(np.percentile(nz_pos, 99.0)) if nz_pos.size > 0 else mx_val
    fg_thr = max(p99_raw * 0.04, mx_val * 0.02)
    mask = arr > fg_thr
    if not np.any(mask):
        mask = arr > (mx_val * 1e-3)
    coords = np.argwhere(mask)
    if len(coords) > 0:
        mn = np.maximum(coords.min(axis=0) - 2, 0)
        mx = np.minimum(coords.max(axis=0) + 3, arr.shape)
        arr = arr[mn[0] : mx[0], mn[1] : mx[1], mn[2] : mx[2]]
        mask = mask[mn[0] : mx[0], mn[1] : mx[1], mn[2] : mx[2]]

    phys_dims = np.asarray(arr.shape, dtype=np.float32) * np.asarray(zooms[:3], dtype=np.float32)
    scale = (out_size * 0.88) / float(phys_dims.max() + 1e-6)
    new_shape = np.clip(np.round(phys_dims * scale).astype(int), 8, out_size)

    t_arr = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    t_msk = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    res_arr = F.interpolate(t_arr, size=tuple(int(x) for x in new_shape), mode="trilinear", align_corners=False)[0, 0].numpy()
    res_msk = F.interpolate(t_msk, size=tuple(int(x) for x in new_shape), mode="trilinear", align_corners=False)[0, 0].numpy() > 0.35

    out = np.zeros((out_size, out_size, out_size), dtype=np.float32)
    omsk = np.zeros((out_size, out_size, out_size), dtype=bool)
    sx = (out_size - res_arr.shape[0]) // 2
    sy = (out_size - res_arr.shape[1]) // 2
    sz = (out_size - res_arr.shape[2]) // 2
    out[sx : sx + res_arr.shape[0], sy : sy + res_arr.shape[1], sz : sz + res_arr.shape[2]] = res_arr
    omsk[sx : sx + res_arr.shape[0], sy : sy + res_arr.shape[1], sz : sz + res_arr.shape[2]] = res_msk

    if omsk.any():
        sigma = out_size * 0.14
        num = gaussian_filter(out * omsk, sigma=sigma)
        den = gaussian_filter(omsk.astype(np.float32), sigma=sigma) + 1e-4
        field = num / den
        mean_f = float(field[omsk].mean()) + 1e-6
        corr = np.where(omsk, out * (mean_f / np.maximum(field, 0.15 * mean_f)), 0.0)
        vals = corr[omsk]
        p1, p99 = np.percentile(vals, [0.5, 99.5])
        scaled = np.clip((corr - p1) / (p99 - p1 + 1e-6), 0.0, 1.0)
        out = np.where(omsk, 0.08 + 0.92 * scaled, 0.0).astype(np.float32)
    return out


def affine_align_to_template(vol: np.ndarray, tmpl: np.ndarray, steps: int = 70) -> np.ndarray:
    """
    Fast 9-DOF affine alignment (rotation + translation + anisotropic scale)
    maximizing zero-mean normalized cross-correlation against an MNI healthy brain template.
    """
    v_t = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0)
    t_t = torch.from_numpy(tmpl).unsqueeze(0).unsqueeze(0)
    v48 = F.interpolate(v_t, size=(48, 48, 48), mode="trilinear", align_corners=False)
    t48 = F.interpolate(t_t, size=(48, 48, 48), mode="trilinear", align_corners=False)

    rot = torch.zeros(3, requires_grad=True)
    trans = torch.zeros(3, requires_grad=True)
    lscale = torch.zeros(3, requires_grad=True)
    opt = torch.optim.Adam([rot, trans, lscale], lr=0.03)

    t48_z = (t48 - t48.mean()) / (t48.std() + 1e-6)
    zero = torch.tensor(0.0)
    one = torch.tensor(1.0)

    def make_theta():
        rx, ry, rz = rot[0], rot[1], rot[2]
        cx, sx = torch.cos(rx), torch.sin(rx)
        cy, sy = torch.cos(ry), torch.sin(ry)
        cz, sz = torch.cos(rz), torch.sin(rz)
        rx_m = torch.stack([torch.stack([one, zero, zero]), torch.stack([zero, cx, -sx]), torch.stack([zero, sx, cx])])
        ry_m = torch.stack([torch.stack([cy, zero, sy]), torch.stack([zero, one, zero]), torch.stack([-sy, zero, cy])])
        rz_m = torch.stack([torch.stack([cz, -sz, zero]), torch.stack([sz, cz, zero]), torch.stack([zero, zero, one])])
        scale_m = torch.diag(torch.exp(torch.clamp(lscale, -0.35, 0.35)))
        mat = rz_m @ ry_m @ rx_m @ scale_m
        t_clamped = torch.clamp(trans, -0.35, 0.35).unsqueeze(1)
        return torch.cat([mat, t_clamped], dim=1).unsqueeze(0)

    for _ in range(steps):
        opt.zero_grad()
        theta = make_theta()
        grid = F.affine_grid(theta, v48.size(), align_corners=False)
        warped = F.grid_sample(v48, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        w_z = (warped - warped.mean()) / (warped.std() + 1e-6)
        loss = -(w_z * t48_z).mean() + 0.02 * (rot.pow(2).sum() + lscale.pow(2).sum())
        loss.backward()
        opt.step()

    with torch.no_grad():
        theta = make_theta()
        grid_hi = F.affine_grid(theta, v_t.size(), align_corners=False)
        aligned = F.grid_sample(v_t, grid_hi, mode="bilinear", padding_mode="zeros", align_corners=False)
    res = aligned[0, 0].numpy()
    # Keep background strictly zero after interpolation
    return np.where(res > 0.03, np.clip(res, 0.0, 1.0), 0.0).astype(np.float32)


def standardize_foreground_robust(vol: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Robust per-volume foreground harmonization:
    - Clips [p2, p97] inside the brain mask so outlier bright vessels (e.g. T1ce) never darken cortex.
    - Returns:
      vol_z : foreground Z-scored volume (background = -2.5) for 3D ResNet
      vol_2d: foreground mapped [-2.5, +2.5] -> [0.05, 1.0] (background = 0.0) for 2.5D Swin
    """
    vol = np.asarray(vol, dtype=np.float32)
    fg = vol > 0.03
    if not fg.any():
        return np.zeros_like(vol, dtype=np.float32), np.zeros_like(vol, dtype=np.float32)
    vals = vol[fg]
    lo, hi = np.percentile(vals, [2.0, 97.0])
    vol_c = np.where(fg, np.clip(vol, lo, hi), 0.0)
    vals_c = vol_c[fg]
    mu, sd = float(vals_c.mean()), float(vals_c.std()) + 1e-6
    vol_z = np.where(fg, (vol_c - mu) / sd, -2.5).astype(np.float32)
    vol_2d = np.where(fg, np.clip((vol_z + 2.5) / 5.0, 0.05, 1.0), 0.0).astype(np.float32)
    return vol_z, vol_2d


def volume_to_model_inputs(vol_128: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert harmonized (128, 128, 128) [0..1] RAS volume into dual-branch inputs:
      1) vol_64: (64, 64, 64) foreground Z-scored 3D tensor
      2) tri_224: (3, 224, 224) tri-planar ImageNet-normalized slices for 2.5D Swin-Tiny
    """
    vol_z, vol_2d = standardize_foreground_robust(vol_128)

    t = torch.from_numpy(vol_z).unsqueeze(0).unsqueeze(0)
    vol_64 = F.interpolate(t, size=(64, 64, 64), mode="trilinear", align_corners=False)[0, 0].numpy().astype(np.float32)

    ax = np.rot90(vol_2d[:, :, 64], k=1)
    co = np.rot90(vol_2d[:, 64, :], k=1)
    sg = np.rot90(vol_2d[64, :, :], k=1)
    tri = np.stack([ax, co, sg], axis=0).astype(np.float32)
    tri_t = F.interpolate(torch.from_numpy(tri).unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False)[0].numpy()
    tri_224 = ((tri_t - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
    return vol_64, tri_224
