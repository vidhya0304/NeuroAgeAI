"""
Self-contained automatic inference & 3D Grad-CAM pipeline for NeuroAgeAI Multi-Disease
MRI Screening (Healthy, AD, MCI, PD, Brain Tumor).

Accepts a raw .nii / .nii.gz file path or uploaded file bytes and runs ALL required
preprocessing automatically (RAS canonicalization, automatic deepbet skull-stripping
for whole-head scans, physical voxel-spacing resampling, tight brain cropping, bias-field
correction, MNI affine alignment, and [p2, p97] foreground standardization).
"""
from __future__ import annotations

import csv
import io
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from models_disease import DISEASE_CLASSES, HybridDiseaseMRIModel, compute_disease_gradcam_3d
from preprocess_utils import (
    affine_align_to_template,
    is_likely_whole_head,
    load_canonical_nifti,
    run_deepbet_on_file,
    tight_crop_bias_correct,
    volume_to_model_inputs,
)

DEFAULT_MODEL_PATH = Path(r"D:\NeuroAgeAI\models\disease_classifier.pth")
DEFAULT_TMPL_PATH = Path(r"D:\NeuroAgeAI\models\disease_mni_template_128.npy")

try:
    from mv96_adapter import MV96_MODEL_NAME, load_mv96_assets, predict_mv96_from_aligned128
    _MV96_IMPORT_OK = True
    _MV96_IMPORT_ERR = None
except Exception as _mv_imp_exc:
    MV96_MODEL_NAME = "5_MV96_FT896_MorphV2_SVC"
    load_mv96_assets = None
    predict_mv96_from_aligned128 = None
    _MV96_IMPORT_OK = False
    _MV96_IMPORT_ERR = str(_mv_imp_exc)


def load_disease_assets(
    model_path: Path = DEFAULT_MODEL_PATH,
    tmpl_path: Path = DEFAULT_TMPL_PATH,
):
    if not model_path.exists():
        raise FileNotFoundError(f"Disease model checkpoint not found: {model_path}")
    if not tmpl_path.exists():
        raise FileNotFoundError(f"Disease MNI template not found: {tmpl_path}")

    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    classes = list(ckpt.get("classes", DISEASE_CLASSES))
    if classes != list(DISEASE_CLASSES):
        raise ValueError(f"Disease class order mismatch: expected {DISEASE_CLASSES}, got {classes}")
    model = HybridDiseaseMRIModel(num_classes=len(classes), use_pretrained_swin=False)
    model.load_state_dict(ckpt["model_state"])
    if ckpt.get("calibrated_head_state") is not None:
        model.enable_calibrated_head(ckpt["calibrated_head_state"])
    model.eval()

    tmpl_128 = np.load(tmpl_path).astype(np.float32)

    mv96_assets = None
    mv96_error = _MV96_IMPORT_ERR
    if _MV96_IMPORT_OK and load_mv96_assets is not None:
        try:
            mv96_assets = load_mv96_assets(base_model=model)
            mv96_error = None
        except Exception as exc:
            mv96_assets = None
            mv96_error = str(exc)

    ckpt["_mv96_assets"] = mv96_assets
    ckpt["_mv96_error"] = mv96_error
    return model, classes, tmpl_128, ckpt


def preprocess_nifti_for_disease(
    nii_path: str | Path,
    tmpl_128: np.ndarray,
    tmp_dir: Optional[Path] = None,
    align_steps: int = 70,
) -> Dict[str, Any]:
    """
    Fully automatic preprocessing from a raw .nii / .nii.gz scan into
    canonical harmonized (128, 128, 128) MNI space + model dual-branch inputs.
    """
    nii_path = Path(nii_path)
    arr_raw, zooms_raw = load_canonical_nifti(nii_path)
    if arr_raw.ndim != 3 or any(d < 16 for d in arr_raw.shape):
        raise ValueError(f"Disease screening requires a valid 3D brain MRI. Got shape {arr_raw.shape}.")

    whole_head = is_likely_whole_head(arr_raw, zooms_raw)
    cleanup_dir = None
    if whole_head:
        work_dir = tmp_dir or Path(tempfile.mkdtemp(prefix="neuroage_bet_"))
        if tmp_dir is None:
            cleanup_dir = work_dir
        brain_path = work_dir / "extracted_brain.nii.gz"
        try:
            run_deepbet_on_file(nii_path, brain_path)
            arr_brain, zooms_brain = load_canonical_nifti(brain_path)
            # Safety check in case extraction failed/returned empty
            if float(arr_brain.max()) <= 1e-6 or float((arr_brain > arr_brain.max() * 1e-3).mean()) < 0.03:
                arr_brain, zooms_brain = arr_raw, zooms_raw
                bet_note = "Whole-head detected; deepbet fallback to foreground crop"
            else:
                bet_note = "Whole-head MRI detected -> automatic deepbet brain extraction applied"
        finally:
            if cleanup_dir is not None:
                import shutil
                shutil.rmtree(cleanup_dir, ignore_errors=True)
    else:
        arr_brain, zooms_brain = arr_raw, zooms_raw
        bet_note = "Pre-skull-stripped brain MRI detected -> deepbet skipped automatically"

    vol_crop = tight_crop_bias_correct(arr_brain, zooms_brain, out_size=128)
    steps = align_steps if whole_head else 25
    aligned_128 = affine_align_to_template(vol_crop, tmpl_128, steps=steps)
    vol_64, tri_224 = volume_to_model_inputs(aligned_128)

    return {
        "aligned_128": aligned_128,
        "vol_64": vol_64,
        "tri_224": tri_224,
        "whole_head_detected": whole_head,
        "preprocessing_note": bet_note,
        "raw_shape": tuple(int(x) for x in arr_raw.shape),
        "raw_zooms": tuple(round(float(z), 2) for z in zooms_raw[:3]),
    }


def _run_mv96_or_fallback(
    canonical_128: np.ndarray,
    vol_64: np.ndarray,
    tri_224: np.ndarray,
    model: HybridDiseaseMRIModel,
    classes: List[str],
    ckpt: Dict[str, Any],
    compute_cam: bool = False,
) -> Dict[str, Any]:
    """Run primary 5_MV96_FT896_MorphV2_SVC adapter on pre-KS canonical 128^3 input, or explicit fallback."""
    mv96_assets = ckpt.get("_mv96_assets")
    mv96_err = ckpt.get("_mv96_error")

    if mv96_assets is not None and predict_mv96_from_aligned128 is not None:
        try:
            mv_res = predict_mv96_from_aligned128(canonical_128, mv96_assets)
            cam_128 = None
            if compute_cam:
                t64 = torch.from_numpy(vol_64).unsqueeze(0).unsqueeze(0)
                t224 = torch.from_numpy(tri_224).unsqueeze(0)
                cam_128 = compute_disease_gradcam_3d(model, t64, t224, target_class=mv_res["predicted_idx"])
            mv_res["cam_128"] = cam_128
            mv_res["calibration_info"] = "5-View + 96^3 MV96 + MorphV2 RBF-SVC (C=3.0)"
            return mv_res
        except Exception as exc:
            mv96_err = str(exc)

    # Explicit rollback fallback to original 896-D baseline classifier (never silent)
    t64 = torch.from_numpy(vol_64).unsqueeze(0).unsqueeze(0)
    t224 = torch.from_numpy(tri_224).unsqueeze(0)
    with torch.no_grad():
        out = model(t64, t224)
        probs_np = F.softmax(out["logits"], dim=1)[0].numpy().astype(np.float32)

    pred_idx = int(np.argmax(probs_np))
    pred_class = classes[pred_idx]
    prob_dict = {cls: float(probs_np[i]) for i, cls in enumerate(classes)}
    cam_128 = compute_disease_gradcam_3d(model, t64, t224, target_class=pred_idx) if compute_cam else None
    reason = mv96_err or "MV96 artifact unavailable"
    return {
        "predicted_class": pred_class,
        "predicted_idx": pred_idx,
        "confidence": float(probs_np[pred_idx]),
        "probabilities": prob_dict,
        "score_type": "Baseline Calibrated LogReg Softmax",
        "model_used": f"HybridDiseaseMRIModel (Fallback Baseline: {reason})",
        "is_fallback": True,
        "feature_dim": 896,
        "cam_128": cam_128,
        "calibration_info": ckpt.get("calibration_info", "Joint fusion head"),
    }


def predict_disease_from_prepared(
    prep: Dict[str, Any],
    preloaded_assets=None,
    compute_cam: bool = False,
    model_path: Path = DEFAULT_MODEL_PATH,
    tmpl_path: Path = DEFAULT_TMPL_PATH,
) -> Dict[str, Any]:
    """Run disease classification directly on an already-harmonized prep dict from preprocess_nifti_for_disease."""
    if preloaded_assets is not None:
        model, classes, _tmpl_128, ckpt = preloaded_assets
    else:
        model, classes, _tmpl_128, ckpt = load_disease_assets(model_path, tmpl_path)

    # Use pre-KS canonical 128^3 volume when provided so MV96 receives its exact training distribution
    canonical_128 = prep.get("raw_aligned_128")
    if canonical_128 is None:
        canonical_128 = prep["aligned_128"]

    core = _run_mv96_or_fallback(
        canonical_128=canonical_128,
        vol_64=prep["vol_64"],
        tri_224=prep["tri_224"],
        model=model,
        classes=classes,
        ckpt=ckpt,
        compute_cam=compute_cam,
    )
    core.update({
        "aligned_128": prep["aligned_128"],
        "whole_head_detected": prep["whole_head_detected"],
        "preprocessing_note": prep["preprocessing_note"],
        "raw_shape": prep["raw_shape"],
        "raw_zooms": prep["raw_zooms"],
    })
    return core


def predict_disease_from_nifti_bytes(
    file_bytes: bytes,
    filename: str,
    model_path: Path = DEFAULT_MODEL_PATH,
    tmpl_path: Path = DEFAULT_TMPL_PATH,
    compute_cam: bool = False,
    preloaded_assets=None,
) -> Dict[str, Any]:
    """End-to-end screening inference directly from uploaded .nii / .nii.gz file bytes."""
    lower = filename.lower()
    if not (lower.endswith(".nii") or lower.endswith(".nii.gz")):
        raise ValueError(
            "Disease Screening requires a 3D NIfTI MRI (.nii or .nii.gz) containing voxel spacing and header metadata."
        )

    suffix = ".nii.gz" if lower.endswith(".nii.gz") else ".nii"
    if preloaded_assets is not None:
        model, classes, tmpl_128, ckpt = preloaded_assets
    else:
        model, classes, tmpl_128, ckpt = load_disease_assets(model_path, tmpl_path)

    with tempfile.TemporaryDirectory(prefix="neuroage_dc_") as tdir:
        tdir_p = Path(tdir)
        in_p = tdir_p / f"upload{suffix}"
        in_p.write_bytes(file_bytes)
        prep = preprocess_nifti_for_disease(in_p, tmpl_128, tmp_dir=tdir_p)

    return predict_disease_from_prepared(
        prep,
        preloaded_assets=(model, classes, tmpl_128, ckpt),
        compute_cam=compute_cam,
    )


def _ncc32(arr_a: np.ndarray, arr_b_z: np.ndarray) -> float:
    t = F.interpolate(
        torch.from_numpy(arr_a.astype(np.float32)).unsqueeze(0).unsqueeze(0),
        size=(32, 32, 32),
        mode="trilinear",
        align_corners=False,
    )[0, 0].numpy()
    tz = (t - t.mean()) / (t.std() + 1e-6)
    return float((tz * arr_b_z).mean())


def predict_disease_from_npy_bytes(
    file_bytes: bytes,
    filename: str,
    model_path: Path = DEFAULT_MODEL_PATH,
    tmpl_path: Path = DEFAULT_TMPL_PATH,
    compute_cam: bool = False,
    preloaded_assets=None,
) -> Dict[str, Any]:
    """
    Screen a 3D .npy MRI volume if it is already MNI-RAS harmonized (128x128x128),
    such as files in D:/NeuroAgeAI/disease_classification/processed/.
    Cleanly rejects headerless stretched Brain-Age .npy volumes (e.g. processed_dataset_3D/)
    that lack voxel-spacing and canonical orientation metadata for brain extraction.
    """
    if preloaded_assets is not None:
        model, classes, tmpl_128, ckpt = preloaded_assets
    else:
        model, classes, tmpl_128, ckpt = load_disease_assets(model_path, tmpl_path)

    arr = np.load(io.BytesIO(file_bytes), allow_pickle=False)
    arr = np.squeeze(np.asarray(arr, dtype=np.float32))
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    if arr.ndim != 3 or arr.shape != (128, 128, 128):
        raise ValueError(
            f"`{filename}` has shape {arr.shape}. Disease Screening for `.npy` only supports "
            "MNI-RAS harmonized `(128, 128, 128)` arrays (e.g. in `disease_classification/processed/`). "
            "For arbitrary scans, upload `.nii` or `.nii.gz`, or use the built-in Held-Out Test MRI loader."
        )

    tmpl_32 = F.interpolate(
        torch.from_numpy(tmpl_128).unsqueeze(0).unsqueeze(0),
        size=(32, 32, 32),
        mode="trilinear",
        align_corners=False,
    )[0, 0].numpy()
    tmpl_32_z = (tmpl_32 - tmpl_32.mean()) / (tmpl_32.std() + 1e-6)
    direct_ncc = _ncc32(arr, tmpl_32_z)

    if is_likely_whole_head(arr) or direct_ncc < 0.72:
        raise ValueError(
            f"`{filename}` appears to be a Brain-Age dataset `.npy` volume (`processed_dataset_3D/`, "
            f"MNI alignment NCC={direct_ncc:.2f}), which lacks NIfTI voxel-spacing and orientation headers "
            "required for safe automatic brain extraction. Keep using it in **Upload MRI / Results** for Brain Age, "
            "and for **Disease Screening** please upload a `.nii`/`.nii.gz` file, a harmonized `.npy` from "
            "`D:\\NeuroAgeAI\\disease_classification\\processed\\`, or select one of the built-in Held-Out Test scans below."
        )

    vol_64, tri_224 = volume_to_model_inputs(arr)
    core = _run_mv96_or_fallback(
        canonical_128=np.clip(arr, 0.0, 1.0).astype(np.float32),
        vol_64=vol_64,
        tri_224=tri_224,
        model=model,
        classes=classes,
        ckpt=ckpt,
        compute_cam=compute_cam,
    )
    core.update({
        "aligned_128": np.clip(arr, 0.0, 1.0).astype(np.float32),
        "whole_head_detected": False,
        "preprocessing_note": f"Pre-harmonized MNI-RAS (128^3) .npy verified (template NCC={direct_ncc:.2f})",
        "raw_shape": (128, 128, 128),
        "raw_zooms": ("harmonized",),
    })
    return core


def list_sample_test_niftis(test_csv: Path = Path(r"D:\NeuroAgeAI\disease_classification\manifests\test.csv")) -> List[Dict[str, str]]:
    """Return representative unseen held-out test NIfTI scans (one or two per disease class) from disk."""
    if not test_csv.exists():
        return []
    with open(test_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    picks: List[Dict[str, str]] = []
    seen_labels = set()
    # Prefer clear representative scans per category
    preferred_sources = [
        ("Healthy", "radiata_OASIS1"),
        ("Healthy", "openneuro_ds007522"),
        ("AD", "radiata_OASIS1"),
        ("MCI", "radiata_OASIS1"),
        ("PD", "openneuro_ds004392"),
        ("Tumor", "openneuro_ds004717"),
        ("Tumor", "brats23_gli"),
    ]
    for cls, src in preferred_sources:
        match = next((r for r in rows if r["class_name"] == cls and r["source_dataset"] == src and Path(r["local_path"]).exists()), None)
        if match:
            picks.append(match)
            seen_labels.add((cls, src))
    return picks


def create_disease_gradcam_figure(aligned_128: np.ndarray, cam_128: Optional[np.ndarray], pred_class: str):
    """Render harmonized RAS Axial / Coronal / Sagittal tri-planar figure (optionally with 3D Grad-CAM overlay)."""
    slices = [
        ("Axial (RAS S-I)", np.rot90(aligned_128[:, :, 64], k=1), np.rot90(cam_128[:, :, 64], k=1) if cam_128 is not None else None),
        ("Coronal (RAS P-A)", np.rot90(aligned_128[:, 64, :], k=1), np.rot90(cam_128[:, 64, :], k=1) if cam_128 is not None else None),
        ("Sagittal (RAS L-R)", np.rot90(aligned_128[64, :, :], k=1), np.rot90(cam_128[64, :, :], k=1) if cam_128 is not None else None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), facecolor="#0b1120", dpi=140)
    for ax, (title, sl, hm) in zip(axes, slices):
        ax.imshow(sl, cmap="gray", vmin=0.0, vmax=1.0)
        if hm is not None and float(hm.max()) > 1e-6:
            masked_hm = np.ma.masked_where(hm < 0.25, hm)
            ax.imshow(masked_hm, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
        ax.set_title(title, color="white", fontsize=10, fontweight="bold", pad=6)
        ax.axis("off")
    has_cam = cam_128 is not None and float(np.max(cam_128)) > 1e-6
    sup = (
        f"Harmonized MNI-RAS MRI & 3D Disease Grad-CAM ({pred_class} Research Attribution)"
        if has_cam
        else f"Harmonized MNI-RAS Tri-Planar MRI ({pred_class})"
    )
    fig.suptitle(
        sup,
        color="#e2e8f0",
        fontsize=11,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout()
    return fig
