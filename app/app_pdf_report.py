# ============================================================
# NeuroAgeAI - Final Dashboard Application
# ============================================================

import os
import sys
import csv
import gc
import io
import importlib.util
import tempfile
import uuid
from datetime import datetime

import numpy as np
import streamlit as st

st.set_page_config(
    page_title="NeuroAgeAI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

from ui_theme import PALETTE, inject_neuroage_theme

inject_neuroage_theme()

from PIL import Image

from ui_components import (
    render_sidebar_brand,
    render_sidebar_session_status,
    render_page_header,
    render_home_hero_split,
    render_home_telemetry_and_charts,
    render_upload_workstation_header,
    render_disease_workstation_header,
    render_empty_specimen_state,
    render_specimen_telemetry_bar,
    render_results_hero_kpis,
    render_branch_and_reliability_panel,
    render_age_comparison_chart,
    render_composite_assessment_card,
    render_disease_probability_matrix,
    render_report_dossier_preview,
    create_dark_gradcam_figure,
)

ALIGNED_PIPELINE_DIR = os.path.join(r"D:\NeuroAgeAI", "aligned_pipeline")
if ALIGNED_PIPELINE_DIR not in sys.path:
    sys.path.insert(0, ALIGNED_PIPELINE_DIR)

DISEASE_SCRIPTS_DIR = os.path.join(r"D:\NeuroAgeAI", "disease_classification", "scripts")
if os.path.isdir(DISEASE_SCRIPTS_DIR) and DISEASE_SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, DISEASE_SCRIPTS_DIR)

HARMONIZED_BA_SCRIPTS_DIR = os.path.join(r"D:\NeuroAgeAI", "harmonized_brain_age", "scripts")
if os.path.isdir(HARMONIZED_BA_SCRIPTS_DIR) and HARMONIZED_BA_SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, HARMONIZED_BA_SCRIPTS_DIR)

DISEASE_MODULE_AVAILABLE = os.path.isfile(os.path.join(DISEASE_SCRIPTS_DIR, "disease_inference.py"))
HARMONIZED_BA_AVAILABLE = os.path.isfile(os.path.join(HARMONIZED_BA_SCRIPTS_DIR, "harmonized_ba_inference.py"))
REPORTLAB_AVAILABLE = importlib.util.find_spec("reportlab") is not None
NIBABEL_AVAILABLE = importlib.util.find_spec("nibabel") is not None


@st.cache_resource
def _get_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


@st.cache_resource
def _get_torch_and_cam():
    import torch
    import torch.nn as nn
    from gradcam_engine import (
        compute_3d_triplanar_gradcam,
        compute_genuine_3d_gradcam,
        compute_high_def_gradcam,
        create_high_def_gradcam_figure,
        render_and_save_gradcam_views,
    )
    from models_def import (
        CompactDenseNet3DBrainAge,
        Swin25DBrainAge,
        AlignedHybridRegressor,
        preprocess_volume_to_branches,
    )
    return {
        "torch": torch,
        "nn": nn,
        "compute_3d_triplanar_gradcam": compute_3d_triplanar_gradcam,
        "compute_genuine_3d_gradcam": compute_genuine_3d_gradcam,
        "compute_high_def_gradcam": compute_high_def_gradcam,
        "create_high_def_gradcam_figure": create_high_def_gradcam_figure,
        "render_and_save_gradcam_views": render_and_save_gradcam_views,
        "CompactDenseNet3DBrainAge": CompactDenseNet3DBrainAge,
        "Swin25DBrainAge": Swin25DBrainAge,
        "AlignedHybridRegressor": AlignedHybridRegressor,
        "preprocess_volume_to_branches": preprocess_volume_to_branches,
    }


@st.cache_resource
def _get_disease_module():
    if not DISEASE_MODULE_AVAILABLE:
        return None
    from disease_inference import (
        load_disease_assets,
        predict_disease_from_nifti_bytes,
        predict_disease_from_npy_bytes,
        list_sample_test_niftis,
        create_disease_gradcam_figure,
    )
    return {
        "load_disease_assets": load_disease_assets,
        "predict_disease_from_nifti_bytes": predict_disease_from_nifti_bytes,
        "predict_disease_from_npy_bytes": predict_disease_from_npy_bytes,
        "list_sample_test_niftis": list_sample_test_niftis,
        "create_disease_gradcam_figure": create_disease_gradcam_figure,
    }


@st.cache_resource
def _get_harmonized_ba_module():
    if not HARMONIZED_BA_AVAILABLE:
        return None
    from harmonized_ba_inference import (
        load_harmonized_ba_assets,
        is_harmonized_mni_npy,
        run_unified_nifti_pipeline,
        run_unified_harmonized_npy_pipeline,
        predict_harmonized_brain_age_from_aligned128,
        render_harmonized_ba_gradcam_views,
        compute_normative_and_uncertainty,
    )
    return {
        "load_harmonized_ba_assets": load_harmonized_ba_assets,
        "is_harmonized_mni_npy": is_harmonized_mni_npy,
        "run_unified_nifti_pipeline": run_unified_nifti_pipeline,
        "run_unified_harmonized_npy_pipeline": run_unified_harmonized_npy_pipeline,
        "predict_harmonized_brain_age_from_aligned128": predict_harmonized_brain_age_from_aligned128,
        "render_harmonized_ba_gradcam_views": render_harmonized_ba_gradcam_views,
        "compute_normative_and_uncertainty": compute_normative_and_uncertainty,
    }


@st.cache_resource
def _get_nibabel():
    import nibabel as nib
    return nib


def _fig_to_png_bytes(fig, dpi: int = 145) -> bytes:
    """Serialize a Matplotlib figure to PNG bytes and close it immediately to prevent memory growth."""
    plt = _get_plt()
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
        buf.seek(0)
        return buf.getvalue()
    finally:
        plt.close(fig)


# ============================================================
# PAGE CONFIGURATION (Configured above prior to heavy ML imports)
# ============================================================


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = r"D:\NeuroAgeAI"

FEATURE_DIR = os.path.join(BASE_DIR, "features_aligned")
SPLIT_DIR = os.path.join(BASE_DIR, "processed_dataset_3D", "splits")
MODEL_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODEL_DIR, "aligned_hybrid_brain_age_model.pth")
DENSE_MODEL_PATH = os.path.join(MODEL_DIR, "aligned_densenet3d_brain_age.pth")
SWIN_MODEL_PATH = os.path.join(MODEL_DIR, "aligned_swin25d_brain_age.pth")


# ============================================================
# LOAD TRAINED ENCODERS & ALIGNED HYBRID MODEL
# ============================================================

@st.cache_resource
def load_model():
    mods = _get_torch_and_cam()
    torch = mods["torch"]
    AlignedHybridRegressor = mods["AlignedHybridRegressor"]
    CompactDenseNet3DBrainAge = mods["CompactDenseNet3DBrainAge"]
    Swin25DBrainAge = mods["Swin25DBrainAge"]

    for path_req, label in [
        (MODEL_PATH, "Aligned hybrid model"),
        (DENSE_MODEL_PATH, "Trained 3D DenseNet encoder"),
        (SWIN_MODEL_PATH, "Trained 2.5D Swin-Tiny encoder"),
    ]:
        if not os.path.exists(path_req):
            raise FileNotFoundError(f"{label} was not found:\n\n{path_req}")

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    input_dim = int(checkpoint.get("input_features", 906))

    hybrid_model = AlignedHybridRegressor(input_dim=input_dim)
    hybrid_model.load_state_dict(checkpoint["model_state_dict"])
    hybrid_model.eval()

    scaler_mean = np.asarray(checkpoint["scaler_mean"], dtype=np.float32).reshape(-1)
    scaler_scale = np.asarray(checkpoint["scaler_scale"], dtype=np.float32).reshape(-1)

    if scaler_mean.shape != (input_dim,) or scaler_scale.shape != (input_dim,):
        raise ValueError(
            f"The saved scaler must contain exactly {input_dim} values for mean and scale."
        )

    if not np.all(np.isfinite(scaler_mean)):
        raise ValueError("Scaler mean contains non-finite values.")

    if not np.all(np.isfinite(scaler_scale)) or np.any(scaler_scale <= 0):
        raise ValueError("Scaler scale contains invalid or non-positive values.")

    dense_ckpt = torch.load(DENSE_MODEL_PATH, map_location="cpu", weights_only=False)
    dense_model = CompactDenseNet3DBrainAge()
    dense_model.load_state_dict(dense_ckpt["model_state_dict"])
    dense_model.eval()

    swin_ckpt = torch.load(SWIN_MODEL_PATH, map_location="cpu", weights_only=False)
    swin_model = Swin25DBrainAge(pretrained=False)
    swin_model.load_state_dict(swin_ckpt["model_state_dict"])
    swin_model.eval()

    return hybrid_model, scaler_mean, scaler_scale, dense_model, swin_model


@st.cache_resource
def load_disease_model_cached():
    dm = _get_disease_module()
    if dm is None:
        raise RuntimeError("Disease screening module is not available.")
    return dm["load_disease_assets"]()


@st.cache_resource
def load_harmonized_ba_model_cached():
    hm = _get_harmonized_ba_module()
    if hm is None:
        raise RuntimeError("Harmonized Brain Age module is not available.")
    return hm["load_harmonized_ba_assets"]()


# ============================================================
# LOAD ALIGNED SUBJECT METADATA
# ============================================================

@st.cache_data
def load_split_metadata():

    split_files = {
        "train": "train_aligned.csv",
        "validation": "validation_aligned.csv",
        "test": "test_aligned.csv"
    }

    metadata = {}

    for split_name, filename in split_files.items():

        csv_path = os.path.join(SPLIT_DIR, filename)

        if not os.path.exists(csv_path):
            continue

        with open(csv_path, "r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)

            for row_index, row in enumerate(reader):
                subject_id = str(row.get("subject_id", "")).strip()
                if not subject_id:
                    continue

                age = None
                age_text = str(row.get("age_years", "")).strip()
                if age_text:
                    try:
                        age = float(age_text)
                    except (TypeError, ValueError):
                        age = None

                if age is not None and (not np.isfinite(age) or age < -0.5 or age > 120):
                    age = None

                idx_val = row.get("row_idx", row_index)
                try:
                    idx_int = int(idx_val)
                except (TypeError, ValueError):
                    idx_int = row_index

                metadata[subject_id.lower()] = {
                    "subject_id": subject_id,
                    "split": split_name,
                    "row_index": idx_int,
                    "age": age
                }

    return metadata


# ============================================================
# LOAD ALIGNED FEATURES FOR A SPLIT
# ============================================================

@st.cache_data
def load_feature_arrays(split_name):

    prefix = "val" if split_name == "validation" else split_name
    if prefix not in ("train", "val", "test"):
        raise ValueError(f"Unknown split: {split_name}")

    dense_path = os.path.join(FEATURE_DIR, f"{prefix}_densenet_features.npy")
    swin_path = os.path.join(FEATURE_DIR, f"{prefix}_swin_features.npy")

    if not os.path.exists(dense_path):
        raise FileNotFoundError(f"Missing aligned DenseNet feature file:\n{dense_path}")

    if not os.path.exists(swin_path):
        raise FileNotFoundError(f"Missing aligned Swin feature file:\n{swin_path}")

    dense_features = np.load(dense_path)
    swin_features = np.load(swin_path)

    return dense_features, swin_features


# ============================================================
# FIND ALIGNED SUBJECT FEATURES
# ============================================================

def get_subject_features(subject_id, metadata):

    key = subject_id.lower()

    if key not in metadata:
        return None

    info = metadata[key]
    split_name = info["split"]
    row_index = info["row_index"]

    dense_features, swin_features = load_feature_arrays(split_name)

    if dense_features.ndim != 2 or dense_features.shape[1] != 138:
        raise ValueError(
            f"Expected aligned DenseNet features with shape (N, 138); received {dense_features.shape}."
        )

    if swin_features.ndim != 2 or swin_features.shape[1] != 768:
        raise ValueError(
            f"Expected aligned Swin features with shape (N, 768); received {swin_features.shape}."
        )

    if row_index >= len(dense_features) or row_index >= len(swin_features):
        raise IndexError(
            f"Feature row {row_index} is not available for subject {subject_id}."
        )

    combined = np.concatenate([
        dense_features[row_index],
        swin_features[row_index]
    ]).astype(np.float32)

    if combined.shape != (906,):
        raise ValueError(f"Expected 906 aligned features but received {combined.shape}.")

    if not np.all(np.isfinite(combined)):
        raise ValueError("The selected feature vector contains NaN or infinite values.")

    return combined, info


# ============================================================
# LOAD MRI
# ============================================================

def load_mri_with_zooms(uploaded_file):

    filename = (
        uploaded_file.lower()
        if isinstance(uploaded_file, str)
        else uploaded_file.name.lower()
    )
    zooms = None

    if filename.endswith(".npy"):

        if isinstance(uploaded_file, str):
            volume = np.load(uploaded_file)
        else:
            uploaded_file.seek(0)
            volume = np.load(uploaded_file)

    elif filename.endswith(".nii") or filename.endswith(".nii.gz"):

        if not NIBABEL_AVAILABLE:
            raise RuntimeError(
                "NiBabel is not installed. Install it using: "
                "python -m pip install nibabel"
            )
        nib = _get_nibabel()

        if isinstance(uploaded_file, str):
            nii_img = nib.as_closest_canonical(nib.load(uploaded_file))
            volume = nii_img.get_fdata()
            raw_z = nii_img.header.get_zooms()[:3]
            zooms = tuple(float(v) if float(v) > 0.05 else 1.0 for v in raw_z)
        else:
            suffix = ".nii.gz" if filename.endswith(".nii.gz") else ".nii"
            uploaded_file.seek(0)

            with tempfile.NamedTemporaryFile(
                suffix=suffix,
                delete=False
            ) as temp_file:
                temp_path = temp_file.name
                temp_file.write(uploaded_file.read())

            try:
                nii_img = nib.as_closest_canonical(nib.load(temp_path))
                volume = nii_img.get_fdata()
                raw_z = nii_img.header.get_zooms()[:3]
                zooms = tuple(float(v) if float(v) > 0.05 else 1.0 for v in raw_z)
            finally:
                try:
                    os.remove(temp_path)
                except OSError:
                    pass

    elif filename.endswith((".png", ".jpg", ".jpeg")):

        if isinstance(uploaded_file, str):
            img = Image.open(uploaded_file).convert("L")
        else:
            uploaded_file.seek(0)
            img = Image.open(uploaded_file).convert("L")

        volume = np.array(img, dtype=np.float32) / 255.0

    else:
        raise ValueError(
            "Unsupported MRI format. Please use .npy, .nii, .nii.gz, .png or .jpg."
        )

    volume = np.asarray(volume, dtype=np.float32)
    volume = np.squeeze(volume)

    if volume.ndim not in (2, 3):
        raise ValueError(
            f"MRI must be a 2D image or 3D volume. Received shape: {volume.shape}"
        )

    return volume, zooms


def load_mri_file(uploaded_file):
    volume, _ = load_mri_with_zooms(uploaded_file)
    return volume


def validate_mri_for_auxiliary(volume):
    """
    Validate an input MRI before 3D CNN inference.
    This checks array validity, not MRI orientation or clinical suitability.
    """

    if volume is None:
        raise ValueError("No MRI volume provided for analysis.")

    vol = np.asarray(volume, dtype=np.float32)

    if vol.ndim != 3:
        raise ValueError(
            "Auxiliary 3D CNN inference requires a 3D MRI volume "
            f"(D, H, W). Received shape: {vol.shape}."
        )

    if any(dim < 16 for dim in vol.shape):
        raise ValueError(
            f"MRI dimensions {vol.shape} are too small. "
            "Each spatial dimension must be at least 16 voxels."
        )

    if not np.all(np.isfinite(vol)):
        bad_count = int(np.sum(~np.isfinite(vol)))
        raise ValueError(
            f"MRI contains {bad_count} NaN or infinite values."
        )

    vol_std = float(np.std(vol))

    if vol_std < 1e-5:
        raise ValueError(
            "MRI volume has virtually no intensity variation. "
            "The scan may be empty, uniform, or corrupted."
        )

    return True


# ============================================================
# NORMALIZE MRI FOR VISUALIZATION
# ============================================================

def normalize_for_display(volume):

    volume = np.nan_to_num(
        volume,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    low = np.percentile(volume, 1)
    high = np.percentile(volume, 99)

    if high <= low:
        return np.zeros_like(volume)

    volume = np.clip(volume, low, high)
    volume = (volume - low) / (high - low)

    return volume


# ============================================================
# MRI VISUALIZATION
# ============================================================

def create_mri_figure(volume, is_ras=False, zooms=None, slices=None):
    plt = _get_plt()
    volume = normalize_for_display(volume)

    if volume.ndim == 2:
        fig, ax = plt.subplots(figsize=(6, 5), facecolor="#101010", dpi=140)
        ax.set_facecolor("#080808")
        ax.imshow(volume, cmap="gray")
        ax.set_title(
            "Uploaded MRI Scan (2D Slice)",
            fontsize=11,
            fontweight="bold",
            color="#E8E0D3",
            pad=8
        )
        ax.axis("off")
        fig.tight_layout()
        return fig

    if is_ras:
        if volume.shape == (128, 128, 128):
            disp = volume
            if slices is not None and len(slices) == 3:
                z_mid, y_mid, x_mid = (int(slices[0]), int(slices[1]), int(slices[2]))
            else:
                z_mid, y_mid, x_mid = (64, 64, 64)
            z_mid = min(max(z_mid, 0), disp.shape[2] - 1)
            y_mid = min(max(y_mid, 0), disp.shape[1] - 1)
            x_mid = min(max(x_mid, 0), disp.shape[0] - 1)
        else:
            fg = volume > 0.04
            if np.any(fg):
                coords = np.argwhere(fg)
                mn = np.maximum(coords.min(axis=0) - 4, 0)
                mx = np.minimum(coords.max(axis=0) + 5, volume.shape)
                disp = volume[mn[0] : mx[0], mn[1] : mx[1], mn[2] : mx[2]]
            else:
                disp = volume

            x, y, z = disp.shape
            x_mid = x // 2
            y_mid = y // 2
            z_mid = z // 2

        axial = np.rot90(disp[:, :, z_mid], k=1)
        coronal = np.rot90(disp[:, y_mid, :], k=1)
        sagittal = np.rot90(disp[x_mid, :, :], k=1)

        if zooms is not None and len(zooms) == 3:
            dx, dy, dz = (max(0.05, float(v)) for v in zooms)
        else:
            dx, dy, dz = (1.0, 1.0, 1.0)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), facecolor="#101010", dpi=150)
        z_lbl = f" (RAS S-I, Z={z_mid})" if volume.shape == (128, 128, 128) else " (RAS)"
        y_lbl = f" (RAS P-A, Y={y_mid})" if volume.shape == (128, 128, 128) else " (RAS)"
        x_lbl = f" (RAS L-R, X={x_mid})" if volume.shape == (128, 128, 128) else " (RAS)"
        panels = [
            (axial, f"Axial View{z_lbl}", dy / dx),
            (coronal, f"Coronal View{y_lbl}", dz / dx),
            (sagittal, f"Sagittal View{x_lbl}", dz / dy),
        ]
        for ax, (sl, title, asp) in zip(axes, panels):
            ax.set_facecolor("#080808")
            ax.imshow(sl, cmap="gray", vmin=0.0, vmax=1.0, aspect=asp)
            ax.set_title(title, color="#C7AA78", fontsize=10, fontweight="bold", pad=7)
    else:
        x, y, z = volume.shape
        y_ax = min(y - 1, max(0, int(round(y * 0.55))))
        x_cor = x // 2
        z_sag = z // 2

        axial = volume[:, y_ax, :]
        coronal = np.rot90(volume[x_cor, :, :], k=2)
        sagittal = np.rot90(volume[:, :, z_sag], k=1)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), facecolor="#101010", dpi=140)

        axes[0].imshow(axial, cmap="gray")
        axes[0].set_title(f"Axial View (Y = {y_ax})", color="#C7AA78", fontsize=10, fontweight="bold", pad=7)

        axes[1].imshow(coronal, cmap="gray")
        axes[1].set_title(f"Coronal View (X = {x_cor})", color="#C7AA78", fontsize=10, fontweight="bold", pad=7)

        axes[2].imshow(sagittal, cmap="gray")
        axes[2].set_title(f"Sagittal View (Z = {z_sag})", color="#C7AA78", fontsize=10, fontweight="bold", pad=7)
        for ax in axes:
            ax.set_facecolor("#080808")

    for axis in axes:
        axis.axis("off")

    fig.tight_layout()
    return fig


# ============================================================
# PREDICT BRAIN AGE
# ============================================================

def predict_brain_age(combined_features):
    mods = _get_torch_and_cam()
    torch = mods["torch"]
    hybrid_model, scaler_mean, scaler_scale, _, _ = load_model()

    features = np.asarray(combined_features, dtype=np.float32)
    expected_dim = len(scaler_mean)

    if features.shape != (expected_dim,):
        raise ValueError(
            f"The combined feature vector must contain {expected_dim} values. "
            f"Received {features.shape}."
        )

    if not np.all(np.isfinite(features)):
        raise ValueError("Input features contain NaN or infinite values.")

    features = (features - scaler_mean) / scaler_scale

    if not np.all(np.isfinite(features)):
        raise ValueError("Scaled features contain NaN or infinite values.")

    tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        prediction = hybrid_model(tensor).item()

    prediction = float(prediction)

    if not np.isfinite(prediction):
        raise ValueError("The model produced a non-finite prediction.")

    return prediction


def predict_brain_age_from_volume(volume):
    """
    Live end-to-end inference directly from an uploaded 3D MRI volume using
    trained CompactDenseNet3DBrainAge + Swin25DBrainAge + AlignedHybridRegressor.
    Works identically for both benchmark and brand-new external MRI scans.
    """
    mods = _get_torch_and_cam()
    torch = mods["torch"]
    preprocess_volume_to_branches = mods["preprocess_volume_to_branches"]
    validate_mri_for_auxiliary(volume)
    hybrid_model, scaler_mean, scaler_scale, dense_model, swin_model = load_model()

    vol_48, tri_2d = preprocess_volume_to_branches(volume)

    with torch.no_grad():
        t_48 = torch.from_numpy(vol_48).unsqueeze(0).unsqueeze(0)
        t_2d = torch.from_numpy(tri_2d).unsqueeze(0)

        f_dense = dense_model.extract_features(t_48)
        dense_pred = float(dense_model.head(f_dense).squeeze(-1).item())

        f_swin = swin_model.extract_features(t_2d)
        swin_pred = float(swin_model.head(f_swin).squeeze(-1).item())

        combined = np.concatenate(
            [f_dense.numpy().reshape(-1), f_swin.numpy().reshape(-1)]
        ).astype(np.float32)

    scaled = (combined - scaler_mean) / scaler_scale
    if not np.all(np.isfinite(scaled)):
        raise ValueError("Scaled features contain NaN or infinite values.")

    with torch.no_grad():
        hybrid_pred = float(hybrid_model(torch.from_numpy(scaled).unsqueeze(0)).item())

    if not np.isfinite(hybrid_pred):
        raise ValueError("The primary hybrid model produced a non-finite prediction.")

    return hybrid_pred, dense_pred, swin_pred


# ============================================================
# BRAIN AGE GAP TEXT
# ============================================================

def describe_bag(bag):
    """Describe the arithmetic direction only; this is not a clinical score."""

    if bag > 0:
        return "The model-estimated brain age is higher than the chronological age."
    if bag < 0:
        return "The model-estimated brain age is lower than the chronological age."
    return "The model-estimated brain age equals the chronological age."


def assess_composite_brain_health(
    bag,
    disease_result=None,
    is_harmonized=False,
    bag_corrected=None,
    normative_z=None,
    sigma_age=None,
    reliability_tier=None,
) -> dict:
    """
    Combine Brain Age Gap (or bias-corrected Normative Z-Score) and 5-class Disease Screening (when available)
    into a unified research summary card and PDF table. Never a clinical diagnosis.
    """
    mae_band = 5.60 if is_harmonized else 4.80
    bag_raw_val = float(bag) if bag is not None and np.isfinite(float(bag)) else None
    bag_val = float(bag_corrected) if (is_harmonized and bag_corrected is not None and np.isfinite(float(bag_corrected))) else bag_raw_val
    z_val = float(normative_z) if (normative_z is not None and np.isfinite(float(normative_z))) else None
    sig_val = float(sigma_age) if (sigma_age is not None and np.isfinite(float(sigma_age))) else mae_band

    if bag_val is None:
        aging_status = "Brain-age gap unavailable"
    elif is_harmonized and z_val is not None:
        band_txt = f"Bias-corr BAG {bag_val:+.2f}y | Z={z_val:+.2f} SD (σ={sig_val:.2f}y)"
        if abs(z_val) <= 1.0:
            aging_status = f"Within 1-SD normative trajectory ({band_txt})"
        elif abs(z_val) <= 1.96:
            aging_status = f"Within 95% normative interval ({band_txt})"
        elif z_val > 1.96:
            aging_status = f"Accelerated aging outlier >95% bound ({band_txt})"
        else:
            aging_status = f"Preserved / youthful outlier <−1.96 SD ({band_txt})"
    elif abs(bag_val) <= mae_band:
        aging_status = f"Within expected lifespan band ({bag_val:+.2f}y; test MAE ±{mae_band:.1f}y)"
    elif bag_val > 10.0:
        aging_status = f"Markedly elevated aging gap ({bag_val:+.2f}y)"
    elif bag_val > mae_band:
        aging_status = f"Mildly elevated aging gap ({bag_val:+.2f}y)"
    else:
        aging_status = f"Younger-appearing structural profile ({bag_val:+.2f}y)"

    elevated_aging = (z_val > 1.96) if (is_harmonized and z_val is not None) else (bag_val is not None and bag_val > 10.0)
    mild_aging = (1.0 < z_val <= 1.96) if (is_harmonized and z_val is not None) else (bag_val is not None and mae_band < bag_val <= 10.0)
    preserved_aging = (z_val < -1.0) if (is_harmonized and z_val is not None) else (bag_val is not None and bag_val < -6.0)
    rel_suffix = f" [Reliability: {reliability_tier}]" if reliability_tier else ""

    has_disease = isinstance(disease_result, dict) and bool(disease_result.get("probabilities") or disease_result.get("predicted_class"))
    if has_disease:
        pred_cls = str(disease_result.get("predicted_class", "Unknown"))
        conf_pct = float(disease_result.get("confidence", 0.0)) * 100.0
        disease_status = f"{pred_cls} ({conf_pct:.1f}% confidence)"

        if pred_cls != "Healthy":
            is_urgent = pred_cls in ("Tumor", "AD")
            level = "High Priority Screening Flag" if is_urgent else "Moderate Screening Attention"
            bg_hex = "#191012" if is_urgent else "#1A140F"
            border_hex = "#7A343C" if is_urgent else "#96653D"
            text_hex = "#D4848C" if is_urgent else "#C48A5A"
            summary = (
                f"Multi-Disease Screening flagged '{pred_cls}' ({conf_pct:.1f}%) alongside {aging_status.lower()}.{rel_suffix} "
                "This is an automated research prototype output — clinical neurological and radiological evaluation is recommended."
            )
        elif elevated_aging:
            level = "Aging Biomarker Attention (No Disease Pattern)"
            bg_hex = "#1A140F"
            border_hex = "#96653D"
            text_hex = "#C48A5A"
            summary = (
                f"No focal disease pattern was detected (Healthy, {conf_pct:.1f}%), while bias-corrected aging gap is elevated ({bag_val:+.2f}y).{rel_suffix} "
                "Elevated positive BAG without disease detection may reflect accelerated global aging factors, normal biological variation, or cross-scanner differences."
            )
        elif preserved_aging:
            level = "Low Research Attention (Preserved Aging Profile)"
            bg_hex = "#121712"
            border_hex = "#4D5E49"
            text_hex = "#8DA388"
            summary = (
                f"Disease Screening indicates Healthy ({conf_pct:.1f}%) with a younger-appearing structural brain profile ({bag_val:+.2f}y) "
                f"and no AD, MCI, PD, or Tumor signature detected.{rel_suffix}"
            )
        elif mild_aging:
            level = "Low-to-Moderate Attention (Mild Aging Gap)"
            bg_hex = "#171512"
            border_hex = "#B58A59"
            text_hex = "#C7AA78"
            summary = (
                f"Disease Screening indicates Healthy ({conf_pct:.1f}%) with a mildly positive Brain Age Gap ({bag_val:+.2f}y), "
                f"remaining within the 95% normative lifespan interval.{rel_suffix}"
            )
        else:
            level = "Normal / Low Research Attention"
            bg_hex = "#121712"
            border_hex = "#4D5E49"
            text_hex = "#8DA388"
            summary = (
                f"Disease Screening indicates Healthy ({conf_pct:.1f}%) and Brain Age agrees closely with age-matched normative expectations "
                f"({aging_status.lower()}).{rel_suffix}"
            )
    else:
        disease_status = "Not run on this scan"
        if elevated_aging:
            level = "Elevated Brain Age Gap Only (No Disease Screening)"
            bg_hex = "#1A140F"
            border_hex = "#96653D"
            text_hex = "#C48A5A"
            summary = (
                f"Brain Age Gap is elevated ({bag_val:+.2f}y). Disease Screening was not run on this file; "
                "use a .nii/.nii.gz or harmonized .npy scan for joint 5-class disease screening."
            )
        else:
            level = "Brain-Age Benchmark Summary Only"
            bg_hex = "#171512"
            border_hex = "#B58A59"
            text_hex = "#C7AA78"
            summary = f"{aging_status}. Disease Screening was not run for this upload."

    return {
        "level": level,
        "aging_status": aging_status,
        "disease_status": disease_status,
        "summary": summary,
        "bg_hex": bg_hex,
        "border_hex": border_hex,
        "text_hex": text_hex,
        "mae_band": mae_band,
    }


def get_gradcam_biomarker_interpretation(bag: float | None = None, is_harmonized: bool = False) -> str:
    """
    Grad-CAM attribution description tailored cleanly to either Option B Harmonized 3D DenseNet
    HiResCAM or legacy Auxiliary 3D CNN Grad-CAM.
    """
    if is_harmonized:
        return (
            "<b>Harmonized 3D DenseNet HiResCAM Analysis:</b> "
            "The heatmap shows genuine 3D gradient-based attribution (<code>|grad × act|</code>) computed from "
            "the <b>Harmonized Primary 3D DenseNet</b> (<code>denseblock1</code>, <code>12×12×12</code>, strictly masked inside brain tissue). "
            "Warm colors indicate cerebral/subcortical regions contributing most strongly to the Brain-Age estimate."
            "<br/><br/><b>Model Scope & Scientific Limitation:</b> "
            "This heatmap explains the <b>Brain-Age 3D DenseNet</b> regression branch only. "
            "It does <b>not</b> explain the separate Disease Screening classifier and does not independently diagnose any neurological condition."
        )

    return (
        "<b>Grad-CAM Attribution Analysis:</b> "
        "The heatmap shows genuine gradient-based feature attribution computed from "
        "the Auxiliary 3D CNN (final convolutional layer). Warm colors highlight "
        "spatial regions that contributed most strongly to the Auxiliary 3D CNN output."
        "<br/><br/><b>Model Scope & Scientific Limitation:</b> "
        "This Grad-CAM map explains <b>only</b> the Auxiliary 3D CNN prediction. "
        "It does <b>not</b> explain the Primary Hybrid (3D DenseNet + 2.5D Swin) "
        "prediction and does not independently diagnose Alzheimer's disease or any other condition."
    )


def get_general_suggestion(bag):
    """
    Provide neutral research-context wording.
    BAG is not a diagnosis or a validated individual health assessment.
    """

    if bag is None:
        return (
            "No brain-age comparison is available. The result should be "
            "reviewed as a research demonstration only."
        )

    return (
        "A brain-age gap is an experimental model output, not a medical "
        "diagnosis or a measure of an individual's overall brain health. "
        "Do not change treatment or health decisions based on this result. "
        "If there are memory, movement, or other neurological concerns, "
        "discuss them with a qualified healthcare professional."
    )


# ============================================================
# PDF REPORT
# ============================================================

def generate_pdf_report(result, volume=None, uploaded_filename=None):

    if not REPORTLAB_AVAILABLE:
        raise RuntimeError(
            "PDF report generation requires ReportLab. "
            "Install it using: python -m pip install reportlab"
        )

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
        Image as ReportImage,
        KeepTogether,
    )
    plt = _get_plt()

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=15 * mm,
        bottomMargin=16 * mm,
        title="NeuroAgeAI — Brain Age & MRI Screening Report",
        author="NeuroAgeAI"
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontName="Times-Bold",
        fontSize=21,
        leading=25,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#1F1D1A"),
        spaceAfter=2 * mm
    ))

    styles.add(ParagraphStyle(
        name="ReportSubtitle",
        parent=styles["Normal"],
        fontSize=10.5,
        leading=14,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#A85C3A"),
        spaceAfter=3 * mm
    ))

    styles.add(ParagraphStyle(
        name="SectionHeading",
        parent=styles["Heading2"],
        fontName="Times-Bold",
        fontSize=12,
        leading=15,
        textColor=colors.HexColor("#1F1D1A"),
        spaceBefore=4 * mm,
        spaceAfter=2 * mm
    ))

    styles.add(ParagraphStyle(
        name="SmallNote",
        parent=styles["BodyText"],
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#5E584F"),
        spaceAfter=2 * mm
    ))

    styles.add(ParagraphStyle(
        name="SafetyBullet",
        parent=styles["BodyText"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#2B2723"),
        leftIndent=2 * mm,
        spaceAfter=1.2 * mm
    ))

    story = [
        Paragraph("NeuroAgeAI", styles["ReportTitle"]),
        Paragraph(
            "Brain Age &amp; MRI Screening Report",
            styles["ReportSubtitle"]
        ),
        Paragraph(
            f"Report generated: {datetime.now().strftime('%d %B %Y, %H:%M')}",
            ParagraphStyle(
                name="ReportTimestamp",
                parent=styles["SmallNote"],
                alignment=TA_CENTER,
                spaceAfter=3 * mm,
            )
        )
    ]

    story.append(
        Paragraph("Brain Age &amp; Patient Summary", styles["SectionHeading"])
    )

    is_hba = bool(result.get("is_harmonized_nifti", False))
    existing_rid = result.get("report_id")
    if existing_rid:
        report_id = str(existing_rid)
    else:
        report_id = f"NAI-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
        result["report_id"] = report_id

    age_source = result.get("age_source", "Not recorded")
    primary_val = result.get("primary_brain_age")
    aux_val = result.get("aux_brain_age")

    if is_hba:
        model_label = "Harmonized Clinical Hybrid (Raw Calibrated)"
        age_text = f"{float(primary_val):.2f} years" if primary_val is not None else "Unavailable"
        raw_bag = result.get("primary_bag")
        bag_text = f"{float(raw_bag):+.2f} years" if raw_bag is not None else "Unavailable"
    elif primary_val is not None:
        model_label = "Primary Hybrid Model (3D DenseNet + 2.5D Swin)"
        age_text = f"{float(primary_val):.2f} years"
        raw_bag = result.get("primary_bag")
        bag_text = f"{float(raw_bag):+.2f} years" if raw_bag is not None else "Unavailable"
    else:
        model_label = "Auxiliary 3D CNN"
        age_text = f"{float(aux_val):.2f} years" if aux_val is not None else "Unavailable"
        raw_bag = result.get("aux_bag")
        bag_text = f"{float(raw_bag):+.2f} years" if raw_bag is not None else "Unavailable"

    output_rows = [
        ["Report ID", report_id],
        ["Chronological Age", f"{float(result['chronological_age']):.2f} years"],
        ["Chronological Age Source", str(age_source)],
        [model_label, age_text],
        ["Brain Age Gap (BAG)", bag_text],
    ]

    output_table = Table(output_rows, colWidths=[76 * mm, 98 * mm])

    output_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F2ECE1")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1F1D1A")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#D6CCC0")),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5)
    ]))

    story.append(output_table)

    if volume is not None:
        fig = create_mri_figure(
            volume,
            is_ras=is_hba,
            zooms=st.session_state.get("uploaded_zooms"),
            slices=st.session_state.get("gradcam_slices") if is_hba else None,
        )
        image_buffer = io.BytesIO()

        fig.savefig(
            image_buffer,
            format="png",
            dpi=150,
            bbox_inches="tight"
        )
        plt.close(fig)
        image_buffer.seek(0)

        story.append(
            KeepTogether([
                Paragraph("Original MRI Visualization", styles["SectionHeading"]),
                ReportImage(
                    image_buffer,
                    width=170 * mm,
                    height=60 * mm,
                    kind="proportional"
                ),
                Spacer(1, 1.5 * mm),
                Paragraph(
                    "Axial, Coronal, and Sagittal views of the evaluated T1-weighted MRI volume.",
                    styles["SmallNote"]
                ),
            ])
        )

        # Include the already-generated genuine 3D Grad-CAM triplanar image when available.
        gradcam_paths = result.get("gradcam_paths") or st.session_state.get("gradcam_paths", {})
        triplanar_path = gradcam_paths.get("triplanar")

        if triplanar_path and os.path.exists(triplanar_path):
            cam_heading = (
                "Harmonized Primary 3D DenseNet Grad-CAM / HiResCAM Attribution"
                if is_hba
                else "Auxiliary 3D CNN Grad-CAM Attribution"
            )
            cam_caption = (
                "Axial, Coronal, and Sagittal 3D HiResCAM gradient attribution maps highlighting regions influencing the brain-age estimate."
                if is_hba
                else "Axial, Coronal, and Sagittal 3D CNN gradient attribution maps highlighting regions influencing the brain-age estimate."
            )
            story.append(
                KeepTogether([
                    Paragraph(cam_heading, styles["SectionHeading"]),
                    ReportImage(
                        triplanar_path,
                        width=170 * mm,
                        height=62 * mm,
                        kind="proportional"
                    ),
                    Spacer(1, 1.5 * mm),
                    Paragraph(cam_caption, styles["SmallNote"]),
                ])
            )

    d_res_pdf = result.get("disease_result") or st.session_state.get("disease_result")
    if isinstance(d_res_pdf, dict) and d_res_pdf.get("predicted_class"):
        pred_cls = str(d_res_pdf.get("predicted_class", "N/A"))
        cls_labels = {
            "Healthy": "Healthy",
            "AD": "Alzheimer's Disease (AD)",
            "MCI": "Mild Cognitive Impairment (MCI)",
            "PD": "Parkinson's Disease (PD)",
            "Tumor": "Brain Tumor",
        }
        pred_display = cls_labels.get(pred_cls, pred_cls)
        model_used_pdf = str(d_res_pdf.get("model_used", "5_MV96_FT896_MorphV2_SVC"))
        d_rows = [
            ["Highest-Scoring Predicted Category", pred_display],
            ["Disease Screening Classifier", model_used_pdf],
        ]
        d_table = Table(d_rows, colWidths=[76 * mm, 98 * mm])
        d_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F2ECE1")),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1F1D1A")),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#D6CCC0")),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ]))
        story.append(
            KeepTogether([
                Paragraph("Disease Screening Result", styles["SectionHeading"]),
                d_table,
            ])
        )

    precautions_items = [
        [Paragraph("&bull;&nbsp; Practice meditation and relaxation techniques to reduce stress.", styles["SafetyBullet"])],
        [Paragraph("&bull;&nbsp; Maintain a consistent sleep schedule and get adequate rest.", styles["SafetyBullet"])],
        [Paragraph("&bull;&nbsp; Keep your brain active through reading, puzzles and learning new skills.", styles["SafetyBullet"])],
        [Paragraph("&bull;&nbsp; Attend regular health checkups and seek professional advice if you notice persistent memory or neurological concerns.", styles["SafetyBullet"])],
    ]
    precautions_table = Table(precautions_items, colWidths=[174 * mm])
    precautions_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FAF7F2")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#C9A96E")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(
        KeepTogether([
            Paragraph("Precautions &amp; Brain Health Recommendations", styles["SectionHeading"]),
            precautions_table,
        ])
    )

    def add_page_number(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#C9A96E"))
        canvas.line(18 * mm, 13 * mm, A4[0] - 18 * mm, 13 * mm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#6A6359"))
        canvas.drawString(
            18 * mm,
            8 * mm,
            "NeuroAgeAI — Brain Age & MRI Screening Report"
        )
        canvas.drawRightString(
            A4[0] - 18 * mm,
            8 * mm,
            f"Page {document.page}"
        )
        canvas.restoreState()

    doc.build(
        story,
        onFirstPage=add_page_number,
        onLaterPages=add_page_number
    )

    buffer.seek(0)
    return buffer.getvalue()


# ============================================================
# SESSION STATE
# ============================================================

SESSION_DEFAULTS = {
    "prediction_result": None,
    "uploaded_volume": None,
    "uploaded_zooms": None,
    "uploaded_filename": None,
    "uploaded_raw_bytes": None,
    "last_loaded_file_sig": None,
    "harmonized_aligned_128": None,
    "sample_nifti_name": None,
    "sample_nifti_bytes": None,
    "sample_nifti_age": None,
    "disease_result": None,
    "disease_error": None,
    "cam_3d": None,
    "aux_pred_age": None,
    "grad_norm": None,
    "gradcam_paths": {},
    "gradcam_error": None,
    "axial_hd": None,
    "heat_curve": None,
    "alpha_map": None,
    "_preview_png_cache": {},
    "_cam_png_cache": {},
    "_cached_pdf": None,
}

for state_key, default_value in SESSION_DEFAULTS.items():
    if state_key not in st.session_state:
        st.session_state[state_key] = {} if isinstance(default_value, dict) else default_value


def reset_analysis_state():
    """Clear all results and explainability data from the previous upload."""

    for state_key, default_value in SESSION_DEFAULTS.items():
        st.session_state[state_key] = {} if isinstance(default_value, dict) else default_value

    gc.collect()
    st.rerun()


# ============================================================
# SIDEBAR & NAVIGATION CALLBACK
# ============================================================

def _navigate_to_upload():
    st.session_state["nav_page"] = "Upload MRI"


render_sidebar_brand()

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Home"

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Upload MRI",
        "Results",
        "Disease Screening",
        "Download Report"
    ],
    key="nav_page",
)

render_sidebar_session_status(
    st.session_state.get("prediction_result"),
    st.session_state.get("uploaded_filename"),
    st.session_state.get("disease_result"),
)


# ============================================================
# HOME PAGE
# ============================================================

if page == "Home":

    render_home_hero_split(_navigate_to_upload)
    render_home_telemetry_and_charts()


# ============================================================
# UPLOAD MRI PAGE
# ============================================================

elif page == "Upload MRI":

    render_page_header(
        kicker="02 / Specimen Acquisition Workstation",
        title="Upload & Harmonize MRI",
        subtitle="Ingest a 3D T1-weighted MRI (.nii, .nii.gz, or .npy) for automated MNI152 alignment, dual-stream brain-age estimation, and optional 5-class screening.",
        badge_text="Supports .nii · .nii.gz · .npy",
    )

    render_upload_workstation_header()

    uploaded_file = st.file_uploader(
        "Choose MRI file (.nii, .nii.gz, .npy)",
        type=["npy", "nii", "gz", "png", "jpg", "jpeg"],
        key="mri_file_uploader"
    )

    active_source = None
    if uploaded_file is not None:
        st.session_state.sample_nifti_name = None
        st.session_state.sample_nifti_bytes = None
        st.session_state.sample_nifti_age = None
        active_source = uploaded_file

    if active_source is None:

        st.info("Upload an MRI file to continue.")

    else:

        filename = active_source.name

        # ----------------------------------------------------
        # DETECT SUBJECT ID
        # ----------------------------------------------------

        lower_filename = filename.lower()
        is_nifti_upload = lower_filename.endswith((".nii", ".nii.gz"))

        if lower_filename.endswith(".nii.gz"):
            subject_id = filename[:-7]
        elif lower_filename.endswith(".nii"):
            subject_id = filename[:-4]
        elif lower_filename.endswith(".npy"):
            subject_id = filename[:-4]
        else:
            subject_id = os.path.splitext(filename)[0]

        # ----------------------------------------------------
        # LOAD METADATA AND FIND SUBJECT
        # ----------------------------------------------------

        try:
            metadata = load_split_metadata()
            matched_info = metadata.get(subject_id.lower())
        except Exception as error:
            st.error(f"Could not load dataset metadata: {error}")
            metadata = {}
            matched_info = None

        # ----------------------------------------------------
        # CHRONOLOGICAL AGE HANDLING
        # ----------------------------------------------------

        if (
            matched_info is not None
            and matched_info.get("age") is not None
        ):

            chronological_age = float(matched_info["age"])
            age_source = (
                f"Dataset CSV ({matched_info.get('split', 'unknown')} split)"
            )

            st.number_input(
                "Chronological Age",
                min_value=0.0,
                max_value=120.0,
                value=chronological_age,
                step=0.1,
                disabled=True,
                key=f"dataset_age_{subject_id.lower()}"
            )

        else:

            default_ext_age = float(st.session_state.get("sample_nifti_age") or 0.0)
            chronological_age = st.number_input(
                "Enter Patient Chronological Age",
                min_value=0.0,
                max_value=120.0,
                value=default_ext_age,
                step=0.1,
                key=f"external_age_{subject_id.lower()}"
            )

            age_source = "Manually entered by user"

        # ----------------------------------------------------
        # FIND PRECOMPUTED FEATURES
        # ----------------------------------------------------

        try:
            subject_data = get_subject_features(
                subject_id,
                metadata
            )
        except Exception as error:
            st.error(
                "Could not load the precomputed hybrid features. "
                f"Details: {error}"
            )
            subject_data = None

        # ----------------------------------------------------
        # LOAD MRI & DETECT PIPELINE (OPTION B HARMONIZED vs LEGACY .NPY)
        # ----------------------------------------------------

        is_harmonized_npy = False
        harm_ncc = 0.0
        try:
            active_source.seek(0)
            raw_loaded_bytes = active_source.read()
            active_source.seek(0)

            file_sig = f"{filename}::{len(raw_loaded_bytes)}"
            if st.session_state.get("last_loaded_file_sig") != file_sig:
                st.session_state.prediction_result = None
                st.session_state.cam_3d = None
                st.session_state.aux_pred_age = None
                st.session_state.grad_norm = None
                st.session_state.gradcam_paths = {}
                st.session_state.gradcam_slices = None
                st.session_state.gradcam_error = None
                st.session_state.axial_hd = None
                st.session_state.heat_curve = None
                st.session_state.alpha_map = None
                st.session_state.harmonized_aligned_128 = None
                st.session_state.disease_result = None
                st.session_state.disease_error = None
                st.session_state["_preview_png_cache"] = {}
                st.session_state["_cam_png_cache"] = {}
                st.session_state["_cached_pdf"] = None
                st.session_state.last_loaded_file_sig = file_sig
                gc.collect()

            st.session_state.uploaded_raw_bytes = raw_loaded_bytes

            volume, volume_zooms = load_mri_with_zooms(active_source)
            st.session_state.uploaded_volume = volume
            st.session_state.uploaded_zooms = volume_zooms
            st.session_state.uploaded_filename = filename

            if (not is_nifti_upload) and lower_filename.endswith(".npy") and HARMONIZED_BA_AVAILABLE and DISEASE_MODULE_AVAILABLE:
                hm_mod = _get_harmonized_ba_module()
                if hm_mod is not None:
                    is_harmonized_npy, harm_ncc = hm_mod["is_harmonized_mni_npy"](volume)

        except Exception as error:

            st.error(f"Could not load MRI:\n\n{error}")
            volume = None
            volume_zooms = None

        use_unified_option_b = (is_nifti_upload or is_harmonized_npy) and HARMONIZED_BA_AVAILABLE

        if use_unified_option_b:

            combined_features = None
            subject_info = {
                "split": matched_info.get("split", "external") if matched_info else "external",
                "age": chronological_age
            }

        elif subject_data is None:

            combined_features = None
            subject_info = {
                "split": "external",
                "age": chronological_age
            }

        else:

            combined_features, subject_info = subject_data

        if volume is not None:

            pipeline_lbl = (
                "MNI-Harmonized"
                if use_unified_option_b
                else "Aligned Dual-Stream (3D)"
            )
            render_specimen_telemetry_bar(
                subject_id=subject_id,
                pipeline_mode=pipeline_lbl,
                volume=volume,
                zooms=st.session_state.get("uploaded_zooms"),
                age_source=age_source,
            )

            st.markdown(
                """
                <div class="na-section-bar" style="margin-top:0.65rem;">
                  <h3>Orthogonal Tri-Planar Scan Preview</h3>
                  <span class="na-section-meta">1st–99th Percentile Display Normalization</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            preview_key = (
                st.session_state.get("last_loaded_file_sig"),
                tuple(int(d) for d in volume.shape),
                bool(is_nifti_upload or is_harmonized_npy),
            )
            preview_cache = st.session_state.setdefault("_preview_png_cache", {})
            if preview_key not in preview_cache:
                fig_prev = create_mri_figure(
                    volume,
                    is_ras=(is_nifti_upload or is_harmonized_npy),
                    zooms=st.session_state.get("uploaded_zooms"),
                )
                preview_cache[preview_key] = _fig_to_png_bytes(fig_prev, dpi=140)
            st.image(preview_cache[preview_key], width="stretch")

        # ----------------------------------------------------
        # PREDICTION BUTTON
        # ----------------------------------------------------

        if volume is not None:

            has_dataset_age = (
                matched_info is not None and matched_info.get("age") is not None
            )
            age_is_valid = (
                np.isfinite(chronological_age)
                and (0.0 <= chronological_age <= 120.0 if has_dataset_age else 0.0 < chronological_age <= 120.0)
            )

            if not age_is_valid:
                st.warning(
                    "Enter a valid chronological age greater than 0 "
                    "before calculating brain age."
                )

            run_disease_too = False
            if DISEASE_MODULE_AVAILABLE and use_unified_option_b:
                run_disease_too = st.checkbox(
                    "Also run 5-Class Disease Classification (Healthy / Alzheimer's Disease / Mild Cognitive Impairment / Parkinson's Disease / Brain Tumor) in the same pass",
                    value=True,
                )

            btn_label = (
                "Calculate Brain Age & Screen Disease"
                if (use_unified_option_b and run_disease_too)
                else "Calculate Brain Age"
            )

            if st.button(
                btn_label,
                type="primary",
                disabled=not age_is_valid
            ):

                try:

                    st.session_state.cam_3d = None
                    st.session_state.aux_pred_age = None
                    st.session_state.grad_norm = None
                    st.session_state.gradcam_paths = {}
                    st.session_state.gradcam_error = None
                    st.session_state.harmonized_aligned_128 = None
                    st.session_state.disease_result = None
                    st.session_state.disease_error = None

                    if use_unified_option_b:

                        with st.spinner(
                            "Running MNI-Harmonized Brain Age (+ Primary 3D DenseNet Grad-CAM) & 5-Class Disease Screening..."
                        ):
                            hm_mod = _get_harmonized_ba_module()
                            hba_assets = load_harmonized_ba_model_cached()
                            d_assets = load_disease_model_cached() if DISEASE_MODULE_AVAILABLE else None
                            if is_nifti_upload:
                                unified = hm_mod["run_unified_nifti_pipeline"](
                                    st.session_state.uploaded_raw_bytes,
                                    filename,
                                    hba_assets=hba_assets,
                                    disease_assets=d_assets,
                                    subject_id=subject_id,
                                    compute_ba_cam=True,
                                    compute_disease_cam=False,
                                    chrono_age=float(chronological_age),
                                    adaptive_hist_match=True,
                                )
                            else:
                                unified = hm_mod["run_unified_harmonized_npy_pipeline"](
                                    st.session_state.uploaded_raw_bytes,
                                    filename,
                                    hba_assets=hba_assets,
                                    disease_assets=d_assets,
                                    subject_id=subject_id,
                                    compute_ba_cam=True,
                                    compute_disease_cam=False,
                                    chrono_age=float(chronological_age),
                                    adaptive_hist_match=True,
                                )
                            st.session_state["_cam_png_cache"] = {}
                            st.session_state["_cached_pdf"] = None

                        aligned_128 = unified["aligned_128"]
                        ba_res = unified["brain_age"]
                        gv = unified.get("gradcam_views") or {}
                        d_res = unified["disease"]

                        st.session_state.harmonized_aligned_128 = aligned_128
                        st.session_state.uploaded_volume = aligned_128
                        st.session_state.uploaded_zooms = (1.0, 1.0, 1.0)

                        primary_prediction = float(ba_res["hybrid_age"])
                        dense_pred = float(ba_res["dense_age"])
                        swin_pred = float(ba_res["swin_age"])
                        primary_bag = primary_prediction - chronological_age
                        primary_direction = describe_bag(primary_bag)

                        aux_pred_age = None
                        aux_bag = None

                        st.session_state.cam_3d = ba_res.get("cam_128")
                        st.session_state.grad_norm = ba_res.get("grad_norm")
                        st.session_state.gradcam_paths = {
                            k: gv[k] for k in ("axial", "coronal", "sagittal", "triplanar") if k in gv
                        }
                        st.session_state.gradcam_slices = gv.get("slices")
                        st.session_state.axial_hd = gv.get("axial_hd")
                        st.session_state.heat_curve = gv.get("heat_curve")
                        st.session_state.alpha_map = gv.get("alpha_map")

                        if run_disease_too:
                            st.session_state.disease_result = d_res
                        else:
                            st.session_state.disease_result = None

                        displayed_brain_age = primary_prediction
                        displayed_bag = primary_bag
                        displayed_direction = primary_direction

                        st.session_state.prediction_result = {
                            "subject_id": subject_id,
                            "chronological_age": float(chronological_age),
                            "age_source": age_source,
                            "primary_brain_age": primary_prediction,
                            "primary_bag": float(primary_bag),
                            "primary_direction": primary_direction,
                            "dense_age": dense_pred,
                            "swin_age": swin_pred,
                            "branch_disagreement": ba_res.get("branch_disagreement"),
                            "mni_ncc": ba_res.get("mni_ncc"),
                            "intensity_ks": unified.get("intensity_ks"),
                            "hist_harmonized": bool(unified.get("hist_harmonized", False)),
                            "reliability_tier": ba_res.get("reliability_tier"),
                            "reliability_color": ba_res.get("reliability_color"),
                            "reliability_note": ba_res.get("reliability_note"),
                            "bag_bias_corrected": ba_res.get("bag_bias_corrected"),
                            "brain_age_bias_corrected": ba_res.get("brain_age_bias_corrected"),
                            "sigma_age": ba_res.get("sigma_age"),
                            "normative_z": ba_res.get("normative_z"),
                            "ci95_half": ba_res.get("ci95_half"),
                            "ci95_low": ba_res.get("ci95_low"),
                            "ci95_high": ba_res.get("ci95_high"),
                            "normative_status": ba_res.get("normative_status"),
                            "aux_brain_age": None,
                            "aux_bag": None,
                            "brain_age": displayed_brain_age,
                            "bag": float(displayed_bag),
                            "direction": displayed_direction,
                            "split": subject_info.get("split", "N/A"),
                            "is_external": matched_info is None,
                            "is_harmonized_nifti": True,
                            "primary_model_label": "MNI-Harmonized Clinical Hybrid (3D DenseNet + 2.5D Swin)",
                            "gradcam_model_label": "Harmonized Primary 3D DenseNet",
                            "preprocessing_note": unified.get("preprocessing_note", ""),
                            "whole_head_detected": bool(unified.get("whole_head_detected", False)),
                            "disease_result": d_res if run_disease_too else None,
                        }

                        st.success("Analysis complete. Open the **Results** page to inspect.")

                    else:

                        # 1. Validate the uploaded MRI volume.
                        validate_mri_for_auxiliary(volume)

                        # 2. Primary Hybrid Model (live extraction directly from uploaded MRI).
                        with st.spinner("Running 3D DenseNet + 2.5D Swin-Tiny Hybrid Model..."):
                            primary_prediction, dense_pred, swin_pred = (
                                predict_brain_age_from_volume(volume)
                            )

                        primary_bag = primary_prediction - chronological_age
                        primary_direction = describe_bag(primary_bag)

                        # 3. Auxiliary 3D CNN and genuine 3D Grad-CAM.
                        aux_pred_age = None
                        cam_3d = None
                        grad_norm = None
                        saved_paths = {}

                        with st.spinner(
                            "Computing Auxiliary 3D CNN prediction and Grad-CAM..."
                        ):

                            try:
                                cam_mods = _get_torch_and_cam()
                                cam_3d, aux_pred_age, grad_norm = (
                                    cam_mods["compute_genuine_3d_gradcam"](volume)
                                )

                                st.session_state.cam_3d = cam_3d
                                st.session_state.aux_pred_age = aux_pred_age
                                st.session_state.grad_norm = grad_norm

                                saved_paths = cam_mods["render_and_save_gradcam_views"](
                                    volume,
                                    cam_3d,
                                    aux_pred_age,
                                    subject_id=subject_id
                                )

                                st.session_state.gradcam_paths = (
                                    saved_paths if isinstance(saved_paths, dict) else {}
                                )

                                axial_hd, heat_curve, alpha_map = cam_mods["compute_high_def_gradcam"](volume)
                                st.session_state.axial_hd = axial_hd
                                st.session_state.heat_curve = heat_curve
                                st.session_state.alpha_map = alpha_map
                                st.session_state["_cam_png_cache"] = {}
                                st.session_state["_cached_pdf"] = None

                            except Exception as cam_error:

                                st.session_state.cam_3d = None
                                st.session_state.aux_pred_age = None
                                st.session_state.grad_norm = None
                                st.session_state.gradcam_paths = {}
                                st.session_state.axial_hd = None
                                st.session_state.heat_curve = None
                                st.session_state.alpha_map = None
                                st.session_state.gradcam_error = str(cam_error)

                        # 4. Calculate the BAG for each model independently.
                        aux_bag = (
                            aux_pred_age - chronological_age
                            if aux_pred_age is not None
                            else None
                        )

                        # 5. Primary result is the main displayed result when
                        # available; otherwise display the auxiliary result.
                        displayed_brain_age = (
                            primary_prediction
                            if primary_prediction is not None
                            else aux_pred_age
                        )

                        displayed_bag = (
                            primary_bag
                            if primary_bag is not None
                            else aux_bag
                        )

                        if primary_prediction is not None:
                            displayed_direction = primary_direction
                        elif aux_bag is not None:
                            displayed_direction = describe_bag(aux_bag)
                        else:
                            displayed_direction = "No prediction available."

                        st.session_state.prediction_result = {
                            "subject_id": subject_id,
                            "chronological_age": float(chronological_age),
                            "age_source": age_source,
                            "primary_brain_age": (
                                float(primary_prediction)
                                if primary_prediction is not None else None
                            ),
                            "primary_bag": (
                                float(primary_bag)
                                if primary_bag is not None else None
                            ),
                            "primary_direction": primary_direction,
                            "aux_brain_age": (
                                float(aux_pred_age)
                                if aux_pred_age is not None else None
                            ),
                            "aux_bag": (
                                float(aux_bag)
                                if aux_bag is not None else None
                            ),
                            "brain_age": (
                                float(displayed_brain_age)
                                if displayed_brain_age is not None else None
                            ),
                            "bag": (
                                float(displayed_bag)
                                if displayed_bag is not None else None
                            ),
                            "direction": displayed_direction,
                            "split": subject_info.get("split", "N/A"),
                            "is_external": matched_info is None,
                            "is_harmonized_nifti": False,
                            "primary_model_label": "Primary Hybrid Model (3D DenseNet + 2.5D Swin)",
                            "gradcam_model_label": "Auxiliary 3D CNN",
                            "disease_result": None,
                        }

                        if aux_pred_age is None and primary_prediction is None:
                            st.warning(
                                "No prediction was produced. Check the Grad-CAM/"
                                "Auxiliary CNN error and model files on the Results page."
                            )
                        elif st.session_state.get("gradcam_error"):
                            st.warning(
                                "A brain-age prediction may be available, but "
                                "Grad-CAM generation failed. Open Results to see "
                                "the error details."
                            )
                        else:
                            st.success(
                                "Analysis complete. Open the **Results** page to inspect."
                            )

                except Exception as error:

                    st.error(f"Analysis failed:\n\n{error}")


# ============================================================
# RESULTS PAGE
# ============================================================

elif page == "Results":

    result = st.session_state.prediction_result
    volume = st.session_state.uploaded_volume

    subj_badge = f"Specimen: {result.get('subject_id', 'N/A')}" if result else "Awaiting Specimen"
    render_page_header(
        kicker="03 / Quantitative Neuroimaging Dossier",
        title="Brain Age Analysis & Attribution",
        subtitle="Review primary brain-age estimation, chronological comparison, brain-age gap, and 3D gradient attribution.",
        badge_text=subj_badge,
    )

    if result is None:

        render_empty_specimen_state(
            kicker="Specimen Buffer Empty",
            title="No Brain-Age Analysis Loaded",
            description="Ingest a 3D T1-weighted MRI volume (.nii, .nii.gz, or .npy) in the Acquisition Workstation to compute Brain Age, Normative Z-Scores, and 3D HiResCAM attribution.",
            button_key="results_empty_cta",
            on_cta_click=_navigate_to_upload,
        )

    else:

        # ----------------------------------------------------
        # TOP: AGE AND MODEL RESULTS
        # ----------------------------------------------------

        col_hdr_l, col_hdr_r = st.columns([3, 1])
        with col_hdr_l:
            st.html(
                """
                <div class="na-section-bar" style="margin-top:0.1rem;">
                  <h2>Brain Age Estimation Summary</h2>
                  <span class="na-section-meta">Primary Model Output</span>
                </div>
                """
            )
        with col_hdr_r:
            presentation_mode = st.toggle(
                "Presentation Dossier Mode",
                value=False,
                key="results_presentation_mode",
                help="Focus view emphasizing primary brain-age metrics and attribution plates.",
            )

        is_hba = bool(result.get("is_harmonized_nifti", False))
        primary_val = result.get("primary_brain_age")

        if primary_val is not None:
            primary_display = f"{float(primary_val):.2f} years"
            if is_hba:
                primary_sub = ""
            else:
                primary_sub = "Primary Hybrid Model (3D DenseNet + 2.5D Swin | Test MAE ±4.8y)"
        elif result.get("aux_brain_age") is not None:
            primary_display = f"{float(result['aux_brain_age']):.2f} years"
            primary_sub = "Auxiliary 3D CNN fallback"
        else:
            primary_display = "Unavailable"
            primary_sub = "Requires valid 3D MRI volume"

        bag_numeric_for_ui = None
        if result.get("primary_bag") is not None:
            if is_hba and result.get("bag_bias_corrected") is not None:
                bag_numeric_for_ui = float(result["bag_bias_corrected"])
                active_bag_str = f"{bag_numeric_for_ui:+.2f} years"
                bag_sub_str = ""
            else:
                bag_numeric_for_ui = float(result["primary_bag"])
                active_bag_str = f"{bag_numeric_for_ui:+.2f} years"
                bag_sub_str = "Brain age − person's age"
        elif result.get("aux_bag") is not None:
            bag_numeric_for_ui = float(result["aux_bag"])
            active_bag_str = f"{bag_numeric_for_ui:+.2f} years"
            bag_sub_str = "Brain age − person's age"
        else:
            active_bag_str = "N/A"
            bag_sub_str = "Brain age − person's age"

        render_results_hero_kpis(
            chrono_age=float(result["chronological_age"]),
            age_source=str(result.get("age_source", "Age source not recorded")),
            primary_display=primary_display,
            primary_sub=primary_sub,
            active_bag_str=active_bag_str,
            bag_sub_str=bag_sub_str,
            bag_numeric=bag_numeric_for_ui,
        )

        # ----------------------------------------------------
        # MIDDLE: GENUINE 3D GRAD-CAM (Clean Results View)
        # ----------------------------------------------------

        with st.container(border=True):

            st.subheader(
                "Primary 3D DenseNet HiResCAM Explainability"
                if is_hba
                else "Auxiliary 3D CNN Grad-CAM Explainability"
            )

            refresh_label = (
                "Generate / Refresh Harmonized 3D DenseNet Grad-CAM"
                if is_hba
                else "Generate / Refresh Auxiliary 3D CNN Grad-CAM"
            )
            if volume is not None and st.button(
                refresh_label,
                key="btn_generate_gradcam_results"
            ):
                with st.spinner("Generating 3D Grad-CAM heatmap..."):
                    try:
                        if is_hba and HARMONIZED_BA_AVAILABLE:
                            hm_mod = _get_harmonized_ba_module()
                            aligned_vol = st.session_state.get("harmonized_aligned_128")
                            if aligned_vol is None:
                                aligned_vol = volume
                            ba_out = hm_mod["predict_harmonized_brain_age_from_aligned128"](
                                aligned_vol,
                                load_harmonized_ba_model_cached(),
                                compute_cam=True,
                            )
                            cam_3d = ba_out["cam_128"]
                            grad_norm = ba_out["grad_norm"]
                            gv = hm_mod["render_harmonized_ba_gradcam_views"](
                                aligned_vol,
                                cam_3d,
                                ba_out["hybrid_age"],
                                subject_id=result.get("subject_id", "Subject"),
                            )
                            st.session_state.cam_3d = cam_3d
                            st.session_state.aux_pred_age = None
                            st.session_state.grad_norm = grad_norm
                            st.session_state.gradcam_paths = {
                                k: gv[k] for k in ("axial", "coronal", "sagittal", "triplanar") if k in gv
                            }
                            st.session_state.gradcam_slices = gv.get("slices")
                            st.session_state.axial_hd = gv.get("axial_hd")
                            st.session_state.heat_curve = gv.get("heat_curve")
                            st.session_state.alpha_map = gv.get("alpha_map")
                            st.session_state["_cam_png_cache"] = {}
                            st.session_state["_cached_pdf"] = None
                            st.session_state.gradcam_error = None
                        else:
                            cam_mods = _get_torch_and_cam()
                            cam_3d, aux_pred_age, grad_norm = cam_mods["compute_genuine_3d_gradcam"](volume)
                            saved_paths = cam_mods["render_and_save_gradcam_views"](
                                volume,
                                cam_3d,
                                aux_pred_age,
                                subject_id=result.get("subject_id", "Subject")
                            )
                            axial_hd, heat_curve, alpha_map = cam_mods["compute_high_def_gradcam"](volume)
                            st.session_state.cam_3d = cam_3d
                            st.session_state.aux_pred_age = aux_pred_age
                            st.session_state.grad_norm = grad_norm
                            st.session_state.gradcam_paths = saved_paths if isinstance(saved_paths, dict) else {}
                            st.session_state.axial_hd = axial_hd
                            st.session_state.heat_curve = heat_curve
                            st.session_state.alpha_map = alpha_map
                            st.session_state["_cam_png_cache"] = {}
                            st.session_state["_cached_pdf"] = None
                            st.session_state.gradcam_error = None
                    except Exception as cam_error:
                        st.session_state.gradcam_error = str(cam_error)

            if st.session_state.get("gradcam_error"):

                st.error(
                    "Grad-CAM calculation or rendering failed: "
                    f"{st.session_state.gradcam_error}"
                )

            paths = st.session_state.get("gradcam_paths", {})
            cam_3d = st.session_state.get("cam_3d")

            if volume is not None and cam_3d is not None:
                plt = _get_plt()
                cam_png_cache = st.session_state.setdefault("_cam_png_cache", {})
                cam_sig = (
                    str(result.get("subject_id", "")),
                    str(st.session_state.get("grad_norm")),
                    bool(is_hba),
                    tuple(int(d) for d in cam_3d.shape),
                )

                tab_hd, tab_triplanar, tab_axial, tab_coronal, tab_sagittal, tab_explorer = st.tabs([
                    "Original MRI vs Grad-CAM (Axial)",
                    "Tri-Planar View (All 3)",
                    "Axial View",
                    "Coronal View",
                    "Sagittal View",
                    "Interactive 3D Slice Explorer",
                ])

                with tab_hd:
                    axial_hd = st.session_state.get("axial_hd")
                    heat_curve = st.session_state.get("heat_curve")
                    alpha_map = st.session_state.get("alpha_map")
                    if (axial_hd is None or heat_curve is None or alpha_map is None) and not is_hba:
                        cam_mods = _get_torch_and_cam()
                        axial_hd, heat_curve, alpha_map = cam_mods["compute_high_def_gradcam"](volume)
                        st.session_state.axial_hd = axial_hd
                        st.session_state.heat_curve = heat_curve
                        st.session_state.alpha_map = alpha_map
                    if axial_hd is not None and heat_curve is not None and alpha_map is not None:
                        hd_key = ("hd", cam_sig)
                        if hd_key not in cam_png_cache:
                            cam_mods = _get_torch_and_cam()
                            fig_hd = cam_mods["create_high_def_gradcam_figure"](
                                axial_hd,
                                heat_curve,
                                alpha_map,
                                aux_pred_age=None,
                                suptitle=(
                                    "Harmonized Primary 3D DenseNet Grad-CAM – explains the MNI-harmonized brain-age prediction."
                                    if is_hba
                                    else None
                                ),
                                lr_labels=("L", "R") if is_hba else ("R", "L"),
                            )
                            cam_png_cache[hd_key] = _fig_to_png_bytes(fig_hd, dpi=150)
                        st.image(cam_png_cache[hd_key], width="stretch")
                    else:
                        st.info("Click Refresh Grad-CAM above to generate the high-definition Axial overlay.")

                cam_caption_prefix = (
                    "Harmonized Primary 3D DenseNet HiResCAM"
                    if is_hba
                    else "Auxiliary 3D CNN Grad-CAM"
                )
                active_slices = st.session_state.get("gradcam_slices") if is_hba else None

                def _render_cached_plane(plane_name: str, fallback_caption: str, missing_msg: str):
                    if volume.ndim == 3 and cam_3d.shape == volume.shape:
                        pkey = (plane_name, cam_sig, tuple(active_slices) if active_slices else None)
                        if pkey not in cam_png_cache:
                            fig_p = create_dark_gradcam_figure(
                                volume,
                                cam_3d,
                                plane=plane_name,
                                is_ras=is_hba,
                                slices=active_slices,
                                title_prefix=cam_caption_prefix,
                            )
                            cam_png_cache[pkey] = _fig_to_png_bytes(fig_p, dpi=150)
                        st.image(cam_png_cache[pkey], width="stretch")
                    elif paths.get(plane_name) and os.path.exists(paths[plane_name]):
                        st.image(paths[plane_name], caption=fallback_caption, width="stretch")
                    else:
                        st.info(missing_msg)

                with tab_triplanar:
                    _render_cached_plane(
                        "triplanar",
                        f"{cam_caption_prefix} — Axial, Coronal, and Sagittal Views",
                        "Tri-planar Grad-CAM view is generated alongside prediction.",
                    )

                with tab_axial:
                    _render_cached_plane(
                        "axial",
                        f"Axial — {cam_caption_prefix}",
                        "Axial Grad-CAM image is displayed in the Tri-Planar and High-Def tabs.",
                    )

                with tab_coronal:
                    _render_cached_plane(
                        "coronal",
                        f"Coronal — {cam_caption_prefix}",
                        "Coronal Grad-CAM image is displayed in the Tri-Planar tab.",
                    )

                with tab_sagittal:
                    _render_cached_plane(
                        "sagittal",
                        f"Sagittal — {cam_caption_prefix}",
                        "Sagittal Grad-CAM image is displayed in the Tri-Planar tab.",
                    )

                with tab_explorer:
                    if volume.ndim == 3 and cam_3d.shape == volume.shape:
                        dx, dy, dz = volume.shape
                        def_z = int(active_slices[0]) if active_slices else dz // 2
                        def_y = int(active_slices[1]) if active_slices else (dy // 2 if is_hba else int(round(dy * 0.55)))
                        def_x = int(active_slices[2]) if active_slices else dx // 2
                        c_s1, c_s2, c_s3, c_s4 = st.columns(4)
                        z_sl = c_s1.slider("Axial Z", 0, dz - 1, min(max(def_z, 0), dz - 1), key="exp_z_slice")
                        y_sl = c_s2.slider("Coronal Y", 0, dy - 1, min(max(def_y, 0), dy - 1), key="exp_y_slice")
                        x_sl = c_s3.slider("Sagittal X", 0, dx - 1, min(max(def_x, 0), dx - 1), key="exp_x_slice")
                        op_sl = c_s4.slider("Heatmap Opacity", 0.0, 0.90, 0.72, step=0.05, key="exp_cam_opacity")
                        fig_exp = create_dark_gradcam_figure(
                            volume,
                            cam_3d,
                            plane="triplanar",
                            is_ras=is_hba,
                            slices=(z_sl, y_sl, x_sl),
                            opacity=op_sl,
                            title_prefix=cam_caption_prefix,
                        )
                        st.pyplot(fig_exp, clear_figure=True, width="stretch")
                        plt.close(fig_exp)
                    else:
                        st.info("Interactive 3D slice exploration requires a matched 3D MRI and attribution volume.")

            elif volume is not None:

                st.subheader("MRI Scan Preview")

                plt = _get_plt()
                figure = create_mri_figure(
                    volume,
                    is_ras=is_hba,
                    zooms=st.session_state.get("uploaded_zooms"),
                    slices=st.session_state.get("gradcam_slices") if is_hba else None,
                )
                st.pyplot(figure, clear_figure=True)
                plt.close(figure)

                if not st.session_state.get("gradcam_error"):
                    st.info(
                        "Grad-CAM output is not available for this result."
                    )

            else:

                st.info(
                    "No MRI preview is available. Upload a scan to display its slices."
                )

        # ----------------------------------------------------
        # BOTTOM: RESET ACTION ONLY (Report is in Download Report)
        # ----------------------------------------------------

        if st.button(
            "Reset & Try Another Scan",
            width="stretch"
        ):
            reset_analysis_state()


# ============================================================
# DISEASE SCREENING PAGE (RESEARCH PROTOTYPE)
# ============================================================

elif page == "Disease Screening":

    render_page_header(
        kicker="04 / Multi-Pathology Classification",
        title="5-Class Disease Screening",
        subtitle="Dual-stream MNI152 classification across Healthy, Alzheimer's Disease (AD), Mild Cognitive Impairment (MCI), Parkinson's Disease (PD), and Brain Tumor.",
        badge_text="MV96 Five-View SVC · Research Test Accuracy: 74.05%",
    )

    render_disease_workstation_header()

    if not DISEASE_MODULE_AVAILABLE:
        st.error("Disease screening scripts/checkpoints could not be loaded.")
    else:
        def _run_disease_upload(raw_b: bytes, fn_str: str):
            dm_mod = _get_disease_module()
            d_assets = load_disease_model_cached()
            fn_low = fn_str.lower()
            if fn_low.endswith(".npy"):
                return dm_mod["predict_disease_from_npy_bytes"](
                    raw_b, fn_str, preloaded_assets=d_assets, compute_cam=False
                )
            return dm_mod["predict_disease_from_nifti_bytes"](
                raw_b, fn_str, preloaded_assets=d_assets, compute_cam=False
            )

        direct_file = st.file_uploader(
            "Choose MRI file (.nii, .nii.gz, .npy)",
            type=["nii", "gz", "npy"],
            key="disease_direct_uploader"
        )
        if direct_file is not None:
            dfn = direct_file.name
            if not dfn.lower().endswith((".nii", ".nii.gz", ".npy")):
                st.error("Please upload a `.nii`, `.nii.gz`, or `.npy` brain MRI.")
            else:
                direct_file.seek(0)
                raw_b = direct_file.read()
                file_sig = f"{dfn}::{len(raw_b)}"
                if st.session_state.get("last_loaded_file_sig") != file_sig:
                    st.session_state.prediction_result = None
                    st.session_state.cam_3d = None
                    st.session_state.aux_pred_age = None
                    st.session_state.grad_norm = None
                    st.session_state.gradcam_paths = {}
                    st.session_state.gradcam_slices = None
                    st.session_state.gradcam_error = None
                    st.session_state.axial_hd = None
                    st.session_state.heat_curve = None
                    st.session_state.alpha_map = None
                    st.session_state.harmonized_aligned_128 = None
                    st.session_state.disease_result = None
                    st.session_state.disease_error = None
                    st.session_state.uploaded_volume = None
                    st.session_state.last_loaded_file_sig = file_sig
                st.session_state.uploaded_raw_bytes = raw_b
                st.session_state.uploaded_filename = dfn
                if st.button("Run Disease Screening", type="primary", key="btn_run_direct_dc"):
                    with st.spinner("Running 5-class disease screening..."):
                        try:
                            d_out = _run_disease_upload(raw_b, dfn)
                            st.session_state.disease_result = d_out
                            st.session_state.harmonized_aligned_128 = d_out.get("aligned_128")
                            st.session_state.uploaded_volume = d_out.get("aligned_128")
                            st.session_state.disease_error = None
                        except Exception as exc:
                            st.session_state.disease_result = None
                            st.session_state.disease_error = str(exc)
        else:
            cur_fn = st.session_state.get("uploaded_filename")
            cur_bytes = st.session_state.get("uploaded_raw_bytes")
            if (
                cur_bytes is not None
                and cur_fn
                and str(cur_fn).lower().endswith((".nii", ".nii.gz", ".npy"))
                and st.session_state.disease_result is None
            ):
                if st.button("Run Disease Screening on Uploaded MRI", type="primary", key="btn_run_session_dc"):
                    with st.spinner("Running 5-class disease screening..."):
                        try:
                            d_out = _run_disease_upload(cur_bytes, cur_fn)
                            st.session_state.disease_result = d_out
                            st.session_state.harmonized_aligned_128 = d_out.get("aligned_128")
                            st.session_state.uploaded_volume = d_out.get("aligned_128")
                            st.session_state.disease_error = None
                        except Exception as exc:
                            st.session_state.disease_result = None
                            st.session_state.disease_error = str(exc)

        if st.session_state.get("disease_error"):
            st.error(f"Disease Screening Error: {st.session_state.disease_error}")

        DISEASE_FULL_NAMES = {
            "Healthy": "Healthy",
            "AD": "Alzheimer's Disease",
            "MCI": "Mild Cognitive Impairment",
            "PD": "Parkinson's Disease",
            "Tumor": "Brain Tumor",
        }

        d_res = st.session_state.get("disease_result")
        if d_res is not None:
            st.markdown(
                """
                <div class="na-section-bar">
                  <h2>Disease Screening Result</h2>
                  <span class="na-section-meta">Highest-Scoring Output</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            render_disease_probability_matrix(d_res, DISEASE_FULL_NAMES)
            active_dc_model = str(d_res.get("model_used", "5_MV96_FT896_MorphV2_SVC"))
            if d_res.get("is_fallback"):
                st.warning(f"Active Classifier Fallback: {active_dc_model}")
            else:
                st.caption(f"Active Screening Classifier: `{active_dc_model}` (96³ + 5 Anatomical Tri-Planar Views + MorphV2 RBF-SVC)")

            aligned_vol = d_res.get("aligned_128")
            if aligned_vol is None:
                aligned_vol = st.session_state.get("harmonized_aligned_128")
            if aligned_vol is not None:
                with st.expander("Inspect MNI-Harmonized Screening Input (Tri-Planar 128³)", expanded=False):
                    d_prev_key = ("disease_prev", str(st.session_state.get("uploaded_filename")), tuple(int(d) for d in aligned_vol.shape))
                    d_cache = st.session_state.setdefault("_preview_png_cache", {})
                    if d_prev_key not in d_cache:
                        fig_d = create_mri_figure(aligned_vol, is_ras=True, zooms=(1.0, 1.0, 1.0))
                        d_cache[d_prev_key] = _fig_to_png_bytes(fig_d, dpi=140)
                    st.image(d_cache[d_prev_key], width="stretch")

            st.html(
                """
                <div style="background:#101010; border:1px solid #272420; border-left:2.5px solid #B58A59; border-radius:3px; padding:0.95rem 1.15rem; margin:0.75rem 0 0.65rem 0;">
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.64rem; letter-spacing:0.14em; text-transform:uppercase; color:#B58A59; margin-bottom:0.45rem;">
                    Precautions &amp; Brain Health Recommendations
                  </div>
                  <ul style="margin:0; padding-left:1.15rem; font-size:0.86rem; line-height:1.55; color:#E8E0D3;">
                    <li>Practice meditation and relaxation techniques to reduce stress.</li>
                    <li>Maintain a consistent sleep schedule and get adequate rest.</li>
                    <li>Keep your brain active through reading, puzzles and learning new skills.</li>
                    <li>Attend regular health checkups and seek professional advice if you notice persistent memory or neurological concerns.</li>
                  </ul>
                </div>
                """
            )


# ============================================================
# DOWNLOAD REPORT PAGE
# ============================================================

elif page == "Download Report":

    render_page_header(
        kicker="05 / Archival Research Dossier",
        title="Download Research Report",
        subtitle="Preview the compiled specimen summary and export an A4 ReportLab PDF containing model estimates, normative Z-scores, and neuroimaging plates.",
        badge_text="A4 PDF · ReportLab",
    )

    result = st.session_state.prediction_result

    if result is None:

        render_empty_specimen_state(
            kicker="Archival Report Unavailable",
            title="Complete an MRI Analysis First",
            description="Once Brain Age and optional Disease Screening metrics have been computed, this archive compiles an A4 ReportLab PDF dossier with tri-planar neuroimaging plates.",
            button_key="report_empty_cta",
            on_cta_click=_navigate_to_upload,
        )

    else:

        d_res_preview = result.get("disease_result") or st.session_state.get("disease_result")
        comp_preview = assess_composite_brain_health(
            result.get("primary_bag") if result.get("primary_bag") is not None else result.get("bag"),
            disease_result=d_res_preview,
            is_harmonized=bool(result.get("is_harmonized_nifti", False)),
            bag_corrected=result.get("bag_bias_corrected"),
            normative_z=result.get("normative_z"),
            sigma_age=result.get("sigma_age"),
            reliability_tier=result.get("reliability_tier"),
        )
        render_report_dossier_preview(result, d_res_preview, comp_preview)

        if not REPORTLAB_AVAILABLE:

            st.error(
                "The PDF dependency ReportLab is not installed "
                "in this Python environment."
            )

            st.code(
                "python -m pip install reportlab",
                language="powershell"
            )

        else:

            try:
                pdf_sig = (
                    str(result.get("subject_id")),
                    str(st.session_state.get("uploaded_filename")),
                    str(result.get("primary_brain_age")),
                    str(result.get("bag_bias_corrected")),
                    str((d_res_preview or {}).get("predicted_class")),
                    bool((st.session_state.get("gradcam_paths") or {}).get("triplanar")),
                )
                cached_pdf = st.session_state.get("_cached_pdf")
                if isinstance(cached_pdf, tuple) and len(cached_pdf) == 2 and cached_pdf[0] == pdf_sig:
                    pdf_bytes = cached_pdf[1]
                else:
                    pdf_bytes = generate_pdf_report(
                        result,
                        volume=st.session_state.uploaded_volume,
                        uploaded_filename=st.session_state.uploaded_filename
                    )
                    st.session_state["_cached_pdf"] = (pdf_sig, pdf_bytes)

                st.success("Research demonstration PDF is compiled and ready for export.")

                st.download_button(
                    label="Download NeuroAgeAI PDF Report",
                    data=pdf_bytes,
                    file_name=f"{result['subject_id']}_NeuroAgeAI_Report.pdf",
                    mime="application/pdf",
                    type="primary"
                )

            except Exception as error:

                st.error(f"Could not generate PDF report: {error}")
