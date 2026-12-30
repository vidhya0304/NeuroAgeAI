"""
NeuroAgeAI — Genuine 3D Grad-CAM Explainability Engine
Target Model: Auxiliary 3D Spatial CNN (auxiliary_spatial_cnn.pth)
Scientifically genuine gradient-based feature attribution using PyTorch hooks.
Explains the auxiliary 3D CNN brain-age prediction across Axial, Coronal, and Sagittal planes.
"""

from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT_DIR = Path(__file__).resolve().parent.parent
CKPT_DEFAULT = ROOT_DIR / "results" / "spatial_explainability_auxiliary" / "auxiliary_spatial_cnn.pth"
OUTPUT_DIR_DEFAULT = ROOT_DIR / "results" / "gradcam_outputs"


def _normalize_volume_for_display(volume: np.ndarray) -> np.ndarray:
    """Normalize MRI intensities using the same 1st–99th percentile rule as app.py."""
    vol = np.asarray(volume, dtype=np.float32)
    vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)
    if vol.ndim != 3:
        raise ValueError(f"Expected a 3D MRI volume, received shape {vol.shape}")
    p1, p99 = np.percentile(vol, [1, 99])
    if p99 <= p1:
        return np.zeros_like(vol, dtype=np.float32)
    return np.clip((vol - p1) / (p99 - p1), 0.0, 1.0)


def _extract_aligned_views(
    volume: np.ndarray, cam_3d: np.ndarray
) -> list[tuple[str, np.ndarray, np.ndarray, str]]:
    """Extract identical center slices and rotations for MRI and Grad-CAM."""
    vol = np.asarray(volume, dtype=np.float32)
    cam = np.asarray(cam_3d, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"Expected a 3D MRI volume, received shape {vol.shape}")
    if cam.shape != vol.shape:
        raise ValueError(f"MRI and Grad-CAM shapes differ: {vol.shape} vs {cam.shape}")

    vol_disp = _normalize_volume_for_display(vol)
    cam = np.nan_to_num(cam, nan=0.0, posinf=0.0, neginf=0.0)
    cam_min, cam_max = float(cam.min()), float(cam.max())
    if cam_max > cam_min:
        cam = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam = np.zeros_like(cam, dtype=np.float32)

    x, y, z = vol.shape
    y_ax = min(y - 1, max(0, int(round(y * 0.55))))
    x_cor = x // 2
    z_sag = z // 2

    # Anatomically aligned orthogonal planes for preprocessed (128, 128, 128) MRI volumes:
    # Axial = Axis 1 (top-down brain), Coronal = Axis 0 (rot90 k=2), Sagittal = Axis 2 (rot90 k=1)
    axial_mri = vol_disp[:, y_ax, :]
    axial_cam = cam[:, y_ax, :]
    coronal_mri = np.rot90(vol_disp[x_cor, :, :], k=2)
    coronal_cam = np.rot90(cam[x_cor, :, :], k=2)
    sagittal_mri = np.rot90(vol_disp[:, :, z_sag], k=1)
    sagittal_cam = np.rot90(cam[:, :, z_sag], k=1)

    return [
        ("axial", axial_mri, axial_cam, f"Axial View (Y = {y_ax})"),
        ("coronal", coronal_mri, coronal_cam, f"Coronal View (X = {x_cor})"),
        ("sagittal", sagittal_mri, sagittal_cam, f"Sagittal View (Z = {z_sag})"),
    ]


# ============================================================
# 1. AUXILIARY 3D SPATIAL CNN ARCHITECTURE
# ============================================================

class AuxiliarySpatialBrainAgeCNN(nn.Module):
    """
    Exact architecture of the auxiliary 3D CNN trained for spatial explainability.
    Input: [B, 1, 48, 48, 48]
    Final Conv Layer: features[12] (Conv3d 32 -> 48)
    Output: Predicted brain age (scalar)
    """
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=3, padding=1, bias=False),  # 0
            nn.BatchNorm3d(8),                                       # 1
            nn.ReLU(inplace=False),                                  # 2 (non-inplace for safe gradient hooks)
            nn.MaxPool3d(2, 2),                                      # 3
            nn.Conv3d(8, 16, kernel_size=3, padding=1, bias=False), # 4
            nn.BatchNorm3d(16),                                      # 5
            nn.ReLU(inplace=False),                                  # 6
            nn.MaxPool3d(2, 2),                                      # 7
            nn.Conv3d(16, 32, kernel_size=3, padding=1, bias=False),# 8
            nn.BatchNorm3d(32),                                      # 9
            nn.ReLU(inplace=False),                                  # 10
            nn.MaxPool3d(2, 2),                                      # 11
            nn.Conv3d(32, 48, kernel_size=3, padding=1, bias=False),# 12 -> FINAL CONV LAYER
            nn.BatchNorm3d(48),                                      # 13
            nn.ReLU(inplace=False),                                  # 14
            nn.AdaptiveAvgPool3d((1, 1, 1)),                         # 15
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),                                            # 0
            nn.Linear(48, 32),                                       # 1
            nn.ReLU(inplace=False),                                  # 2
            nn.Dropout(p=0.2),                                       # 3
            nn.Linear(32, 1),                                        # 4
        )

    def forward(self, x):
        feat = self.features(x)
        out = self.regressor(feat)
        return out.squeeze(-1)


def load_auxiliary_spatial_cnn(checkpoint_path: str | Path | None = None, device: str = "cpu") -> AuxiliarySpatialBrainAgeCNN:
    """
    Loads trained weights from auxiliary_spatial_cnn.pth.
    Raises FileNotFoundError if checkpoint is missing.
    """
    ckpt_path = Path(checkpoint_path) if checkpoint_path else CKPT_DEFAULT
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Auxiliary CNN checkpoint not found at: {ckpt_path}")

    model = AuxiliarySpatialBrainAgeCNN().to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


# ============================================================
# 2. GENUINE GRADIENT-BASED 3D GRAD-CAM CALCULATION
# ============================================================

def compute_genuine_3d_gradcam(
    volume: np.ndarray,
    checkpoint_path: str | Path | None = None,
    device: str = "cpu"
) -> tuple[np.ndarray, float, float]:
    """
    Computes genuine 3D Grad-CAM using PyTorch forward and backward hooks.
    
    Returns:
        cam_3d_norm: np.ndarray [D, H, W] normalized in [0, 1]
        aux_pred_age: float, predicted brain age from auxiliary CNN
        grad_norm: float, L2 norm of the captured gradients (confirms gradient calculation)
    """
    vol = np.asarray(volume, dtype=np.float32)
    vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)

    # Ensure 3D shape
    if vol.ndim == 2:
        vol = np.repeat(vol[np.newaxis, :, :], 16, axis=0)
    elif vol.ndim > 3:
        vol = vol.squeeze()

    orig_shape = vol.shape

    # Z-score normalization for model input (zero mean, unit variance matching training)
    vol_norm = (vol - vol.mean()) / (vol.std() + 1e-8)

    model = load_auxiliary_spatial_cnn(checkpoint_path, device=device)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(module, inp, out):
        activations.append(out)

    def bwd_hook(module, grad_inp, grad_out):
        gradients.append(grad_out[0])

    # Target final convolutional layer: features[12]
    target_conv = model.features[12]
    h_fwd = target_conv.register_forward_hook(fwd_hook)
    h_bwd = target_conv.register_full_backward_hook(bwd_hook)

    try:
        t_vol = torch.from_numpy(vol_norm).unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, D, H, W)

        # Auxiliary model expects (48, 48, 48)
        if t_vol.shape[2:] != (48, 48, 48):
            t_in = torch.nn.functional.interpolate(
                t_vol, size=(48, 48, 48), mode="trilinear", align_corners=False
            )
        else:
            t_in = t_vol

        t_in.requires_grad_(True)
        model.zero_grad()

        # Forward pass: predict auxiliary brain age
        pred_age = model(t_in)
        aux_pred_age = float(pred_age.item())

        # Backward pass: compute actual gradients d(pred_age) / d(A^k)
        pred_age.backward()

        if not activations or not gradients:
            raise RuntimeError("Failed to capture forward activations or backward gradients from features[12].")

        act = activations[0]  # Shape: (1, 48, D', H', W')
        grad = gradients[0]   # Shape: (1, 48, D', H', W')

        grad_norm = float(grad.norm().item())
        if grad_norm == 0.0:
            raise RuntimeError("Gradients are all zero. Backward propagation failed.")

        # Importance weights alpha_k via Global Average Pooling of gradients
        alpha = torch.mean(grad, dim=(2, 3, 4), keepdim=True)  # Shape: (1, 48, 1, 1, 1)

        # Weighted combination of feature maps
        cam_3d = torch.sum(alpha * act, dim=1, keepdim=True)    # Shape: (1, 1, D', H', W')

        # ReLU: retain only features that positively drive the predicted brain age
        cam_3d = torch.relu(cam_3d)

        # Trilinear interpolation back to original MRI volume dimensions
        cam_upsampled = torch.nn.functional.interpolate(
            cam_3d, size=orig_shape, mode="trilinear", align_corners=False
        )
        cam_np = cam_upsampled.squeeze().detach().cpu().numpy()

        # Normalize heatmap to [0, 1]
        c_min, c_max = cam_np.min(), cam_np.max()
        if c_max > c_min:
            cam_norm = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_norm = np.zeros_like(cam_np)

        return cam_norm, aux_pred_age, grad_norm

    finally:
        h_fwd.remove()
        h_bwd.remove()


# ============================================================
# 3. RENDERING AND SAVING TRI-PLANAR VIEWS (AXIAL, CORONAL, SAGITTAL)
# ============================================================

def render_and_save_gradcam_views(
    volume: np.ndarray,
    cam_3d: np.ndarray,
    aux_pred_age: float,
    subject_id: str = "Subject",
    output_dir: str | Path | None = None
) -> dict[str, str]:
    """
    Renders and saves:
      1. Axial Grad-CAM
      2. Coronal Grad-CAM
      3. Sagittal Grad-CAM
      4. Combined Tri-Planar Benchmark Grid
    to output_dir (default: results/gradcam_outputs).
    
    Returns dictionary mapping view name -> absolute file path.
    """
    out_dir = Path(output_dir) if output_dir else OUTPUT_DIR_DEFAULT
    out_dir.mkdir(parents=True, exist_ok=True)

    views = _extract_aligned_views(volume, cam_3d)

    saved_paths: dict[str, str] = {}

    # Save individual plane figures
    for name, mri_sl, cam_sl, title in views:
        fig, ax = plt.subplots(figsize=(6, 6), facecolor="#101010", dpi=200)
        ax.set_facecolor("#080808")
        ax.imshow(mri_sl, cmap="gray")

        alpha_map = np.clip(cam_sl * 0.75, 0.0, 0.70)
        alpha_map = np.where(cam_sl < 0.10, 0.0, alpha_map)

        im = ax.imshow(cam_sl, cmap="jet", alpha=alpha_map, vmin=0.10, vmax=1.0)
        ax.set_title(
            f"Auxiliary 3D CNN Grad-CAM — {title}\nPredicted Age: {aux_pred_age:.2f} yrs",
            fontsize=11, fontweight="bold", color="#E8E0D3", pad=8
        )
        ax.axis("off")

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Gradient Attribution Intensity", fontsize=9, fontweight="bold", color="#E8E0D3")
        cbar.ax.tick_params(labelsize=8.5, colors="#8D877D")
        cbar.outline.set_edgecolor("#2E2A24")

        out_path = out_dir / f"{subject_id}_{name}_gradcam.png"
        fig.tight_layout()
        fig.savefig(out_path, bbox_inches="tight", dpi=200)
        plt.close(fig)
        saved_paths[name] = str(out_path)

    # Save Combined Tri-Planar figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="#101010", dpi=200)
    for ax, (name, mri_sl, cam_sl, title) in zip(axes, views):
        ax.set_facecolor("#080808")
        ax.imshow(mri_sl, cmap="gray")
        alpha_map = np.clip(cam_sl * 0.75, 0.0, 0.70)
        alpha_map = np.where(cam_sl < 0.10, 0.0, alpha_map)
        im = ax.imshow(cam_sl, cmap="jet", alpha=alpha_map, vmin=0.10, vmax=1.0)
        ax.set_title(title, fontsize=12, fontweight="bold", color="#C7AA78", pad=8)
        ax.axis("off")

    fig.suptitle(
        f"Auxiliary 3D CNN Grad-CAM – explains the auxiliary model's brain-age prediction.\n"
        f"Subject: {subject_id} | Auxiliary Predicted Age: {aux_pred_age:.2f} yrs",
        fontsize=12, fontweight="bold", color="#E8E0D3", y=0.98
    )
    fig.subplots_adjust(right=0.88, top=0.86, wspace=0.15)
    cbar_ax = fig.add_axes([0.90, 0.18, 0.015, 0.62])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Gradient Attribution Intensity", fontsize=10, fontweight="bold", color="#E8E0D3")
    cbar.ax.tick_params(labelsize=8.5, colors="#8D877D")
    cbar.outline.set_edgecolor("#2E2A24")

    tri_path = out_dir / f"{subject_id}_triplanar_gradcam.png"
    fig.savefig(tri_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    saved_paths["triplanar"] = str(tri_path)

    return saved_paths


# ============================================================
# 4. STREAMLIT & PDF COMPATIBILITY WRAPPERS
# ============================================================

def compute_high_def_gradcam(
    volume: np.ndarray,
    checkpoint_path: str | Path | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes genuine 3D Grad-CAM and extracts high-definition central axial slice.
    Returns:
        axial_mri_hd: [512, 512] normalized [0, 1]
        axial_cam_hd: [512, 512] normalized attribution [0, 1]
        alpha_map: [512, 512] opacity map [0, 0.75]
    """
    import scipy.ndimage as ndi

    cam_3d, aux_pred_age, grad_norm = compute_genuine_3d_gradcam(
        volume, checkpoint_path=checkpoint_path
    )

    views = _extract_aligned_views(volume, cam_3d)
    _, axial_mri, axial_cam, _ = views[0]

    # Resize to 512x512 for high-definition display
    TARGET = 512
    if axial_mri.shape != (TARGET, TARGET):
        zy = TARGET / axial_mri.shape[0]
        zx = TARGET / axial_mri.shape[1]
        axial_mri_hd = np.clip(ndi.zoom(axial_mri, (zy, zx), order=2), 0.0, 1.0)
        axial_cam_hd = np.clip(ndi.zoom(axial_cam, (zy, zx), order=2), 0.0, 1.0)
    else:
        axial_mri_hd = axial_mri
        axial_cam_hd = axial_cam

    alpha_map = np.clip(axial_cam_hd * 0.75, 0.0, 0.70)
    alpha_map = np.where(axial_cam_hd < 0.10, 0.0, alpha_map)

    return axial_mri_hd, axial_cam_hd, alpha_map


def create_high_def_gradcam_figure(
    axial_hd: np.ndarray,
    heat_curve: np.ndarray,
    alpha_map: np.ndarray,
    aux_pred_age: float | None = None,
    suptitle: str | None = None,
    lr_labels: tuple[str, str] = ("R", "L"),
) -> plt.Figure:
    """
    Renders publication-grade side-by-side figure with accurate model attribution caption.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.8), facecolor="#101010", dpi=200)

    for ax in axes:
        ax.set_facecolor("#080808")
        ax.text(0.5, 0.96, "Anterior (A)", color="#C7AA78", fontsize=8.5, fontweight="bold",
                ha="center", va="top", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#171717", edgecolor="#B58A59", alpha=0.92))
        ax.text(0.5, 0.04, "Posterior (P)", color="#C7AA78", fontsize=8.5, fontweight="bold",
                ha="center", va="bottom", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#171717", edgecolor="#B58A59", alpha=0.92))
        ax.text(0.03, 0.5, lr_labels[0], color="#C7AA78", fontsize=9.5, fontweight="bold",
                ha="left", va="center", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#171717", edgecolor="#B58A59", alpha=0.92))
        ax.text(0.97, 0.5, lr_labels[1], color="#C7AA78", fontsize=9.5, fontweight="bold",
                ha="right", va="center", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#171717", edgecolor="#B58A59", alpha=0.92))

    # 1. Original MRI Scan
    axes[0].imshow(axial_hd, cmap="gray")
    axes[0].set_title("Original Axial T1-Weighted MRI", fontsize=11.5, fontweight="bold", color="#E8E0D3", pad=10,
                      bbox=dict(boxstyle="square,pad=0.4", facecolor="#171717", edgecolor="#2E2A24", alpha=1.0))
    axes[0].axis("off")

    # 2. Genuine Grad-CAM Biomarker Localization
    axes[1].imshow(axial_hd, cmap="gray")
    im = axes[1].imshow(heat_curve, cmap="jet", alpha=alpha_map, vmin=0.10, vmax=1.0, interpolation="bicubic")
    age_str = f" (Auxiliary Pred: {aux_pred_age:.1f}y)" if aux_pred_age is not None else ""
    axes[1].set_title(f"Genuine 3D Grad-CAM Localization{age_str}", fontsize=11.5, fontweight="bold", color="#C7AA78", pad=10,
                      bbox=dict(boxstyle="square,pad=0.4", facecolor="#1D1B19", edgecolor="#B58A59", alpha=1.0))
    axes[1].axis("off")

    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Gradient Attribution Intensity", fontsize=10, fontweight="bold", color="#E8E0D3")
    cbar.ax.tick_params(labelsize=9, colors="#8D877D")
    cbar.outline.set_edgecolor("#2E2A24")

    fig.suptitle(
        suptitle or "Auxiliary 3D CNN Grad-CAM – explains the auxiliary model's brain-age prediction.",
        fontsize=12.5,
        fontweight="bold",
        color="#E8E0D3",
        y=1.01,
    )
    fig.tight_layout()
    fig.subplots_adjust(top=0.88)
    return fig


def create_high_def_pdf_figure(
    axial_hd: np.ndarray,
    heat_curve: np.ndarray,
    alpha_map: np.ndarray,
    aux_pred_age: float | None = None
) -> plt.Figure:
    """
    Renders publication-grade figure formatted specifically for PDF clinical reports.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6), facecolor="#FBF9F5", dpi=180)

    for ax in axes:
        ax.set_facecolor("#0E0D0C")
        ax.text(0.5, 0.96, "Anterior (A)", color="#E5D5B5", fontsize=7.5, fontweight="bold",
                ha="center", va="top", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#1C1A17", edgecolor="#A85C3A", alpha=0.92))
        ax.text(0.5, 0.04, "Posterior (P)", color="#E5D5B5", fontsize=7.5, fontweight="bold",
                ha="center", va="bottom", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#1C1A17", edgecolor="#A85C3A", alpha=0.92))
        ax.text(0.03, 0.5, "R", color="#E5D5B5", fontsize=8.5, fontweight="bold",
                ha="left", va="center", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#1C1A17", edgecolor="#A85C3A", alpha=0.92))
        ax.text(0.97, 0.5, "L", color="#E5D5B5", fontsize=8.5, fontweight="bold",
                ha="right", va="center", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#1C1A17", edgecolor="#A85C3A", alpha=0.92))

    axes[0].imshow(axial_hd, cmap="gray")
    axes[0].set_title("Original Axial T1-Weighted MRI", fontsize=11, fontweight="bold", color="#1F1D1A", pad=8,
                      bbox=dict(boxstyle="square,pad=0.35", facecolor="#F2ECE1", edgecolor="#D8CEBF", alpha=1.0))
    axes[0].axis("off")

    axes[1].imshow(axial_hd, cmap="gray")
    im = axes[1].imshow(heat_curve, cmap="jet", alpha=alpha_map, vmin=0.10, vmax=1.0, interpolation="bicubic")
    age_str = f" (Aux: {aux_pred_age:.1f}y)" if aux_pred_age is not None else ""
    axes[1].set_title(f"Genuine 3D Grad-CAM{age_str}", fontsize=11, fontweight="bold", color="#7B2D38", pad=8,
                      bbox=dict(boxstyle="square,pad=0.35", facecolor="#F7ECEE", edgecolor="#DFC4C8", alpha=1.0))
    axes[1].axis("off")

    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Gradient Attribution Intensity", fontsize=8.5, fontweight="bold", color="#1F1D1A")
    cbar.ax.tick_params(labelsize=8, colors="#4A443C")

    fig.suptitle("Auxiliary 3D CNN Grad-CAM – explains the auxiliary model's brain-age prediction.",
                 fontsize=10.5, fontweight="bold", color="#1F1D1A", y=0.99)
    fig.tight_layout()
    fig.subplots_adjust(top=0.86)
    return fig


def compute_3d_triplanar_gradcam(
    volume: np.ndarray,
    subject_id: str = "Subject",
    age: float | None = None,
    checkpoint_path: str | Path | None = None
) -> plt.Figure:
    """
    Computes genuine 3D Grad-CAM and renders the Tri-Planar Benchmark Grid
    across Axial, Coronal, and Sagittal orthogonal views.
    Returns:
        fig: matplotlib.pyplot.Figure
    """
    cam_3d, aux_pred_age, grad_norm = compute_genuine_3d_gradcam(
        volume, checkpoint_path=checkpoint_path
    )

    views = _extract_aligned_views(volume, cam_3d)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="#101010", dpi=200)
    for ax, (name, mri_sl, cam_sl, title) in zip(axes, views):
        ax.set_facecolor("#080808")
        ax.imshow(mri_sl, cmap="gray")
        alpha_map = np.clip(cam_sl * 0.75, 0.0, 0.70)
        alpha_map = np.where(cam_sl < 0.10, 0.0, alpha_map)
        im = ax.imshow(cam_sl, cmap="jet", alpha=alpha_map, vmin=0.10, vmax=1.0)
        ax.set_title(title, fontsize=12, fontweight="bold", color="#C7AA78", pad=8)
        ax.axis("off")

    fig.suptitle(
        f"Auxiliary 3D CNN Grad-CAM – explains the auxiliary model's brain-age prediction.\n"
        f"Subject: {subject_id} | Auxiliary Predicted Age: {aux_pred_age:.2f} yrs",
        fontsize=12, fontweight="bold", color="#E8E0D3", y=0.98
    )
    fig.subplots_adjust(right=0.88, top=0.86, wspace=0.15)
    cbar_ax = fig.add_axes([0.90, 0.18, 0.015, 0.62])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Gradient Attribution Intensity", fontsize=10, fontweight="bold", color="#E8E0D3")
    cbar.ax.tick_params(labelsize=8.5, colors="#8D877D")
    cbar.outline.set_edgecolor("#2E2A24")

    return fig
