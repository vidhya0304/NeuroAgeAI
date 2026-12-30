"""
Hybrid 3D + 2.5D Swin-Tiny Multi-Disease MRI Classifier (5 classes):
  0: Healthy
  1: AD (Alzheimer's Disease)
  2: MCI (Mild Cognitive Impairment)
  3: PD (Parkinson's Disease)
  4: Tumor (Brain Tumor)

Supports:
- Full 3D volumetric spatial representation via Disease3DBranch (1 x 64 x 64 x 64)
- Pretrained 2.5D Tri-Planar Swin-Tiny representation (3 x 224 x 224)
- Genuine 3D Grad-CAM target layer (`branch3d.cam_target`) for volumetric disease attribution
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import Swin_T_Weights, swin_t

DISEASE_CLASSES = ["Healthy", "AD", "MCI", "PD", "Tumor"]


class Conv3DBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.GELU(),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.GELU(),
        )
        self.skip = (
            nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm3d(out_ch, affine=True),
            )
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) + self.skip(x)


class Disease3DBranch(nn.Module):
    """Compact 3D ResNet capturing full 3D brain atrophy, basal ganglia, and tumor lesions."""

    def __init__(self, feat_dim: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(1, 24, kernel_size=3, stride=2, padding=1, bias=False),  # 64 -> 32
            nn.InstanceNorm3d(24, affine=True),
            nn.GELU(),
        )
        self.stage1 = Conv3DBlock(24, 48, stride=2)    # 32 -> 16
        self.stage2 = Conv3DBlock(48, 96, stride=2)    # 16 -> 8
        self.cam_target = Conv3DBlock(96, feat_dim, stride=1)  # 8 x 8 x 8 Grad-CAM grid!
        self.drop = nn.Dropout3d(0.15)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.pool_max = nn.AdaptiveMaxPool3d(1)
        self.proj = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.cam_target(h)
        h = self.drop(h)
        avg_f = self.pool(h).flatten(1)
        max_f = self.pool_max(h).flatten(1)
        return self.proj(torch.cat([avg_f, max_f], dim=1))


class HybridDiseaseMRIModel(nn.Module):
    def __init__(self, num_classes: int = 5, use_pretrained_swin: bool = True):
        super().__init__()
        self.branch3d = Disease3DBranch(feat_dim=128)
        weights = Swin_T_Weights.DEFAULT if use_pretrained_swin else None
        self.swin = swin_t(weights=weights)
        swin_dim = self.swin.head.in_features  # 768
        self.swin.head = nn.Identity()

        self.fusion_head = nn.Sequential(
            nn.LayerNorm(128 + swin_dim),
            nn.Dropout(0.35),
            nn.Linear(128 + swin_dim, 256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )
        # Auxiliary 3D-only classifier head for clean 3D volumetric Grad-CAM attribution
        self.aux_3d_head = nn.Linear(128, num_classes)
        # Optional validation-calibrated linear fusion head (set when calibrated_head_state is loaded)
        self.calibrated_head = None

    def enable_calibrated_head(self, state_dict=None):
        in_dim = self.fusion_head[2].in_features
        num_classes = self.aux_3d_head.out_features
        self.calibrated_head = nn.Linear(in_dim, num_classes)
        if state_dict is not None:
            self.calibrated_head.load_state_dict(state_dict)
        return self.calibrated_head

    def forward(self, vol_64: torch.Tensor, tri_224: torch.Tensor) -> dict[str, torch.Tensor]:
        f3d = self.branch3d(vol_64)
        f25d = self.swin(tri_224)
        fused = torch.cat([f3d, f25d], dim=1)
        logits = self.calibrated_head(fused) if self.calibrated_head is not None else self.fusion_head(fused)
        logits_3d = self.aux_3d_head(f3d)
        return {"logits": logits, "logits_3d": logits_3d, "feat_3d": f3d, "feat_25d": f25d}


def compute_disease_gradcam_3d(model: HybridDiseaseMRIModel, vol_64: torch.Tensor, tri_224: torch.Tensor, target_class: int):
    """
    Compute genuine 3D Grad-CAM on `model.branch3d.cam_target` (8x8x8) wrt target_class logit
    of the joint model output (`logits[:, target_class]`). Returns normalized (128,128,128) heatmap.
    """
    model.eval()
    activations = {}
    gradients = {}

    def fwd_hook(_m, _inp, out):
        activations["val"] = out

    def bwd_hook(_m, _gin, gout):
        gradients["val"] = gout[0]

    h1 = model.branch3d.cam_target.register_forward_hook(fwd_hook)
    h2 = model.branch3d.cam_target.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        out = model(vol_64, tri_224)
        score = out["logits"][0, int(target_class)]
        score.backward()
        act = activations["val"][0]   # (C, 8, 8, 8)
        grad = gradients["val"][0]    # (C, 8, 8, 8)
        weights = grad.mean(dim=(1, 2, 3), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0, keepdim=True)).unsqueeze(0)  # (1, 1, 8, 8, 8)
        cam_128 = F.interpolate(cam, size=(128, 128, 128), mode="trilinear", align_corners=False)[0, 0]
        cam_np = cam_128.detach().cpu().numpy().astype("float32")
        mx = float(cam_np.max())
        if mx > 1e-8:
            cam_np = cam_np / mx
        return cam_np
    finally:
        h1.remove()
        h2.remove()
