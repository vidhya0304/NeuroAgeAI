"""
End-to-End Multi-View (5 Anatomical Tri-Planar Views) + 96^3 3D CNN Architecture
Stored strictly inside D:/NeuroAgeAI/research_optimization/.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import swin_t

sys.path.insert(0, r"D:\NeuroAgeAI\disease_classification\scripts")
from models_disease import DISEASE_CLASSES, Conv3DBlock, HybridDiseaseMRIModel
from preprocess_utils import IMAGENET_MEAN, IMAGENET_STD, standardize_foreground_robust

# 5 Anatomical Tri-Planar Coordinates in 128^3 MNI152 RAS space (X=L->R, Y=P->A, Z=I->S)
VIEW_NAMES = [
    "central_ref",
    "left_hippo_mtl",
    "right_hippo_mtl",
    "midbrain_bg_pd",
    "dorsal_precuneus",
]
VIEW_COORDS = [
    (64, 64, 64),  # Central reference (CC, ventricles, whole-brain symmetry)
    (44, 72, 48),  # Left hippocampus, amygdala, temporal horn
    (84, 72, 48),  # Right hippocampus, medial temporal lobe
    (60, 62, 40),  # Substantia nigra, midbrain, basal ganglia (PD focus)
    (68, 46, 82),  # Precuneus, posterior cingulate, dorsal cortex (AD & tumors)
]


def extract_5_triplanar_slices(vol_2d: np.ndarray) -> torch.Tensor:
    """Extract (5, 3, 224, 224) ImageNet-normalized anatomical tri-planar views from 128^3 [0..1] volume."""
    tris = []
    for x, y, z in VIEW_COORDS:
        ax = np.rot90(vol_2d[:, :, z], k=1)
        co = np.rot90(vol_2d[:, y, :], k=1)
        sg = np.rot90(vol_2d[x, :, :], k=1)
        tris.append(np.stack([ax, co, sg], axis=0))
    arr = np.stack(tris, axis=0).astype(np.float32)  # (5, 3, 128, 128)
    t = F.interpolate(torch.from_numpy(arr), size=(224, 224), mode="bilinear", align_corners=False).numpy()
    t = (t - IMAGENET_MEAN[None, ...]) / IMAGENET_STD[None, ...]
    return torch.from_numpy(t.astype(np.float32))


def prepare_scan_96_and_5views(raw_128: np.ndarray, flip_lr: bool = False):
    """Return vol_96 (1, 96, 96, 96) float32 and tri_5views (5, 3, 224, 224) float32."""
    vol = raw_128[::-1, :, :].copy() if flip_lr else raw_128
    vol_z, vol_2d = standardize_foreground_robust(vol.astype(np.float32))
    vol_96 = F.interpolate(
        torch.from_numpy(vol_z).unsqueeze(0).unsqueeze(0),
        size=(96, 96, 96),
        mode="trilinear",
        align_corners=False,
    )[0]  # (1, 96, 96, 96)
    tri_5 = extract_5_triplanar_slices(vol_2d)  # (5, 3, 224, 224)
    return vol_96, tri_5


class Disease3DBranch96(nn.Module):
    """Higher-resolution 96^3 3D ResNet branch (12x12x12 Grad-CAM grid vs 8x8x8 in 64^3)."""

    def __init__(self, feat_dim: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(1, 24, kernel_size=3, stride=2, padding=1, bias=False),  # 96 -> 48
            nn.InstanceNorm3d(24, affine=True),
            nn.GELU(),
        )
        self.stage1 = Conv3DBlock(24, 48, stride=2)             # 48 -> 24
        self.stage2 = Conv3DBlock(48, 96, stride=2)             # 24 -> 12
        self.cam_target = Conv3DBlock(96, feat_dim, stride=1)   # 12 x 12 x 12
        self.drop = nn.Dropout3d(0.20)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.pool_max = nn.AdaptiveMaxPool3d(1)
        self.proj = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(feat_dim * 2, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
        )

    def load_from_pretrained_64(self, src_branch: nn.Module):
        """Warm-start matching conv & norm layers from existing 64^3 branch3d."""
        dst = self.state_dict()
        src = src_branch.state_dict()
        matched = 0
        for k, v in src.items():
            if k.startswith("proj.0."):
                dk = "proj.1." + k[7:]
            elif k.startswith("proj.1."):
                dk = "proj.2." + k[7:]
            else:
                dk = k
            if dk in dst and dst[dk].shape == v.shape:
                dst[dk].copy_(v)
                matched += 1
        self.load_state_dict(dst)
        return matched

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.cam_target(h)
        h = self.drop(h)
        avg_f = self.pool(h).flatten(1)
        max_f = self.pool_max(h).flatten(1)
        return self.proj(torch.cat([avg_f, max_f], dim=1))


class GatedViewAttention(nn.Module):
    """Ilse et al. (2018) Gated Attention Pooling over V=5 anatomical MRI views."""

    def __init__(self, dim: int = 768, hidden: int = 192, num_views: int = 5):
        super().__init__()
        self.view_pos = nn.Parameter(torch.zeros(1, num_views, dim))
        nn.init.normal_(self.view_pos, std=0.02)
        self.norm = nn.LayerNorm(dim)
        self.att_v = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh())
        self.att_u = nn.Sequential(nn.Linear(dim, hidden), nn.Sigmoid())
        self.att_w = nn.Linear(hidden, 1)

    def forward(self, feats: torch.Tensor, view_mask: Optional[torch.Tensor] = None):
        # feats: (B, V, D)
        h = self.norm(feats + self.view_pos)
        scores = self.att_w(self.att_v(h) * self.att_u(h)).squeeze(-1)  # (B, V)
        if view_mask is not None:
            scores = scores.masked_fill(~view_mask, -1e4)
        alpha = F.softmax(scores, dim=1)  # (B, V)
        att_pooled = torch.bmm(alpha.unsqueeze(1), h).squeeze(1)  # (B, D)
        # Mild residual mean blend stabilizes gradient flow across all 5 planes
        if view_mask is not None:
            m = view_mask.float().unsqueeze(-1)
            mean_pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            mean_pooled = h.mean(dim=1)
        out = 0.45 * h[:, 0] + 0.40 * att_pooled + 0.15 * mean_pooled
        return out, alpha


class MultiViewHybridMRI96(nn.Module):
    """End-to-End 96^3 3D ResNet + 5-View Attention-Pooled Swin-Tiny Classifier."""

    def __init__(self, num_classes: int = 5, ckpt_path: Optional[Path] = None):
        super().__init__()
        self.branch3d = Disease3DBranch96(feat_dim=128)
        self.swin = swin_t(weights=None)
        swin_dim = self.swin.head.in_features  # 768
        self.swin.head = nn.Identity()

        if ckpt_path is not None and Path(ckpt_path).exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            base_m = HybridDiseaseMRIModel(num_classes=len(DISEASE_CLASSES), use_pretrained_swin=False)
            base_m.load_state_dict(ckpt["model_state"])
            self.swin.load_state_dict(base_m.swin.state_dict())
            self.branch3d.load_from_pretrained_64(base_m.branch3d)

        self.view_drop = nn.Dropout(0.15)
        self.view_attn = GatedViewAttention(dim=swin_dim, hidden=192, num_views=len(VIEW_NAMES))
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(128 + swin_dim),
            nn.Dropout(0.45),
            nn.Linear(128 + swin_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.35),
            nn.Linear(256, num_classes),
        )
        self.aux_3d_head = nn.Sequential(nn.Dropout(0.30), nn.Linear(128, num_classes))

    def forward_swin_from_stage2(self, s2: torch.Tensor) -> torch.Tensor:
        """
        s2: (B, V, 14, 14, 384) output from frozen swin.features[0:6].
        Runs trainable swin.features[6:] + norm + global pool -> (B, V, 768).
        """
        b, v, h, w, c = s2.shape
        x = s2.reshape(b * v, h, w, c)
        x = self.swin.features[6:](x)
        x = self.swin.norm(x)
        x = self.swin.permute(x)
        x = self.swin.avgpool(x)
        x = self.swin.flatten(x)
        x = self.view_drop(x)
        return x.view(b, v, -1)

    def forward_swin_raw(self, tri_5views: torch.Tensor) -> torch.Tensor:
        b, v, c, h, w = tri_5views.shape
        x = tri_5views.reshape(b * v, c, h, w)
        s2 = self.swin.features[0:6](x)
        return self.forward_swin_from_stage2(s2.view(b, v, s2.shape[1], s2.shape[2], s2.shape[3]))

    def forward(
        self,
        vol_96: torch.Tensor,
        s2_feats: Optional[torch.Tensor] = None,
        tri_5views: Optional[torch.Tensor] = None,
        view_mask: Optional[torch.Tensor] = None,
        mix_lam: Optional[float] = None,
        mix_perm: Optional[torch.Tensor] = None,
    ):
        f3d = self.branch3d(vol_96)
        v_feats = self.forward_swin_from_stage2(s2_feats) if s2_feats is not None else self.forward_swin_raw(tri_5views)
        f25d, attn_w = self.view_attn(v_feats, view_mask=view_mask)

        # Optional Manifold Mixup at fused encoder boundary (Train only)
        if mix_lam is not None and mix_perm is not None:
            f3d_use = mix_lam * f3d + (1.0 - mix_lam) * f3d[mix_perm]
            f25d_use = mix_lam * f25d + (1.0 - mix_lam) * f25d[mix_perm]
        else:
            f3d_use, f25d_use = f3d, f25d

        fused = torch.cat([f3d_use, f25d_use], dim=1)
        logits = self.fusion_head(fused)
        logits_3d = self.aux_3d_head(f3d_use)
        return {
            "logits": logits,
            "logits_3d": logits_3d,
            "feat_3d": f3d,
            "feat_25d": f25d,
            "view_feats": v_feats,
            "attn_weights": attn_w,
        }
