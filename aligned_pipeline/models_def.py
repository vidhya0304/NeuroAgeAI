"""
Shared model definitions and deterministic preprocessing for the aligned
NeuroAgeAI Choice B pipeline:
  - CompactDenseNet3DBrainAge (48x48x48 3D volume -> 138-D embedding -> age)
  - Swin25DBrainAge (3x128x128 Tri-Planar Axial/Coronal/Sagittal -> 768-D embedding -> age)
  - AlignedHybridRegressor (906-D fused features -> age)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import DenseNet
from torchvision.models import swin_t, Swin_T_Weights

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def preprocess_volume_to_branches(vol_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Deterministic preprocessing matching both training and inference.
    Returns:
        vol_48: (48, 48, 48) float32 per-volume Z-scored 3D array
        tri_2d: (3, 128, 128) float32 tri-planar [Axial, Coronal, Sagittal] ImageNet-scaled
    """
    vol = np.asarray(vol_raw, dtype=np.float32)
    vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)

    if vol.shape != (128, 128, 128):
        t = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0)
        t = F.interpolate(t, size=(128, 128, 128), mode="trilinear", align_corners=False)
        vol = t.squeeze(0).squeeze(0).numpy()

    vol_z = (vol - float(vol.mean())) / (float(vol.std()) + 1e-6)

    t_48 = F.interpolate(
        torch.from_numpy(vol_z).unsqueeze(0).unsqueeze(0),
        size=(48, 48, 48),
        mode="trilinear",
        align_corners=False,
    )
    vol_48 = t_48.squeeze(0).squeeze(0).numpy().astype(np.float32)

    axial = vol_z[:, 64, :]
    coronal = np.rot90(vol_z[64, :, :], k=2).copy()
    sagittal = np.rot90(vol_z[:, :, 64], k=1).copy()

    tri = np.stack([axial, coronal, sagittal], axis=0).astype(np.float32)
    tri = np.clip((tri + 3.0) / 6.0, 0.0, 1.0)
    tri_2d = ((tri - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)

    return vol_48, tri_2d


class CompactDenseNet3DBrainAge(nn.Module):
    """Compact 3D DenseNet operating on (B, 1, 48, 48, 48) volumes -> 138-D embedding."""

    FEATURE_DIM = 138

    def __init__(self):
        super().__init__()
        base = DenseNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=1,
            init_features=32,
            growth_rate=16,
            block_config=(3, 4, 6, 4),
        )
        self.features = base.features
        self.head = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(self.FEATURE_DIM, 128),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(128, 1),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        return F.adaptive_avg_pool3d(f, (1, 1, 1)).flatten(1)  # (B, 138)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_features(x)).squeeze(-1)


class Swin25DBrainAge(nn.Module):
    """Pretrained Swin-Tiny on 2.5D Tri-Planar (B, 3, 128, 128) slices -> 768-D embedding."""

    FEATURE_DIM = 768

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = Swin_T_Weights.DEFAULT if pretrained else None
        sw = swin_t(weights=weights)
        self.features = sw.features
        self.norm = sw.norm
        self.permute = sw.permute
        self.avgpool = sw.avgpool
        self.flatten = sw.flatten
        self.head = nn.Sequential(
            nn.LayerNorm(self.FEATURE_DIM),
            nn.Dropout(0.25),
            nn.Linear(self.FEATURE_DIM, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 1),
        )

    def set_finetune_stage4_only(self):
        for p in self.features[:6].parameters():
            p.requires_grad = False
        for p in self.features[6:].parameters():
            p.requires_grad = True
        for p in self.norm.parameters():
            p.requires_grad = True
        for p in self.head.parameters():
            p.requires_grad = True

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.norm(x)
        x = self.permute(x)
        x = self.avgpool(x)
        return self.flatten(x)  # (B, 768)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_features(x)).squeeze(-1)


class AlignedHybridRegressor(nn.Module):
    """Fuses 3D DenseNet (138-D) + 2.5D Swin-Tiny (768-D) = 906-D embeddings."""

    def __init__(self, input_dim: int = 906):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)
