"""
Standalone Inference Adapter for 5_MV96_FT896_MorphV2_SVC (96^3 3D ResNet + 5-View Attention Swin-T + MorphV2 44-D + RBF-SVC).
Reproduces the exact research pipeline from aligned (128, 128, 128) MNI-RAS T1w volumes:
  1. prepare_scan_96_and_5views(aligned_128, flip_lr=False/True) -> 96^3 + 5 anatomical tri-planar 224^2 views
  2. Swin Stage 0-5 (from disease_classifier.pth) -> best_mv96_val.pth Stage 6-7 + GatedViewAttention + Disease3DBranch96
  3. L-R TTA average of 128-D (3D) + 768-D (5-view) embeddings
  4. extract_morph_v2(aligned_128) -> 44-D regional 3D radiomics
  5. Per-stream L2 normalization -> [128, 768, 44] = 940-D
  6. Exported StandardScaler + RBF SVC (C=3.0, Platt probability=True) -> ordered 5-class probabilities
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import Normalizer
from torchvision.models import swin_t

from models_disease import DISEASE_CLASSES, Conv3DBlock, HybridDiseaseMRIModel
from preprocess_utils import IMAGENET_MEAN, IMAGENET_STD, standardize_foreground_robust

MV96_MODEL_NAME = "5_MV96_FT896_MorphV2_SVC"
DEFAULT_MV96_CKPT_PATH = Path(r"D:\NeuroAgeAI\research_optimization\checkpoints\best_mv96_val.pth")
DEFAULT_MV96_SVC_PATH = Path(r"D:\NeuroAgeAI\research_optimization\mv96_ft896_morphv2_svc.pkl")
DEFAULT_BASE_CKPT_PATH = Path(r"D:\NeuroAgeAI\models\disease_classifier.pth")

VIEW_NAMES = [
    "central_ref",
    "left_hippo_mtl",
    "right_hippo_mtl",
    "midbrain_bg_pd",
    "dorsal_precuneus",
]
VIEW_COORDS = [
    (64, 64, 64),
    (44, 72, 48),
    (84, 72, 48),
    (60, 62, 40),
    (68, 46, 82),
]


def extract_5_triplanar_slices(vol_2d: np.ndarray) -> torch.Tensor:
    tris = []
    for x, y, z in VIEW_COORDS:
        ax = np.rot90(vol_2d[:, :, z], k=1)
        co = np.rot90(vol_2d[:, y, :], k=1)
        sg = np.rot90(vol_2d[x, :, :], k=1)
        tris.append(np.stack([ax, co, sg], axis=0))
    arr = np.stack(tris, axis=0).astype(np.float32)
    t = F.interpolate(torch.from_numpy(arr), size=(224, 224), mode="bilinear", align_corners=False).numpy()
    t = (t - IMAGENET_MEAN[None, ...]) / IMAGENET_STD[None, ...]
    return torch.from_numpy(t.astype(np.float32))


def prepare_scan_96_and_5views(raw_128: np.ndarray, flip_lr: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    vol = raw_128[::-1, :, :].copy() if flip_lr else raw_128
    vol_z, vol_2d = standardize_foreground_robust(vol.astype(np.float32))
    vol_96 = F.interpolate(
        torch.from_numpy(vol_z).unsqueeze(0).unsqueeze(0),
        size=(96, 96, 96),
        mode="trilinear",
        align_corners=False,
    )[0]
    tri_5 = extract_5_triplanar_slices(vol_2d)
    return vol_96, tri_5


def extract_morph_v2(vol: np.ndarray) -> np.ndarray:
    """Exact 44-D MNI152 3D regional radiomic feature vector matching research training."""
    vz, _ = standardize_foreground_robust(vol)
    fg = vol > 0.03
    if not fg.any():
        return np.zeros(44, dtype=np.float32)

    vals = vz[fg]
    qs = np.percentile(vals, [2, 5, 10, 20, 25, 40, 50, 60, 75, 85, 95, 98])
    csf_global = float((vals < -0.9).mean())
    hyper_global = float((vals > 1.8).mean())
    hyper_extreme = float((vals > 2.5).mean())

    t_vz = torch.from_numpy((vz * fg).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    b_max = float(F.avg_pool3d(t_vz, kernel_size=6, stride=3).max().item())
    b_min = float(F.avg_pool3d(t_vz, kernel_size=6, stride=3).min().item())

    lh, rh = vz[:64], vz[64:][::-1]
    bfg = fg[:64] & fg[64:][::-1]
    if bfg.any():
        d_lr = np.abs(lh - rh)[bfg]
        asym_mean, asym_p95, asym_p99 = float(d_lr.mean()), float(np.percentile(d_lr, 95)), float(np.percentile(d_lr, 99))
        a_vol = np.abs(lh - rh) * bfg
        a_blk = F.avg_pool3d(torch.from_numpy(a_vol.astype(np.float32)).unsqueeze(0).unsqueeze(0), 8, 4)
        blk_max = float(a_blk.max().item())
        blk_p99 = float(np.percentile(a_blk.numpy(), 99))
    else:
        asym_mean = asym_p95 = asym_p99 = blk_max = blk_p99 = 0.0

    vent = vz[44:84, 42:88, 44:86][fg[44:84, 42:88, 44:86]]
    v_csf = float((vent < -0.9).mean()) if len(vent) else 0.0
    v_mean = float(vent.mean()) if len(vent) else 0.0

    lhip = vz[34:52, 52:78, 36:58][fg[34:52, 52:78, 36:58]]
    rhip = vz[76:94, 52:78, 36:58][fg[76:94, 52:78, 36:58]]
    lh_m, lh_h, lh_s = (float(lhip.mean()), float((lhip < -0.7).mean()), float(lhip.std())) if len(lhip) else (0.0, 0.0, 0.0)
    rh_m, rh_h, rh_s = (float(rhip.mean()), float((rhip < -0.7).mean()), float(rhip.std())) if len(rhip) else (0.0, 0.0, 0.0)

    hip_vent_gap = 0.5 * (lh_m + rh_m) - v_mean
    tp_l = vz[32:54, 72:96, 32:54][fg[32:54, 72:96, 32:54]]
    tp_r = vz[74:96, 72:96, 32:54][fg[74:96, 72:96, 32:54]]
    tp_hypo = 0.5 * ((float((tp_l < -0.8).mean()) if len(tp_l) else 0.0) + (float((tp_r < -0.8).mean()) if len(tp_r) else 0.0))

    mb = vz[46:82, 48:76, 34:54][fg[46:82, 48:76, 34:54]]
    mb_mean = float(mb.mean()) if len(mb) else 0.0
    mb_std = float(mb.std()) if len(mb) else 0.0
    mb_p15 = float(np.percentile(mb, 15)) if len(mb) else 0.0
    mb_p85 = float(np.percentile(mb, 85)) if len(mb) else 0.0

    prec = vz[46:82, 30:56, 66:98][fg[46:82, 30:56, 66:98]]
    prec_mean = float(prec.mean()) if len(prec) else 0.0
    prec_csf = float((prec < -0.7).mean()) if len(prec) else 0.0

    gx, gy, gz = np.gradient(vz)
    gmag = np.sqrt(gx * gx + gy * gy + gz * gz)[fg]
    g_mean, g_std = float(gmag.mean()), float(gmag.std())

    feats = list(qs) + [
        float(fg.mean()), csf_global, hyper_global, hyper_extreme, b_max, b_min,
        asym_mean, asym_p95, asym_p99, blk_max, blk_p99,
        v_csf, v_mean, lh_m, lh_h, lh_s, rh_m, rh_h, rh_s, abs(lh_m - rh_m),
        hip_vent_gap, tp_hypo, mb_mean, mb_std, mb_p15, mb_p85,
        prec_mean, prec_csf, g_mean, g_std,
        float((qs[9] - qs[4])), float((qs[10] + qs[1] - 2 * qs[6])),
    ]
    return np.nan_to_num(np.array(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


class Disease3DBranch96(nn.Module):
    def __init__(self, feat_dim: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(1, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.InstanceNorm3d(24, affine=True),
            nn.GELU(),
        )
        self.stage1 = Conv3DBlock(24, 48, stride=2)
        self.stage2 = Conv3DBlock(48, 96, stride=2)
        self.cam_target = Conv3DBlock(96, feat_dim, stride=1)
        self.drop = nn.Dropout3d(0.20)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.pool_max = nn.AdaptiveMaxPool3d(1)
        self.proj = nn.Sequential(
            nn.Dropout(0.25),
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
        return self.proj(torch.cat([self.pool(h).flatten(1), self.pool_max(h).flatten(1)], dim=1))


class GatedViewAttention(nn.Module):
    def __init__(self, dim: int = 768, hidden: int = 192, num_views: int = 5):
        super().__init__()
        self.view_pos = nn.Parameter(torch.zeros(1, num_views, dim))
        self.norm = nn.LayerNorm(dim)
        self.att_v = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh())
        self.att_u = nn.Sequential(nn.Linear(dim, hidden), nn.Sigmoid())
        self.att_w = nn.Linear(hidden, 1)

    def forward(self, feats: torch.Tensor, view_mask: Optional[torch.Tensor] = None):
        h = self.norm(feats + self.view_pos)
        scores = self.att_w(self.att_v(h) * self.att_u(h)).squeeze(-1)
        if view_mask is not None:
            scores = scores.masked_fill(~view_mask, -1e4)
        alpha = F.softmax(scores, dim=1)
        att_pooled = torch.bmm(alpha.unsqueeze(1), h).squeeze(1)
        mean_pooled = h.mean(dim=1)
        return 0.45 * h[:, 0] + 0.40 * att_pooled + 0.15 * mean_pooled, alpha


class MultiViewHybridMRI96(nn.Module):
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.branch3d = Disease3DBranch96(feat_dim=128)
        self.swin = swin_t(weights=None)
        swin_dim = self.swin.head.in_features
        self.swin.head = nn.Identity()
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
        b, v, h, w, c = s2.shape
        x = s2.reshape(b * v, h, w, c)
        x = self.swin.features[6:](x)
        x = self.swin.norm(x)
        x = self.swin.permute(x)
        x = self.swin.avgpool(x)
        x = self.swin.flatten(x)
        x = self.view_drop(x)
        return x.view(b, v, -1)

    def forward(self, vol_96: torch.Tensor, s2_feats: torch.Tensor):
        f3d = self.branch3d(vol_96)
        v_feats = self.forward_swin_from_stage2(s2_feats)
        f25d, attn_w = self.view_attn(v_feats)
        return {"feat_3d": f3d, "feat_25d": f25d, "attn_weights": attn_w}


def load_mv96_assets(
    mv96_ckpt_path: Path = DEFAULT_MV96_CKPT_PATH,
    svc_pkl_path: Path = DEFAULT_MV96_SVC_PATH,
    base_ckpt_path: Path = DEFAULT_BASE_CKPT_PATH,
    base_model: Optional[HybridDiseaseMRIModel] = None,
) -> Dict[str, Any]:
    if not mv96_ckpt_path.exists():
        raise FileNotFoundError(f"MV96 checkpoint not found: {mv96_ckpt_path}")
    if not svc_pkl_path.exists():
        raise FileNotFoundError(f"MV96 SVC classifier artifact not found: {svc_pkl_path}")

    if base_model is None:
        if not base_ckpt_path.exists():
            raise FileNotFoundError(f"Base disease checkpoint for Swin Stage 0-5 not found: {base_ckpt_path}")
        b_ck = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
        base_model = HybridDiseaseMRIModel(num_classes=len(DISEASE_CLASSES), use_pretrained_swin=False)
        base_model.load_state_dict(b_ck["model_state"])
    swin_front = base_model.swin.features[:6].eval()

    mv_ck = torch.load(mv96_ckpt_path, map_location="cpu", weights_only=False)
    mv_model = MultiViewHybridMRI96(num_classes=len(DISEASE_CLASSES))
    mv_model.load_state_dict(mv_ck["model_state"])
    mv_model.eval()

    with open(svc_pkl_path, "rb") as f:
        svc_payload = pickle.load(f)

    classes = list(svc_payload.get("classes", []))
    if classes != list(DISEASE_CLASSES):
        raise ValueError(f"MV96 class order mismatch: expected {DISEASE_CLASSES}, got {classes}")
    feat_dim = int(svc_payload.get("feature_dim", -1))
    if feat_dim != 940:
        raise ValueError(f"MV96 feature_dim mismatch: expected 940, got {feat_dim}")

    return {
        "model_name": str(svc_payload.get("model_name", MV96_MODEL_NAME)),
        "swin_front": swin_front,
        "mv_model": mv_model,
        "svc_pipeline": svc_payload["pipeline"],
        "classes": classes,
        "feature_dim": feat_dim,
        "normalizer": Normalizer(norm="l2"),
    }


def predict_mv96_from_aligned128(aligned_128: np.ndarray, mv96_assets: Dict[str, Any]) -> Dict[str, Any]:
    arr = np.asarray(aligned_128, dtype=np.float32)
    if arr.ndim != 3 or arr.shape != (128, 128, 128):
        raise ValueError(f"MV96 adapter requires canonical (128, 128, 128) MNI-RAS input, got {arr.shape}")

    vo, to = prepare_scan_96_and_5views(arr, flip_lr=False)
    vf, tf = prepare_scan_96_and_5views(arr, flip_lr=True)
    mo2 = extract_morph_v2(arr).reshape(1, 44)

    swin_front = mv96_assets["swin_front"]
    mv_model = mv96_assets["mv_model"]
    norm_l2 = mv96_assets["normalizer"]
    svc_pipe = mv96_assets["svc_pipeline"]
    classes = mv96_assets["classes"]

    with torch.inference_mode():
        s2_o = swin_front(to).unsqueeze(0)  # (1, 5, 14, 14, 384)
        s2_f = swin_front(tf).unsqueeze(0)
        oo = mv_model(vo.unsqueeze(0), s2_feats=s2_o)
        of = mv_model(vf.unsqueeze(0), s2_feats=s2_f)
        f3d = (0.5 * (oo["feat_3d"] + of["feat_3d"])).numpy().reshape(1, 128)
        f25d = (0.5 * (oo["feat_25d"] + of["feat_25d"])).numpy().reshape(1, 768)
        attn_w = oo["attn_weights"][0].numpy()

    x_940 = np.hstack([norm_l2.transform(f3d), norm_l2.transform(f25d), norm_l2.transform(mo2)]).astype(np.float32)
    if x_940.shape != (1, mv96_assets["feature_dim"]):
        raise ValueError(f"Unexpected concatenated MV96 feature shape {x_940.shape}, expected (1, {mv96_assets['feature_dim']})")

    probs = svc_pipe.predict_proba(x_940)[0].astype(np.float32)
    pred_idx = int(np.argmax(probs))
    pred_class = classes[pred_idx]
    prob_dict = {cls: float(probs[i]) for i, cls in enumerate(classes)}

    return {
        "predicted_class": pred_class,
        "predicted_idx": pred_idx,
        "confidence": float(probs[pred_idx]),
        "probabilities": prob_dict,
        "score_type": "Platt-calibrated SVC probability (5-fold Train sigmoid scaling)",
        "model_used": mv96_assets["model_name"],
        "is_fallback": False,
        "feature_dim": int(x_940.shape[1]),
        "view_attention": {vn: round(float(attn_w[i]), 4) for i, vn in enumerate(VIEW_NAMES)},
        "embedding_940": x_940[0],
    }
