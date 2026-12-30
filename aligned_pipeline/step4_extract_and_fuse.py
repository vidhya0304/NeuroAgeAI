"""
Step 4 (Choice B):
1. Extract strictly unshuffled (shuffle=False) features from both trained encoders:
   - CompactDenseNet3DBrainAge (138-D)
   - Swin25DBrainAge (768-D)
2. Verify 100% 1-to-1 subject_id and age alignment across train (2727), val (584), test (585).
3. Train AlignedHybridRegressor (906-D) on train, choose best on val, evaluate ONCE on test.
4. Save aligned features to features_aligned/ and model to models/aligned_hybrid_brain_age_model.pth.
"""
import os
import sys
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, r"D:\NeuroAgeAI\aligned_pipeline")
from models_def import (
    CompactDenseNet3DBrainAge,
    Swin25DBrainAge,
    AlignedHybridRegressor,
    preprocess_volume_to_branches,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(12)

ROOT = r"D:\NeuroAgeAI"
CACHE_DIR = os.path.join(ROOT, "aligned_pipeline", "cache")
SPLIT_DIR = os.path.join(ROOT, "processed_dataset_3D", "splits")
MRI_DIR = os.path.join(ROOT, "processed_dataset_3D")
FEAT_OUT = os.path.join(ROOT, "features_aligned")
MODEL_DIR = os.path.join(ROOT, "models")
os.makedirs(FEAT_OUT, exist_ok=True)

DENSE_CKPT = os.path.join(MODEL_DIR, "aligned_densenet3d_brain_age.pth")
SWIN_CKPT = os.path.join(MODEL_DIR, "aligned_swin25d_brain_age.pth")
HYBRID_CKPT = os.path.join(MODEL_DIR, "aligned_hybrid_brain_age_model.pth")


def metrics_dict(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "bias": float(np.mean(y_pred - y_true)),
    }


def extract_split(split_prefix, csv_name, dense_model, swin_model):
    df = pd.read_csv(os.path.join(SPLIT_DIR, csv_name))
    vol48 = np.load(os.path.join(CACHE_DIR, f"{split_prefix}_vol48.npy"))
    tri2d = np.load(os.path.join(CACHE_DIR, f"{split_prefix}_tri2d.npy"))
    ages = np.load(os.path.join(CACHE_DIR, f"{split_prefix}_ages.npy"))
    sids = np.load(os.path.join(CACHE_DIR, f"{split_prefix}_subject_ids.npy"), allow_pickle=True)
    sids = np.array([str(s) for s in sids])

    # Strict alignment verification
    assert len(df) == len(vol48) == len(tri2d) == len(ages) == len(sids)
    assert list(df["subject_id"].astype(str)) == sids.tolist(), f"Subject ID mismatch in {split_prefix}"
    assert np.allclose(df["age_years"].values.astype(np.float32), ages, atol=1e-5), f"Age mismatch in {split_prefix}"

    dl_dense = DataLoader(TensorDataset(torch.from_numpy(vol48).unsqueeze(1)), batch_size=32, shuffle=False)
    dl_swin = DataLoader(TensorDataset(torch.from_numpy(tri2d)), batch_size=32, shuffle=False)

    dense_feats, dense_preds = [], []
    with torch.no_grad():
        for (xb,) in dl_dense:
            f = dense_model.extract_features(xb)
            p = dense_model.head(f).squeeze(-1)
            dense_feats.append(f.numpy())
            dense_preds.append(p.numpy())

    swin_feats, swin_preds = [], []
    with torch.no_grad():
        for (xb,) in dl_swin:
            f = swin_model.extract_features(xb)
            p = swin_model.head(f).squeeze(-1)
            swin_feats.append(f.numpy())
            swin_preds.append(p.numpy())

    fd = np.concatenate(dense_feats, axis=0).astype(np.float32)
    pd_age = np.concatenate(dense_preds, axis=0).astype(np.float32)
    fs = np.concatenate(swin_feats, axis=0).astype(np.float32)
    ps_age = np.concatenate(swin_preds, axis=0).astype(np.float32)

    np.save(os.path.join(FEAT_OUT, f"{split_prefix}_densenet_features.npy"), fd)
    np.save(os.path.join(FEAT_OUT, f"{split_prefix}_swin_features.npy"), fs)
    np.save(os.path.join(FEAT_OUT, f"{split_prefix}_ages.npy"), ages)
    np.save(os.path.join(FEAT_OUT, f"{split_prefix}_subject_ids.npy"), sids)
    np.save(os.path.join(FEAT_OUT, f"{split_prefix}_densenet_preds.npy"), pd_age)
    np.save(os.path.join(FEAT_OUT, f"{split_prefix}_swin_preds.npy"), ps_age)
    df.to_csv(os.path.join(FEAT_OUT, f"{split_prefix}_manifest.csv"), index=False)

    print(f"[{split_prefix:5s}] n={len(df)} | dense={fd.shape} | swin={fs.shape} | "
          f"DenseNet MAE={mean_absolute_error(ages, pd_age):.3f} | Swin25D MAE={mean_absolute_error(ages, ps_age):.3f}")
    return fd, fs, ages, pd_age, ps_age, df


def main():
    print("=" * 75)
    print("STEP 4: EXTRACTING ALIGNED FEATURES & TRAINING HYBRID FUSION MODEL")
    print("=" * 75)

    dense_ckpt = torch.load(DENSE_CKPT, map_location="cpu", weights_only=False)
    dense_model = CompactDenseNet3DBrainAge()
    dense_model.load_state_dict(dense_ckpt["model_state_dict"])
    dense_model.eval()

    swin_ckpt = torch.load(SWIN_CKPT, map_location="cpu", weights_only=False)
    swin_model = Swin25DBrainAge(pretrained=False)
    swin_model.load_state_dict(swin_ckpt["model_state_dict"])
    swin_model.eval()

    tr_d, tr_s, tr_y, tr_dp, tr_sp, _ = extract_split("train", "train_aligned.csv", dense_model, swin_model)
    va_d, va_s, va_y, va_dp, va_sp, _ = extract_split("val", "validation_aligned.csv", dense_model, swin_model)
    te_d, te_s, te_y, te_dp, te_sp, te_df = extract_split("test", "test_aligned.csv", dense_model, swin_model)

    X_train = np.concatenate([tr_d, tr_s], axis=1).astype(np.float32)  # (2727, 906)
    X_val = np.concatenate([va_d, va_s], axis=1).astype(np.float32)    # (584, 906)
    X_test = np.concatenate([te_d, te_s], axis=1).astype(np.float32)   # (585, 906)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train).astype(np.float32)
    X_val_sc = scaler.transform(X_val).astype(np.float32)
    X_test_sc = scaler.transform(X_test).astype(np.float32)

    fusion = AlignedHybridRegressor(input_dim=X_train.shape[1])
    opt = torch.optim.AdamW(fusion.parameters(), lr=1e-3, weight_decay=1e-3)
    crit = nn.SmoothL1Loss(beta=2.0)

    tx = torch.from_numpy(X_train_sc)
    ty = torch.from_numpy(tr_y)
    vx = torch.from_numpy(X_val_sc)

    best_val_mae = float("inf")
    best_state = None
    bs = 64

    for epoch in range(1, 151):
        fusion.train()
        perm = torch.randperm(len(tx))
        for i in range(0, len(tx), bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            pred = fusion(tx[idx])
            loss = crit(pred, ty[idx])
            loss.backward()
            opt.step()

        fusion.eval()
        with torch.no_grad():
            vp = fusion(vx).numpy()
        v_mae = float(mean_absolute_error(va_y, vp))
        if v_mae < best_val_mae:
            best_val_mae = v_mae
            best_state = {k: v.cpu().clone() for k, v in fusion.state_dict().items()}

    fusion.load_state_dict(best_state)
    fusion.eval()
    with torch.no_grad():
        te_fusion_p = fusion(torch.from_numpy(X_test_sc)).numpy()

    # Check ablation: does removing EITHER DenseNet or Swin hurt performance?
    te_dense_zero = X_test_sc.copy(); te_dense_zero[:, :138] = 0.0
    te_swin_zero = X_test_sc.copy(); te_swin_zero[:, 138:] = 0.0
    with torch.no_grad():
        p_swin_only = fusion(torch.from_numpy(te_dense_zero)).numpy()
        p_dense_only = fusion(torch.from_numpy(te_swin_zero)).numpy()

    m_dense = metrics_dict(te_y, te_dp)
    m_swin = metrics_dict(te_y, te_sp)
    m_hybrid = metrics_dict(te_y, te_fusion_p)
    m_ens = metrics_dict(te_y, 0.5 * (te_dp + te_sp))
    m_abl_dense_only = metrics_dict(te_y, p_dense_only)
    m_abl_swin_only = metrics_dict(te_y, p_swin_only)

    print("\n" + "=" * 75)
    print("HELD-OUT TEST RESULTS (N = 585, 100% ALIGNED)")
    print("=" * 75)
    for label, m in [
        ("Compact DenseNet3D", m_dense),
        ("Swin-Tiny 2.5D", m_swin),
        ("Aligned Hybrid MLP (906-D)", m_hybrid),
        ("50/50 Encoder Ensemble", m_ens),
        ("Ablation: DenseNet-only in MLP", m_abl_dense_only),
        ("Ablation: Swin-only in MLP", m_abl_swin_only),
    ]:
        print(f"{label:32s} | MAE={m['mae']:6.4f} | RMSE={m['rmse']:6.4f} | R2={m['r2']:6.4f} | Bias={m['bias']:+6.4f}")

    # Verify live raw .npy inference matches cached feature inference on 5 test subjects
    print("\n--- LIVE RAW MRI EQUIVALENCE CHECK (5 TEST SUBJECTS) ---")
    for idx in range(5):
        sid = str(te_df.iloc[idx]["subject_id"])
        raw_vol = np.load(os.path.join(MRI_DIR, f"{sid}.npy"))
        v48, t2d = preprocess_volume_to_branches(raw_vol)
        with torch.no_grad():
            fd_live = dense_model.extract_features(torch.from_numpy(v48).unsqueeze(0).unsqueeze(0))
            fs_live = swin_model.extract_features(torch.from_numpy(t2d).unsqueeze(0))
            comb = np.concatenate([fd_live.numpy(), fs_live.numpy()], axis=1).astype(np.float32)
            comb_sc = (comb - scaler.mean_.astype(np.float32)) / scaler.scale_.astype(np.float32)
            pred_live = float(fusion(torch.from_numpy(comb_sc)).item())
        diff = abs(pred_live - float(te_fusion_p[idx]))
        assert diff < 1e-4, f"Live vs cached mismatch for {sid}: {diff}"
        print(f"  {sid:14s} | True={te_y[idx]:5.2f} | Cached Pred={te_fusion_p[idx]:5.2f} | Live Pred={pred_live:5.2f} | diff={diff:.2e}")

    torch.save(
        {
            "model_name": "AlignedHybridRegressor",
            "input_features": int(X_train.shape[1]),
            "densenet_dim": 138,
            "swin_dim": 768,
            "scaler_mean": scaler.mean_.astype(np.float32),
            "scaler_scale": scaler.scale_.astype(np.float32),
            "model_state_dict": best_state,
            "val_mae": best_val_mae,
            "test_mae": m_hybrid["mae"],
            "test_rmse": m_hybrid["rmse"],
            "test_r2": m_hybrid["r2"],
            "test_bias": m_hybrid["bias"],
            "densenet_test_metrics": m_dense,
            "swin_test_metrics": m_swin,
            "seed": SEED,
        },
        HYBRID_CKPT,
    )

    summary = {
        "counts": {"train": len(tr_y), "val": len(va_y), "test": len(te_y)},
        "feature_dims": {"densenet3d": 138, "swin25d": 768, "fused": 906},
        "test_metrics": {
            "densenet3d": m_dense,
            "swin25d": m_swin,
            "hybrid_mlp": m_hybrid,
            "ensemble_avg": m_ens,
            "ablation_densenet_only": m_abl_dense_only,
            "ablation_swin_only": m_abl_swin_only,
        },
    }
    with open(os.path.join(ROOT, "aligned_pipeline", "evaluation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved aligned hybrid checkpoint: {HYBRID_CKPT}")
    print("Saved aligned features to:", FEAT_OUT)


if __name__ == "__main__":
    main()
