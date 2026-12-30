"""
Train MultiViewHybridMRI96 (96^3 3D ResNet + 5-View Attention-Pooled Swin Stage-3)
Strictly on Train (N=629) & Val (N=134) ONLY — ZERO Test set access!
Includes:
  - Coherent 3D+5View L-R Flip, 3D shift/intensity jitter, skull-rim robustness aug, View Dropout
  - Manifold Mixup (Beta 0.4) + Logit-Adjusted Focal Loss (tau=0.55, gamma=1.5) + 0.30*Aux3D
  - L-R Test-Time Augmentation (TTA) on Validation
  - Saves both Val-selected best & fixed-epoch-12 checkpoints + fine-tuned Train/Val embeddings
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, r"D:\NeuroAgeAI\research_optimization")
from multiview_model import VIEW_NAMES, MultiViewHybridMRI96
from investigate_train_val_only import extract_morph_v2, l2_norm, make_w

ROOT = Path(r"D:\NeuroAgeAI")
DC_MAN = ROOT / "disease_classification" / "manifests"
RES_DIR = ROOT / "research_optimization"
CACHE_DIR = RES_DIR / "cache"
CKPT_DIR = RES_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
CLASSES = ["Healthy", "AD", "MCI", "PD", "Tumor"]
SEED = 42


def set_seed(s=SEED):
    np.random.seed(s)
    torch.manual_seed(s)


class CachedMultiViewDataset(Dataset):
    def __init__(self, pt_path: Path, augment: bool = False, seed: int = 42):
        d = torch.load(pt_path, map_location="cpu", weights_only=False)
        self.vol96 = d["vol_96"]      # (N, 1, 96, 96, 96) float16
        self.s2_orig = d["s2_orig"]   # (N, 5, 14, 14, 384) float16
        self.s2_flip = d["s2_flip"]   # (N, 5, 14, 14, 384) float16
        self.y = d["y"]               # (N,)
        self.subs = d["subject_uid"]
        self.srcs = d["source_dataset"]
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        v = self.vol96[idx].float()  # (1, 96, 96, 96)
        y = self.y[idx]
        if not self.augment:
            return v, self.s2_orig[idx].float(), self.s2_flip[idx].float(), y

        # 1. Coherent L-R flip (p=0.5): flip vol_96 X-axis & select L-R flipped 5-view tensor
        if self.rng.random() < 0.5:
            v = torch.flip(v, dims=[1])
            s2 = self.s2_flip[idx].float()
        else:
            s2 = self.s2_orig[idx].float()

        # 2. Small 3D spatial shift jitter (+-2 voxels)
        dx, dy, dz = self.rng.integers(-2, 3, size=3)
        if dx != 0 or dy != 0 or dz != 0:
            v = torch.roll(v, shifts=(int(dx), int(dy), int(dz)), dims=(1, 2, 3))

        # 3. Skull-margin/outer-rim perturbation (p=0.35) to eliminate deepbet edge shortcuts
        fg = v > -2.0
        if self.rng.random() < 0.15 and fg.any():
            # Slightly erode 1-voxel outer mask shell using min-pool
            fg_f = fg.float().unsqueeze(0)
            eroded = (F.avg_pool3d(fg_f, kernel_size=3, stride=1, padding=1)[0] > 0.85)
            v = torch.where(eroded, v, torch.tensor(-2.5))
            fg = eroded

        # 4. Mild multiplicative gain, bias & Gaussian noise
        if fg.any():
            gain = float(self.rng.uniform(0.90, 1.10))
            bias = float(self.rng.uniform(-0.08, 0.08))
            noise = torch.randn_like(v) * 0.04
            v = torch.where(fg, v * gain + bias + noise, torch.tensor(-2.5))

        # 5. View Dropout (p=0.15 drops 1 random non-central view)
        vmask = torch.ones(5, dtype=torch.bool)
        if self.rng.random() < 0.15:
            drop_idx = int(self.rng.integers(1, 5))
            vmask[drop_idx] = False

        return v, s2, vmask, y


def logit_adjusted_focal_loss(logits, y, log_priors, tau=0.55, gamma=1.5, ls=0.05):
    adj_logits = logits + tau * log_priors
    ce = F.cross_entropy(adj_logits, y, reduction="none", label_smoothing=ls)
    if gamma > 0:
        pt = torch.exp(-F.cross_entropy(adj_logits, y, reduction="none"))
        loss = (((1.0 - pt) ** gamma) * ce).mean()
    else:
        loss = ce.mean()
    return loss


@torch.no_grad()
def evaluate_val_tta(model: MultiViewHybridMRI96, val_loader: DataLoader):
    model.eval()
    all_y, probs_orig, probs_tta, feats_list, attn_list = [], [], [], [], []
    for v, s2_o, s2_f, y in val_loader:
        out_o = model(v, s2_feats=s2_o)
        out_f = model(torch.flip(v, dims=[2]), s2_feats=s2_f)
        p_o = F.softmax(out_o["logits"], dim=1)
        p_f = F.softmax(out_f["logits"], dim=1)
        p_tta = 0.5 * (p_o + p_f)
        probs_orig.append(p_o.numpy())
        probs_tta.append(p_tta.numpy())
        # Average L-R invariant fine-tuned 896-D + 5-view features
        joint = torch.cat([0.5 * (out_o["feat_3d"] + out_f["feat_3d"]), 0.5 * (out_o["feat_25d"] + out_f["feat_25d"])], dim=1)
        feats_list.append(joint.numpy())
        attn_list.append(out_o["attn_weights"].numpy())
        all_y.append(y.numpy())

    yt = np.concatenate(all_y)
    po = np.concatenate(probs_orig)
    pt = np.concatenate(probs_tta)
    fv = np.concatenate(feats_list)
    av = np.concatenate(attn_list)
    return yt, po, pt, fv, av


def main():
    set_seed(SEED)
    torch.set_num_threads(10)
    t_start = time.time()

    tr_ds = CachedMultiViewDataset(CACHE_DIR / "mv96_train.pt", augment=True, seed=SEED)
    va_ds = CachedMultiViewDataset(CACHE_DIR / "mv96_val.pt", augment=False, seed=SEED)
    tr_eval_ds = CachedMultiViewDataset(CACHE_DIR / "mv96_train.pt", augment=False, seed=SEED)

    tr_loader = DataLoader(tr_ds, batch_size=16, shuffle=True, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=0)
    tr_eval_loader = DataLoader(tr_eval_ds, batch_size=16, shuffle=False, num_workers=0)

    # Prior log probabilities for Logit Adjustment
    cnt = np.bincount(tr_ds.y.numpy(), minlength=len(CLASSES)).astype(np.float32)
    log_priors = torch.from_numpy(np.log(np.maximum(cnt / cnt.sum(), 1e-6)))

    model = MultiViewHybridMRI96(num_classes=len(CLASSES), ckpt_path=ROOT / "models" / "disease_classifier.pth")
    # Freeze Stage 0..5 (already precomputed cleanly), train Swin Stage 3 + branch3d + view_attn + heads
    for p in model.swin.features[:6].parameters():
        p.requires_grad = False

    swin_s3_params = list(model.swin.features[6:].parameters()) + list(model.swin.norm.parameters())
    head_params = (
        list(model.branch3d.parameters())
        + list(model.view_attn.parameters())
        + list(model.fusion_head.parameters())
        + list(model.aux_3d_head.parameters())
    )

    optimizer = torch.optim.AdamW([
        {"params": head_params, "lr": 2.5e-4, "weight_decay": 1.5e-2},
        {"params": swin_s3_params, "lr": 2.0e-5, "weight_decay": 3.0e-2},
    ])
    epochs = 8
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-6)
    rng = np.random.default_rng(SEED)

    # Also warm-start fusion_head / aux_3d_head shapes where compatible? (different LayerNorm dim/depth -> kept fresh, evaluate Ep00!)
    yt0, p_orig0, p_tta0, _, _ = evaluate_val_tta(model, va_loader)
    print(f"Ep 00/08 | Warm-Start | Val Orig={accuracy_score(yt0, p_orig0.argmax(1)):.4f} | Val TTA AUC={roc_auc_score(yt0, p_tta0, multi_class='ovr', average='macro'):.4f}", flush=True)

    best_score = -1.0
    best_ep = -1
    history = []

    print("=" * 78, flush=True)
    print("TRAINING MultiViewHybridMRI96 (96^3 3D ResNet + 5-View Attention Swin-T)", flush=True)
    print("=" * 78, flush=True)

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tot_loss, n_seen = 0.0, 0
        for v, s2, vmask, y in tr_loader:
            optimizer.zero_grad()
            do_mix = (rng.random() < 0.35)
            if do_mix:
                lam = float(rng.beta(0.4, 0.4))
                perm = torch.randperm(len(y))
                out = model(v, s2_feats=s2, view_mask=vmask, mix_lam=lam, mix_perm=perm)
                loss_main = lam * logit_adjusted_focal_loss(out["logits"], y, log_priors) + (1.0 - lam) * logit_adjusted_focal_loss(out["logits"], y[perm], log_priors)
                loss_3d = lam * logit_adjusted_focal_loss(out["logits_3d"], y, log_priors) + (1.0 - lam) * logit_adjusted_focal_loss(out["logits_3d"], y[perm], log_priors)
            else:
                out = model(v, s2_feats=s2, view_mask=vmask)
                loss_main = logit_adjusted_focal_loss(out["logits"], y, log_priors)
                loss_3d = logit_adjusted_focal_loss(out["logits_3d"], y, log_priors)
            loss = loss_main + 0.30 * loss_3d
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tot_loss += float(loss.item()) * len(y)
            n_seen += len(y)

        scheduler.step()
        yt, p_orig, p_tta, _, av = evaluate_val_tta(model, va_loader)
        acc_o = float(accuracy_score(yt, p_orig.argmax(1)))
        f1_o = float(f1_score(yt, p_orig.argmax(1), average="macro", zero_division=0))
        acc_t = float(accuracy_score(yt, p_tta.argmax(1)))
        f1_t = float(f1_score(yt, p_tta.argmax(1), average="macro", zero_division=0))
        auc_t = float(roc_auc_score(yt, p_tta, multi_class="ovr", average="macro"))
        score = f1_t + 0.05 * acc_t

        rec = {
            "epoch": ep,
            "train_loss": round(tot_loss / max(1, n_seen), 4),
            "val_orig_acc": round(acc_o, 4),
            "val_orig_f1": round(f1_o, 4),
            "val_tta_acc": round(acc_t, 4),
            "val_tta_f1": round(f1_t, 4),
            "val_tta_auc": round(auc_t, 4),
            "sec": round(time.time() - ep_t0, 1),
        }
        history.append(rec)
        print(f"Ep {ep:02d}/{epochs} | loss={rec['train_loss']:.4f} | Val Orig={acc_o:.4f}/{f1_o:.4f} | Val TTA={acc_t:.4f}/{f1_t:.4f} AUC={auc_t:.4f} ({rec['sec']}s)", flush=True)

        if score > best_score:
            best_score = score
            best_ep = ep
            torch.save({"epoch": ep, "model_state": model.state_dict(), "val_rec": rec}, CKPT_DIR / "best_mv96_val.pth")

    # Also save fixed-schedule final epoch checkpoint (zero Val early-stopping leakage)
    torch.save({"epoch": epochs, "model_state": model.state_dict(), "val_rec": history[-1]}, CKPT_DIR / "last_mv96_fixed.pth")

    # Evaluate Val Attention Breakdown + Fine-tuned Feature Fusion + MorphV2 on Val
    best_ck = torch.load(CKPT_DIR / "best_mv96_val.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["model_state"])
    yt_tr, p_tr_o, p_tr_t, f_tr_896, _ = evaluate_val_tta(model, tr_eval_loader)
    yt_va, p_va_o, p_va_t, f_va_896, av_va = evaluate_val_tta(model, va_loader)

    # Attention mean weights per true class on Val
    attn_by_cls = {}
    for ci, cname in enumerate(CLASSES):
        m = (yt_va == ci)
        attn_by_cls[cname] = {vn: round(float(av_va[m, vi].mean()), 4) for vi, vn in enumerate(VIEW_NAMES)}

    # Also test post-hoc RBF-SVC & 50/50 Blend on new fine-tuned 896-D + existing Hippo + MorphV2 strictly on Train -> Val
    import csv
    mo2_tr = np.stack([extract_morph_v2(np.load(r["processed_path"]).astype(np.float32)) for r in csv.DictReader(open(DC_MAN / "train.csv", encoding="utf-8"))])
    mo2_va = np.stack([extract_morph_v2(np.load(r["processed_path"]).astype(np.float32)) for r in csv.DictReader(open(DC_MAN / "val.csv", encoding="utf-8"))])

    X_ft_tr = np.hstack([l2_norm(f_tr_896[:, :128]), l2_norm(f_tr_896[:, 128:]), l2_norm(mo2_tr)])
    X_ft_va = np.hstack([l2_norm(f_va_896[:, :128]), l2_norm(f_va_896[:, 128:]), l2_norm(mo2_va)])
    svc_ft = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=3.0, class_weight=make_w(yt_tr, "sqrt"), probability=True, random_state=SEED))]).fit(X_ft_tr, yt_tr)
    p_svc_va = svc_ft.predict_proba(X_ft_va)
    p_blend_va = 0.5 * p_va_t + 0.5 * p_svc_va

    posthoc = {
        "End2End_BestVal_TTA": {
            "val_acc": round(float(accuracy_score(yt_va, p_va_t.argmax(1))), 4),
            "val_f1": round(float(f1_score(yt_va, p_va_t.argmax(1), average="macro", zero_division=0)), 4),
            "val_auc": round(float(roc_auc_score(yt_va, p_va_t, multi_class="ovr", average="macro")), 4),
        },
        "FineTuned896_MorphV2_SVC": {
            "val_acc": round(float(accuracy_score(yt_va, p_svc_va.argmax(1))), 4),
            "val_f1": round(float(f1_score(yt_va, p_svc_va.argmax(1), average="macro", zero_division=0)), 4),
            "val_auc": round(float(roc_auc_score(yt_va, p_svc_va, multi_class="ovr", average="macro")), 4),
        },
        "Blend_50End2EndTTA_50SVC": {
            "val_acc": round(float(accuracy_score(yt_va, p_blend_va.argmax(1))), 4),
            "val_f1": round(float(f1_score(yt_va, p_blend_va.argmax(1), average="macro", zero_division=0)), 4),
            "val_auc": round(float(roc_auc_score(yt_va, p_blend_va, multi_class="ovr", average="macro")), 4),
        },
    }

    report = {
        "best_epoch": best_ep,
        "total_sec": round(time.time() - t_start, 1),
        "history": history,
        "val_attn_by_class": attn_by_cls,
        "posthoc_val_comparison": posthoc,
        "val_cm_best_tta": confusion_matrix(yt_va, p_va_t.argmax(1)).tolist(),
    }
    with open(RES_DIR / "mv96_training_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\n=== MV96 VAL SUMMARY ===", flush=True)
    print(json.dumps(posthoc, indent=2), flush=True)


if __name__ == "__main__":
    main()
