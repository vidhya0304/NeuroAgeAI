"""
Build Train (N=629) & Val (N=134) Multi-View 96^3 Cache ONLY (Zero Test Set Access).
Precomputes:
  - vol_96: (N, 1, 96, 96, 96) float16 foreground-Z-scored volumes
  - s2_orig: (N, 5, 14, 14, 384) float16 Swin Stage 0-5 features (5 anatomical planes)
  - s2_flip: (N, 5, 14, 14, 384) float16 Swin Stage 0-5 features from L-R flipped scan
Saves uncompressed .pt files into D:/NeuroAgeAI/research_optimization/cache/.
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"D:\NeuroAgeAI\research_optimization")
from multiview_model import prepare_scan_96_and_5views
sys.path.insert(0, r"D:\NeuroAgeAI\disease_classification\scripts")
from models_disease import DISEASE_CLASSES, HybridDiseaseMRIModel

ROOT = Path(r"D:\NeuroAgeAI")
DC_MAN = ROOT / "disease_classification" / "manifests"
CACHE_DIR = ROOT / "research_optimization" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def build_split(csv_path: Path, swin_front: torch.nn.Module, split_name: str, batch_scans: int = 8):
    t0 = time.time()
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)

    vol96_arr = torch.empty((n, 1, 96, 96, 96), dtype=torch.float16)
    s2_orig_arr = torch.empty((n, 5, 14, 14, 384), dtype=torch.float16)
    s2_flip_arr = torch.empty((n, 5, 14, 14, 384), dtype=torch.float16)
    y_arr = torch.empty((n,), dtype=torch.long)
    subs, srcs = [], []

    for st in range(0, n, batch_scans):
        en = min(n, st + batch_scans)
        batch_tri_o, batch_tri_f = [], []
        for idx in range(st, en):
            r = rows[idx]
            raw = np.load(r["processed_path"]).astype(np.float32)
            v96_o, tri_o = prepare_scan_96_and_5views(raw, flip_lr=False)
            _, tri_f = prepare_scan_96_and_5views(raw, flip_lr=True)
            vol96_arr[idx] = v96_o.half()
            y_arr[idx] = int(r["class_idx"])
            subs.append(r["subject_uid"])
            srcs.append(r["source_dataset"])
            batch_tri_o.append(tri_o)
            batch_tri_f.append(tri_f)

        bo = torch.stack(batch_tri_o, dim=0)  # (B, 5, 3, 224, 224)
        bf = torch.stack(batch_tri_f, dim=0)
        b = en - st
        with torch.inference_mode():
            fo = swin_front(bo.view(b * 5, 3, 224, 224)).view(b, 5, 14, 14, 384).half()
            ff = swin_front(bf.view(b * 5, 3, 224, 224)).view(b, 5, 14, 14, 384).half()
        s2_orig_arr[st:en] = fo
        s2_flip_arr[st:en] = ff

        if (en % 80 == 0) or en == n:
            print(f"[{split_name}] {en}/{n} scans processed ({time.time()-t0:.1f}s)", flush=True)

    out_path = CACHE_DIR / f"mv96_{split_name}.pt"
    torch.save({
        "vol_96": vol96_arr,
        "s2_orig": s2_orig_arr,
        "s2_flip": s2_flip_arr,
        "y": y_arr,
        "subject_uid": subs,
        "source_dataset": srcs,
    }, out_path)
    print(f"Saved {out_path} ({out_path.stat().st_size / (1024**2):.1f} MB) in {time.time()-t0:.1f}s", flush=True)


def main():
    torch.set_num_threads(10)
    ckpt = torch.load(ROOT / "models" / "disease_classifier.pth", map_location="cpu", weights_only=False)
    base_m = HybridDiseaseMRIModel(num_classes=len(DISEASE_CLASSES), use_pretrained_swin=False)
    base_m.load_state_dict(ckpt["model_state"])
    swin_front = base_m.swin.features[:6].eval()

    # Strictly Train & Val ONLY
    build_split(DC_MAN / "train.csv", swin_front, "train")
    build_split(DC_MAN / "val.csv", swin_front, "val")


if __name__ == "__main__":
    main()
