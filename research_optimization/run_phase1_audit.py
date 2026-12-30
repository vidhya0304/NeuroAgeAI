"""
Phase 1 Complete Audit Script for NeuroAgeAI Disease Classification.
Read-only over D:/NeuroAgeAI/{disease_classification,harmonized_brain_age,models};
writes outputs strictly inside D:/NeuroAgeAI/research_optimization/.
"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"D:\NeuroAgeAI")
DC_MAN = ROOT / "disease_classification" / "manifests"
HA_MAN = ROOT / "harmonized_brain_age" / "manifests"
OUT_DIR = ROOT / "research_optimization"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    tr = load_csv(DC_MAN / "train.csv")
    va = load_csv(DC_MAN / "val.csv")
    te = load_csv(DC_MAN / "test.csv")
    raw = load_csv(DC_MAN / "raw_manifest.csv")
    proc = load_csv(DC_MAN / "processed_manifest.csv")

    print("=== 1. SPLIT COUNTS & LEAKAGE CHECK ===")
    splits = {"train": tr, "val": va, "test": te}
    subj_sets = {k: {r["subject_uid"] for r in v} for k, v in splits.items()}
    print("train & val overlap:", len(subj_sets["train"] & subj_sets["val"]))
    print("train & test overlap:", len(subj_sets["train"] & subj_sets["test"]))
    print("val & test overlap:", len(subj_sets["val"] & subj_sets["test"]))

    # Exact MD5 duplicate volume check across processed_path
    hashes = {}
    dup_cross = []
    dup_within = []
    for sp_name, rows in splits.items():
        for r in rows:
            p = r["processed_path"]
            md = file_md5(p)
            if md in hashes:
                prev_sp, prev_id = hashes[md]
                if prev_sp != sp_name:
                    dup_cross.append((sp_name, r["sample_id"], prev_sp, prev_id))
                else:
                    dup_within.append((sp_name, r["sample_id"], prev_id))
            else:
                hashes[md] = (sp_name, r["sample_id"])
    print("MD5 duplicate scans across splits:", len(dup_cross), dup_cross[:5])
    print("MD5 duplicate scans within same split:", len(dup_within), dup_within[:5])

    print("\n=== 2. PER-CLASS SUBJECTS, SCANS, SCANS/SUBJECT ===")
    classes = ["Healthy", "AD", "MCI", "PD", "Tumor"]
    for sp_name, rows in splits.items():
        print(f"-- {sp_name.upper()} (scans={len(rows)}, subjects={len(subj_sets[sp_name])}) --")
        for c in classes:
            crows = [r for r in rows if r["class_name"] == c]
            csubs = {r["subject_uid"] for r in crows}
            ages = []
            for r in crows:
                try:
                    ages.append(float(r["age"]))
                except Exception:
                    pass
            age_str = (
                f"{np.mean(ages):.1f}+/-{np.std(ages):.1f} ({np.min(ages):.0f}-{np.max(ages):.0f}, n={len(ages)})"
                if ages else f"missing all (n_miss={len(crows)})"
            )
            sk_str = dict(Counter(r["already_skull_stripped"] for r in crows))
            print(f"  {c:8s}: scans={len(crows):3d} | subj={len(csubs):3d} | ratio={len(crows)/max(1,len(csubs)):.2f} | age={age_str} | pre_stripped={sk_str}")

    print("\n=== 3. CLASS x SOURCE DATASET MATRIX ===")
    all_rows = tr + va + te
    srcs = sorted({r["source_dataset"] for r in all_rows})
    for s in srcs:
        srows = [r for r in all_rows if r["source_dataset"] == s]
        cc = dict(Counter(r["class_name"] for r in srows))
        sp_c = dict(Counter(r["split"] for r in srows))
        print(f"  {s:20s}: total={len(srows):3d} | classes={cc} | splits={sp_c}")

    print("\n=== 4. CROSS-PIPELINE OVERLAP (harmonized_brain_age vs disease test) ===")
    ha_tr = load_csv(HA_MAN / "train.csv")
    ha_va = load_csv(HA_MAN / "val.csv")
    ha_te = load_csv(HA_MAN / "test.csv")
    ha_tr_sub = {r["subject_uid"] for r in ha_tr}
    ha_all_sub = ha_tr_sub | {r["subject_uid"] for r in ha_va} | {r["subject_uid"] for r in ha_te}
    # normalize uid formats
    ha_pids = {r.get("participant_id", r["subject_uid"].split("_", 1)[-1]) for r in ha_tr}
    dc_te_pids = {r["subject_uid"].split("_", 1)[-1] for r in te}
    print("Direct subject_uid overlap (HA train vs DC test):", len(ha_tr_sub & subj_sets["test"]))
    print("Participant suffix overlap (HA train vs DC test):", sorted(list(ha_pids & dc_te_pids))[:15], "count=", len(ha_pids & dc_te_pids))

    print("\n=== 5. CHECKPOINT & HISTORY AUDIT ===")
    ckpt = torch.load(ROOT / "models" / "disease_classifier.pth", map_location="cpu", weights_only=False)
    print("Checkpoint keys:", list(ckpt.keys()))
    print("Best epoch:", ckpt.get("epoch"), "val_acc:", ckpt.get("val_acc"), "val_macro_f1:", ckpt.get("val_macro_f1"), "cal:", ckpt.get("calibration_info"))
    te_ev = json.load(open(DC_MAN / "test_evaluation.json"))
    print("Locked Test acc:", te_ev["test_accuracy"], "macro_f1:", te_ev["test_macro_f1"], "weighted_f1:", te_ev["test_weighted_f1"], "auc:", te_ev["test_macro_ovr_auc"])


if __name__ == "__main__":
    main()
