"""
Step 3 (Disease Classification):
Build strictly subject-disjoint, stratified Train (~70%), Validation (~15%), and Held-Out Test (~15%)
splits from processed_manifest.csv.

Guarantees:
- 0 subject overlap between Train, Val, and Test (all sessions/visits of a subject stay in 1 split).
- Stratification preserves rare classes (especially AD) and balances multi-source cohorts across splits.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(r"D:\NeuroAgeAI\disease_classification")
MANIFEST_DIR = ROOT / "manifests"

CLASSES = ["Healthy", "AD", "MCI", "PD", "Tumor"]
PRIORITY = {"AD": 4, "PD": 3, "MCI": 2, "Tumor": 1, "Healthy": 0}


def main():
    in_csv = MANIFEST_DIR / "processed_manifest.csv"
    with open(in_csv, "r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    # Exclude openneuro_ds004471 (post-contrast gadolinium T1ce DBS scans) to avoid contrast shortcut in PD
    rows = [r for r in all_rows if r["source_dataset"] != "openneuro_ds004471"]
    print(f"Loaded processed_manifest.csv: {len(all_rows)} scans -> kept {len(rows)} pure non-contrast T1w scans (excluded ds004471 T1ce={len(all_rows)-len(rows)})")

    # Group all scans strictly by subject_uid
    subj_to_rows = defaultdict(list)
    for r in rows:
        subj_to_rows[r["subject_uid"]].append(r)

    subjects = sorted(subj_to_rows.keys())
    subj_strata = []
    for s in subjects:
        srows = subj_to_rows[s]
        # Stratify by highest-priority class present for this subject + source group (OpenNeuro vs radiata/BraTS)
        dom_cls = max((r["class_name"] for r in srows), key=lambda c: PRIORITY[c])
        src_dom = "openneuro" if srows[0]["source_dataset"].startswith("openneuro") else "mni_atlas"
        # Combine for Healthy & Tumor (multi-source); keep AD/MCI/PD clean
        if dom_cls in ("Healthy", "Tumor"):
            stratum = f"{dom_cls}_{src_dom}"
        else:
            stratum = dom_cls
        subj_strata.append(stratum)

    # Check minimum stratum count >= 4 so stratified split never crashes
    st_counts = Counter(subj_strata)
    subj_strata_safe = [st if st_counts[st] >= 4 else st.split("_")[0] for st in subj_strata]

    idx_all = np.arange(len(subjects))
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, hold_idx = next(sss1.split(idx_all, subj_strata_safe))

    hold_strata = [subj_strata_safe[i] for i in hold_idx]
    hc = Counter(hold_strata)
    hold_strata_safe = [st if hc[st] >= 2 else st.split("_")[0] for st in hold_strata]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_sub, test_sub = next(sss2.split(hold_idx, hold_strata_safe))
    val_idx = hold_idx[val_sub]
    test_idx = hold_idx[test_sub]

    split_map = {}
    for i in train_idx:
        split_map[subjects[i]] = "train"
    for i in val_idx:
        split_map[subjects[i]] = "val"
    for i in test_idx:
        split_map[subjects[i]] = "test"

    split_rows = {"train": [], "val": [], "test": []}
    for r in rows:
        sp = split_map[r["subject_uid"]]
        split_rows[sp].append({**r, "split": sp})

    # Verify strict subject disjointness
    tr_s = {r["subject_uid"] for r in split_rows["train"]}
    va_s = {r["subject_uid"] for r in split_rows["val"]}
    te_s = {r["subject_uid"] for r in split_rows["test"]}
    assert len(tr_s & va_s) == 0, "Leakage: train & val share subjects!"
    assert len(tr_s & te_s) == 0, "Leakage: train & test share subjects!"
    assert len(va_s & te_s) == 0, "Leakage: val & test share subjects!"
    assert len(tr_s) + len(va_s) + len(te_s) == len(subjects)

    summary = {"total_scans": len(rows), "total_subjects": len(subjects), "splits": {}}
    fieldnames = list(rows[0].keys()) + ["split"]
    for sp in ["train", "val", "test"]:
        srows = split_rows[sp]
        out_p = MANIFEST_DIR / f"{sp}.csv"
        with open(out_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(srows)
        cls_cnt = dict(Counter(r["class_name"] for r in srows))
        subj_cls = {}
        for c in CLASSES:
            subj_cls[c] = len({r["subject_uid"] for r in srows if r["class_name"] == c})
        src_cnt = dict(Counter((r["class_name"], r["source_dataset"]) for r in srows))
        summary["splits"][sp] = {
            "scans": len(srows),
            "unique_subjects": len({r["subject_uid"] for r in srows}),
            "class_scans": {c: cls_cnt.get(c, 0) for c in CLASSES},
            "class_subjects": subj_cls,
        }
        print(f"\n[{sp.upper()}] scans={len(srows)} subjects={summary['splits'][sp]['unique_subjects']}")
        for c in CLASSES:
            srcs = {k[1]: v for k, v in src_cnt.items() if k[0] == c}
            print(f"  {c:8s}: {cls_cnt.get(c, 0):3d} scans ({subj_cls[c]:3d} subj) | sources={srcs}")

    with open(MANIFEST_DIR / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n0 subject overlap verified across train/val/test! Saved split_summary.json.")


if __name__ == "__main__":
    main()
