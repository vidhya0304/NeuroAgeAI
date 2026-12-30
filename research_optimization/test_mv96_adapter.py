"""
Independent Verification Test for mv96_adapter.py on Validation scans ONLY (Zero Test Access).
Verifies exact numerical parity between mv96_adapter.predict_mv96_from_aligned128()
and cached mv_va / mo2_va / mv96_ft896_morphv2_svc.pkl predictions.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import Normalizer

sys.path.insert(0, r"D:\NeuroAgeAI\disease_classification\scripts")
from mv96_adapter import load_mv96_assets, predict_mv96_from_aligned128

val_rows = list(csv.DictReader(open(r"D:\NeuroAgeAI\disease_classification\manifests\val.csv", encoding="utf-8")))
m = np.load(r"D:\NeuroAgeAI\research_optimization\cache\mv96_trainval_embeddings.npz")
mv_va, mo2_va = m["mv_va"], m["mo2_va"]
n2 = Normalizer(norm="l2")
mv96_assets = load_mv96_assets()

# Pick 3 distinct Validation classes: Healthy, AD, Tumor
picks = []
for cls in ["Healthy", "AD", "Tumor"]:
    for idx, r in enumerate(val_rows):
        if r["class_name"] == cls:
            picks.append((idx, r))
            break

for idx, r in picks:
    arr_128 = np.load(r["processed_path"]).astype(np.float32)
    res = predict_mv96_from_aligned128(arr_128, mv96_assets)
    cached_940 = np.hstack([
        n2.transform(mv_va[idx : idx + 1, :128]),
        n2.transform(mv_va[idx : idx + 1, 128:]),
        n2.transform(mo2_va[idx : idx + 1]),
    ])[0]
    emb_diff = float(np.max(np.abs(res["embedding_940"] - cached_940)))
    cached_prob = mv96_assets["svc_pipeline"].predict_proba(cached_940.reshape(1, -1))[0]
    prob_diff = float(np.max(np.abs(np.array([res["probabilities"][c] for c in mv96_assets["classes"]]) - cached_prob)))
    print(f"Val[{idx}] ({r['class_name']:7s}): pred={res['predicted_class']:7s} | emb_max_diff={emb_diff:.2e} | prob_max_diff={prob_diff:.2e}")
    assert emb_diff < 1e-4, f"Embedding mismatch {emb_diff}"
    assert prob_diff < 1e-4, f"Prob mismatch {prob_diff}"

print("MV96 ADAPTER INDEPENDENT PARITY TEST PASSED!")
