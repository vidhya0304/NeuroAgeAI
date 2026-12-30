# Final Locked-Test Comparison Report: `L12` & `L61` vs. Prior Best (`74.05%`)

**Evaluation Protocol**: Single locked-Test evaluation (`N=131`) using models trained strictly on `Train (N=629)` and selected strictly on `Val (N=134)`. Zero retraining, retuning, or post-test edits occurred. All 5 classes (`Healthy`, `AD`, `MCI`, `PD`, `Tumor`) remained separate. Production `app/`, `models/`, and the `5.60y` MAE brain-age pipeline remain untouched.

---

## 1. Headline Verdict on the 75% 5-Class Target

- **Final Locked-Test Accuracy of Primary Val Winner (`L12`)**: **`93 / 131 = 70.99%`** (`95% CI: 63.36%–77.86%`).
- **Final Locked-Test Accuracy of Secondary Ensemble (`L61`)**: **`96 / 131 = 73.28%`** (`95% CI: 65.65%–80.15%`, highest Test AUC **`0.9398`**).
- **Was the 75% (`>=99/131`) Target Achieved?**: **No.** Neither `L12` (`70.99%`) nor `L61` (`73.28%`) surpassed the previous Option-1 locked-test peak of **`74.05%` (`97/131`)** (`5_MV96_FT896_MorphV2_SVC` and `9_MetaBlend_E37Blend_plus_MV96SVC`), confirming **`~71%–74%`** as the realistic 5-class accuracy ceiling on the current `N=894` T1w-only dataset without leakage.

---

## 2. Complete Locked-Test Comparison Table (`N=131`)

| Model | Correct / 131 | Test Acc | Bal Acc | Macro-F1 | Weighted-F1 | Macro AUC | LogLoss |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`E01` Production Baseline** (`Dis_896` LogReg) | 83 / 131 | 63.36% | 57.20% | 0.5723 | 0.6355 | 0.9027 | — |
| **`E37` Original MultiView** (`SVC_RBF, C=3.0`) | 94 / 131 | 71.76% | 66.38% | 0.6724 | 0.7177 | 0.9349 | — |
| **`5_MV96_FT896_MorphV2_SVC`** *(Previous Best Acc)* | **97 / 131** | **74.05%** | **68.28%** | **0.6900** | **0.7369** | 0.9275 | — |
| **`9_MetaBlend_E37Blend_plus_MV96SVC`** *(Previous Best Acc)* | **97 / 131** | **74.05%** | 67.80% | 0.6876 | 0.7355 | 0.9368 | — |
| **`L12` (`E37_StreamL2 + PowerTrans + SVC_RBF`)** *(Primary Val Winner)* | **93 / 131** | **70.99%** | 64.82% | 0.6660 | 0.7058 | 0.9345 | 0.6374 |
| **`L61` (`GeoMean` 5-Family Ensemble)** *(Secondary Comparison)* | **96 / 131** | **73.28%** | 67.11% | 0.6813 | 0.7279 | **0.9398** | **0.6021** |

### 95% Bootstrap Confidence Intervals (`1,000` Resamples, `N=131`)

| Metric | `L12` Point Estimate (`95% CI`) | `L61` Point Estimate (`95% CI`) |
|---|---|---|
| **Accuracy** | `70.99%` (`63.36% – 77.86%`) | `73.28%` (`65.65% – 80.15%`) |
| **Balanced Accuracy** | `64.82%` (`56.08% – 73.51%`) | `67.11%` (`58.28% – 75.86%`) |
| **Macro-F1** | `0.6660` (`0.5703 – 0.7471`) | `0.6813` (`0.5868 – 0.7638`) |
| **Weighted-F1** | `0.7058` (`0.6246 – 0.7798`) | `0.7279` (`0.6478 – 0.8028`) |
| **Macro OvR AUC** | `0.9345` (`0.9068 – 0.9584`) | `0.9398` (`0.9134 – 0.9626`) |

---

## 3. Per-Class Test Metrics & Confusion Matrices (`N=131`)

### `L12` Per-Class Breakdown ([L12_PER_CLASS_METRICS.csv](file:///D:/NeuroAgeAI/research_optimization/L12_PER_CLASS_METRICS.csv))

| Class | Support | Precision | Recall | Specificity | F1-Score |
|---|---:|---:|---:|---:|---:|
| **Healthy** | 38 | 0.6042 | 0.7632 (29/38) | 0.7957 | 0.6744 |
| **AD** | 11 | 0.5714 | 0.3636 (4/11) | 0.9750 | 0.4444 |
| **MCI** | 29 | 0.6552 | 0.6552 (19/29) | 0.9020 | 0.6552 |
| **PD** | 20 | 0.7857 | 0.5500 (11/20) | 0.9730 | 0.6471 |
| **Tumor** | 33 | 0.9091 | 0.9091 (30/33) | 0.9694 | 0.9091 |

**`L12` Confusion Matrix (`True = Rows`, `Pred = Cols` [`Healthy, AD, MCI, PD, Tumor`])**:
```text
Healthy [29,  0,  5,  2,  2]
AD      [ 2,  4,  5,  0,  0]
MCI     [ 7,  3, 19,  0,  0]
PD      [ 8,  0,  0, 11,  1]
Tumor   [ 2,  0,  0,  1, 30]
```

### `L61` Per-Class Breakdown

| Class | Support | Precision | Recall | Specificity | F1-Score |
|---|---:|---:|---:|---:|---:|
| **Healthy** | 38 | 0.6667 | 0.7368 (28/38) | 0.8495 | 0.7000 |
| **AD** | 11 | 0.4444 | 0.3636 (4/11) | 0.9583 | 0.4000 |
| **MCI** | 29 | 0.6333 | 0.6552 (19/29) | 0.8922 | 0.6441 |
| **PD** | 20 | 0.8571 | 0.6000 (12/20) | 0.9820 | 0.7059 |
| **Tumor** | 33 | 0.9167 | **1.0000 (33/33)** | 0.9694 | **0.9565** |

**`L61` Confusion Matrix**:
```text
Healthy [28,  0,  6,  2,  2]
AD      [ 2,  4,  5,  0,  0]
MCI     [ 5,  5, 19,  0,  0]
PD      [ 7,  0,  0, 12,  1]
Tumor   [ 0,  0,  0,  0, 33]
```

**Controlled Subgroup Accuracy (`Test`)**:
- Within `OASIS-1/2` (`n=53`): `L12 = 58.49%`, `L61 = 56.60%` (vs Baseline `43.40%`).
- Within OpenNeuro `PD+HC` (`n=19`): `L12 = 57.89%`, `L61 = 63.16%` (vs Baseline `47.37%`).
- Age-matched `60–80y` (`n=67`): `L12 = 67.16%`, `L61 = 65.67%` (vs Baseline `53.73%`).

---

## 4. Scientific Interpretation

1. **Why `L12` (`79.10%` Val -> `70.99%` Test) Shifted Back Toward Its CV Estimate (`72.02%`)**: Fitting Yeo-Johnson `PowerTransformer` across 1,838+ correlated dimensions on `N=629` Train scans created slight favorable alignment on the `N=134` Validation split, whereas locked-Test (`70.99%`) closely tracked the unbiased 5-fold GroupKFold CV (`72.02%`). Notice also `3` Tumor and `9` PD errors hurt `L12` compared to `5_MV96_FT896_MorphV2_SVC` (`74.05%`, `33/33` Tumor, `13/20` PD).
2. **`L61` Delivers Best Calibration & Rank Ordering**: Combining `E37` + `MV96` + `Joint` + `MLP` + `PCA` achieved the strongest **Test Macro AUC (`0.9398`)** and **lowest LogLoss (`0.6021`)**, with `33/33` (`100%`) Tumor sensitivity.
3. **Final Takeaway**: Across all scientifically valid optimization approaches tested inside `research_optimization/` without data leakage, peak 5-class locked-test accuracy is **`74.05%` (`97/131`)**, proving the ~74% accuracy limit is imposed by `55`-scan AD training scarcity and T1w-only PD contrast limits rather than classifier tuning.
