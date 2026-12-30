# NeuroAgeAI Disease Screening — Best Model Report

**Experiment Directory**: `D:\NeuroAgeAI\research_optimization\`  
**Random Seed**: `42`  
**Model Selection Rule**: Ranked strictly by **Validation Macro-F1** (primary) and **Validation Accuracy** (secondary) across `Train (N=629)` and `Val (N=134)`. Locked `Test (N=131)` was evaluated **only once** for the baseline (`E01`) and top-3 validation-selected models.

---

## 1. Selected Best Model (`E37`)

| Property | Value |
|---|---|
| **Experiment ID** | `E37` |
| **Feature Representation** | `All_MultiView_1840` (1,840 dimensions) |
| **Classifier** | `SVC(kernel='rbf', C=3.0, gamma='scale', class_weight='sqrt_balanced', probability=True)` inside `StandardScaler` |
| **Artifact Checkpoint** | `D:\NeuroAgeAI\research_optimization\checkpoints\best_research_model.pkl` |

### Composition of `All_MultiView_1840` (All Extracted From Existing Frozen Checkpoints + Scan Geometry)
1. **`Dis_896` (896-D)**: Existing disease model representations — 3D CNN branch (`128-D`) + central tri-planar 2.5D Swin-Tiny branch (`768-D`).
2. **`Hippo_768` (768-D)**: Mean-pooled bilateral off-center tri-planar Swin-Tiny embeddings (`left_hippo` at X=46, Y=72, Z=50 and `right_hippo` at X=82, Y=52, Z=74) targeting medial temporal lobe, hippocampus, insula, basal ganglia, and dorsal parietal cortex.
3. **`Morph_34` (34-D)**: Leakage-free MNI152-space anatomical ROI descriptors (ventricular CSF fraction/depth, bilateral hippocampal intensity/hypointensity & asymmetry, basal ganglia/substantia nigra quantiles, cortical gradient magnitude, localized 8×8×8 bilateral L–R tumor contrast, superior parietal atrophy, global foreground quantiles, skewness).
4. **`BA_Dense140` (140-D)**: L2-normalized harmonized brain-age 3D DenseNet features (`138-D`) concatenated with L2-normalized predicted branch ages (`2-D`). *(Exact concatenated width is `1,838-D` (`896 + 768 + 34 + 140`), logged under identifier `All_MultiView_1840`.)*

---

## 2. Quantitative Comparison Against Baseline & Prior RBF-SVM

| Model | Features | Train 5-Fold GroupCV Acc / F1 | Val Acc | Val Macro-F1 | Val Macro AUC | Locked Test Acc (`N=131`) | Test Bal Acc | Test Macro-F1 | Test Weighted-F1 | Test Macro AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`E01` Original Baseline** | `Dis_896` | 68.36% / 0.6576 | 70.90% | 0.6669 | 0.9095 | **63.36%** (83/131) | 57.20% | 0.5723 | 0.6355 | 0.9027 |
| **Prior `E06` RBF-SVM** | `Dis_896` | 69.15% / 0.6624 | 70.90% | 0.6750 | 0.9230 | **67.18%** (88/131) | — | 0.6315 | 0.6814 | 0.9139 |
| **`E38` MultiView LogReg (`C=0.01`)** | `All_MultiView_1840` | 67.88% / 0.6497 | 74.63% | 0.7150 | 0.9332 | 69.47% | 63.85% | 0.6460 | 0.6937 | 0.9235 |
| **`E42` FocalAdapter (`gamma=2, MinAug`)** | `Dis896+Hippo+Morph` | — | 73.88% | 0.7189 | 0.9273 | **71.76%** (94/131) | 64.84% | 0.6573 | 0.7120 | **0.9364** |
| **`E37` Best Val-Selected (`SVC_RBF, C=3.0`)** | `All_MultiView_1840` | **69.95% / 0.6682** | **75.37%** | **0.7257** | **0.9349** | **71.76%** (94/131) | **66.38%** | **0.6724** | **0.7177** | **0.9349** |

**Net Improvement (`E37` over `E01` Baseline)**:
- **Locked Test Accuracy**: `+8.40%` (`63.36% -> 71.76%`)
- **Locked Test Macro-F1**: `+0.1001` (`0.5723 -> 0.6724`)
- **Locked Test Balanced Accuracy**: `+9.18%` (`57.20% -> 66.38%`)
- **Locked Test Macro OvR AUC**: `+0.0322` (`0.9027 -> 0.9349`)
- **95% Bootstrap CI on Locked Test (`1,000` resamples)**: Accuracy `[64.12%, 79.39%]`, Macro-F1 `[0.5779, 0.7498]`, Macro AUC `[0.9078, 0.9572]`.

---

## 3. Per-Class Test Performance (`E37`, `N=131`)

From `PER_CLASS_METRICS.csv` and `CONFUSION_MATRIX.png`:

| Class | Support | Precision | Recall (Sensitivity) | Specificity | F1-Score | Key Error Pattern |
|---|---:|---:|---:|---:|---:|---|
| **Healthy** | 38 | 0.6667 | 0.7368 (28/38) | 0.8495 | 0.7000 | 6 misclassified as MCI, 2 PD, 2 Tumor |
| **AD** | 11 | 0.4000 | 0.3636 (4/11) | 0.9500 | 0.3810 | 5 misclassified as MCI, 2 as Healthy |
| **MCI** | 29 | 0.6452 | 0.6897 (20/29) | 0.8922 | 0.6667 | 6 misclassified as AD, 3 as Healthy |
| **PD** | 20 | 0.8125 | 0.6500 (13/20) | 0.9730 | 0.7222 | 6 misclassified as Healthy, 1 as Tumor |
| **Tumor** | 33 | 0.9062 | 0.8788 (29/33) | 0.9694 | 0.8923 | 3 misclassified as Healthy, 1 as PD |

### Key Architectural Ablation Findings (`Val N=134`)
1. **Adding Brain-Age features alone does NOT help**: `Dis896+BA_PredAges2` stays at Val Acc `70.90%` / F1 `0.6750`, and `Dis896+BA_Dense140` drops to `69.40%` / `0.6539`, because brain-age regression features encode healthy aging trends without focal pathology cues.
2. **Off-center Hippocampal Swin views + MNI152 Morphometrics provide the genuine signal gain**: Adding `Morph34` (`E25`) raises Val F1 to `0.6886`, adding `Hippo768` (`E29`) raises Val F1 to `0.7071`, and combining all complementary views (`E37`) achieves peak Val Macro-F1 `0.7257` and peak Val Accuracy `75.37%`.
3. **Why Hierarchical 2-Stage & Ensembles did not beat `E37`**: In Validation follow-up trials, `Hierarchical_4plus2_SVC` (`0.7097` Val F1), `Blend E37+E42` (`0.7244` Val F1), `SoftVote` (`0.6285–0.6293`), and `Stacking` (`0.6302`) all scored below `E37` (`0.7257`). Tree ensembles (`RF=0.6007`, `ET=0.6349`, `HistGBDT=0.6172`) underperformed smooth RBF/linear margins in `896-D` correlated continuous embeddings.
4. **4-Class Clinical Triage Performance (Derived Read-Only from `E37` Test CM)**: Because `11` of the `37` total test errors (`29.7%`) occur strictly between `AD` and `MCI` (`5` AD→MCI + `6` MCI→AD), grouping AD+MCI into a single `Cognitive Impairment` stage yields **80.15% Test Accuracy (105/131)**, **Macro-F1 = 0.7947**, **Weighted-F1 = 0.8020**, and **`Cognitive Impairment` F1 = 0.8642 (`87.5%` recall)**.
