# NeuroAgeAI Lightweight Optimization & Separability Report (Train + Val Only)

**Scope & Strict Compliance**:
- **Zero Locked-Test Access**: `Test (N=131)` was never loaded or touched during all `66` experiments (`15m 24s` total runtime on CPU).
- **Zero `96³` Retraining**: Reused cached `E37` (`Dis_896`, `Hippo_768`, `BA_908`, `Morph_34`) and `MV96` (`mv_tr/va`, `mv_fix_tr/va`, `MorphV2_44`) representations.
- **5-Class Integrity Preserved**: `Healthy`, `AD`, `MCI`, `PD`, `Tumor` kept completely separate.
- **Production Preserved**: Zero modifications to `app/`, `models/`, `IEEE_Submission_Paper/`, or the `5.60y` MAE brain-age pipeline.

---

## 1. Validation-Selected Top Candidates ([LIGHTWEIGHT_TRAINVAL_COMPARISON.csv](file:///D:/NeuroAgeAI/research_optimization/LIGHTWEIGHT_TRAINVAL_COMPARISON.csv))

Ranked strictly by **Validation Macro-F1** (primary), **Validation Accuracy** (secondary), and lowest **Log-Loss**:

| Exp | View | Classifier | Unbiased 5-Fold Train GroupCV Acc / F1 | Val Acc (`N=134`) | Val Bal Acc | Val Macro-F1 | Val AUC | Val LogLoss |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`L12`** *(Best Pure Frozen & Overall Val Winner)* | `E37_StreamL2` | `PowerTrans + SVC_RBF(sqrt, C=3)` | **72.02% / 0.6886** | **79.10%** (`106/134`) | **76.07%** | **0.7684** | 0.9381 | 0.6365 |
| **`L07`** | `E37_StreamL2` | `SVC_RBF(sqrt, C=3.0)` | 71.38% / 0.6812 | 77.61% | 75.02% | 0.7565 | 0.9363 | 0.6350 |
| **`L09`** | `E37_StreamL2` | `SVC_RBF(bal, C=2.5)` | 69.47% / 0.6742 | 76.87% | 73.97% | 0.7433 | 0.9321 | 0.6590 |
| **`L43`** *(Uses MV96)* | `Mega_AllStreams_3414` | `SVC_RBF(w025, C=3.0)` | *Omitted (MV96 tuned)* | 77.61% | 74.52% | 0.7427 | 0.9409 | 0.6178 |
| **`L15`** | `Frozen_NoBA_MorphV2` | `SVC_RBF(bal, C=2.5)` | 70.58% / 0.6813 | 76.87% | 73.91% | 0.7427 | 0.9341 | 0.6532 |
| **`L08`** | `E37_StreamL2` | `SVC_RBF(w025, C=3.5)` | 71.07% / 0.6774 | 76.87% | 72.80% | 0.7378 | 0.9386 | 0.6247 |
| **`L61`** *(Best Ensemble / Best Calibration & AUC)* | `Ensemble` | `GeoMean(E37+MV96+Jnt+MLP+PCA)` | *Omitted (MV96 tuned)* | 77.61% | 74.20% | 0.7363 | **0.9467** | **0.5864** |
| **`L01`** *(Prior E37 Ref)* | `E37_Orig_1838` | `SVC_RBF(sqrt, C=3.0)` | 69.32% / 0.6615 | 76.12% | 72.27% | 0.7314 | 0.9341 | 0.6445 |

### Why `L12` (`E37_StreamL2 | PowerTrans + SVC_RBF`) Jumped Across Both CV and Validation
1. **Per-Stream `L2` Normalization**: Equalizes vector norms across heterogeneous feature blocks (`Dis_128`, `Dis_768`, `Hippo_768`, `MorphV2_44`, `BA_Dense140`) so higher-variance blocks do not dominate RBF distances.
2. **Yeo-Johnson `PowerTransformer` (Fitted Strictly Inside Train/CV Folds)**: Gaussianizes skewed GELU/DenseNet activations and morphometric tails before `SVC_RBF`, lifting 5-fold Train GroupCV from `69.32% -> 72.02%` (`+2.70%`) and Validation from `76.12% -> 79.10%` (`95% Val Bootstrap CI: [73.13%, 85.82%]` Acc, `[0.6782, 0.8361]` F1).
3. **Validation Confusion Matrix of `L12` (`N=134`)**: `Healthy 28/38`, `AD 6/9`, `MCI 26/31`, `PD 13/22`, `Tumor 33/34` (`106/134 = 79.10%`).
4. **Why ExtraTrees/HistGBDT/KNN/Specialist-Reweighting Lagged**: Tree ensembles (`PCA64+ExtraTrees = 67.16%`, `HistGBDT = 62.69%`), `CosineKNN` (`70.15%`), and binary-pair reweighting (`75.37%`) underperformed smooth regularized RBF/probability fusion in continuous 1,800–3,400-D space.

---

## 2. Diagnostic Discovery: `AD/MCI` vs. `PD/Healthy` Separability ([lightweight_study_summary.json](file:///D:/NeuroAgeAI/research_optimization/lightweight_study_summary.json))

| Pairwise Validation Diagnostic | Key Feature Stream AUCs | Age Match | Pre-Stripped Rate | Scientific Takeaway |
|---|---|---|---:|---|
| **`AD` vs `MCI` Within `OASIS-1/2` (`Train: 54/131, Val: 9/31`)** | `BA_Swin_768`: **`0.8996`** (`90.0%` Acc), `Hippo_768`: **`0.8495`**, `MorphV2_44`: `0.8387`, `Dis_3D_128`: `0.8280` | `76.65y` vs `76.90y` *(matched)* | `1.00` vs `1.00` *(matched)* | **True anatomical separation exists** (`csf_global` `d=-0.96`, `q25` `d=+0.94`, `blk8_max` `d=-0.91`), limited mainly by `55` AD Train scans. |
| **`PD` vs `Healthy` Across All Cohorts (`Train: 91/190, Val: 22/38`)** | `Dis_Swin_768`: `0.9079`, `Dis_3D_128`: `0.8995`, `MV96_5View_768`: `0.8935`, `MorphV2_44`: `0.8481` | `69.16y` vs `70.78y` | `31.9%` PD vs `66.7%` HC | **Heavily inflated by site/skull-strip asymmetry** (`grad_std` `d=+0.91`) between OpenNeuro and Radiata. |
| **`PD` vs `Healthy` Within `OpenNeuro` (`Train: 51/56, Val: 14/7`)** | `Dis_3D_128` (SVC): **`0.7449`**, `Hippo_768`: `0.5714`, `Dis_Swin_768`: **`0.4388`**, `MV96_5View_768`: **`0.4286`**, `MorphV2_44`: **`0.3980`** | `67.72y` vs `70.95y` | `55.4%` vs `69.8%` | **Crucial Root Cause Found:** 2D slices lose `PD vs HC` signal inside OpenNeuro (`<0.50` AUC); only 3D `Dis_3D_128` (`0.7449` AUC) preserves real PD structure! |

---

## 3. Is One Final Locked-Test Evaluation Worth Running?

- **Yes — strictly for `L12` (`E37_StreamL2 | PowerTrans + SVC_RBF`) alongside `L61` (`GeoMean` 5-family ensemble) as a single final locked check (if you approve).**
  - **Why it is scientifically justified**: Unlike `MV96` (which boosted Train CV optimistically and amplified site classification to `82.44%`), **`L12` uses zero MV96 fine-tuning**, improves **unbiased 5-fold Train GroupCV** (`69.32% -> 72.02%`) AND **Validation** (`76.12% -> 79.10%`, `95% CI [73.13%, 85.82%]`), and takes ~5 seconds to fit.
  - **Realistic Expectation (No Fabrication)**: Because 5-fold Train GroupCV sits at `72.02%` and `PD/Healthy` within OpenNeuro has limited 2D separability, `L12` may land around **`72%–76%` on Locked Test (`N=131`)**. Reaching `75.00%` (`>=99/131`) is **plausible (`1–2` scans above `74.05%`), not guaranteed**.
- **If Locked Test Still Stops Below 75%, Most Efficient Next Experiment**:
  - Do **NOT** spend more time tuning 2D Swin slices or MLPs on the same features. The diagnostic proves the next bottleneck is **`PD vs Healthy` within-cohort 3D sensitivity (`0.7449` 3D AUC vs `0.44` 2D AUC)** and **`AD` sample scarcity (`55` Train scans)**:
    1. **3D-Focused Brainstem/Substantia Nigra + Hippocampal Sub-Volume Ensemble** (e.g., cropping `MNI152` anatomical ROIs directly for lightweight 3D features or using `harmonized_brain_age` `BA_Swin_768` specifically for `AD vs MCI` where it reached **`0.8996` binary AUC**!), OR
    2. **DUA-Approved Cohort Expansion (`ADNI + OASIS-3 + PPMI`)**, which directly cures both the `55`-scan `AD` ceiling and within-scanner `PD` contrast.
