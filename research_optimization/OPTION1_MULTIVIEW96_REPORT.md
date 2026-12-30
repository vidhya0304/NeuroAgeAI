# NeuroAgeAI Option 1 Report: End-to-End Multi-Slice (`96³` 3D CNN + 5-View Attention Swin-Tiny)

**Experiment Directory**: `D:\NeuroAgeAI\research_optimization\`  
**Preservation Verified**: Production `D:\NeuroAgeAI\app\`, `D:\NeuroAgeAI\models\disease_classifier.pth`, `IEEE_Submission_Paper/`, and the `5.60y` MAE Harmonized Brain-Age pipeline remain **100% untouched**.  
**5-Class Constraint**: All five categories (`Healthy`, `AD`, `MCI`, `PD`, `Tumor`) remained strictly separate throughout training, validation selection, and locked test evaluation.

---

## 1. Architecture & Training Methodology Implemented

Implemented in [multiview_model.py](file:///D:/NeuroAgeAI/research_optimization/multiview_model.py), [build_multiview_trainval_cache.py](file:///D:/NeuroAgeAI/research_optimization/build_multiview_trainval_cache.py), and [train_multiview_96.py](file:///D:/NeuroAgeAI/research_optimization/train_multiview_96.py):

1. **Five Anatomical Tri-Planar Views (`224×224`) in MNI152 `128³` Space**:
   - `central_ref` `(64, 64, 64)` — whole-brain reference
   - `left_hippo_mtl` `(44, 72, 48)` — left hippocampus & medial temporal lobe
   - `right_hippo_mtl` `(84, 72, 48)` — right hippocampus & medial temporal lobe
   - `midbrain_bg_pd` `(60, 62, 40)` — midbrain / substantia nigra / basal ganglia (PD focus)
   - `dorsal_precuneus` `(68, 46, 82)` — precuneus, posterior cingulate, superior parietal cortex
2. **`96³` 3D ResNet Branch (`Disease3DBranch96`)**: `3.375×` higher voxel resolution than production `64³`, yielding a `12×12×12` `cam_target` grid (`1,728` cells vs `512`), warm-started from `models/disease_classifier.pth`.
3. **Gated MIL View Attention (`GatedViewAttention`)**: Learnable per-view positional embeddings + gated `tanh ⊙ sigmoid` attention pooling anchored to the central plane (`0.45*central + 0.40*att + 0.15*mean`).
4. **Augmentation & Loss**: Coherent 3D + 5-view L–R flipping (`p=0.5`), 3D `±2` voxel shift jitter, skull-rim mask erosion (`p=0.15`), intensity gain/bias/noise, View Dropout (`p=0.15`), Manifold Mixup (`Beta(0.4, 0.4)`, `p=0.35`), **Logit-Adjusted Focal Loss (`τ=0.55, γ=1.5`) + `0.30*Aux3D`**, cosine schedule (`8` epochs), and L–R Test-Time Augmentation (`TTA`).

---

## 2. Validation Selection vs. Single Locked-Test Evaluation (`N=131`)

All models were ranked and frozen strictly using `Train (N=629)` and `Val (N=134)` ([val_final_model_selection.json](file:///D:/NeuroAgeAI/research_optimization/val_final_model_selection.json)), then evaluated once on Locked Test ([MV96_FINAL_TEST_RESULTS.json](file:///D:/NeuroAgeAI/research_optimization/MV96_FINAL_TEST_RESULTS.json)):

| Model | Val Acc | Val Macro-F1 | Val AUC | Locked Test Acc (`N=131`) | Test Bal Acc | Test Macro-F1 | Test Weighted-F1 | Test Macro AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`E01` Original Production Baseline** | 70.90% | 0.6669 | 0.9095 | **63.36%** | 57.20% | 0.5723 | 0.6355 | 0.9027 |
| **`E37` Prior Research Best** (`SVC_RBF, C=3.0`) | 75.37% | 0.7257 | 0.9349 | **71.76%** | 66.38% | 0.6724 | 0.7177 | 0.9349 |
| **`2_E37_Blend_50SVC_50FixedMLP`** *(Primary Val Winner)* | **76.87%** | **0.7394** | 0.9375 | **70.23%** (92/131) | 63.82% | 0.6505 | 0.6981 | **0.9365** |
| **`6_Joint_E37_MV96_MorphV2_SVC`** *(Tied Best Val Acc)* | **76.87%** | 0.7230 | 0.9445 | **73.28%** (96/131) | 66.80% | 0.6834 | 0.7257 | 0.9334 |
| **`7_Joint_E37_MV96Fixed_MorphV2_SVC`** *(Fixed Ep8, Zero Val Peek)* | **76.87%** | 0.7230 | **0.9448** | **72.52%** (95/131) | 66.11% | 0.6742 | 0.7188 | 0.9333 |
| **`5_MV96_FT896_MorphV2_SVC`** *(Standalone Option-1)* | 73.13% | 0.6992 | 0.9410 | **74.05%** (97/131) | 68.28% | **0.6900** | **0.7369** | 0.9275 |
| **`9_MetaBlend_E37Blend_plus_MV96SVC`** | 75.37% | 0.7184 | 0.9454 | **74.05%** (97/131) | 67.80% | 0.6876 | 0.7355 | **0.9368** |
| **`4_MV96_End2End_FixedEp8_TTA`** *(Pure Neural Ep8)* | 60.45% | 0.5481 | 0.9026 | **68.70%** (90/131) | **71.00%** | 0.6525 | 0.6650 | 0.9173 |
| **`3_MV96_End2End_BestVal_TTA`** *(Pure Neural Ep7)* | 62.69% | 0.5714 | 0.9028 | **64.12%** (84/131) | 64.49% | 0.6023 | 0.6217 | 0.9187 |

*(Note: `1_E37_SVC_RBF (Reference)` re-run with mean-normalized `sqrt` weights scored `73.28%` Test Acc / `0.6880` Macro-F1; original unnormalized `E37` in `EXPERIMENT_COMPARISON.csv` scored `71.76%` / `0.6724`.)*

### Per-Class Locked-Test Breakdown of Top Option-1 Models (`N=131`)

| Model | Class | Precision | Recall | Specificity | F1-Score | Support |
|---|---|---:|---:|---:|---:|---:|
| **`6_Joint_E37_MV96_MorphV2_SVC`** | Healthy | 0.6364 | 0.7368 | 0.8280 | 0.6829 | 38 |
| | AD | 0.5714 | 0.3636 | 0.9750 | 0.4444 | 11 |
| | MCI | 0.6452 | 0.6897 | 0.8922 | 0.6667 | 29 |
| | PD | 0.8462 | 0.5500 | 0.9820 | 0.6667 | 20 |
| | Tumor | 0.9167 | **1.0000** | 0.9694 | **0.9565** | 33 |
| **`5_MV96_FT896_MorphV2_SVC`** | Healthy | 0.6923 | 0.7105 | 0.8710 | 0.7013 | 38 |
| | AD | 0.4444 | 0.3636 | 0.9583 | 0.4000 | 11 |
| | MCI | 0.6250 | 0.6897 | 0.8824 | 0.6557 | 29 |
| | PD | 0.8125 | 0.6500 | 0.9730 | 0.7222 | 20 |
| | Tumor | 0.9429 | **1.0000** | 0.9796 | **0.9706** | 33 |

---

## 3. Leakage, Site-Shortcut & Interpretability Audit

1. **Leakage Check**: Strictly zero `Test` scans (`N=131`) touched `build_multiview_trainval_cache.py`, `train_multiview_96.py`, or `select_final_val_model.py`. Fixed-schedule `Epoch 8` (`7_Joint_E37_MV96Fixed_MorphV2_SVC`, `72.52%`) behaved consistently with Val-selected `Epoch 7` (`6_Joint_E37_MV96_MorphV2_SVC`, `73.28%`).
2. **Site-Shortcut Audit**: A 13-cohort site-prediction probe on `MV96` fine-tuned `896-D` embeddings reached **`82.44%`** accuracy (up from `74.05%` on frozen `Dis_896`), demonstrating that fine-tuning the neural backbone on source-isolated cohorts strengthens scanner signatures alongside pathology cues (for example lifting `Tumor` to **`100%` recall**, `33/33`, while within-OASIS-1/2 accuracy remains `58.49%` and within-OpenNeuro PD/HC sits at `57.89%`).
3. **Learned Anatomical Attention (`val_attn_by_class`)**: `GatedViewAttention` shifted meaningful view focus across classes (`dorsal_precuneus`: `0.2743` MCI / `0.2447` AD; `midbrain_bg_pd`: `0.1468` PD vs `0.1305` MCI; uniform multi-plane focus `0.17–0.23` for spatially distributed `Tumor`).

---

## 4. Honest Verdict: Did 5-Class Accuracy Reach 75%?

- **No — not quite on the locked Test set (`N=131`).**
  - Validation accuracy exceeded 75% across multiple candidates (`76.87%` for `E37 Blend`, `Joint_E37_MV96`, and `Joint_E37_MV96Fixed`).
  - On the locked Test set (`N=131`), Option 1 raised best 5-class accuracy to **`74.05%` (`97/131`, Macro-F1 `0.6900`)** with `5_MV96_FT896_MorphV2_SVC` and `9_MetaBlend_E37Blend_plus_MV96SVC` (and **`73.28%`, `96/131`** with Val-tied `6_Joint_E37_MV96_MorphV2_SVC`), while the primary Val-F1 winner (`2_E37_Blend_50SVC_50FixedMLP`) scored **`70.23%`** (`95% CI: 62.60%–77.86%`).
  - **`97/131` (`74.05%`) is literally `2` test scans short of `75.57%` (`99/131`).** Looking at `MV96_CONFUSION_MATRIX.png`, **`10` AD/MCI cross-swaps (`5` AD→MCI + `5` MCI→AD)** plus `6` PD→Healthy and `7` Healthy→MCI errors account for almost all remaining error, while `Tumor` reached `33/33 (100%)`.
- **Scientific Conclusion**: Within the existing `N=894` T1w-only dataset (`40` AD Train subjects, `78` PD Train subjects), `71.76% -> 73.28%–74.05%` (`+10.69%` over the `63.36%` production baseline) represents the realistic performance ceiling without data leakage. Surpassing **`>=75%`–`85%` reliably** requires additional DUA-approved cohorts (**ADNI + OASIS-3 + PPMI**) or complementary clinical/imaging modalities (`MMSE/CDR`, `T2/FLAIR`, `DaTscan`).
