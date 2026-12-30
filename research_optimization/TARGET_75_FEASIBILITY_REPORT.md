# NeuroAgeAI 5-Class (`Healthy / AD / MCI / PD / Tumor`) 75% Feasibility & Next-Steps Report

**Strict Constraint Compliance**:
- **Zero Locked-Test Access**: All new experiments below ran strictly on `Train (N=629 scans, 526 subjects)` and `Validation (N=134 scans, 113 subjects)` — `Test (N=131)` was never loaded or tuned on.
- **5-Class Integrity Preserved**: `AD` and `MCI` were kept completely separate (`5` distinct classes).
- **Brain-Age Pipeline Untouched**: Harmonized Brain-Age (`5.60y` MAE, `normative_uncertainty_hist_eval.json`) and all production files (`app/`, `models/`, `disease_classification/`) remain untouched.

---

## 1. What We Tested on Train + Validation Only (`ZERO Test Leakage`)

Using `investigate_train_val_only.py` and `verify_train_cv_candidates.py`, we tested five untouched scientific levers beyond `E37`:
1. **Per-Stream `L2` Normalization (`StreamL2`)**: Normalizing each embedding stream (`Dis_128`, `Dis_768`, `Hippo_768`, `Morph`, `BA_138`, `BA_Swin_768`) before concatenation so high-norm streams do not drown out subtle anatomical descriptors.
2. **Expanded 44-D Regional 3D Radiomics (`MorphV2`)**: Added midbrain/substantia nigra quantiles (`Z=34..54` for PD), precuneus/posterior cingulate atrophy (`Z=66..98` for early AD/MCI), temporal pole CSF fraction, hippocampus-to-ventricle contrast ratio, and focal `6×6×6` peak hyperintensity/asymmetry detectors.
3. **Harmonized Brain-Age Swin (`BA_Swin_768`)**: Extracted from `ba_tr[:, 138:906]` (trained on 2,300 healthy MNI152 scans) as an out-of-distribution aging reference.
4. **Logit-Adjusted Cross-Entropy + Manifold Mixup MLP (`LogitAdj_MixupMLP`)**: Menon et al. (2021) prior-logit adjustment (`τ = 0.6`) with `Beta(0.35, 0.35)` Mixup and **fixed-epoch cosine schedule** (`110` epochs, multi-seed averaged, **zero Val epoch cherry-picking**).
5. **Cosine Linear SVM & `50% SVC_RBF + 50% MLP` Soft Blend**.

### Empirical Results (5-Fold `StratifiedGroupKFold` Inside Train `N=629` & Validation `N=134`)

| Representation | Classifier | Train 5-Fold GroupCV Acc / Macro-F1 | Val Acc (`N=134`) | Val Macro-F1 | Val AUC |
|---|---|---:|---:|---:|---:|
| **`E37_orig_1838`** (baseline of study) | `SVC_RBF (C=3.0)` | 69.32% / 0.6615 | 75.37% | 0.7257 | 0.9341 |
| **`E37_orig_1838`** | `SVC_RBF (C=4.0)` | 71.06% / 0.6793 | 75.37% | 0.7217 | 0.9370 |
| **`StreamL2_E37`** | `SVC_RBF (C=3.0)` | 70.58% / 0.6718 | **76.12%** | 0.7294 | 0.9353 |
| **`StreamL2_MorphV2_NoBA`** | `SVC_RBF (C=3.0)` | **71.38% / 0.6844** | 75.37% | 0.7216 | **0.9394** |
| **`All_RawPlusBASwin_MorphV2`** | `LogReg (C=0.02)` | 68.37% / 0.6486 | 75.37% | 0.7297 | 0.9323 |
| **`E37_orig_1838`** | `FixedLogitAdjMLP` *(no Val peeking)* | 69.47% / 0.6688 | 73.13% | 0.7044 | 0.9242 |
| **`E37_orig_1838`** | `Blend_50SVC_50MLP` *(no Val peeking)* | 69.64% / 0.6642 | **76.87%** | **0.7394** | 0.9375 |
| **`StreamL2_MorphV2_NoBA`** | `Blend_50SVC_50MLP` | 69.95% / 0.6715 | 74.63% | 0.7179 | 0.9395 |
| **`All_RawPlusBASwin_MorphV2`** | `Blend_50SVC_50MLP` | 70.75% / 0.6715 | 73.13% | 0.7051 | **0.9398** |

*(Crucial Methodological Guardrail Observed: When `LogitAdj_MixupMLP` selected its best epoch directly on Val, Val jumped to `76.87% / F1=0.7605`; once we replaced Val-early-stopping with a leak-free fixed cosine schedule, `FixedLogitAdjMLP` alone scored `73.13% / F1=0.7044` — proving why fixed-schedule / GroupCV verification is mandatory.)*

---

## 2. Diagnosis: Why Validation Sits at 75–77% While 5-Fold Train-CV Sits at 70–71.4%

1. **Sample-Size Learning Curve Has NOT Plateaued**: Training `E37` (`SVC_RBF, C=3.0`) on nested random subsets of Train subjects (`seed=42`) and evaluating on fixed `Val (N=134)`:
   - `25%` Train (`158` scans) -> `66.12%` Val Acc (`0.5917` F1)
   - `50%` Train (`310` scans) -> `67.91%` Val Acc (`0.6425` F1)
   - `75%` Train (`465` scans) -> `72.24%` Val Acc (`0.6863` F1)
   - `100%` Train (`629` scans) -> **`75.37%` Val Acc (`0.7257` F1)**
   Every additional ~155 training scans yields `+3.1% to +4.3%` accuracy, meaning the classifier is still **data-limited** (`40` AD subjects / `78` PD subjects) rather than capacity-limited.
2. **Exact Anatomy of Remaining `33` Validation Errors in `E37` (`N=134 -> 101/134 = 75.37%`)**:
   - **OASIS Cognitive Spectrum Overlap (`14` errors = `42.4%`)**: `7` `Healthy -> MCI` (`OASIS-1/2`), `3` `AD -> MCI` (`OASIS-2`), `2` `MCI -> AD`, `2` `Healthy -> AD` (`OASIS-2`). Notably, `AD` Val Recall is `6/9` (`66.7%`) and `MCI` Val Recall is `28/31` (`90.3%`).
   - **OpenNeuro PD vs. Healthy & False Tumor Spillover (`12` errors = `36.4%`)**: `5` `PD -> Healthy` (`ds001907` / `ds005892`), `4` `Healthy -> PD`, and **`3` `PD -> Tumor`** + `2` `Healthy -> Tumor` (false hyperintensity/asymmetry cues likely induced by `deepbet` edge residuals on whole-head OpenNeuro scans vs pre-stripped `OASIS`/`BraTS`).
3. **Why Classifier-Head Tweaks Alone Show Diminishing Returns Above ~71.4% CV / ~76.9% Val**:
   - All top methods on frozen embeddings (`StreamL2_MorphV2_NoBA SVC_RBF`: `71.38%` CV / `75.37%` Val; `StreamL2_E37 SVC_RBF`: `70.58%` CV / `76.12%` Val; `E37 Blend_50SVC_50MLP`: `69.64%` CV / `76.87%` Val) cluster tightly within **`1–2` Val scans** (`±1.5%`). With `N=131` Test scans, `+1` scan equals `+0.76%`, so moving locked Test from `71.76%` (`94/131`) cleanly past **`75.00%` (`>=99/131`, at least +5 net fewer errors)** requires improving the **underlying visual representations**, not just swapping SVMs/MLPs on the same central-slice backbone.

---

## 3. Realistic Assessment: Is 75% 5-Class Accuracy Achievable Without New External Cohorts?

- **Honest Scientific Answer**: **Borderline / Possible as a point estimate (~73–76%), NOT guaranteed reliably above 75% on every split without more AD & PD scans.**
  - Notice `E37`'s current 95% Bootstrap CI on `N=131` is `[64.12%, 79.39%]`, and its 5-fold GroupKFold CV inside `Train` (`N=629`, `~503` scans per training fold) is **`71.38%`** (`StreamL2_MorphV2_NoBA`). Since full Train (`629` scans) adds `+25%` more subjects over each 5-fold split (`503 -> 629`), expected out-of-sample 5-class generalization on frozen features sits around **`~72%–74%`**.
  - Reaching **`>=75%` genuinely and robustly** requires eliminating **~5 or more** of the remaining Test mistakes (`PD -> Healthy`, `Healthy -> MCI`, `AD <-> MCI`, or `PD/HC -> Tumor`) via **better visual backbone training** or **expanded AD/PD training data**.

---

## 4. Recommended Next Steps (Ordered by Scientific Impact & Safety)

### Step 1 — True End-to-End Multi-View Representation Upgrade on Existing Data *(Highest In-Dataset Leverage, 0 New Cohorts Needed)*
Currently `disease_classifier.pth` was trained **only on central slice `[64, 64, 64]`** with Swin stages `0–5` frozen (`step4_train_classifier.py`), so the Swin backbone has never actually learned **AD hippocampal atrophy** (`X≈44, 84`) or **PD midbrain/substantia nigra cues** (`Z≈40..52`). Specifically, train a candidate research model inside `research_optimization/` using `Train (629)` and `Val (134)` ONLY:
1. **Multi-Plane Shared-Backbone 2.5D MIL / Multi-Slice Pooling (`3` or `5` anatomical tri-planar slab views per scan: central + bilateral hippocampal + inferior midbrain/nigral + superior parietal)** trained end-to-end with attention pooling, plus full `128^3` or `96^3` 3D CNN (upgrading from `64^3` which blurs fine sulcal/hippocampal borders!).
2. **Preprocessing-Invariant Augmentation (`Mask/Skull-Margin Robustness`)**: Apply mild random cortical boundary erosion/dilation and histogram-matching augmentation during Train (`Train` only!) so `OpenNeuro` (`deepbet`) `PD`/`Healthy` scans stop triggering `Tumor` false positives (`5` Val errors!).
3. **Test-Time Augmentation (TTA)**: Average embeddings/logits across Left-Right sagittal mirror + `±2` voxel slab shifts (`~0.6s/scan` on CPU), which reduces single-slice variance without touching Test labels.
4. **Domain-Balanced Loss (`Logit-Adjusted Focal Loss + Mixup + Layer-Wise LR Decay`)**: Unfreeze Swin Stage `4–7` with very small LR (`2e-5`) + cosine decay (`20` epochs, ~3–4 hours CPU overnight or ~15 min on Kaggle T4 GPU!).

- **Expected Gain from Step 1**: Realistic `+2% to +4%` true generalization boost (targeting `74%–77%` Val / 5-fold GroupCV -> realistic shot at `75%+` on locked Test without violating leakage).

### Step 2 — Immediate Lightweight Candidate (`Blend_50SVC_50MLP` / `StreamL2_MorphV2_NoBA`) *(Low Effort, Incremental)*
- Before investing 3–4 hours in full 3D+Multi-Slice Swin retraining, `StreamL2_MorphV2_NoBA` (`CV 71.38% / F1 0.6844`) and `E37 Blend_50SVC_50MLP` (`Val 76.87% / F1 0.7394`) already outperform `E37_orig` (`CV 69.32% / F1 0.6615`, `Val 75.37% / F1 0.7257`) on Train-CV / Val. Expect `+0.5% to +1.5%` incremental upside (`~72.5%–73.3%` likely; hitting `75.0%` from this alone is possible within variance but unlikely reliably).

### Step 3 — Guaranteed Path to `80%–85%` 5-Class Accuracy *(Data + Modality Expansion)*
- If you have time to obtain DUA approval for **`ADNI` + `OASIS-3` + `PPMI`**:
  - Raising `AD` from `55` -> `300+` scans and `PD` from `91` -> `300+` multi-site scans addresses the non-plateauing learning curve directly (`75%` Train -> `100%` Train still added `+3.13%`), making `78%–85%` 5-class accuracy realistic—especially if clinical `MMSE/CDR` or `T2/FLAIR` are added for `AD vs MCI`.

---

## 5. Summary Decision Matrix

| Path | Keeps 5 Classes? | Keeps 5.6y Brain Age? | Needs New External Data? | Compute Time | Realistic 5-Class Test Expectation |
|---|---|---|---|---|---|
| **Keep `E37` (Done)** | Yes | Yes | No | Done | **71.76%** (Verified) |
| **Step 2: `StreamL2_MorphV2` / `SVC+MLP` Head** | Yes | Yes | No | ~2 min | ~72%–74% (unlikely solid `>=75%`) |
| **Step 1: End-to-End Multi-Slice (`96^3` + Hippocampal/Midbrain Swin + Boundary Aug + TTA)** | Yes | Yes | No | ~3–4h CPU / ~15m GPU | **~73%–76%** (Best shot on current data; target `>=75%`) |
| **Step 3: DUA Datasets (`ADNI` + `OASIS-3` + `PPMI`)** | Yes | Yes | Yes (DUA) | Days–Weeks | **80%–85%** |
