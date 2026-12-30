# NeuroAgeAI Disease Classification — Phase 1 Complete Project Audit

**Audit Scope:** Read-only forensic inspection of `D:\NeuroAgeAI\disease_classification\`, `D:\NeuroAgeAI\harmonized_brain_age\`, `D:\NeuroAgeAI\aligned_pipeline\`, and `D:\NeuroAgeAI\models\`. Zero production files, splits, or checkpoints were modified.

---

## 1. Architecture & Feature Dimensions

- **Model Class:** `HybridDiseaseMRIModel` ([disease_classification/scripts/models_disease.py](file:///D:/NeuroAgeAI/disease_classification/scripts/models_disease.py)) — `29,075,752` total parameters.
  - **Stream 1 (`Disease3DBranch`):** Takes `(B, 1, 64, 64, 64)` foreground Z-scored MNI152 volume -> stem Conv3d(`1->24`, stride 2) + 3 residual 3D Conv blocks (`24->48->96->128`, InstanceNorm3d + GELU), `cam_target` at `8x8x8` -> dual `AdaptiveAvgPool3d` + `AdaptiveMaxPool3d` (`256-D`) -> linear/LayerNorm/GELU projection to **`128-D`** (`feat_3d`).
  - **Stream 2 (`swin_t` 2.5D):** Takes `(B, 3, 224, 224)` single central tri-planar slice tensor (Axial `Z=64`, Coronal `Y=64`, Sagittal `X=64`) -> ImageNet-pretrained `swin_t` backbone -> **`768-D`** (`feat_25d`).
  - **Joint Representation:** Concatenation **`896-D`** (`128 + 768`).
  - **Training Head (`fusion_head`):** `LayerNorm(896) -> Dropout(0.35) -> Linear(896,256) -> GELU -> Dropout(0.25) -> Linear(256,5)`, co-trained with `aux_3d_head = Linear(128,5)` using joint cross-entropy `L_main + 0.35 * L_3d` (label smoothing `0.05`).
  - **Inference Calibrated Head (`step4b`):** `StandardScaler` + `LogisticRegression(class_weight=sqrt_balanced, C=0.003)` folded into `nn.Linear(896, 5)` inside `disease_classifier.pth`.

---

## 2. Dataset Inventory, Subject Splits & Scan-to-Subject Ratios

Curated manifest: `934` scans (`raw_manifest.csv`, `processed_manifest.csv`). `40` contrast-enhanced `T1ce` PD DBS scans (`openneuro_ds004471`) were rightly excluded by `step3_build_splits.py` to avoid a gadolinium contrast shortcut, leaving **`894` non-contrast 3D T1w scans (`752` unique subjects)** across 14 datasets:

| Class | Train Scans (Subj / Ratio) | Val Scans (Subj / Ratio) | Test Scans (Subj / Ratio) | Train Age (Mean±SD, Range) | Test Age (Mean±SD, Range) |
|---|---:|---:|---:|---|---|
| **Healthy** | 190 (164 / 1.16) | 38 (35 / 1.09) | 38 (35 / 1.09) | 70.5±9.5 (50–92, *n*=150) | 69.2±9.9 (51–91, *n*=32) |
| **AD** | **55 (40 / 1.38)** | **9 (8 / 1.12)** | **11 (9 / 1.22)** | 76.1±6.1 (65–96, *n*=55) | 75.1±6.2 (67–88, *n*=11) |
| **MCI** | 136 (99 / 1.37) | 31 (22 / 1.41) | 29 (21 / 1.38) | 77.1±6.9 (62–92, *n*=136) | 77.0±7.0 (63–92, *n*=29) |
| **PD** | 91 (78 / 1.17) | 22 (17 / 1.29) | 20 (17 / 1.18) | 68.7±7.8 (55–94, *n*=65) | 70.8±7.5 (58–83, *n*=14) |
| **Tumor** | 157 (157 / 1.00) | 34 (34 / 1.00) | 33 (33 / 1.00) | 57.2±11.5 (26–76, *n*=54) | **49.8±11.7** (30–66, *n*=12) |
| **Total** | **629 (526)** | **134 (113)** | **131 (113)** | 14 source cohorts | 13 source cohorts |

---

## 3. Leakage & Duplicate Forensic Verification

1. **Subject-ID Disjointness (`train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`):** Strictly verified — zero subjects cross any split boundary.
2. **Cross-Pipeline Overlap (`harmonized_brain_age` train vs `disease_classification` test):** Verified `0` overlapping subject IDs or participant suffixes between Brain-Age training data and Disease locked test scans.
3. **Exact Volume MD5 Hash Audit (`894` `.npy` files):**
   - **1 Cross-Split Duplicate Found (`Train` vs `Val` inside `openneuro_ds005003` Tumor):** `openneuro_ds005003__sub-RS003__ses-1` (Val) and `openneuro_ds005003__sub-RS005__ses-1` (Train) have identical MD5 hashes (likely duplicated upstream BIDS upload under two subject IDs).
   - **1 Within-Train Duplicate Found (`openneuro_ds001907` PD):** `sub-RC4206__ses-1` and `sub-RC4206__ses-2` share identical MD5 hash.
   - **Locked Test Set Integrity:** **`0` duplicate hashes** exist between the locked `Test (N=131)` split and either `Train` or `Val`.

---

## 4. Site-to-Class Coupling, Preprocessing Asymmetry & Age Confounding

1. **Severe Class-to-Source Isolation:**
   - **74 / 75 (98.7%) of `AD` scans** and **191 / 196 (97.4%) of `MCI` scans** come exclusively from **Radiata (`OASIS-1` + `OASIS-2`)**.
   - **133 / 133 (100%) of `PD` scans** come exclusively from **OpenNeuro (`ds001907`, `ds004392`, `ds005892`)**.
   - **7 out of 14 cohorts contain only 1 class** (`brats23_gli`, `brats23_men`, `ds004392` [100% PD], `ds004717`, `ds005003`, `ds007345`, `ds007522` [100% Healthy], `radiata_DLBS`, `radiata_IXI`).
2. **Preprocessing Pipeline Asymmetry (`already_skull_stripped`):**
   - `AD` (98.7% pre-stripped) and `MCI` (97.4% pre-stripped) skipped `deepbet` and used 25 affine alignment steps, whereas `PD` (68.4% whole-head) and OpenNeuro `Tumor` (64.3% whole-head) underwent `deepbet` brain extraction + 70 alignment steps. This creates measurable boundary/mask signatures correlated with source dataset.
3. **Age Confounding:**
   - Locked Test `Tumor` patients average **49.8 years**, whereas `AD` (75.1y) and `MCI` (77.0y) are ~25–27 years older.
   - Under the age-matched `60–80y` audit (`n=67`), baseline accuracy drops from `63.36%` to `53.73%`.

---

## 5. Underfitting vs. Overfitting & Root Causes of Current `63.36%` Performance

- **Overfitting (`training_history.json`):** `HybridDiseaseMRIModel` (29.08M params) reached best epoch at **Epoch 6** (`Val Macro-F1 = 0.6669` after `step4b`), then steadily overfitted on `629` scans (`train_acc` rose to `73.45%` by Epoch 10 while `val_loss` climbed from `0.9502` to `1.0351`).
- **Central-Slice Blindness:** `volume_to_model_inputs` passes only exact central planes `[64, 64, 64]` to Swin-Tiny (`224x224`), skipping lateral medial temporal/hippocampal slices (`X≈44, 84`) critical for AD vs. MCI staging.
- **Sample Size Starvation:** Training a 5-class deep visual network with only **40 unique AD subjects (55 scans)** leaves `AD` recall unstable (`18.18%`, `7/11` predicted as `MCI`).
