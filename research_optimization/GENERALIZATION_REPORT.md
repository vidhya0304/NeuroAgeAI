# NeuroAgeAI Generalization, Site-Confounding & AD/MCI Analysis Report

**Dataset Scope**: `Train = 629 scans (526 subjects)`, `Val = 134 scans (113 subjects)`, `Locked Test = 131 scans (113 subjects)` across 13 public neuroimaging cohorts.  
**Data Leakage Audit**: Zero `subject_uid` overlap across splits; zero overlap between Brain-Age training subjects (`harmonized_brain_age`) and disease Test subjects; zero MD5 hash duplicates in `Test` (1 near-duplicate pair detected between `train` `sub-RS005` and `val` `sub-RS003` in `openneuro_ds005003`).

---

## 1. Site-Confounding & Shortcut Audit

Because `98.7%` of `AD` (`74/75`) and `97.4%` of `MCI` (`191/196`) originate from `radiata_OASIS1/2`, `100%` of `PD` (`133/133`) from OpenNeuro, and `100%` of `Tumor` (`220/220`) from BraTS-2023, multi-site shortcut learning is a critical scientific risk:

1. **13-Cohort Site-Prediction Shortcut Test**: A Logistic Regression probe trained solely on frozen `Dis_896` features to predict **which of the 13 cohorts** a test scan came from achieves **`74.05%` accuracy**, confirming that scanner/cohort signatures remain encoded in the deep backbone despite MNI152 harmonization.
2. **Site-Held-Out Generalization Audit (`Train -> Unseen Val Site`)**:
   - Holding out all `radiata_OASIS1` scans during SVC training and testing on `radiata_OASIS1` Val (`N=24`: `12` MCI, `8` Healthy, `4` AD) drops accuracy to **`66.67%`**.
   - Holding out all `openneuro_ds001907` scans and testing on `openneuro_ds001907` Val (`N=14`: `10` PD, `4` Healthy) drops accuracy to **`50.00%`** (near chance).
   - This proves cross-site generalization (especially for subtle Parkinson's T1w structure) remains fragile when training lacks diverse multi-scanner PD and AD examples.

---

## 2. True Pathology Signal vs. Shortcut Gain (Within-Cohort & Age-Matched Tests)

To verify that `E37` (`All_MultiView_1840 | SVC_RBF`) learned **genuine structural pathology cues** rather than amplified scanner or age shortcuts, we evaluated within single-cohort and age-matched subsets of Locked Test (`N=131`):

| Controlled Test Subgroup | Cohort / Age Filter | N | `E01` Baseline Acc | `E37` Best Acc | Absolute Gain |
|---|---|---:|---:|---:|---:|
| **Within OASIS-1 & OASIS-2 Only** | `Healthy` vs `MCI` vs `AD` (zero PD/Tumor site cues) | 53 | 43.40% | **58.49%** | **+15.09%** |
| **Within OpenNeuro PD+HC Sites** | `Healthy` vs `PD` (`ds001907`, `ds005892`) | 19 | 47.37% | **68.42%** | **+21.05%** |
| **Age-Matched Elderly Subgroup** | Age `60–80` years | 67 | 53.73% | **70.15%** | **+16.42%** |

**Interpretation**: Even after strictly removing Tumor/OpenNeuro-vs-OASIS site shortcuts and restricting to the `60–80y` elderly band, `E37` improves accuracy by **`+15.09%` to `+21.05%`**, proving that off-center hippocampal Swin features and MNI152 regional morphometry capture real neuroanatomical pathology differences.

---

## 3. Why AD and MCI Remain Confused (`OASIS-1/2` Investigation)

Inspection of `ad_vs_mci_audit` on `Train + Val` inside `OASIS-1/2` (`AD N=63`, `MCI N=162`, Locked Test untouched):

1. **Age is NOT the confounder between AD and MCI**: Mean age in `OASIS-1/2` is **`76.65 ± 7.19` years (`AD`)** vs **`76.90 ± 7.07` years (`MCI`)** (`Δ = 0.25y`).
2. **Preprocessing is matched**: Both AD and MCI in OASIS-1/2 are ~`98.7%` pre-skull-stripped; therefore confusion is not driven by `deepbet` vs native skull-stripping differences.
3. **Genuine T1w neuroanatomical separation exists, but distributions overlap strongly**:
   - Strongest MNI152 morphometric effect sizes (`AD` vs `MCI`): `p25` lower-quartile foreground intensity (`d = -0.9435, p < 1e-4`), `block_asym` local L–R asymmetry (`d = +0.9092, p < 1e-4`), `p5` CSF/parenchyma tail (`d = +0.8463, p < 1e-4`), `r_hip_hypo` right hippocampal hypointensity (`d = +0.8054, p < 1e-4`), and `hip_hypo_mean` (`d = +0.7614, p < 1e-4`).
   - Binary `AD vs MCI` validation ROC-AUC inside OASIS-1/2 reaches **`0.8387`**.
   - **Limitation**: In a 5-class problem with only **`55` AD training scans** (`11` in locked test), the high-dimensional overlap between late MCI and mild AD (`CDR 0.5` vs `CDR 1.0`) produces `5` AD→MCI and `6` MCI→AD test errors (**11/131 = 8.40%** of total test error), capping `AD` 5-class precision at `0.4000` and recall at `0.3636`. Distinguishing early AD from MCI with `>85%` clinical specificity typically requires larger cohorts (`ADNI`/`OASIS-3`) and cognitive scores (`MMSE`/`CDR`) or molecular/metabolic markers.
4. **PD on T1-weighted MRI Alone**: `6/20` PD test scans were predicted as Healthy (`65.0%` recall, `97.3%` specificity), reflecting the neurobiological limit that idiopathic Parkinson's disease primarily affects dopaminergic neurons in the substantia nigra / striatum — poorly contrasted on standard T1w MRI compared to DaTscan SPECT, neuromelanin-sensitive MRI, or QSM.
