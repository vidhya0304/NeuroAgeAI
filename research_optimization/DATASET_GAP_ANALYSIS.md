# Dataset Expansion & Feasibility Analysis (`DATASET_GAP_ANALYSIS.md`)

## 1. Current Dataset Bottlenecks

- **AD Minority Bottleneck:** Only **55 training scans (40 subjects)**, **9 validation scans**, and **11 test scans** — `98.7%` from `OASIS-1/2` via Radiata.
- **AD + MCI Overlap:** `40` combined AD/MCI test scans already achieve `87.50%` within-spectrum recall (`35/40`), but `AD` precision/recall is severely constrained because OASIS `CDR=0.5` (`MCI`) and `CDR=1/2` (`AD`) differ subtly on single-timepoint T1w MRI.
- **PD Cohort Heterogeneity:** `133` PD scans across 3 OpenNeuro datasets (`ds001907`, `ds004392`, `ds005892`). Within-cohort `ds001907` PD recall was `16.67%` vs `80.0%` on PD-only `ds004392` (`test_evaluation.json`), revealing scanner sensitivity when T1w PD pathology is subtle.

---

## 2. Evaluation of External Datasets for True Expansion

| Dataset | Access Requirements | Modality & T1w | Approximate Eligible Subjects / Labels | Compatibility & Subject Overlap Risk | Actionable Within 1–2 Days? |
|---|---|---|---|---|---|
| **ADNI** (Alzheimer's Disease Neuroimaging Initiative) | Formal Researcher Application + DUA + IRB/Supervisor sign-off at `adni.loni.usc.edu` | 3D T1w, T2/FLAIR, PET, DTI + MMSE/CDR | >2,000+ subjects (`CN`, `MCI`, `AD`) | Compatible with MNI152 pipeline (`deepbet` + affine); zero overlap with OASIS/OpenNeuro | **No** (manual committee approval typically takes days–weeks) |
| **OASIS-3** | Researcher Data Usage Agreement + NITRC/XNAT account approval (`oasis-brains.org`) | 3D T1w, T2/FLAIR + CDR/MMSE | >1,300+ subjects (`CN`, `AD/dementia`) | Compatible (`NIfTI`), but **must deduplicate OASIS-1/2 IDs**; gated access | **No** (requires XNAT approval & multi-GB download + preprocessing) |
| **PPMI** (Parkinson's Progression Markers Initiative) | Application & DUA at `ppmi-info.org` | 3D T1w, DTI, DaTscan SPECT | >1,000+ (`PD`, `HC`, prodromal) | Compatible (`T1w`), zero overlap with OpenNeuro `ds001907/4392/5892` | **No** (requires gated credential review) |
| **Public OpenNeuro AD/PD (`ds007561`, `ds001907`, `ds004392`, `ds005892`, `ds004471`)** | Public open S3 (`no-sign-request`) | T1w NIfTI | **Already 100% inspected/ingested in `step1_download_cohorts.py`** | **`ds004471` (40 PD DBS scans) is post-contrast gadolinium (`T1ce`)** — rightly excluded to prevent contrast shortcuts | **Already Exhausted** (`no new non-contrast open AD/PD cohorts remain untapped on OpenNeuro`) |
| **Radiata (`radiata-ai/brain-structure` HF)** | Public HuggingFace | Pre-MNI skull-stripped T1w NIfTI | `3,794` total scans (`OASIS-1` AD/MCI 100, `OASIS-2` AD/MCI 165, plus `3,529` CN) | Only additional `Cognitively Normal` (`DLBS/IXI/NKI-RS/OASIS`) remain un-sampled; **0 unused AD/MCI/PD scans exist** | **Healthy Controls Only** (adding more CN without AD/PD increases class imbalance & site bias) |

---

## 3. Conclusion on Dataset Expansion

1. **Publicly unlocked T1w AD/MCI/PD MRI sources are already saturated** inside `disease_classification/`. There is no free public plug-and-play NIfTI dataset with 300+ non-contrast AD/PD scans that avoids gated DUAs (`ADNI`, `OASIS-3`, `PPMI`).
2. **Wait — Can We Use Existing `harmonized_brain_age` Healthy Scans (`2,300` scans)?** Adding hundreds more Healthy controls from `NKI-RS` / `DLBS` / `IXI` without matching `AD`/`PD` scans worsens minority-class imbalance (`55` AD vs `1,000+` Healthy) and risks Healthy-vs-Disease scanner shortcuts. Therefore, controlled optimization must focus on **representation enrichment (off-center hippocampal views, volumetric/ROI descriptors), non-linear/ensemble classification, and Train-only minority regularization** without leaking or fabricating data.
