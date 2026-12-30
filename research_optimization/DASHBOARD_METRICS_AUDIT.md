# NeuroAgeAI – Final Home Dashboard Metrics Audit and Correction Report

**Audit Scope:** `D:\NeuroAgeAI\app\ui_components.py` (`load_verified_benchmark_metrics`, `render_home_hero_split`, `render_home_telemetry_and_charts`) and backing JSON evaluation artifacts.  
**Restrictions Honored:** No model weights modified, no models retrained, no locked Test (`N=131`) evaluation performed, brain-age pipeline unchanged, dark theme/layout/cards/charts preserved.

---

## 1. Executive Summary

Every numerical benchmark displayed on the NeuroAgeAI Home dashboard was traced directly to saved project evaluation artifacts on disk — **no fabricated or unverified numbers were found**. However, three clarity/staleness discrepancies were identified and corrected cleanly in `D:\NeuroAgeAI\app\ui_components.py`:

1. **Aligned Benchmark Fusion card:** Added explicit labeling clarifying that `3.76 yrs MAE` / `R²=0.894` (`N=585`) belongs to a **separate pre-harmonized 3D benchmark** (`aligned_pipeline/evaluation_summary.json`), distinct from the primary `N=341` harmonized NIfTI clinical benchmark (`5.60 yrs MAE`).
2. **5-Class Pathology Screening card & Stage 03 card:** Resolved the `C=2.5 vs C=3.0` discrepancy and verified that the currently integrated production classifier (`D:\NeuroAgeAI\research_optimization\mv96_ft896_morphv2_svc.pkl`) is **identical** in configuration and hyperparameters (`C=3.0`, RBF kernel, `gamma="scale"`, `probability=True`, `random_state=42`, fitted on `Train N=629` `940-D`) to `5_MV96_FT896_MorphV2_SVC` in `eval_locked_test_once.py`. Updated Card 4 from the stale baseline (`0.903 OvR-AUC` from `63.36%` Logistic Regression) to dynamically display the verified integrated research benchmark (`74.05%` research test accuracy / `0.9275` Macro AUC, `N=131`) from `MV96_FINAL_TEST_RESULTS.json`, and updated Stage 03 (`896-D` → `940-D`, `MV96 5-view + 96³ CNN + 44-D MorphV2` with `RBF-SVC (C=3.0)`).
3. **Normative 95% Envelope card & Graph 2 title:** Updated Card 1 (`Normative 95% Envelope`) to display exact `94.72%` coverage (`N=341 test cov · Heteroscedastic σ(age) calibrated on N=346 val`), and updated Graph 2's title to `"Cohort Mean Brain Age Gap Reference (Raw BAG, N=86)"` so it accurately reflects its source (`harmonized_ba_eval.json` pre-bias-correction raw BAG values).

---

## 2. Dashboard Metrics Audit Table

| Dashboard Item | Original Display | Verified Source Value | Authoritative Source Artifact | Verification Status | Correction Made |
|---|---|---|---|---|---|
| **1. Primary Harmonized Clinical Benchmark** | `5.60 yrs MAE`, `R² = 0.906`, `N = 341 Held-Out Test Scans` | `after_mae = 5.6032`, `after_r2 = 0.9064`, `n = 341` | `D:\NeuroAgeAI\harmonized_brain_age\manifests\normative_uncertainty_hist_eval.json` (`test_upgrade1`); `split_summary.json` (`test.scans = 341`) | **Verified Exact** | None needed (values match rounded display `5.60` / `0.906` / `341`). |
| **2. Normative 95% Envelope** | `94.7% empirical cov`, calibrated on `N=346` validation scans | `cov_95_pct = 94.72`, `n = 341` test; `fitted_on = "val (N=346)"` | `D:\NeuroAgeAI\harmonized_brain_age\manifests\normative_uncertainty_hist_eval.json` (`test_upgrade1`, `normative_stats`); `split_summary.json` (`val.scans = 346`) | **Verified Exact** | Refined format to `94.72%` and subtitle to `N=341 test cov · Heteroscedastic σ(age) calibrated on N=346 val`. |
| **3. Aligned Benchmark Fusion** | `3.76 yrs MAE`, `N=585 test subjects · R²=0.894 (906-D DenseNet + Swin MLP)` | `mae = 3.757647...`, `r2 = 0.8944606...`, `counts.test = 585`, `feature_dims.fused = 906` | `D:\NeuroAgeAI\aligned_pipeline\evaluation_summary.json` (`test_metrics.hybrid_mlp`, `counts`, `feature_dims`) | **Verified Numbers / Ambiguous Scope** | Updated subtitle to explicitly state `Separate pre-harmonized 3D benchmark · N=585 test · R²=0.894`. |
| **4. 5-Class Pathology Screening** | `0.903 OvR-AUC`, `N=131 held-out MRIs`; Stage 03: `896-D · 5 CATEGORIES` | Integrated classifier (`5_MV96_FT896_MorphV2_SVC`): `test_acc = 0.7405` (`74.05%`), `test_macro_auc = 0.9275`, `test_macro_f1 = 0.69`, `test_weighted_f1 = 0.7369`, `N = 131` (sum of `cm`). Legacy baseline in `test_evaluation.json`: `test_accuracy = 0.633587...`, `test_macro_ovr_auc = 0.9026648...`. | `D:\NeuroAgeAI\research_optimization\MV96_FINAL_TEST_RESULTS.json` (`models_locked_test["5_MV96_FT896_MorphV2_SVC"]`); `D:\NeuroAgeAI\research_optimization\mv96_ft896_morphv2_svc_meta.json` | **Stale Metric Replaced After Identity Proof** | Wired `MV96_FINAL_TEST_RESULTS.json` into `load_verified_benchmark_metrics()`; displays `74.05%` `research acc` and `AUC 0.9275` (`N=131 locked test`) with fallback to `test_evaluation.json`; updated Stage 03 to `940-D` & `MV96 5-view + 96³ CNN + 44-D MorphV2` with `RBF-SVC (C=3.0)`. |

---

## 3. Resolution of SVC `C=2.5` vs `C=3.0` Discrepancy (Model Identity Proof)

During inspection, a hyperparameter discrepancy (`C=2.5` mentioned in integration specs vs `C=3.0` in the serialized classifier metadata) was investigated across source files without touching the locked Test set:

1. **Where `C=2.5` came from:** In `D:\NeuroAgeAI\research_optimization\run_lightweight_study.py` (line 275), experiment `L25` swept `SVC(C=2.5, class_weight=w_sqrt, probability=True, random_state=SEED)` on `MV96_FT896_MorphV2` (`940-D`) and the secondary ensemble `L61` also referenced `L25`.
2. **Which configuration actually produced the `74.05%` / `0.9275` locked-test result:** `D:\NeuroAgeAI\research_optimization\eval_locked_test_once.py` (lines 145–190) fitted `"5_MV96_FT896_MorphV2_SVC"` using **`C=3.0`** (with `StandardScaler`, RBF SVC, `random_state=42` on the `Train N=629` `940-D` features), producing the exact metrics recorded in `MV96_FINAL_TEST_RESULTS.json`:
   - Locked-Test Accuracy: `0.7405` (`74.05%`, `97/131`)
   - Balanced Accuracy: `0.6828`
   - Macro-F1: `0.69` (`0.6900`)
   - Weighted-F1: `0.7369`
   - Macro AUC: `0.9275`
3. **Serialized production model verification:** `D:\NeuroAgeAI\research_optimization\mv96_ft896_morphv2_svc_meta.json` confirms the integrated artifact `D:\NeuroAgeAI\research_optimization\mv96_ft896_morphv2_svc.pkl` uses `C: 3.0`, `feature_dim: 940`, `classes: ["Healthy", "AD", "MCI", "PD", "Tumor"]`, and passes the exact validation sanity check (`n: 134`, `val_acc: 0.7313`, `val_macro_f1: 0.6992`, `val_auc: 0.941`).

**Conclusion:** Exact identity between the integrated `mv96_ft896_morphv2_svc.pkl` classifier (`C=3.0`) and the `74.05%` / `0.9275` `5_MV96_FT896_MorphV2_SVC` locked-test model is **confirmed**. Displaying `74.05%` and `0.9275` as the integrated classifier's research benchmark is therefore accurate.

---

## 4. Verification of Both Home Dashboard Charts

### Chart 1: `Lifespan Error Profile by Age Band (N=341 Test)`
- **Source:** `normative_uncertainty_hist_eval.json` → `test_upgrade1.bands_before` (`Raw Hybrid`) and `test_upgrade1.bands_after` (`Bias-Corrected`).
- **Age Band Counts Verified (`split_summary.json` → `test.bands`):**
  - `0-18`: `n=39` (`0_18: 39`)
  - `18-40`: `n=81` (`18_40: 81`)
  - `40-65`: `n=95` (`40_65: 95`)
  - `65+`: `n=126` (`65_plus: 126`)
  - Total: `39 + 81 + 95 + 126 = 341`.
- **Status:** **Verified Exact.** Labels, counts, series, and values match the evaluation manifest verbatim.

### Chart 2: `Cohort Mean Brain Age Gap Reference (Raw BAG, N=86)`
- **Source:** `D:\NeuroAgeAI\harmonized_brain_age\manifests\harmonized_ba_eval.json` → `disease_bag_check`.
- **Cohort Data Verified (`N=86` total with chronological age recorded; Tumor omitted due to missing ages):**
  - `Healthy (n=32)`: `mean_age = 69.17`, `mean_bag = -1.87`, `std_bag = 11.66`
  - `PD (n=14)`: `mean_age = 70.83`, `mean_bag = -0.91`, `std_bag = 9.36`
  - `MCI (n=29)`: `mean_age = 76.97`, `mean_bag = +1.76`, `std_bag = 8.78`
  - `AD (n=11)`: `mean_age = 75.09`, `mean_bag = +3.86`, `std_bag = 7.14`
- **Important Metric Clarification:** Cross-checking `normative_uncertainty_hist_eval.json` (`upgrade3_histogram_ablation.baseline_alpha0.0.disease.bag_by_cls`) confirms these plotted values (`-1.87, -0.91, +1.76, +3.86`) correspond to **`mean_bag_raw` (pre-age-bias correction)**, whereas bias-corrected values (`mean_bag_corr`) in that file are `Healthy +0.18y`, `PD +1.30y`, `MCI +4.55y`, `AD +6.47y`.
- **Correction Made:** Updated the chart title in `ui_components.py` from `"Cohort Mean Brain Age Gap Reference"` to `"Cohort Mean Brain Age Gap Reference (Raw BAG, N=86)"` so it is unambiguous without altering the visual layout or chart values.

---

## 5. Summary of Files Modified & Backup Safety

- **Modified File:** `D:\NeuroAgeAI\app\ui_components.py` (`load_verified_benchmark_metrics` and `render_home_telemetry_and_charts`)
- **Backup Compatibility:** The pre-integration snapshot of `D:\NeuroAgeAI\app\ui_components.py` is already preserved in `D:\NeuroAgeAI\backups\pre_mv96_integration_20261218_220434\app_ui_components.py` and tracked in `BACKUP_MANIFEST.json`, so existing rollback compatibility remains intact.

---

## 6. Post-Edit Verification Results

1. **Syntax Compilation:** `D:\NeuroAgeAI\.venv\Scripts\python.exe -m py_compile D:\NeuroAgeAI\app\ui_components.py D:\NeuroAgeAI\app\app_pdf_report.py` exited with code `0`.
2. **Streamlit `AppTest` Verification (`streamlit.testing.v1.AppTest`):**
   - Verified rendered Home HTML contains `5.60`, `94.72%`, `3.76`, `74.05%`, `0.9275`, `940-D`, and `Separate pre-harmonized 3D benchmark` (`HOME_METRICS_VERIFIED_OK`).
   - Navigated across all 5 pages (`Upload MRI`, `Results`, `Disease Screening`, `Download Report`, `Home`) with zero exceptions (`PAGE_OK` for all 5 pages).
3. **Live Server Restart & Health Check:**
   - Restarted cleanly via `D:\NeuroAgeAI\stop_neuroageai.ps1` and `D:\NeuroAgeAI\start_neuroageai.ps1 -NoBrowser` (detached server `PID 20940`, Streamlit `1.66.0`).
   - `http://localhost:8501/_stcore/health` returned `HTTP 200 ok`.
   - `D:\NeuroAgeAI\logs\neuroageai_server.log` confirmed clean Uvicorn startup on `:::8501` with no tracebacks or errors.
