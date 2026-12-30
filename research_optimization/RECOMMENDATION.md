# NeuroAgeAI Optimization Outcome & Recommendation

**Audit Classification (Per Benchmark Thresholds)**:  
- **5-Class Locked Test Accuracy (`N=131`)**: **`71.76%`** (`95% CI: 64.12%–79.39%`), **Macro-F1 = `0.6724`**, **Macro OvR AUC = `0.9349`**.  
- **Status**: **Moderate Improvement (`70–74%` Tier)** — improves `+8.40%` accuracy and `+0.1001` Macro-F1 over the `63.36%` baseline (`+4.58%` over `67.18%` `Dis_896` RBF-SVM), **falls short of the `75%` minimum 5-class locked-test threshold**, and confirms why **80–85% 5-class accuracy cannot be reached legitimately on the current `N=894` T1w-only dataset without synthetic/leakage artifacts**.
- **4-Class Pathology-Group Triage (`Healthy / Cognitive_Imp(AD+MCI) / PD / Tumor`)**: **`80.15%` Accuracy (`105/131`), Macro-F1 = `0.7947`** on the exact same `E37` model without retraining.

---

## 1. Scientific Explanation of the 5-Class Performance Ceiling

1. **AD Training Scarcity & Continuum Overlap**: With only **`55` AD training scans** (`11` test scans) exclusively from OASIS-1/2 and matched mean age (`76.7y` AD vs `76.9y` MCI), AD vs MCI boundary confusion causes **11 of 37** total test errors (`8.40%` of the entire test set).
2. **T1w Modality Limits for Parkinson's Disease**: `133` total PD scans (`20` test) lack dopaminergic imaging (DaTscan) or nigral neuromelanin MRI; structural T1w captures secondary atrophy rather than primary nigrostriatal pathology, yielding `65.0%` PD sensitivity (`6` PD missed as Healthy) despite `97.3%` specificity.
3. **Cross-Site / Scanner Fragility**: Holding out `openneuro_ds001907` reduces unseen-site PD/HC accuracy to `50.00%`, and a 13-cohort site classifier achieves `74.05%` on `Dis_896` embeddings.
4. **Public Dataset Exhaustion**: Read-only manifest inspection verified that `radiata-ai/brain-structure` (`3,794` scans) has zero unused AD/MCI/PD cohorts, OpenNeuro S3 PD/AD T1w sources are exhausted (excluding `ds004471` gadolinium DBS scans), and `ADNI` / `OASIS-3` / `PPMI` require institutional DUA approval and multi-week curation.

---

## 2. Production Integration Options (Awaiting User Approval)

**Note**: Zero production files (`app/`, `models/`, `disease_classification/`, `IEEE_Submission_Paper/`) have been modified. All artifacts remain isolated in `D:\NeuroAgeAI\research_optimization\`.

### Option A — Keep Production Frozen (`63.36%` Baseline) & Report Optimization Study Separately
- Zero code/UI/PDF/paper changes; safest if viva/submission freeze is already final.

### Option B — Recommended Safe Upgrade (`E37 All_MultiView_1840 SVC_RBF` -> `71.76%` 5-Class / `80.15%` 4-Class Triage)
- **What changes if approved**: Re-uses existing frozen `disease_classifier.pth` + `harmonized_brain_age` checkpoints at inference time, extracts the 2 off-center hippocampal Swin passes (`+0.3s` CPU per scan) + `morph_34` vector (zero neural training needed), and loads `best_research_model.pkl` instead of the `63.36%` Logistic Regression head.
- **Benefits**: Raises locked 5-class screening accuracy from `63.36% -> 71.76%` (`+8.40%`), Macro-F1 `0.5723 -> 0.6724`, AD F1 `0.1739 -> 0.3810`, PD F1 `0.6154 -> 0.7222`, Within-OASIS accuracy `43.40% -> 58.49%`, and Within-OpenNeuro PD/HC accuracy `47.37% -> 68.42%` — with **0% change** to brain-age predictions, Grad-CAM maps, or PDF formatting.

### Option C — Long-Term Path to True 80–85% 5-Class Clinical Performance
- Requires DUA-approved cohort expansion (**ADNI + OASIS-3 + PPMI**, >=300–500 scans per class across multiple scanners), domain-adversarial / scanner-invariant harmonization (ComBat / CORAL), and multimodal inputs (`T2/FLAIR`, `DaTscan/neuromelanin`, `MMSE/CDR`).

**Decision Needed**: Please confirm explicitly if you want **Option A** (leave app & IEEE paper unchanged and cite this study as post-hoc ablation/discussion) or **Option B** (integrate `E37` into `disease_inference.py` cleanly and verify the Streamlit app & PDF workflow).
