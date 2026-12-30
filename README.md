# NeuroAgeAI

**AI-Powered Brain Age Estimation and Five-Class Neurological Disease Screening Using Structural T1-Weighted MRI**

NeuroAgeAI is an interpretable neuroimaging research framework and Streamlit application that estimates biological brain age from structural T1-weighted MRI scans while independently screening for five neurological categories (**Healthy**, **Alzheimer's Disease (AD)**, **Mild Cognitive Impairment (MCI)**, **Parkinson's Disease (PD)**, and **Brain Tumor**) with 3D visual explainability and automated PDF reporting.

---

## Project Objectives

1. **Standardize Multi-Site T1w MRI:** Reduce inter-scanner intensity and spatial variations using orientation standardization, conditional skull stripping (`deepbet`), MNI152 registration, and adaptive Kolmogorov–Smirnov (KS) intensity normalization.
2. **Dual-Stream Brain-Age Estimation:** Fuse local volumetric features (`3D DenseNet`) with global tri-planar symmetry (`2.5D Swin-Tiny Transformer`), followed by age-bias correction and a 3-tier epistemic reliability gate (`High Reliability`, `Moderate Uncertainty`, `Low Reliability`).
3. **Independent Five-Class Pathology Screening:** Classify scans into `Healthy`, `AD`, `MCI`, `PD`, and `Tumor` using `96³ 3D ResNet`, 5-view `Swin-Tiny`, and `44-D MorphV2` regional descriptors with a calibrated RBF-SVC classifier.
4. **Explainability & Reporting:** Generate baseline-referenced 3D HiResCAM / Grad-CAM attribution maps and export structured research PDF reports.

---

## Features & Functionalities

- **Multi-Format MRI Ingestion:** Supports `.nii`, `.nii.gz`, and preprocessed `.npy` volumes.
- **Automated Preprocessing & Harmonization:** Conditional `deepbet` brain extraction, `128³` MNI152 affine alignment, and adaptive KS harmonization (`D_KS <= 0.1545` native preservation).
- **Brain-Age & Normative Calibration:** Predicts biological brain age, Brain-Age Gap (`BAG = Predicted - Chronological`), peer-normalized `Z_BAG`, and reliability tier.
- **Five-Class Disease Screening:** Keeps all five clinical categories separate (`Healthy`, `AD`, `MCI`, `PD`, `Tumor`) with calibrated class probabilities.
- **3D Visual Explainability:** Axial, coronal, and sagittal HiResCAM / Grad-CAM overlays highlighting influential brain regions.
- **Interactive Dashboard & PDF Export:** Multi-page Streamlit UI (`Home`, `Upload MRI`, `Results`, `Disease Screening`, `Download Report`) with one-click PDF report generation.

---

## Verified Benchmark Results

| Evaluation Benchmark | Cohort Size | Key Metric |
| :--- | :--- | :--- |
| Pre-Aligned Brain-Age Benchmark | `N = 585` | `3.76 years` MAE (`R² = 0.8945`) |
| Harmonized Internal Brain-Age | `N = 341` | `5.60 years` MAE (`R² = 0.9064`, `94.72%` 95% coverage) |
| External OpenNeuro Zero-Shot | `N = 91` | `10.19 years` MAE (`7.41y` on High-Reliability tier) |
| Five-Class Locked-Test Screening | `N = 131` | `74.05%` Accuracy (`97/131`), `0.690` Macro-F1, `0.9275` Macro ROC-AUC |

---

## Technologies & Frameworks

- **Deep Learning & Vision:** PyTorch, Torchvision, MONAI, `timm` (3D DenseNet, 3D ResNet, Swin-Tiny Transformer)
- **Machine Learning & Calibration:** scikit-learn (RBF-SVC, Platt scaling, StandardScaler), NumPy, SciPy, pandas
- **Neuroimaging & XAI:** NiBabel, `deepbet`, 3D HiResCAM / Grad-CAM (`app/gradcam_engine.py`), Matplotlib
- **Web App & Reporting:** Streamlit, ReportLab / FPDF PDF generation, PowerShell service scripts

---

## Installation Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/NeuroAgeAI.git
   cd NeuroAgeAI
   ```

2. **Create and activate a Python virtual environment (Python 3.10+ recommended):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
   *(Additional neuroimaging/vision packages such as `nibabel`, `timm`, `monai`, `scipy`, `deepbet`, and `reportlab` may be required depending on your environment.)*

4. **Model Checkpoints & Datasets:**
   Large trained model weights (`.pth`, `.pkl`) and raw MRI datasets (`.nii.gz`, `.npy`) are excluded from Git due to GitHub's 100 MB file limit and patient-data privacy. Place the trained checkpoints into `models/` and `research_optimization/checkpoints/` before running inference.

---

## Dependencies

Core dependencies listed in `requirements.txt`:
- `torch`, `torchvision`
- `numpy`, `pandas`, `scikit-learn`
- `matplotlib`, `captum`
- `streamlit`, `jupyter`, `ipykernel`

---

## Running the Application

Start the Streamlit application using the included PowerShell launcher or directly via Streamlit:

```powershell
# Option 1: Using the project launcher
.\start_neuroageai.ps1

# Option 2: Direct Streamlit launch
streamlit run app/app_pdf_report.py
```

To verify service health or stop the background server:
```powershell
.\health_check.ps1
.\stop_neuroageai.ps1
```

---

## Project Directory Structure

```text
NeuroAgeAI/
├── app/                         # Streamlit UI, inference engines, Grad-CAM, and PDF reporting
│   ├── app_pdf_report.py        # Main Streamlit entry point
│   ├── ui_components.py         # Dashboard & page components
│   ├── ui_theme.py              # Dark theme styling
│   ├── gradcam_engine.py        # 3D HiResCAM / Grad-CAM attribution engine
│   └── new_mri_prediction.py    # End-to-end MRI preprocessing & prediction pipeline
├── aligned_pipeline/            # Pre-aligned brain-age training & evaluation scripts
├── disease_classification/      # Five-class screening manifests & evaluation scripts
├── kaggle_pipeline/             # Kaggle training/evaluation scripts
├── metadata/                    # Cohort & normative metadata CSV/JSON files
├── notebooks/                   # Research & evaluation Jupyter notebooks
├── research_optimization/       # Locked-test evaluation reports, scripts & audit docs
├── results/                     # Sample Grad-CAM visualizations & evaluation summaries
├── .streamlit/config.toml       # Streamlit theme and server configuration
├── requirements.txt             # Python dependencies
├── start_neuroageai.ps1         # Startup script
├── stop_neuroageai.ps1          # Shutdown script
└── health_check.ps1             # Health check script
```

---

## Screenshots & Visual Outputs

- **Five-Class Confusion Matrix (`N = 131` Locked Test):** `research_optimization/MV96_CONFUSION_MATRIX.png`
- **3D Tri-Planar Brain-Age Grad-CAM:** `results/gradcam_outputs/OASIS10011_M000_harmonized_triplanar_gradcam.png`

---

## Research Disclaimer

**NeuroAgeAI is strictly an experimental AI research prototype and is NOT a certified medical device.** Outputs—including predicted brain age, Brain-Age Gap, reliability tiers, five-class screening indicators, and 3D HiResCAM heatmaps—are intended solely for academic research and educational demonstration, not for clinical diagnosis or patient treatment decisions.
