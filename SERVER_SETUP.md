# NeuroAgeAI Server Lifecycle & Stability Guide

## Root Causes Diagnosed

1. **Process Lifecycle Termination ("Connection error: Is Streamlit still running?")**
   - Running Streamlit inside temporary agent background tasks (`IsDaemon`) or child terminal shells binds the server process tree to that parent terminal / Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`). When the task finishes, restarts, or the shell exits, Windows terminates `python.exe` on port `8501`, causing `"Connection error"` in open browser tabs.
   - Additionally, `D:\NeuroAgeAI\.venv\Scripts\python.exe` is a Windows venv shim (`venvlauncher.exe`) that spawns the real interpreter (`Python311\python.exe`) as a child process (`OwningProcess`), so process management must target the actual port-owning child interpreter rather than only the shim PID.
2. **Streamlit Watchdog / Module Inspection Freeze (Black Screen on `Stop / Deploy`)**
   - Without `[server] fileWatcherType = "none"` in `.streamlit\config.toml`, Streamlit's default file watcher / `LocalSourcesWatcher` stalled during live Chrome verification (`71.2s` CPU, `437.8 MB` RAM, blank `#080808` page stuck at `Skip to main content / Stop / Deploy` past `25s`). Setting `fileWatcherType = "none"` resolved the hang immediately.
3. **Synchronous Cold Imports & Repeated Figure/PDF Re-rendering**
   - `app\app_pdf_report.py` previously injected the `#080808` dark theme and then imported `torch`, `matplotlib`, `monai`, `torchvision`, `nibabel`, `deepbet`, and inference pipelines synchronously (~`12.6s` cold import) before rendering the sidebar and Home page.
   - Navigating `Results` or adjusting sliders in `Interactive 3D Slice Explorer` also re-generated static Matplotlib Grad-CAM plates on every rerun, and `Download Report` rebuilt the ReportLab PDF on every rerun.

---

## Files Created & Modified

### Created
- `D:\NeuroAgeAI\start_neuroageai.ps1` — Persistent WMI (`Win32_Process.Create`) detached server launcher using `D:\NeuroAgeAI\.venv\Scripts\python.exe -u -m streamlit run app\app_pdf_report.py --server.port 8501 --server.headless true --server.fileWatcherType none`, with port `8501` ownership inspection, duplicate-instance protection, and `/_stcore/health` + `/` readiness checks.
- `D:\NeuroAgeAI\stop_neuroageai.ps1` — Safe shutdown script stopping only verified `app\app_pdf_report.py` Streamlit processes (`python.exe`, `streamlit.exe`, `cmd.exe`), leaving unrelated Python/IDE processes untouched.
- `D:\NeuroAgeAI\health_check.ps1` — Verifies port `8501` ownership, RAM/CPU usage, `http://localhost:8501/_stcore/health` (`HTTP 200 ok`), main HTML bootstrap (`HTTP 200`), live WebSocket (`ws://localhost:8501/_stcore/stream`, `101` + `ping/pong`), and recent traceback entries; supports `-Recover` with a 60-second crash-loop cooldown.
- `D:\NeuroAgeAI\logs\neuroageai_server.log` — Persistent unbuffered (`PYTHONUNBUFFERED=1`, `PYTHONFAULTHANDLER=1`) Streamlit stdout/stderr log.
- `D:\NeuroAgeAI\logs\neuroageai_launcher.log` — Timestamped launcher, shutdown, and health-check audit log (separated from `neuroageai_server.log` to avoid Windows file-handle sharing conflicts).
- `D:\NeuroAgeAI\backups\pre_stability_fix_20261214\` — Backup snapshot of original `app\*.py` and `.streamlit\config.toml` created prior to edits.

### Modified
- `D:\NeuroAgeAI\.streamlit\config.toml` — Preserved `[theme]` and added `[server]` (`headless = true`, `port = 8501`, `fileWatcherType = "none"`, `runOnSave = false`, `maxUploadSize = 512`) and `[browser]` (`gatherUsageStats = false`).
- `D:\NeuroAgeAI\app\app_pdf_report.py` — Deferred heavy ML/imaging imports (`torch`, `gradcam_engine`, `models_def`, `disease_inference`, `harmonized_ba_inference`, `nibabel`, `reportlab`) into cached `@st.cache_resource` helpers while preserving all module-level APIs and flags (`HARMONIZED_BA_AVAILABLE`, `DISEASE_MODULE_AVAILABLE`, `REPORTLAB_AVAILABLE`, `NIBABEL_AVAILABLE`), added per-session PNG figure caching (`_preview_png_cache`, `_cam_png_cache`) and PDF byte caching (`_cached_pdf`), and added `gc.collect()` cleanup on reset/new file upload. All AI/ML models, preprocessing, normative calibration, 3D Grad-CAM/HiResCAM math, Interactive 3D Slice Explorer, and ReportLab PDF content remain unchanged.

---

## Usage Instructions

### Start Server (Opens `http://localhost:8501`)
```powershell
cd D:\NeuroAgeAI
.\start_neuroageai.ps1
```
Pass `-NoBrowser` to start headless without launching a browser tab:
```powershell
.\start_neuroageai.ps1 -NoBrowser
```

### Stop Server
```powershell
cd D:\NeuroAgeAI
.\stop_neuroageai.ps1
```

### Check Server & WebSocket Health
```powershell
cd D:\NeuroAgeAI
.\health_check.ps1
```
Optional controlled single recovery restart (aborts if triggered twice within 60 seconds):
```powershell
.\health_check.ps1 -Recover
```

---

## Verified End-to-End Test Results

- **Detached Persistence & Duplicate Guard**: `start_neuroageai.ps1` starts a detached process surviving parent command termination; re-running detects the active healthy PID and avoids duplicate servers. `stop_neuroageai.ps1` + `start_neuroageai.ps1` cleanly frees port `8501` and restarts a fresh instance (`PID 29852`).
- **Health & WebSocket Check (`health_check.ps1`)**: Verified `HTTP 200 ok` on `/_stcore/health`, `HTTP 200` on `/`, and live WebSocket `101 Switching Protocols` + `ping/pong` on `ws://localhost:8501/_stcore/stream`.
- **Live Chrome DevTools E2E Verification**:
  - **Home**: Sidebar, hero SVG, and validation ledger rendered in `7.80s` (no black-screen hang).
  - **Upload MRI**: Uploaded `D:\NeuroAgeAI\disease_classification\brain_extracted\openneuro_ds004392__sub-0202__ses-01_brain.nii.gz`, set chronological age `65.0`, ran full Option B + 5-Class Disease inference + 3D HiResCAM in `24.26s`.
  - **Results**: Verified normative Z-score trajectory, epistemic gate (`Moderate Uncertainty`), comparison chart, composite card, Grad-CAM tabs, and `Interactive 3D Slice Explorer`.
  - **Disease Screening**: Verified 5-class probability distribution rendering (`Healthy 61.9%`, `PD 27.3%`, `MCI 4.3%`, `Tumor 4.0%`, `AD 2.6%`).
  - **Download Report**: Verified archival dossier preview and downloaded valid ReportLab PDF (`openneuro_ds004392__sub-0202__ses-01_brain_NeuroAgeAI_Report.pdf`, `278,993` bytes, `%PDF-1.4`).
  - **Zero Errors**: Browser console errors `[]`, network failures `[]`, WebSocket remained open with no unexpected closure frames.

---

## Known Operational Limitations

1. **System Sleep / Full Host Reboot**: Detached background processes persist across terminal and agent session closures, but do not auto-start after a full Windows OS reboot unless registered as a Windows boot Scheduled Task (run `.\start_neuroageai.ps1` after reboot).
2. **Host Memory Budget**: The test machine has `7.72 GB` total physical RAM; first cold model inference loads both Option B Brain-Age and Disease Classification weights into `@st.cache_resource` (`~395 MB` Python working set). Running many concurrent heavy browser/IDE apps simultaneously leaves tight physical memory headroom.
3. **Cold First-Inference Duration**: Initial NIfTI preprocessing + MNI152 alignment + dual-stream CPU inference + 3D HiResCAM still takes ~`24s` on CPU (preserved intentionally to avoid altering model or preprocessing behavior).
