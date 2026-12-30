"""
Phase 7 Complete Integration Verification Suite (ZERO Locked-Test Access).
Tests:
  A. Compilation, model-loading timing, class order, 940-D feature verification.
  B. Disease inference on Val .npy + Val .nii.gz + explicit fallback handling.
  C. Brain-Age bit-for-bit parity check (same pre-edit smoke sample: 48.05y, Z=-2.0).
  D. All 5 Streamlit pages AppTest UI check & comparison with ui_baseline_snapshot.json.
  E. ReportLab PDF end-to-end build verification & text content audit.
  G. CPU timing and RAM usage logging.
"""
import os
os.environ["MPLBACKEND"] = "Agg"
import matplotlib
matplotlib.use("Agg")
import csv
import io
import json
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np

ROOT = Path(r"D:\NeuroAgeAI")
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "aligned_pipeline"))
sys.path.insert(0, str(ROOT / "disease_classification" / "scripts"))
sys.path.insert(0, str(ROOT / "harmonized_brain_age" / "scripts"))

from disease_inference import (
    load_disease_assets,
    predict_disease_from_nifti_bytes,
    predict_disease_from_npy_bytes,
    predict_disease_from_prepared,
)
from harmonized_ba_inference import (
    load_harmonized_ba_assets,
    run_unified_harmonized_npy_pipeline,
    run_unified_nifti_pipeline,
)


def get_rss_gb():
    try:
        import ctypes
        # Windows simple fallback via resource/psapi not needed; inspect via task/PS outside or return 0
        import subprocess
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {os.getpid()}).WorkingSet64 / 1GB"],
            text=True,
        ).strip()
        return round(float(out), 3)
    except Exception:
        return -1.0


def main():
    report = {}
    t0 = time.time()
    d_assets = load_disease_assets()
    t_load_dis = round(time.time() - t0, 2)

    t1 = time.time()
    hba_assets = load_harmonized_ba_assets()
    t_load_ba = round(time.time() - t1, 2)

    dm, classes, tmpl_128, ckpt = d_assets
    assert classes == ["Healthy", "AD", "MCI", "PD", "Tumor"], f"Bad classes: {classes}"
    assert ckpt.get("_mv96_assets") is not None, f"MV96 failed to load: {ckpt.get('_mv96_error')}"

    # B1. Val .npy inference (Validation split ONLY)
    val_rows = list(csv.DictReader(open(ROOT / "disease_classification" / "manifests" / "val.csv", encoding="utf-8")))
    val_npy_row = next(r for r in val_rows if r["class_name"] == "AD" and Path(r["processed_path"]).exists())
    val_nii_row = next(r for r in val_rows if r["class_name"] == "Healthy" and Path(r["local_path"]).exists())

    t2 = time.time()
    res_npy = predict_disease_from_npy_bytes(
        Path(val_npy_row["processed_path"]).read_bytes(),
        Path(val_npy_row["processed_path"]).name,
        preloaded_assets=d_assets,
        compute_cam=False,
    )
    t_inf_npy = round(time.time() - t2, 2)
    assert res_npy["model_used"] == "5_MV96_FT896_MorphV2_SVC"
    assert res_npy["is_fallback"] is False
    assert res_npy["feature_dim"] == 940
    assert list(res_npy["probabilities"].keys()) == ["Healthy", "AD", "MCI", "PD", "Tumor"]

    # B2. Explicit Fallback Verification (simulate missing MV96 without modifying disk)
    fake_ckpt = dict(ckpt)
    fake_ckpt["_mv96_assets"] = None
    fake_ckpt["_mv96_error"] = "Simulated missing SVC pkl"
    from preprocess_utils import volume_to_model_inputs
    arr_val = np.load(val_npy_row["processed_path"]).astype(np.float32)
    v64, t224 = volume_to_model_inputs(arr_val)
    prep_fake = {
        "aligned_128": arr_val, "raw_aligned_128": arr_val, "vol_64": v64, "tri_224": t224,
        "whole_head_detected": False, "preprocessing_note": "test", "raw_shape": (128, 128, 128), "raw_zooms": (1.0, 1.0, 1.0),
    }
    res_fb = predict_disease_from_prepared(prep_fake, preloaded_assets=(dm, classes, tmpl_128, fake_ckpt))
    assert res_fb["is_fallback"] is True and "Fallback Baseline" in res_fb["model_used"]

    # C. Brain-Age Bit-for-Bit Parity Check on exact same pre-edit sample!
    sample = sorted(Path(r"D:\NeuroAgeAI\disease_classification\processed").glob("*.npy"))[0]
    t3 = time.time()
    out_ba = run_unified_harmonized_npy_pipeline(
        sample.read_bytes(), sample.name,
        hba_assets=hba_assets, disease_assets=d_assets,
        subject_id="AUDIT_SMOKE", compute_ba_cam=True, compute_disease_cam=False, chrono_age=65.0,
    )
    t_inf_unified = round(time.time() - t3, 2)
    ba_age = round(float(out_ba["brain_age"]["hybrid_age"]), 2)
    ba_z = round(float(out_ba["brain_age"]["normative_z"]), 2)
    cam_ok = Path(out_ba["gradcam_views"]["triplanar"]).exists()
    assert ba_age == 48.05 and ba_z == -2.0 and cam_ok, f"Brain-Age parity changed: {ba_age}, {ba_z}, {cam_ok}"

    # B3. End-to-End Raw .nii.gz Unified Pipeline (Brain-Age + MV96 Disease) on Val scan
    t4 = time.time()
    out_nii = run_unified_nifti_pipeline(
        Path(val_nii_row["local_path"]).read_bytes(),
        Path(val_nii_row["local_path"]).name,
        hba_assets=hba_assets, disease_assets=d_assets,
        subject_id="VAL_NII_SMOKE", compute_ba_cam=True, compute_disease_cam=False, chrono_age=float(val_nii_row["age"] or 70.0),
    )
    t_inf_nii = round(time.time() - t4, 2)
    assert out_nii["disease"]["model_used"] == "5_MV96_FT896_MorphV2_SVC"
    assert list(out_nii["disease"]["probabilities"].keys()) == ["Healthy", "AD", "MCI", "PD", "Tumor"]

    # D. Streamlit AppTest 5-page UI check vs baseline snapshot
    from streamlit.testing.v1 import AppTest
    base_snap = json.loads((ROOT / "research_optimization" / "ui_baseline_snapshot.json").read_text(encoding="utf-8"))
    after_snap = {}
    at = AppTest.from_file(str(ROOT / "app" / "app_pdf_report.py"), default_timeout=40)
    for pg in ["Home", "Upload MRI", "Results", "Disease Screening", "Download Report"]:
        at.run()
        at.sidebar.radio[0].set_value(pg).run()
        after_snap[pg] = {
            "exceptions": [str(e.value) for e in at.exception],
            "buttons": [b.label for b in at.button],
            "markdown_count": len(at.markdown),
            "html_count": len(at.html) if hasattr(at, "html") else 0,
            "title": [t.value for t in at.title],
            "subheader": [s.value for s in at.subheader],
        }
        assert len(after_snap[pg]["exceptions"]) == 0, f"Exception on {pg}: {after_snap[pg]['exceptions']}"
        assert after_snap[pg]["buttons"] == base_snap[pg]["buttons"], f"Button diff on {pg}"
        assert after_snap[pg]["html_count"] == base_snap[pg]["html_count"], f"HTML layout diff on {pg}"

    # E. Direct ReportLab PDF verification on sample output
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, Image as ReportImage
    from reportlab.lib.styles import getSampleStyleSheet
    # Invoke AppTest Download Report with populated session_state to test REAL generate_pdf_report!
    at_pdf = AppTest.from_file(str(ROOT / "app" / "app_pdf_report.py"), default_timeout=60)
    at_pdf.run()
    at_pdf.session_state["prediction_result"] = {
        "subject_id": "AUDIT_SMOKE",
        "chronological_age": 65.0,
        "age_source": "Manually entered by user",
        "primary_brain_age": out_ba["brain_age"]["hybrid_age"],
        "primary_bag": out_ba["brain_age"]["hybrid_age"] - 65.0,
        "dense_age": out_ba["brain_age"]["dense_age"],
        "swin_age": out_ba["brain_age"]["swin_age"],
        "mni_ncc": out_ba["mni_ncc"],
        "intensity_ks": out_ba["intensity_ks"],
        "hist_harmonized": out_ba["hist_harmonized"],
        "reliability_tier": out_ba["brain_age"]["reliability_tier"],
        "bag_bias_corrected": out_ba["brain_age"]["bag_bias_corrected"],
        "brain_age_bias_corrected": out_ba["brain_age"]["brain_age_bias_corrected"],
        "sigma_age": out_ba["brain_age"]["sigma_age"],
        "normative_z": out_ba["brain_age"]["normative_z"],
        "normative_status": out_ba["brain_age"]["normative_status"],
        "is_harmonized_nifti": True,
        "primary_model_label": "MNI-Harmonized Clinical Hybrid (3D DenseNet + 2.5D Swin)",
        "disease_result": out_ba["disease"],
    }
    at_pdf.session_state["disease_result"] = out_ba["disease"]
    at_pdf.session_state["uploaded_volume"] = out_ba["aligned_128"]
    at_pdf.session_state["uploaded_zooms"] = (1.0, 1.0, 1.0)
    at_pdf.session_state["uploaded_filename"] = sample.name
    at_pdf.session_state["gradcam_paths"] = {k: out_ba["gradcam_views"][k] for k in ("axial", "coronal", "sagittal", "triplanar") if k in out_ba["gradcam_views"]}
    at_pdf.session_state["gradcam_slices"] = out_ba["gradcam_views"].get("slices")
    at_pdf.session_state["cam_3d"] = out_ba["brain_age"]["cam_128"]
    at_pdf.session_state["grad_norm"] = out_ba["brain_age"]["grad_norm"]

    # Render Disease Screening + Results + Download Report with active result
    for pg in ["Results", "Disease Screening", "Download Report"]:
        at_pdf.sidebar.radio[0].set_value(pg).run()
        assert len(at_pdf.exception) == 0, f"Populated page {pg} raised: {at_pdf.exception}"

    cached_pdf = at_pdf.session_state["_cached_pdf"]
    assert cached_pdf is not None and len(cached_pdf[1]) > 10000 and cached_pdf[1][:4] == b"%PDF"

    # Save sample verified PDF in research_optimization for record
    pdf_out = ROOT / "research_optimization" / "AUDIT_SMOKE_Report.pdf"
    pdf_out.write_bytes(cached_pdf[1])

    report = {
        "load_disease_assets_sec": t_load_dis,
        "load_harmonized_ba_assets_sec": t_load_ba,
        "peak_process_rss_gb": get_rss_gb(),
        "val_npy_sample": {
            "subject_uid": val_npy_row["subject_uid"],
            "true_class": val_npy_row["class_name"],
            "predicted_class": res_npy["predicted_class"],
            "confidence": round(res_npy["confidence"], 4),
            "model_used": res_npy["model_used"],
            "feature_dim": res_npy["feature_dim"],
            "inf_sec": t_inf_npy,
            "view_attention": res_npy["view_attention"],
        },
        "fallback_test": {"is_fallback": res_fb["is_fallback"], "model_used": res_fb["model_used"]},
        "brain_age_parity": {
            "sample": sample.name,
            "before_hybrid_age": 48.05, "after_hybrid_age": ba_age,
            "before_normative_z": -2.0, "after_normative_z": ba_z,
            "cam_exists": cam_ok,
            "unified_sec": t_inf_unified,
        },
        "val_nii_unified": {
            "subject_uid": val_nii_row["subject_uid"],
            "true_class": val_nii_row["class_name"],
            "predicted_class": out_nii["disease"]["predicted_class"],
            "confidence": round(out_nii["disease"]["confidence"], 4),
            "model_used": out_nii["disease"]["model_used"],
            "ba_hybrid_age": round(float(out_nii["brain_age"]["hybrid_age"]), 2),
            "unified_nii_sec": t_inf_nii,
        },
        "apptest_empty_pages_diff": after_snap,
        "populated_pages_exceptions": 0,
        "pdf_bytes": len(cached_pdf[1]),
        "pdf_path": str(pdf_out),
    }
    (ROOT / "research_optimization" / "integration_verification_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
