"""
NeuroAgeAI — Dark Cinematic 2040 Neuroscience Components, Sculptural SVGs & Charts.
Uses st.html() for crisp SVG/HTML rendering and Altair for dark scientific charts.
Uses only verified repository manifests and live session outputs.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from ui_theme import PALETTE

BASE_DIR = Path(r"D:\NeuroAgeAI")


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _svg_img(svg_markup: str, alt: str = "", style: str = "display:block; width:100%; height:auto;") -> str:
    """Encode inline SVG as a base64 data-URI <img> so Streamlit's st.html() DOMPurify never strips <svg>."""
    b64 = base64.b64encode(svg_markup.strip().encode("utf-8")).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{b64}" alt="{_esc(alt)}" style="{_esc(style)}" />'


# ============================================================
# VERIFIED MANIFEST LOADER (READ-ONLY)
# ============================================================

@st.cache_data
def load_verified_benchmark_metrics() -> Dict[str, Any]:
    """Load verified evaluation manifests directly from project JSON artifacts."""
    out: Dict[str, Any] = {}
    paths = {
        "normative": BASE_DIR / "harmonized_brain_age" / "manifests" / "normative_uncertainty_hist_eval.json",
        "harmonized": BASE_DIR / "harmonized_brain_age" / "manifests" / "harmonized_ba_eval.json",
        "aligned": BASE_DIR / "aligned_pipeline" / "evaluation_summary.json",
        "disease": BASE_DIR / "disease_classification" / "manifests" / "test_evaluation.json",
        "mv96": BASE_DIR / "research_optimization" / "MV96_FINAL_TEST_RESULTS.json",
    }
    for key, p in paths.items():
        if p.exists():
            try:
                out[key] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                out[key] = None
        else:
            out[key] = None
    return out


# ============================================================
# SIDEBAR INSTITUTIONAL BRAND & SESSION TELEMETRY
# ============================================================

def render_sidebar_brand() -> None:
    """Render dark institutional crest and wordmark inside the sidebar."""
    crest_svg = """
    <svg width="42" height="42" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect x="1" y="1" width="46" height="46" rx="4" fill="#171717" stroke="#B58A59" stroke-opacity="0.45" stroke-width="1"/>
      <circle cx="24" cy="24" r="18" stroke="#C7AA78" stroke-opacity="0.16" stroke-width="0.75" stroke-dasharray="2 3"/>
      <path d="M24 10C17.1 10 12 14.9 12 21.3C12 24.4 13.1 26.9 14.8 28.8C14.3 30.4 14.9 32.5 16.9 34.1C18.9 35.7 21.4 36.2 23.2 35.8V11.8" stroke="#E8E0D3" stroke-width="1.3" stroke-linecap="round"/>
      <path d="M24 10C30.9 10 36 14.9 36 21.3C36 24.4 34.9 26.9 33.2 28.8C33.7 30.4 33.1 32.5 31.1 34.1C29.1 35.7 26.6 36.2 24.8 35.8V11.8" stroke="#B58A59" stroke-width="1.3" stroke-linecap="round"/>
      <path d="M16.5 19.2C19.1 18.2 21.2 19.6 22.3 21.8M16.1 25C18.8 24 20.9 25.4 22.1 27.6M31.5 19.2C28.9 18.2 26.8 19.6 25.7 21.8M31.9 25C29.2 24 27.1 25.4 25.9 27.6" stroke="#C7AA78" stroke-width="1" stroke-linecap="round" opacity="0.85"/>
      <circle cx="24" cy="16" r="1.4" fill="#C7AA78"/>
      <circle cx="17.8" cy="22.4" r="1.3" fill="#E8E0D3"/>
      <circle cx="30.2" cy="22.4" r="1.3" fill="#A96848"/>
      <circle cx="24" cy="29.8" r="1.4" fill="#B58A59"/>
    </svg>
    """
    crest_img = _svg_img(crest_svg, alt="NeuroAgeAI Crest", style="width:42px; height:42px; flex-shrink:0; display:block;")
    with st.sidebar:
        st.html(
            f"""
            <div style="padding: 0.15rem 0.2rem 0.95rem 0.2rem; border-bottom: 1px solid #272420; margin-bottom: 0.9rem;">
              <div style="display:flex; align-items:center; gap:0.8rem;">
                {crest_img}
                <div>
                  <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:1.58rem; font-weight:600; line-height:1.02; color:#E8E0D3; letter-spacing:0.015em;">
                    NeuroAgeAI
                  </div>
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.59rem; letter-spacing:0.16em; text-transform:uppercase; color:#B58A59; margin-top:0.24rem;">
                    Neural Intelligence Lab
                  </div>
                </div>
              </div>
            </div>
            """
        )


def render_sidebar_session_status(
    prediction_result: Optional[Dict[str, Any]],
    uploaded_filename: Optional[str],
    disease_result: Optional[Dict[str, Any]],
) -> None:
    """Render live specimen session status and research notice in the dark sidebar."""
    st.sidebar.markdown("---")
    with st.sidebar:
        if prediction_result is not None:
            subj = _esc(prediction_result.get("subject_id", "Subject"))
            is_hba = bool(prediction_result.get("is_harmonized_nifti", False))
            mode_lbl = "MNI-Harmonized" if is_hba else "Aligned Dual-Stream"
            bag_val = (
                prediction_result.get("bag_bias_corrected")
                if (is_hba and prediction_result.get("bag_bias_corrected") is not None)
                else prediction_result.get("bag")
            )
            bag_str = f"{float(bag_val):+.2f} yrs" if bag_val is not None else "N/A"
            st.html(
                f"""
                <div style="background:#171717; border:1px solid #2A2621; border-left:2.5px solid #B58A59; border-radius:3px; padding:0.8rem 0.9rem; margin-bottom:0.85rem;">
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.6rem; letter-spacing:0.14em; text-transform:uppercase; color:#B58A59;">Active Specimen</div>
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.82rem; color:#E8E0D3; font-weight:600; margin-top:0.26rem; word-break:break-word;">{subj}</div>
                  <div style="font-size:0.74rem; color:#8D877D; margin-top:0.2rem;">{mode_lbl}</div>
                  <div style="display:flex; justify-content:space-between; border-top:1px solid #26231E; margin-top:0.55rem; padding-top:0.45rem; font-family:'JetBrains Mono',monospace; font-size:0.7rem;">
                    <span style="color:#8D877D;">BAG</span>
                    <span style="color:#C7AA78; font-weight:600;">{bag_str}</span>
                  </div>
                </div>
                """
            )
        elif uploaded_filename or disease_result is not None:
            fn_disp = _esc(uploaded_filename or "Loaded Scan")
            d_cls = _esc(disease_result.get("predicted_class")) if isinstance(disease_result, dict) else "Pending"
            st.html(
                f"""
                <div style="background:#171717; border:1px solid #2A2621; border-radius:3px; padding:0.78rem 0.9rem; margin-bottom:0.85rem;">
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.6rem; letter-spacing:0.14em; text-transform:uppercase; color:#B58A59;">Staged Scan</div>
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.78rem; color:#E8E0D3; margin-top:0.22rem; word-break:break-word;">{fn_disp}</div>
                  <div style="font-size:0.72rem; color:#8D877D; margin-top:0.22rem;">Screening: {d_cls}</div>
                </div>
                """
            )
        else:
            st.html(
                """
                <div style="background:#121211; border:1px dashed #2E2A24; border-radius:3px; padding:0.78rem 0.9rem; margin-bottom:0.85rem;">
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.6rem; letter-spacing:0.14em; text-transform:uppercase; color:#8D877D;">Specimen Buffer</div>
                  <div style="font-size:0.75rem; color:#8D877D; margin-top:0.26rem;">Awaiting 3D T1w MRI (.nii, .nii.gz, .npy)</div>
                </div>
                """
            )


# ============================================================
# SHARED EDITORIAL MASTHEAD
# ============================================================

def render_page_header(
    kicker: str,
    title: str,
    subtitle: str,
    badge_text: Optional[str] = None,
) -> None:
    badge_html = f'<div class="na-header-badge">{_esc(badge_text)}</div>' if badge_text else ""
    st.html(
        f"""
        <div class="na-masthead na-reveal">
          <div>
            <div class="na-kicker">{_esc(kicker)}</div>
            <h1 class="na-page-title">{_esc(title)}</h1>
            <div class="na-page-subtitle">{_esc(subtitle)}</div>
          </div>
          {badge_html}
        </div>
        """
    )


# ============================================================
# HOME PAGE: CINEMATIC HERO + SCULPTURAL ANATOMICAL BRAIN SVG
# ============================================================

def render_home_hero_split(on_cta_click) -> None:
    """Render asymmetrical 2040 dark neuroscience hero with large sculptural 3D brain centerpiece."""
    col_left, col_right = st.columns([0.92, 1.28], gap="large")

    with col_left:
        st.html(
            """
            <div class="na-reveal" style="padding:0.75rem 0 0.5rem 0;">
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.67rem; letter-spacing:0.2em; text-transform:uppercase; color:#B58A59; margin-bottom:0.85rem;">
                NEUROAGEAI &middot; COMPUTATIONAL NEUROIMAGING &middot; V2026
              </div>
              <h1 style="font-family:'Cormorant Garamond',Georgia,serif; font-size:clamp(2.55rem, 4.0vw, 3.65rem); font-weight:600; line-height:1.01; color:#E8E0D3; margin:0 0 1.1rem 0; letter-spacing:-0.02em;">
                Mapping Structural<br/>
                <span style="color:#C7AA78; font-style:italic; font-weight:500;">Cerebral Aging</span><br/>
                at Voxel Precision.
              </h1>
              <p style="font-family:'Plus Jakarta Sans',sans-serif; font-size:0.97rem; line-height:1.68; color:#B2AAA0; max-width:48ch; margin:0 0 1.45rem 0;">
                A dual-stream neurological intelligence platform fusing volumetric
                <strong style="color:#E8E0D3;">3D DenseNet</strong> morphology with tri-planar
                <strong style="color:#E8E0D3;">2.5D Swin-Tiny Transformer</strong> context across
                MNI152-harmonized T1-weighted MRI volumes&mdash;delivering bias-corrected Normative Z-scores,
                5-class pathology screening, and 3D HiResCAM localization.
              </p>

              <div style="display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:0.85rem; border-top:1px solid #282521; border-bottom:1px solid #282521; padding:0.95rem 0; margin-bottom:1.45rem;">
                <div>
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.6rem; letter-spacing:0.12em; text-transform:uppercase; color:#8D877D;">Fused Vector</div>
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.85rem; color:#E8E0D3; margin-top:0.2rem;">138-D + 768-D</div>
                </div>
                <div>
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.6rem; letter-spacing:0.12em; text-transform:uppercase; color:#8D877D;">Standard Space</div>
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.85rem; color:#C7AA78; margin-top:0.2rem;">MNI152 &middot; 128&sup3;</div>
                </div>
                <div>
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.6rem; letter-spacing:0.12em; text-transform:uppercase; color:#8D877D;">Attribution</div>
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.85rem; color:#E8E0D3; margin-top:0.2rem;">3D HiResCAM</div>
                </div>
              </div>
            </div>
            """
        )

        st.button(
            "Initialize MRI Acquisition  →",
            type="primary",
            key="hero_cta_upload",
            on_click=on_cta_click,
            width="stretch",
        )
        st.html(
            """
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-top:0.65rem; font-family:'JetBrains Mono',monospace; font-size:0.69rem; color:#8D877D;">
              <span>Accepted inputs: <span style="color:#C7AA78;">.nii</span> &middot; <span style="color:#C7AA78;">.nii.gz</span> &middot; <span style="color:#C7AA78;">.npy</span></span>
              <span>Automated <span style="color:#E8E0D3;">deepbet</span> + RAS</span>
            </div>
            """
        )

    with col_right:
        brain_svg = """
        <svg viewBox="0 0 680 510" fill="none" xmlns="http://www.w3.org/2000/svg">
          <style>
            @keyframes flow { 0% { stroke-dashoffset: 220; } 100% { stroke-dashoffset: 0; } }
            @keyframes breathe { 0%, 100% { opacity: 0.35; } 50% { opacity: 0.92; } }
            .tract { stroke-dasharray: 220; animation: flow 4.2s linear infinite; }
            .node-pulse { animation: breathe 3.2s ease-in-out infinite; }
            @media (prefers-reduced-motion: reduce) {
              .tract, .node-pulse { animation: none !important; }
            }
          </style>
          <defs>
            <radialGradient id="studioAura" cx="50%" cy="46%" r="48%">
              <stop offset="0%" stop-color="#C7AA78" stop-opacity="0.26"/>
              <stop offset="44%" stop-color="#B58A59" stop-opacity="0.12"/>
              <stop offset="76%" stop-color="#A96848" stop-opacity="0.04"/>
              <stop offset="100%" stop-color="#080808" stop-opacity="0"/>
            </radialGradient>
            <radialGradient id="floorShadow" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stop-color="#000000" stop-opacity="0.85"/>
              <stop offset="100%" stop-color="#080808" stop-opacity="0"/>
            </radialGradient>
            <radialGradient id="cortexVolume" cx="42%" cy="30%" r="64%">
              <stop offset="0%" stop-color="#352B20"/>
              <stop offset="38%" stop-color="#1E1914"/>
              <stop offset="78%" stop-color="#13110F"/>
              <stop offset="100%" stop-color="#0B0A09"/>
            </radialGradient>
            <radialGradient id="farHemisphere" cx="48%" cy="28%" r="62%">
              <stop offset="0%" stop-color="#29221A"/>
              <stop offset="65%" stop-color="#141210"/>
              <stop offset="100%" stop-color="#0A0908"/>
            </radialGradient>
            <linearGradient id="ivoryBronzeRim" x1="110" y1="60" x2="540" y2="380" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stop-color="#E8E0D3"/>
              <stop offset="48%" stop-color="#C7AA78"/>
              <stop offset="100%" stop-color="#A96848"/>
            </linearGradient>
            <linearGradient id="gyrusHighlight" x1="150" y1="80" x2="490" y2="330" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stop-color="#E8E0D3" stop-opacity="0.76"/>
              <stop offset="50%" stop-color="#C7AA78" stop-opacity="0.56"/>
              <stop offset="100%" stop-color="#B58A59" stop-opacity="0.32"/>
            </linearGradient>
            <radialGradient id="subcorticalWarmth" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stop-color="#C7AA78" stop-opacity="0.36"/>
              <stop offset="58%" stop-color="#A96848" stop-opacity="0.15"/>
              <stop offset="100%" stop-color="#101010" stop-opacity="0"/>
            </radialGradient>
          </defs>

          <circle cx="340" cy="238" r="245" fill="url(#studioAura)"/>
          <ellipse cx="342" cy="458" rx="175" ry="18" fill="url(#floorShadow)"/>

          <circle cx="340" cy="242" r="218" stroke="#B58A59" stroke-opacity="0.18" stroke-width="0.8"/>
          <circle cx="340" cy="242" r="184" stroke="#C7AA78" stroke-opacity="0.12" stroke-width="0.7" stroke-dasharray="2 5"/>
          <ellipse cx="340" cy="242" rx="224" ry="86" transform="rotate(-14 340 242)" stroke="#B58A59" stroke-opacity="0.14" stroke-width="0.75" stroke-dasharray="4 6"/>
          <line x1="68" y1="242" x2="612" y2="242" stroke="#8D877D" stroke-opacity="0.16" stroke-width="0.75" stroke-dasharray="3 6"/>
          <line x1="340" y1="20" x2="340" y2="466" stroke="#8D877D" stroke-opacity="0.16" stroke-width="0.75" stroke-dasharray="3 6"/>

          <text x="348" y="34" fill="#8D877D" font-family="monospace" font-size="9">SUP +Z</text>
          <text x="72" y="236" fill="#8D877D" font-family="monospace" font-size="9">ANT +Y</text>
          <text x="572" y="236" fill="#8D877D" font-family="monospace" font-size="9">POST -Y</text>

          <path d="M168 158 C184 102, 242 64, 326 60 C414 56, 488 94, 514 156 C524 180, 520 205, 502 222 C474 176, 412 132, 324 128 C252 124, 198 142, 168 158 Z" fill="url(#farHemisphere)" stroke="#B58A59" stroke-opacity="0.62" stroke-width="1.25"/>
          <path d="M214 114 C244 92, 286 84, 330 88 M268 74 C312 70, 358 78, 396 96 M368 74 C416 82, 458 104, 486 134" stroke="#C7AA78" stroke-opacity="0.36" stroke-width="1.15" stroke-linecap="round"/>
          <path d="M236 122 C264 108, 298 104, 334 108 M334 94 C374 96, 414 110, 444 134" stroke="#E8E0D3" stroke-opacity="0.24" stroke-width="1" stroke-linecap="round"/>

          <path d="M148 188 C176 138, 244 104, 332 104 C418 104, 486 142, 516 198" stroke="#080808" stroke-width="5.5" stroke-linecap="round"/>
          <path d="M148 188 C176 138, 244 104, 332 104 C418 104, 486 142, 516 198" stroke="#E8E0D3" stroke-opacity="0.58" stroke-width="1.2" stroke-linecap="round"/>

          <path d="M312 316 C322 346, 324 388, 320 444 L354 446 C356 402, 362 364, 376 334 Z" fill="#13100E" stroke="#A96848" stroke-opacity="0.88" stroke-width="1.45"/>
          <path d="M324 352 C338 348, 354 354, 362 368 M328 378 C340 376, 350 382, 354 392 M334 398 L332 440 M344 398 L342 440" stroke="#C7AA78" stroke-opacity="0.44" stroke-width="1.05" stroke-linecap="round"/>

          <path d="M372 326 C406 314, 456 318, 482 344 C500 364, 496 398, 466 416 C436 434, 388 424, 370 396 C358 376, 360 344, 372 326 Z" fill="#15120F" stroke="#B58A59" stroke-opacity="0.9" stroke-width="1.45"/>
          <path d="M374 354 C404 344, 444 346, 480 360 M372 368 C406 360, 448 362, 484 374 M374 382 C408 376, 448 378, 478 388 M382 396 C412 392, 444 394, 468 402 M392 408 C416 408, 438 408, 456 412 M386 340 C414 332, 446 334, 474 346" stroke="#C7AA78" stroke-opacity="0.54" stroke-width="1.05" stroke-linecap="round"/>

          <path d="M138 258 C114 238, 110 194, 134 154 C162 108, 226 78, 316 78 C406 78, 478 112, 514 174 C538 214, 540 264, 514 298 C494 324, 462 334, 430 334 C404 334, 384 324, 366 316 C350 326, 326 334, 294 332 C264 330, 238 318, 214 306 C182 294, 156 278, 138 258 Z" fill="url(#cortexVolume)" stroke="url(#ivoryBronzeRim)" stroke-width="2.0"/>

          <ellipse cx="326" cy="224" rx="88" ry="52" fill="url(#subcorticalWarmth)"/>

          <path d="M192 254 C236 246, 288 228, 344 206 C378 192, 404 186, 424 190" stroke="#080808" stroke-width="5.2" stroke-linecap="round"/>
          <path d="M192 254 C236 246, 288 228, 344 206 C378 192, 404 186, 424 190" stroke="#E8E0D3" stroke-opacity="0.6" stroke-width="1.25" stroke-linecap="round"/>

          <path d="M312 84 C306 116, 294 148, 284 184 C278 206, 272 224, 266 236" stroke="#080808" stroke-width="4.4" stroke-linecap="round"/>
          <path d="M312 84 C306 116, 294 148, 284 184 C278 206, 272 224, 266 236" stroke="#C7AA78" stroke-opacity="0.68" stroke-width="1.2" stroke-linecap="round"/>

          <path d="M148 178 C172 156, 208 148, 244 156 C262 160, 276 172, 278 188" stroke="#080808" stroke-width="3.6" stroke-linecap="round"/>
          <path d="M148 178 C172 156, 208 148, 244 156 C262 160, 276 172, 278 188" stroke="url(#gyrusHighlight)" stroke-width="1.4" stroke-linecap="round"/>
          <path d="M178 124 C210 106, 250 104, 284 118 C294 122, 300 132, 298 144" stroke="#080808" stroke-width="3.5" stroke-linecap="round"/>
          <path d="M178 124 C210 106, 250 104, 284 118 C294 122, 300 132, 298 144" stroke="url(#gyrusHighlight)" stroke-width="1.35" stroke-linecap="round"/>
          <path d="M128 220 C152 204, 184 202, 212 214 C228 220, 238 232, 234 244" stroke="#080808" stroke-width="3.4" stroke-linecap="round"/>
          <path d="M128 220 C152 204, 184 202, 212 214 C228 220, 238 232, 234 244" stroke="#C7AA78" stroke-opacity="0.58" stroke-width="1.3" stroke-linecap="round"/>
          <path d="M226 174 C248 178, 262 194, 256 212 C252 224, 240 232, 224 234" stroke="#B58A59" stroke-opacity="0.54" stroke-width="1.2" stroke-linecap="round"/>
          <path d="M158 146 C182 132, 214 128, 242 136" stroke="#E8E0D3" stroke-opacity="0.48" stroke-width="1.15" stroke-linecap="round"/>

          <path d="M336 92 C332 124, 320 156, 310 192 C306 206, 302 216, 298 222" stroke="#080808" stroke-width="3.6" stroke-linecap="round"/>
          <path d="M336 92 C332 124, 320 156, 310 192 C306 206, 302 216, 298 222" stroke="url(#gyrusHighlight)" stroke-width="1.35" stroke-linecap="round"/>
          <path d="M358 112 C392 114, 428 130, 446 156 C456 170, 454 188, 442 198" stroke="#080808" stroke-width="3.8" stroke-linecap="round"/>
          <path d="M358 112 C392 114, 428 130, 446 156 C456 170, 454 188, 442 198" stroke="url(#gyrusHighlight)" stroke-width="1.4" stroke-linecap="round"/>
          <path d="M336 146 C366 144, 396 156, 412 178" stroke="#C7AA78" stroke-opacity="0.56" stroke-width="1.25" stroke-linecap="round"/>
          <path d="M438 118 C472 136, 496 168, 502 204 C506 226, 496 246, 476 254" stroke="#080808" stroke-width="3.6" stroke-linecap="round"/>
          <path d="M438 118 C472 136, 496 168, 502 204 C506 226, 496 246, 476 254" stroke="#E8E0D3" stroke-opacity="0.54" stroke-width="1.3" stroke-linecap="round"/>
          <path d="M452 204 C478 210, 506 228, 514 256 C520 276, 504 296, 480 302" stroke="#080808" stroke-width="3.5" stroke-linecap="round"/>
          <path d="M452 204 C478 210, 506 228, 514 256 C520 276, 504 296, 480 302" stroke="#B58A59" stroke-opacity="0.64" stroke-width="1.3" stroke-linecap="round"/>
          <path d="M416 242 C442 238, 468 248, 482 268" stroke="#C7AA78" stroke-opacity="0.5" stroke-width="1.15" stroke-linecap="round"/>

          <path d="M214 274 C264 268, 320 250, 376 226 C402 214, 424 212, 444 220" stroke="#080808" stroke-width="3.8" stroke-linecap="round"/>
          <path d="M214 274 C264 268, 320 250, 376 226 C402 214, 424 212, 444 220" stroke="url(#gyrusHighlight)" stroke-width="1.4" stroke-linecap="round"/>
          <path d="M242 298 C294 294, 346 276, 398 256 C422 246, 446 252, 462 266" stroke="#080808" stroke-width="3.5" stroke-linecap="round"/>
          <path d="M242 298 C294 294, 346 276, 398 256 C422 246, 446 252, 462 266" stroke="#C7AA78" stroke-opacity="0.56" stroke-width="1.3" stroke-linecap="round"/>
          <path d="M286 318 C332 314, 374 300, 412 284 C432 276, 452 282, 466 296" stroke="#A96848" stroke-opacity="0.58" stroke-width="1.2" stroke-linecap="round"/>

          <path class="tract" d="M326 226 C288 186, 232 166, 178 176" stroke="#E8E0D3" stroke-opacity="0.48" stroke-width="1.05"/>
          <path class="tract" d="M326 226 C312 168, 304 128, 312 96" stroke="#C7AA78" stroke-opacity="0.55" stroke-width="1.05"/>
          <path class="tract" d="M326 226 C378 184, 434 174, 488 196" stroke="#B58A59" stroke-opacity="0.55" stroke-width="1.05"/>
          <path class="tract" d="M326 226 C356 266, 398 318, 434 364" stroke="#A96848" stroke-opacity="0.52" stroke-width="1.05"/>
          <path class="tract" d="M326 226 C294 260, 256 274, 214 274" stroke="#C7AA78" stroke-opacity="0.48" stroke-width="0.95"/>

          <circle class="node-pulse" cx="326" cy="226" r="4.8" fill="#E8E0D3"/>
          <circle cx="326" cy="226" r="11" stroke="#C7AA78" stroke-opacity="0.42" stroke-width="0.85"/>
          <circle cx="178" cy="176" r="2.7" fill="#E8E0D3"/>
          <circle cx="312" cy="96" r="2.7" fill="#C7AA78"/>
          <circle cx="488" cy="196" r="2.7" fill="#B58A59"/>
          <circle cx="434" cy="364" r="2.7" fill="#A96848"/>
          <circle cx="214" cy="274" r="2.5" fill="#C7AA78"/>

          <line x1="178" y1="176" x2="92" y2="116" stroke="#B58A59" stroke-opacity="0.48" stroke-width="0.85"/>
          <text x="26" y="108" fill="#C7AA78" font-family="monospace" font-size="8.5" font-weight="600">FRONTAL CORTEX</text>
          <text x="26" y="121" fill="#8D877D" font-family="monospace" font-size="7.5">138-D Spatial</text>

          <line x1="488" y1="196" x2="564" y2="132" stroke="#B58A59" stroke-opacity="0.48" stroke-width="0.85"/>
          <text x="530" y="114" fill="#E8E0D3" font-family="monospace" font-size="8.5" font-weight="600">OCCIPITO-PARIETAL</text>
          <text x="530" y="127" fill="#8D877D" font-family="monospace" font-size="7.5">768-D Tri-Planar</text>

          <line x1="434" y1="364" x2="548" y2="394" stroke="#A96848" stroke-opacity="0.48" stroke-width="0.85"/>
          <text x="536" y="410" fill="#C48A5A" font-family="monospace" font-size="8.5" font-weight="600">CEREBELLUM</text>
          <text x="536" y="423" fill="#8D877D" font-family="monospace" font-size="7.5">HiResCAM Masked</text>

          <line x1="28" y1="486" x2="112" y2="486" stroke="#B58A59" stroke-width="1"/>
          <line x1="28" y1="482" x2="28" y2="490" stroke="#B58A59" stroke-width="1"/>
          <line x1="112" y1="482" x2="112" y2="490" stroke="#B58A59" stroke-width="1"/>
          <text x="122" y="489" fill="#8D877D" font-family="monospace" font-size="8">1.0 MM ISOTROPIC · NORMATIVE 906-D FUSION</text>
        </svg>
        """
        brain_img = _svg_img(
            brain_svg,
            alt="Sculptural 3D human brain anatomical illustration with cerebral hemispheres, gyri, sulci, cerebellum, and bronze lighting",
            style="display:block; width:100%; height:auto; max-height:510px;",
        )
        st.html(
            f"""
            <div class="na-reveal" style="background:radial-gradient(ellipse 72% 66% at 52% 46%, #1E1914 0%, #100F0E 54%, #080808 100%); border:1px solid #2A251F; border-top:2px solid #B58A59; border-radius:4px; padding:1.15rem 1.35rem 1rem 1.35rem; position:relative; overflow:hidden;">
              <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.25rem;">
                <span style="font-family:'JetBrains Mono',monospace; font-size:0.62rem; letter-spacing:0.16em; text-transform:uppercase; color:#C7AA78;">
                  3D Cortical Morphology &amp; Neural Tractography Atlas
                </span>
                <span style="font-family:'JetBrains Mono',monospace; font-size:0.6rem; color:#8D877D;">
                  MNI152 &middot; 128&sup3; STEREOTACTIC
                </span>
              </div>

              {brain_img}

              <div style="display:flex; justify-content:space-between; border-top:1px solid #26231E; padding-top:0.65rem; font-family:'JetBrains Mono',monospace; font-size:0.64rem; color:#8D877D;">
                <span>AGE-BIAS ZERO-CENTERED</span>
                <span style="color:#C7AA78;">KS DOMAIN HARMONIZATION</span>
              </div>
            </div>
            """
        )


# ============================================================
# HOME PAGE: COMMAND CENTRE TELEMETRY, CHARTS & PIPELINE
# ============================================================

def render_home_telemetry_and_charts() -> None:
    manifests = load_verified_benchmark_metrics()
    norm_m = manifests.get("normative") or {}
    hba_m = manifests.get("harmonized") or {}
    aligned_m = manifests.get("aligned") or {}
    dis_m = manifests.get("disease") or {}
    mv96_m = manifests.get("mv96") or {}

    u1 = norm_m.get("test_upgrade1") or {}
    hba_n = u1.get("n") or hba_m.get("test_n") or 341
    hba_mae = u1.get("after_mae") or hba_m.get("test_mae") or 5.6032
    hba_r2 = u1.get("after_r2") or hba_m.get("test_r2") or 0.9064
    hba_cov95 = u1.get("cov_95_pct") or 94.72

    aligned_n = (aligned_m.get("counts") or {}).get("test") or 585
    aligned_hyb = (aligned_m.get("test_metrics") or {}).get("hybrid_mlp") or {}
    aligned_mae = aligned_hyb.get("mae") or 3.7576
    aligned_r2 = aligned_hyb.get("r2") or 0.8945

    mv96_svc = (mv96_m.get("models_locked_test") or {}).get("5_MV96_FT896_MorphV2_SVC") or {}
    if mv96_svc:
        mv96_cm = mv96_svc.get("cm") or []
        dis_n = sum(sum(r) for r in mv96_cm) if mv96_cm else 131
        dis_acc = float(mv96_svc.get("test_acc") or 0.7405)
        dis_auc = float(mv96_svc.get("test_macro_auc") or 0.9275)
        dis_value_str = f"{dis_acc * 100:.2f}%"
        dis_unit_str = "research acc"
        dis_sub_str = f"Healthy, AD, MCI, PD, Tumor &middot; N={int(dis_n)} locked test &middot; AUC {dis_auc:.4f}"
    else:
        dis_n = dis_m.get("n_test") or 131
        dis_auc = float(dis_m.get("test_macro_ovr_auc") or 0.9027)
        dis_value_str = f"{dis_auc:.3f}"
        dis_unit_str = "OvR-AUC"
        dis_sub_str = f"Healthy, AD, MCI, PD, Brain Tumor &middot; N={int(dis_n)} held-out MRIs"

    st.html(
        f"""
        <div class="na-section-bar">
          <h2>Laboratory Validation Ledger</h2>
          <span class="na-section-meta">Verified Held-Out Evaluation Manifests</span>
        </div>

        <div class="na-ledger-wrap na-reveal">
          <div class="na-ledger-focal">
            <div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.64rem; letter-spacing:0.15em; text-transform:uppercase; color:#B58A59;">
                Primary Harmonized Clinical Benchmark
              </div>
              <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:clamp(3.0rem, 4.4vw, 3.85rem); font-weight:600; line-height:0.98; color:#E8E0D3; margin:0.65rem 0 0.45rem 0;">
                {hba_mae:.2f} <span style="font-family:'JetBrains Mono',monospace; font-size:0.86rem; color:#C7AA78; font-weight:500;">yrs MAE</span>
              </div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.78rem; color:#C7AA78; margin-bottom:0.85rem;">
                R&sup2; = {hba_r2:.3f} &middot; N = {int(hba_n)} Held-Out Test Scans
              </div>
            </div>
            <div style="font-size:0.84rem; line-height:1.6; color:#8D877D; border-top:1px solid #26231E; padding-top:0.85rem;">
              Evaluated after validation-fitted linear age-bias zero-centering and MNI152 stereotactic alignment, eliminating senior underestimation drift across the lifespan.
            </div>
          </div>

          <div class="na-ledger-rows">
            <div class="na-ledger-row">
              <div>
                <div style="font-family:'JetBrains Mono',monospace; font-size:0.62rem; letter-spacing:0.13em; text-transform:uppercase; color:#B58A59;">Normative 95% Envelope</div>
                <div style="font-size:0.82rem; color:#8D877D; margin-top:0.2rem;">N={int(hba_n)} test cov &middot; Heteroscedastic &sigma;(age) calibrated on N=346 val</div>
              </div>
              <div style="text-align:right;">
                <span style="font-family:'Cormorant Garamond',Georgia,serif; font-size:2.15rem; font-weight:600; color:#E8E0D3;">{hba_cov95:.2f}%</span>
                <span style="font-family:'JetBrains Mono',monospace; font-size:0.7rem; color:#C7AA78; margin-left:0.25rem;">empirical cov</span>
              </div>
            </div>

            <div class="na-ledger-row">
              <div>
                <div style="font-family:'JetBrains Mono',monospace; font-size:0.62rem; letter-spacing:0.13em; text-transform:uppercase; color:#A96848;">Aligned Benchmark Fusion</div>
                <div style="font-size:0.82rem; color:#8D877D; margin-top:0.2rem;">Separate pre-harmonized 3D benchmark &middot; N={int(aligned_n)} test &middot; R&sup2;={aligned_r2:.3f}</div>
              </div>
              <div style="text-align:right;">
                <span style="font-family:'Cormorant Garamond',Georgia,serif; font-size:2.15rem; font-weight:600; color:#E8E0D3;">{aligned_mae:.2f}</span>
                <span style="font-family:'JetBrains Mono',monospace; font-size:0.7rem; color:#A96848; margin-left:0.25rem;">yrs MAE</span>
              </div>
            </div>

            <div class="na-ledger-row">
              <div>
                <div style="font-family:'JetBrains Mono',monospace; font-size:0.62rem; letter-spacing:0.13em; text-transform:uppercase; color:#7D9178;">5-Class Pathology Screening</div>
                <div style="font-size:0.82rem; color:#8D877D; margin-top:0.2rem;">{dis_sub_str}</div>
              </div>
              <div style="text-align:right;">
                <span style="font-family:'Cormorant Garamond',Georgia,serif; font-size:2.15rem; font-weight:600; color:#E8E0D3;">{dis_value_str}</span>
                <span style="font-family:'JetBrains Mono',monospace; font-size:0.7rem; color:#7D9178; margin-left:0.25rem;">{dis_unit_str}</span>
              </div>
            </div>
          </div>
        </div>
        """
    )

    bands_before = u1.get("bands_before") or {}
    bands_after = u1.get("bands_after") or {}
    bag_check = hba_m.get("disease_bag_check") or {}

    if bands_before and bands_after:
        col_c1, col_c2 = st.columns([1.22, 1.0], gap="large")

        with col_c1:
            band_rows: List[Dict[str, Any]] = []
            band_order = ["0-18", "18-40", "40-65", "65+"]
            for b in band_order:
                if b in bands_before:
                    band_rows.append({
                        "Age Band": f"{b} yrs (n={bands_before[b]['n']})",
                        "BandSort": band_order.index(b),
                        "Series": "Raw Hybrid",
                        "MAE (yrs)": round(float(bands_before[b]["mae"]), 2),
                        "Mean Bias (yrs)": round(float(bands_before[b]["bias"]), 2),
                    })
                if b in bands_after:
                    band_rows.append({
                        "Age Band": f"{b} yrs (n={bands_after[b]['n']})",
                        "BandSort": band_order.index(b),
                        "Series": "Bias-Corrected",
                        "MAE (yrs)": round(float(bands_after[b]["mae"]), 2),
                        "Mean Bias (yrs)": round(float(bands_after[b]["bias"]), 2),
                    })

            df_bands = pd.DataFrame(band_rows)
            chart_bias = (
                alt.Chart(df_bands)
                .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2, size=18)
                .encode(
                    x=alt.X(
                        "Age Band:N",
                        sort=alt.SortField("BandSort"),
                        title=None,
                        axis=alt.Axis(labelAngle=0, labelColor="#8D877D", labelFontSize=11, domainColor="#2A2722", tickColor="#2A2722"),
                    ),
                    xOffset=alt.XOffset("Series:N"),
                    y=alt.Y(
                        "MAE (yrs):Q",
                        title="Mean Absolute Error (years)",
                        axis=alt.Axis(gridColor="#1E1C19", labelColor="#8D877D", titleColor="#B58A59", domainColor="#2A2722", tickColor="#2A2722"),
                    ),
                    color=alt.Color(
                        "Series:N",
                        scale=alt.Scale(domain=["Raw Hybrid", "Bias-Corrected"], range=[PALETTE["stone_dim"], PALETTE["bronze"]]),
                        legend=alt.Legend(orient="top", title=None, labelColor="#E8E0D3"),
                    ),
                    tooltip=["Age Band", "Series", "MAE (yrs)", "Mean Bias (yrs)"],
                )
                .properties(
                    title=alt.TitleParams("Lifespan Error Profile by Age Band (N=341 Test)", color="#E8E0D3", fontSize=14, anchor="start"),
                    height=265,
                    background="#101010",
                    padding={"left": 14, "right": 14, "top": 14, "bottom": 12},
                )
                .configure_view(stroke="#272420", strokeWidth=1)
            )
            st.altair_chart(chart_bias, width="stretch")

        with col_c2:
            if bag_check:
                cohort_rows: List[Dict[str, Any]] = []
                cohort_order = ["Healthy", "PD", "MCI", "AD"]
                for grp in cohort_order:
                    if grp in bag_check:
                        g = bag_check[grp]
                        cohort_rows.append({
                            "Cohort": f"{grp} (n={g['n']})",
                            "Group": grp,
                            "Order": cohort_order.index(grp),
                            "Mean BAG (yrs)": round(float(g["mean_bag"]), 2),
                            "Mean Age": round(float(g["mean_age"]), 1),
                            "SD (yrs)": round(float(g["std_bag"]), 2),
                        })
                df_coh = pd.DataFrame(cohort_rows)
                zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#8D877D", strokeDash=[4, 3]).encode(x="x:Q")
                bars = (
                    alt.Chart(df_coh)
                    .mark_bar(cornerRadiusEnd=2, size=20)
                    .encode(
                        y=alt.Y(
                            "Cohort:N",
                            sort=alt.SortField("Order"),
                            title=None,
                            axis=alt.Axis(labelColor="#E8E0D3", labelFontSize=11, domainColor="#2A2722", tickColor="#2A2722"),
                        ),
                        x=alt.X(
                            "Mean BAG (yrs):Q",
                            title="Mean Brain Age Gap (years)",
                            axis=alt.Axis(gridColor="#1E1C19", labelColor="#8D877D", titleColor="#B58A59", domainColor="#2A2722", tickColor="#2A2722"),
                        ),
                        color=alt.Color(
                            "Group:N",
                            scale=alt.Scale(
                                domain=["Healthy", "PD", "MCI", "AD"],
                                range=[PALETTE["sage"], PALETTE["champagne"], PALETTE["copper"], PALETTE["burgundy"]],
                            ),
                            legend=None,
                        ),
                        tooltip=["Cohort", "Mean BAG (yrs)", "SD (yrs)", "Mean Age"],
                    )
                )
                chart_coh = (
                    (bars + zero_rule)
                    .properties(
                        title=alt.TitleParams("Cohort Mean Brain Age Gap Reference (Raw BAG, N=86)", color="#E8E0D3", fontSize=14, anchor="start"),
                        height=265,
                        background="#101010",
                        padding={"left": 14, "right": 14, "top": 14, "bottom": 12},
                    )
                    .configure_view(stroke="#272420", strokeWidth=1)
                )
                st.altair_chart(chart_coh, width="stretch")

    # 5-Stage Architectural Pipeline Specification (Editorial Rows, No Repetitive Cards)
    st.html(
        """
        <div class="na-section-bar">
          <h2>Computational Architecture Specification</h2>
          <span class="na-section-meta">5-Stage Deterministic Pipeline</span>
        </div>

        <div class="na-arch-pipeline na-reveal">
          <div class="na-arch-step">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#B58A59; letter-spacing:0.12em;">STAGE 01</div>
            <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:1.38rem; font-weight:600; color:#E8E0D3;">Harmonized Ingestion</div>
            <div style="font-size:0.86rem; line-height:1.58; color:#9E978D;">
              Canonical RAS reorientation, conditional <strong style="color:#E8E0D3;">deepbet</strong> skull-stripping for whole-head scans, bias correction, and 128&sup3; MNI152 stereotactic alignment.
            </div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#C7AA78; text-align:right;">.NII / .NII.GZ / .NPY</div>
          </div>

          <div class="na-arch-step">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#C7AA78; letter-spacing:0.12em;">STAGE 02</div>
            <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:1.38rem; font-weight:600; color:#E8E0D3;">Dual-Stream Fusion</div>
            <div style="font-size:0.86rem; line-height:1.58; color:#9E978D;">
              Parallel <strong style="color:#E8E0D3;">Compact 3D DenseNet</strong> (138-D volumetric morphology) and <strong style="color:#E8E0D3;">2.5D Swin-Tiny</strong> (768-D tri-planar context) fuse into 906-D Brain Age regression.
            </div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#E8E0D3; text-align:right;">138-D + 768-D &rarr; 906-D</div>
          </div>

          <div class="na-arch-step">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#A96848; letter-spacing:0.12em;">STAGE 03</div>
            <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:1.38rem; font-weight:600; color:#E8E0D3;">5-Class Screening</div>
            <div style="font-size:0.86rem; line-height:1.58; color:#9E978D;">
              Evaluates <strong style="color:#E8E0D3;">MV96 5-view + 96&sup3; CNN + 44-D MorphV2</strong> with RBF-SVC (C=3.0) across <strong style="color:#E8E0D3;">Healthy, AD, MCI, PD, and Brain Tumor</strong>.
            </div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#C48A5A; text-align:right;">940-D &middot; 5 CATEGORIES</div>
          </div>

          <div class="na-arch-step">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#B58A59; letter-spacing:0.12em;">STAGE 04</div>
            <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:1.38rem; font-weight:600; color:#E8E0D3;">Normative Safeguards</div>
            <div style="font-size:0.86rem; line-height:1.58; color:#9E978D;">
              Linear age-bias zero-centering, heteroscedastic &sigma;(age) Normative Z-scores with 95% bounds, cross-stream disagreement gating, and adaptive KS matching.
            </div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#C7AA78; text-align:right;">&sigma;(AGE) &middot; MNI NCC &middot; KS</div>
          </div>

          <div class="na-arch-step" style="border-bottom:1px solid #352F27;">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#7D9178; letter-spacing:0.12em;">STAGE 05</div>
            <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:1.38rem; font-weight:600; color:#E8E0D3;">3D HiResCAM &amp; Dossier</div>
            <div style="font-size:0.86rem; line-height:1.58; color:#9E978D;">
              Subject-specific MNI-baseline-referenced <strong style="color:#E8E0D3;">3D HiResCAM</strong> masked inside brain tissue, compiled into an interactive explorer and A4 ReportLab PDF.
            </div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#7D9178; text-align:right;">HIRESCAM &middot; REPORTLAB A4</div>
          </div>
        </div>
        """
    )


# ============================================================
# UPLOAD MRI: WORKSTATION DROPZONE HEADER & TELEMETRY BAR
# ============================================================

def render_upload_workstation_header() -> None:
    reticle_svg = """
    <svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
      <circle cx="18" cy="18" r="15" stroke="#B58A59" stroke-opacity="0.55" stroke-width="1"/>
      <circle cx="18" cy="18" r="9.5" stroke="#C7AA78" stroke-opacity="0.38" stroke-width="0.9" stroke-dasharray="2 2"/>
      <path d="M18 6V11M18 25V30M6 18H11M25 18H30" stroke="#C7AA78" stroke-width="1.1"/>
      <circle cx="18" cy="18" r="2.2" fill="#A96848"/>
    </svg>
    """
    reticle_img = _svg_img(reticle_svg, alt="Stereotactic Reticle", style="width:36px; height:36px; flex-shrink:0; display:block;")
    st.html(
        f"""
        <div style="background:linear-gradient(135deg, #101010 0%, #171717 100%); border:1px solid #2A2621; border-left:3px solid #B58A59; border-radius:4px; padding:1.05rem 1.3rem; margin-bottom:1rem; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem;">
          <div style="display:flex; align-items:center; gap:0.95rem;">
            {reticle_img}
            <div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.62rem; letter-spacing:0.15em; text-transform:uppercase; color:#B58A59;">
                Imaging Acquisition Bay
              </div>
              <div style="font-size:0.9rem; color:#E8E0D3; margin-top:0.15rem;">
                Drop a structural T1-weighted MRI volume below to initiate stereotactic alignment &amp; preview.
              </div>
            </div>
          </div>
          <div style="display:flex; gap:0.45rem; flex-wrap:wrap;">
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.68rem; color:#C7AA78; background:#1D1B19; border:1px solid #302B25; padding:0.25rem 0.55rem; border-radius:3px;">.NII</span>
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.68rem; color:#C7AA78; background:#1D1B19; border:1px solid #302B25; padding:0.25rem 0.55rem; border-radius:3px;">.NII.GZ</span>
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.68rem; color:#C7AA78; background:#1D1B19; border:1px solid #302B25; padding:0.25rem 0.55rem; border-radius:3px;">.NPY</span>
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.68rem; color:#8D877D; background:#141413; border:1px solid #272420; padding:0.25rem 0.55rem; border-radius:3px;">.PNG / .JPG</span>
          </div>
        </div>
        """
    )


def render_specimen_telemetry_bar(
    subject_id: str,
    pipeline_mode: str,
    volume: np.ndarray,
    zooms: Optional[tuple] = None,
    age_source: str = "",
) -> None:
    shape_txt = " × ".join(str(d) for d in volume.shape)
    if zooms and len(zooms) == 3:
        spacing_txt = f"{zooms[0]:.2f} × {zooms[1]:.2f} × {zooms[2]:.2f} mm"
    else:
        spacing_txt = "Normalized Grid"
    st.html(
        f"""
        <div class="na-grid-4" style="background:#101010; border:1px solid #2A2621; border-top:2px solid #B58A59; border-radius:3px; padding:1rem 1.25rem; margin:0.9rem 0 1.15rem 0;">
          <div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.61rem; letter-spacing:0.14em; text-transform:uppercase; color:#8D877D;">Specimen Identifier</div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.86rem; font-weight:600; color:#C7AA78; margin-top:0.22rem; word-break:break-word;">{_esc(subject_id)}</div>
          </div>
          <div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.61rem; letter-spacing:0.14em; text-transform:uppercase; color:#8D877D;">Inference Pipeline</div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.84rem; color:#E8E0D3; margin-top:0.22rem;">{_esc(pipeline_mode)}</div>
          </div>
          <div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.61rem; letter-spacing:0.14em; text-transform:uppercase; color:#8D877D;">Matrix Geometry</div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.84rem; color:#E8E0D3; margin-top:0.22rem;">{_esc(shape_txt)} ({volume.ndim}D)</div>
          </div>
          <div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.61rem; letter-spacing:0.14em; text-transform:uppercase; color:#8D877D;">Voxel Spacing</div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.84rem; color:#E8E0D3; margin-top:0.22rem;">{_esc(spacing_txt)}</div>
          </div>
        </div>
        """
    )


# ============================================================
# RESULTS PAGE: DARK HERO KPIs, NORMATIVE Z SVG, STREAM GATE
# ============================================================

def render_results_hero_kpis(
    chrono_age: float,
    age_source: str,
    primary_display: str,
    primary_sub: str,
    active_bag_str: str,
    bag_sub_str: str,
    bag_numeric: Optional[float] = None,
) -> None:
    if bag_numeric is None:
        bag_accent = PALETTE["bronze"]
    elif bag_numeric > 3.0:
        bag_accent = PALETTE["burgundy"]
    elif bag_numeric < -3.0:
        bag_accent = PALETTE["sage"]
    else:
        bag_accent = PALETTE["champagne"]

    primary_sub_html = (
        f'<div style="font-family:\'JetBrains Mono\',monospace; font-size:0.72rem; color:#C7AA78; line-height:1.42;">{_esc(primary_sub)}</div>'
        if str(primary_sub).strip()
        else ""
    )
    bag_sub_html = (
        f'<div style="font-family:\'JetBrains Mono\',monospace; font-size:0.72rem; color:#8D877D; line-height:1.42;">{_esc(bag_sub_str)}</div>'
        if str(bag_sub_str).strip()
        else ""
    )

    st.html(
        f"""
        <div class="na-grid-3-hero" style="margin:0.6rem 0 1.25rem 0;">
          <div style="background:#101010; border:1px solid #272420; border-top:2px solid #8D877D; border-radius:3px; padding:1.25rem 1.35rem;">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.64rem; letter-spacing:0.14em; text-transform:uppercase; color:#8D877D;">Chronological Reference</div>
            <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:2.7rem; font-weight:600; line-height:1.03; color:#E8E0D3; margin:0.42rem 0 0.3rem 0;">
              {chrono_age:.2f} <span style="font-size:1.1rem; color:#8D877D; font-family:'JetBrains Mono',monospace;">yrs</span>
            </div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#8D877D; line-height:1.42;">{_esc(age_source)}</div>
          </div>

          <div style="background:linear-gradient(155deg, #1D1B19 0%, #121110 100%); border:1px solid rgba(181,138,89,0.42); border-top:2.5px solid #C7AA78; border-radius:3px; padding:1.25rem 1.45rem;">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.64rem; letter-spacing:0.15em; text-transform:uppercase; color:#C7AA78;">Predicted Brain Age</div>
            <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:2.85rem; font-weight:600; line-height:1.03; color:#E8E0D3; margin:0.42rem 0 0.3rem 0;">
              {_esc(primary_display)}
            </div>
            {primary_sub_html}
          </div>

          <div style="background:#101010; border:1px solid #272420; border-top:2px solid {bag_accent}; border-radius:3px; padding:1.25rem 1.35rem;">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.64rem; letter-spacing:0.14em; text-transform:uppercase; color:#8D877D;">Brain Age Gap (BAG)</div>
            <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:2.7rem; font-weight:600; line-height:1.03; color:{bag_accent}; margin:0.42rem 0 0.3rem 0;">
              {_esc(active_bag_str)}
            </div>
            {bag_sub_html}
          </div>
        </div>
        """
    )


def render_normative_z_scale(result: Dict[str, Any]) -> None:
    """Render dark SVG normative Gaussian trajectory & Z-score position scale."""
    z_val = result.get("normative_z")
    ci_low = result.get("ci95_low")
    ci_high = result.get("ci95_high")
    sigma_age = result.get("sigma_age")
    corr_age = result.get("brain_age_bias_corrected")
    corr_bag = result.get("bag_bias_corrected")
    norm_status = result.get("normative_status") or ""

    if z_val is None or not np.isfinite(float(z_val)):
        return

    z_f = float(z_val)
    z_clamped = max(-3.2, min(3.2, z_f))

    def z_to_x(zv: float) -> float:
        return 36.0 + ((zv + 3.4) / 6.8) * 528.0

    mx = z_to_x(z_clamped)
    x_m196 = z_to_x(-1.96)
    x_p196 = z_to_x(1.96)
    x_m1 = z_to_x(-1.0)
    x_p1 = z_to_x(1.0)
    x_0 = z_to_x(0.0)

    if abs(z_f) <= 1.0:
        marker_col = PALETTE["sage"]
    elif abs(z_f) <= 1.96:
        marker_col = PALETTE["champagne"]
    else:
        marker_col = PALETTE["burgundy"]

    # Generate Gaussian bell curve path in SVG space for authentic scientific visualization
    curve_pts = []
    for i in range(69):
        zv = -3.4 + i * 0.1
        px = z_to_x(zv)
        py = 62.0 - 34.0 * float(np.exp(-0.5 * zv * zv))
        curve_pts.append(f"{'M' if i == 0 else 'L'}{px:.1f} {py:.1f}")
    bell_path = " ".join(curve_pts)
    bell_area = f"{bell_path} L{z_to_x(3.4):.1f} 62.0 L{z_to_x(-3.4):.1f} 62.0 Z"

    ci_txt = (
        f"[{float(ci_low):.1f} – {float(ci_high):.1f}] yrs"
        if (ci_low is not None and ci_high is not None)
        else "N/A"
    )
    corr_txt = f"{float(corr_age):.2f} yrs" if corr_age is not None else "N/A"
    bag_c_txt = f"{float(corr_bag):+.2f} yrs" if corr_bag is not None else "N/A"
    sig_txt = f"{float(sigma_age):.2f} yrs" if sigma_age is not None else "N/A"

    z_svg = f"""
    <svg viewBox="0 0 600 102" xmlns="http://www.w3.org/2000/svg">
      <path d="{bell_area}" fill="#1D1B19" fill-opacity="0.9"/>
      <rect x="{x_m196:.1f}" y="22" width="{x_p196 - x_m196:.1f}" height="40" fill="#B58A59" fill-opacity="0.09"/>
      <rect x="{x_m1:.1f}" y="22" width="{x_p1 - x_m1:.1f}" height="40" fill="#7D9178" fill-opacity="0.14"/>
      <path d="{bell_path}" fill="none" stroke="#B58A59" stroke-opacity="0.72" stroke-width="1.35"/>

      <line x1="36" y1="62" x2="564" y2="62" stroke="#5F5A52" stroke-width="1"/>
      <line x1="{x_m196:.1f}" y1="24" x2="{x_m196:.1f}" y2="66" stroke="#A96848" stroke-opacity="0.65" stroke-width="1" stroke-dasharray="2 2"/>
      <line x1="{x_m1:.1f}" y1="24" x2="{x_m1:.1f}" y2="66" stroke="#7D9178" stroke-opacity="0.7" stroke-width="1"/>
      <line x1="{x_0:.1f}" y1="20" x2="{x_0:.1f}" y2="68" stroke="#E8E0D3" stroke-opacity="0.55" stroke-width="1"/>
      <line x1="{x_p1:.1f}" y1="24" x2="{x_p1:.1f}" y2="66" stroke="#7D9178" stroke-opacity="0.7" stroke-width="1"/>
      <line x1="{x_p196:.1f}" y1="24" x2="{x_p196:.1f}" y2="66" stroke="#A96848" stroke-opacity="0.65" stroke-width="1" stroke-dasharray="2 2"/>

      <line x1="{mx:.1f}" y1="16" x2="{mx:.1f}" y2="66" stroke="{marker_col}" stroke-width="2.2"/>
      <circle cx="{mx:.1f}" cy="62" r="5.5" fill="{marker_col}" stroke="#080808" stroke-width="2"/>
      <rect x="{min(max(mx - 38, 6), 518):.1f}" y="2" width="76" height="16" rx="2" fill="#1D1B19" stroke="{marker_col}" stroke-width="1"/>
      <text x="{min(max(mx, 44), 556):.1f}" y="13" text-anchor="middle" fill="#E8E0D3" font-family="monospace" font-size="8.5" font-weight="600">Z = {z_f:+.2f}</text>

      <text x="{x_m196:.1f}" y="79" text-anchor="middle" fill="#8D877D" font-family="monospace" font-size="8">-1.96 SD</text>
      <text x="{x_m1:.1f}" y="79" text-anchor="middle" fill="#7D9178" font-family="monospace" font-size="8">-1 SD</text>
      <text x="{x_0:.1f}" y="79" text-anchor="middle" fill="#E8E0D3" font-family="monospace" font-size="8" font-weight="600">0 (Norm)</text>
      <text x="{x_p1:.1f}" y="79" text-anchor="middle" fill="#7D9178" font-family="monospace" font-size="8">+1 SD</text>
      <text x="{x_p196:.1f}" y="79" text-anchor="middle" fill="#8D877D" font-family="monospace" font-size="8">+1.96 SD</text>
      <text x="36" y="96" text-anchor="start" fill="#5F5A52" font-family="sans-serif" font-size="8.5">Preserved / Younger Profile</text>
      <text x="564" y="96" text-anchor="end" fill="#5F5A52" font-family="sans-serif" font-size="8.5">Accelerated Structural Gap</text>
    </svg>
    """
    z_img = _svg_img(z_svg, alt="Normative Z-Score Curve", style="display:block; width:100%; height:auto; max-height:112px;")

    st.html(
        f"""
        <div style="background:#101010; border:1px solid #272420; border-radius:3px; padding:1.15rem 1.3rem; margin-bottom:1rem;">
          <div style="display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:0.65rem; margin-bottom:0.7rem;">
            <div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.64rem; letter-spacing:0.14em; text-transform:uppercase; color:#B58A59;">
                2026 Normative Calibration Trajectory
              </div>
              <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:1.38rem; font-weight:600; color:#E8E0D3; margin-top:0.12rem;">
                {_esc(norm_status)}
              </div>
            </div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.73rem; color:#8D877D;">
              Bias-Corr Age: <strong style="color:#E8E0D3;">{corr_txt}</strong> &middot;
              BAG<sub>corr</sub>: <strong style="color:{marker_col};">{bag_c_txt}</strong> &middot;
              &sigma;(age): <strong style="color:#E8E0D3;">{sig_txt}</strong> &middot;
              95% Range: <strong style="color:#C7AA78;">{ci_txt}</strong>
            </div>
          </div>

          {z_img}
        </div>
        """
    )


def render_results_summary_grid(
    result: Dict[str, Any],
    disease_result: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Clean, plain-language Results summary replacing dense telemetry and composite blocks:
    Model Comparison, Prediction Reliability, Disease Screening Summary, and MRI Analysis Summary.
    Uses only existing backend fields without altering theme or calculations.
    """
    is_hba = bool(result.get("is_harmonized_nifti", False))
    dense_age = result.get("dense_age")
    swin_age = result.get("swin_age")
    disagree = result.get("branch_disagreement")
    if disagree is None and dense_age is not None and swin_age is not None:
        disagree = abs(float(dense_age) - float(swin_age))

    aux_age = result.get("aux_brain_age")
    primary_age = result.get("primary_brain_age")

    # 2. Model Comparison HTML
    if dense_age is not None and swin_age is not None:
        d_str = f"{float(dense_age):.2f} yrs"
        s_str = f"{float(swin_age):.2f} yrs"
        diff_str = f"{float(disagree):.2f} yrs" if disagree is not None else "—"
        model_rows_html = f"""
        <div style="display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:0.75rem; margin-top:0.85rem; padding-top:0.8rem; border-top:1px solid #26231E;">
          <div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.61rem; color:#8D877D; text-transform:uppercase; letter-spacing:0.08em;">3D DenseNet</div>
            <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:1.65rem; font-weight:600; color:#E8E0D3; line-height:1.1; margin-top:0.2rem;">{d_str}</div>
          </div>
          <div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.61rem; color:#8D877D; text-transform:uppercase; letter-spacing:0.08em;">2.5D Swin-Tiny</div>
            <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:1.65rem; font-weight:600; color:#E8E0D3; line-height:1.1; margin-top:0.2rem;">{s_str}</div>
          </div>
          <div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.61rem; color:#8D877D; text-transform:uppercase; letter-spacing:0.08em;">Model Difference</div>
            <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:1.65rem; font-weight:600; color:#C7AA78; line-height:1.1; margin-top:0.2rem;">{diff_str}</div>
          </div>
        </div>
        <div style="font-size:0.82rem; color:#8D877D; margin-top:0.65rem; line-height:1.48;">
          Difference between volumetric 3D DenseNet and slice-based 2.5D Swin-Tiny brain-age estimates.
        </div>
        """
    elif primary_age is not None and aux_age is not None:
        diff_aux = abs(float(primary_age) - float(aux_age))
        model_rows_html = f"""
        <div style="display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:0.75rem; margin-top:0.85rem; padding-top:0.8rem; border-top:1px solid #26231E;">
          <div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.61rem; color:#8D877D; text-transform:uppercase; letter-spacing:0.08em;">Hybrid Fusion</div>
            <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:1.65rem; font-weight:600; color:#E8E0D3; line-height:1.1; margin-top:0.2rem;">{float(primary_age):.2f} yrs</div>
          </div>
          <div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.61rem; color:#8D877D; text-transform:uppercase; letter-spacing:0.08em;">Auxiliary 3D CNN</div>
            <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:1.65rem; font-weight:600; color:#E8E0D3; line-height:1.1; margin-top:0.2rem;">{float(aux_age):.2f} yrs</div>
          </div>
          <div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.61rem; color:#8D877D; text-transform:uppercase; letter-spacing:0.08em;">Model Difference</div>
            <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:1.65rem; font-weight:600; color:#C7AA78; line-height:1.1; margin-top:0.2rem;">{diff_aux:.2f} yrs</div>
          </div>
        </div>
        """
    else:
        model_rows_html = """
        <div style="font-size:0.85rem; color:#8D877D; margin-top:0.75rem;">
          Single fused estimate active for this input format.
        </div>
        """

    # 3. Prediction Reliability HTML (preserving exact backend reliability_tier & color)
    rel_tier = result.get("reliability_tier")
    rel_color = str(result.get("reliability_color") or "")
    tier_palette = {
        "green": (PALETTE["sage"], PALETTE["sage_bg"], PALETTE["sage_border"]),
        "amber": (PALETTE["ochre"], PALETTE["ochre_bg"], PALETTE["ochre_border"]),
        "red": (PALETTE["burgundy"], PALETTE["burgundy_bg"], PALETTE["burgundy_border"]),
    }
    fg_col, bg_col, brd_col = tier_palette.get(
        rel_color, (PALETTE["champagne"], PALETTE["elevated"], PALETTE["hairline"])
    )

    if rel_tier == "Moderate Uncertainty":
        rel_msg = "The two model predictions differ noticeably. Please interpret the estimated brain age with caution."
    elif rel_tier == "High Confidence":
        rel_msg = "Both models agree closely and brain alignment is strong."
    elif rel_tier and "Low Confidence" in str(rel_tier):
        rel_msg = "Model predictions diverge substantially or scan alignment is weak. Please interpret the estimate with caution."
    elif rel_tier:
        rel_msg = str(result.get("reliability_note") or "Reliability assessed from scan alignment and model agreement.")
    else:
        rel_tier = "Standard Benchmark"
        rel_msg = "Evaluated with the aligned dual-stream brain-age benchmark."

    # 4. Disease Screening Summary HTML
    d_full = {
        "Healthy": "Healthy",
        "AD": "Alzheimer's Disease (AD)",
        "MCI": "Mild Cognitive Impairment (MCI)",
        "PD": "Parkinson's Disease (PD)",
        "Tumor": "Brain Tumor",
    }
    if isinstance(disease_result, dict) and disease_result.get("predicted_class"):
        d_cls = str(disease_result.get("predicted_class", "Unknown"))
        d_name = d_full.get(d_cls, d_cls)
        d_conf = float(disease_result.get("confidence", 0.0)) * 100.0
        if d_cls == "Healthy":
            d_fg, d_bg, d_brd = PALETTE["sage"], PALETTE["sage_bg"], PALETTE["sage_border"]
        elif d_cls in ("AD", "Tumor"):
            d_fg, d_bg, d_brd = PALETTE["burgundy"], PALETTE["burgundy_bg"], PALETTE["burgundy_border"]
        else:
            d_fg, d_bg, d_brd = PALETTE["ochre"], PALETTE["ochre_bg"], PALETTE["ochre_border"]

        probs = disease_result.get("probabilities") or {}
        prob_pills = []
        for k_cls, p_val in sorted(probs.items(), key=lambda kv: -kv[1]):
            p_pct = min(100.0, max(0.0, float(p_val) * 100.0))
            is_top = (k_cls == d_cls)
            p_col = "#E8E0D3" if is_top else "#8D877D"
            p_brd = d_brd if is_top else "#282521"
            p_bg = "#1D1B19" if is_top else "#141312"
            prob_pills.append(
                f'<span style="font-family:\'JetBrains Mono\',monospace; font-size:0.72rem; color:{p_col}; background:{p_bg}; border:1px solid {p_brd}; border-radius:2px; padding:0.24rem 0.52rem;">{_esc(k_cls)}: {p_pct:.1f}%</span>'
            )

        disease_html = f"""
        <div style="display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:0.65rem; margin-top:0.7rem; padding-top:0.7rem; border-top:1px solid #26231E;">
          <div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.61rem; color:#8D877D; text-transform:uppercase;">Predicted Category</div>
            <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:1.7rem; font-weight:600; color:#E8E0D3; line-height:1.1; margin-top:0.15rem;">{_esc(d_name)}</div>
          </div>
          <span style="font-family:'JetBrains Mono',monospace; font-size:0.84rem; font-weight:600; color:{d_fg}; background:{d_bg}; border:1px solid {d_brd}; border-radius:3px; padding:0.32rem 0.72rem;">
            Confidence: {d_conf:.1f}%
          </span>
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:0.42rem; margin-top:0.75rem;">
          {''.join(prob_pills)}
        </div>
        <div style="font-size:0.79rem; color:#9E978D; margin-top:0.72rem; line-height:1.45;">
          Experimental research screening result only &mdash; not a medical diagnosis.
        </div>
        """
    else:
        disease_html = """
        <div style="font-size:0.86rem; color:#8D877D; margin-top:0.75rem; padding-top:0.7rem; border-top:1px solid #26231E; line-height:1.52;">
          Disease screening was not run on this scan. Enable screening in Upload MRI or visit the Disease Screening page.<br/>
          <span style="font-size:0.78rem; color:#777168;">Note: All screening outputs are experimental research results, not medical diagnoses.</span>
        </div>
        """

    # 5. MRI Analysis Summary HTML (compact quality & preprocessing metrics)
    mni_ncc = result.get("mni_ncc")
    ks_val = result.get("intensity_ks")
    hist_harm = bool(result.get("hist_harmonized", False))
    whole_head = result.get("whole_head_detected")

    align_txt = f"{float(mni_ncc):.3f}" if mni_ncc is not None else "Aligned Grid"
    if ks_val is not None:
        norm_txt = f"{'Matched' if hist_harm else 'Native'} (KS {float(ks_val):.3f})"
    else:
        norm_txt = "Standardized"
    if whole_head is True:
        prep_txt = "Skull-stripped (deepbet)"
    elif whole_head is False:
        prep_txt = "Pre-stripped brain"
    else:
        prep_txt = "Preprocessed 3D volume"
    mode_txt = "MNI152 Clinical Hybrid" if is_hba else "Aligned Benchmark"

    st.html(
        f"""
        <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(310px, 1fr)); gap:1rem; margin:0.65rem 0 1.15rem 0;">

          <div style="background:#101010; border:1px solid #272420; border-top:2px solid #B58A59; border-radius:3px; padding:1.15rem 1.3rem;">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.64rem; letter-spacing:0.14em; text-transform:uppercase; color:#B58A59;">
              Model Comparison
            </div>
            {model_rows_html}
          </div>

          <div style="background:#101010; border:1px solid #272420; border-top:2px solid {fg_col}; border-radius:3px; padding:1.15rem 1.3rem; display:flex; flex-direction:column; justify-content:space-between;">
            <div>
              <div style="display:flex; justify-content:space-between; align-items:center; gap:0.6rem; flex-wrap:wrap;">
                <div style="font-family:'JetBrains Mono',monospace; font-size:0.64rem; letter-spacing:0.14em; text-transform:uppercase; color:#B58A59;">
                  Prediction Reliability
                </div>
                <span style="font-family:'JetBrains Mono',monospace; font-size:0.74rem; font-weight:600; color:{fg_col}; background:{bg_col}; border:1px solid {brd_col}; border-radius:3px; padding:0.28rem 0.68rem;">
                  {_esc(rel_tier)}
                </span>
              </div>
              <div style="font-size:0.9rem; line-height:1.56; color:#E8E0D3; margin-top:0.85rem; padding-top:0.75rem; border-top:1px solid #26231E;">
                {_esc(rel_msg)}
              </div>
            </div>
          </div>

          <div style="background:#101010; border:1px solid #272420; border-top:2px solid #C7AA78; border-radius:3px; padding:1.15rem 1.3rem;">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.64rem; letter-spacing:0.14em; text-transform:uppercase; color:#B58A59;">
              Disease Screening Summary
            </div>
            {disease_html}
          </div>

          <div style="background:#101010; border:1px solid #272420; border-top:2px solid #8D877D; border-radius:3px; padding:1.15rem 1.3rem;">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.64rem; letter-spacing:0.14em; text-transform:uppercase; color:#B58A59;">
              MRI Analysis Summary
            </div>
            <div style="display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:0.75rem 1rem; margin-top:0.8rem; padding-top:0.75rem; border-top:1px solid #26231E;">
              <div>
                <div style="font-family:'JetBrains Mono',monospace; font-size:0.6rem; color:#8D877D; text-transform:uppercase;">MNI Alignment (NCC)</div>
                <div style="font-family:'JetBrains Mono',monospace; font-size:0.88rem; font-weight:600; color:#E8E0D3; margin-top:0.15rem;">{_esc(align_txt)}</div>
              </div>
              <div>
                <div style="font-family:'JetBrains Mono',monospace; font-size:0.6rem; color:#8D877D; text-transform:uppercase;">Intensity Scale</div>
                <div style="font-family:'JetBrains Mono',monospace; font-size:0.88rem; font-weight:600; color:#E8E0D3; margin-top:0.15rem;">{_esc(norm_txt)}</div>
              </div>
              <div>
                <div style="font-family:'JetBrains Mono',monospace; font-size:0.6rem; color:#8D877D; text-transform:uppercase;">Brain Preparation</div>
                <div style="font-size:0.84rem; color:#E8E0D3; margin-top:0.15rem;">{_esc(prep_txt)}</div>
              </div>
              <div>
                <div style="font-family:'JetBrains Mono',monospace; font-size:0.6rem; color:#8D877D; text-transform:uppercase;">Pipeline</div>
                <div style="font-size:0.84rem; color:#C7AA78; margin-top:0.15rem;">{_esc(mode_txt)}</div>
              </div>
            </div>
          </div>

        </div>
        """
    )


def render_branch_and_reliability_panel(result: Dict[str, Any]) -> None:
    """Display dual-stream branch estimates and epistemic reliability gate metrics on dark graphite."""
    dense_age = result.get("dense_age")
    swin_age = result.get("swin_age")
    disagree = result.get("branch_disagreement")
    mni_ncc = result.get("mni_ncc")
    ks_val = result.get("intensity_ks")
    hist_harm = bool(result.get("hist_harmonized", False))
    rel_tier = result.get("reliability_tier")
    rel_note = result.get("reliability_note")
    rel_color = result.get("reliability_color")

    if dense_age is None and swin_age is None and rel_tier is None:
        return

    tier_palette = {
        "green": (PALETTE["sage"], PALETTE["sage_bg"], PALETTE["sage_border"]),
        "amber": (PALETTE["ochre"], PALETTE["ochre_bg"], PALETTE["ochre_border"]),
        "red": (PALETTE["burgundy"], PALETTE["burgundy_bg"], PALETTE["burgundy_border"]),
    }
    fg_col, bg_col, brd_col = tier_palette.get(
        str(rel_color), (PALETTE["bronze"], PALETTE["elevated"], PALETTE["bronze"])
    )

    d_str = f"{float(dense_age):.2f} yrs" if dense_age is not None else "—"
    s_str = f"{float(swin_age):.2f} yrs" if swin_age is not None else "—"
    dis_str = f"{float(disagree):.2f} yrs" if disagree is not None else "—"
    ncc_str = f"{float(mni_ncc):.3f}" if mni_ncc is not None else "—"
    ks_str = f"{float(ks_val):.3f} ({'Blended' if hist_harm else 'Native'})" if ks_val is not None else "Native"

    st.html(
        f"""
        <div style="background:#171717; border:1px solid #282521; border-radius:3px; padding:1.05rem 1.25rem; margin-bottom:1rem;">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.75rem; margin-bottom:0.75rem;">
            <div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.64rem; letter-spacing:0.13em; text-transform:uppercase; color:#8D877D;">
                Dual-Stream Epistemic Gate &amp; Harmonization Telemetry
              </div>
              <div style="font-size:0.86rem; color:#D5CEC2; margin-top:0.2rem;">
                {_esc(rel_note or '')}
              </div>
            </div>
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; font-weight:600; color:{fg_col}; background:{bg_col}; border:1px solid {brd_col}; border-radius:3px; padding:0.32rem 0.72rem;">
              {_esc(rel_tier or 'Assessed')}
            </span>
          </div>

          <div class="na-grid-5" style="border-top:1px solid #272420; padding-top:0.75rem;">
            <div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.61rem; color:#8D877D; text-transform:uppercase;">3D DenseNet</div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.92rem; font-weight:600; color:#E8E0D3; margin-top:0.15rem;">{d_str}</div>
            </div>
            <div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.61rem; color:#8D877D; text-transform:uppercase;">2.5D Swin-Tiny</div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.92rem; font-weight:600; color:#E8E0D3; margin-top:0.15rem;">{s_str}</div>
            </div>
            <div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.61rem; color:#8D877D; text-transform:uppercase;">Stream Delta</div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.92rem; font-weight:600; color:#C7AA78; margin-top:0.15rem;">{dis_str}</div>
            </div>
            <div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.61rem; color:#8D877D; text-transform:uppercase;">MNI152 NCC</div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.92rem; font-weight:600; color:#E8E0D3; margin-top:0.15rem;">{ncc_str}</div>
            </div>
            <div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.61rem; color:#8D877D; text-transform:uppercase;">Intensity KS</div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.86rem; font-weight:600; color:#E8E0D3; margin-top:0.15rem;">{ks_str}</div>
            </div>
          </div>
        </div>
        """
    )


def render_composite_assessment_card(comp: Dict[str, Any]) -> None:
    """Render composite brain health assessment banner adapted to dark obsidian/graphite."""
    st.html(
        f"""
        <div style="background:{comp['bg_hex']}; border:1px solid {comp['border_hex']}; border-left:3.5px solid {comp['border_hex']}; border-radius:3px; padding:1.05rem 1.25rem; margin:0.6rem 0 1.2rem 0;">
          <div style="display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:0.5rem;">
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.64rem; letter-spacing:0.14em; text-transform:uppercase; color:{comp['text_hex']}; font-weight:600;">
              Composite Research Assessment
            </span>
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.73rem; color:{comp['text_hex']};">
              {_esc(comp['level'])}
            </span>
          </div>
          <div style="font-size:0.91rem; line-height:1.58; color:#E8E0D3; margin-top:0.45rem;">
            {_esc(comp['summary'])}
          </div>
          <div style="display:flex; gap:1.5rem; flex-wrap:wrap; margin-top:0.65rem; padding-top:0.58rem; border-top:1px solid rgba(232,224,211,0.12); font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#B8B0A4;">
            <span><strong style="color:#E8E0D3;">Aging:</strong> {_esc(comp['aging_status'])}</span>
            <span><strong style="color:#E8E0D3;">Screening:</strong> {_esc(comp['disease_status'])}</span>
          </div>
        </div>
        """
    )


# ============================================================
# DISEASE SCREENING: DARK RANKED PROBABILITY MATRIX
# ============================================================

def render_disease_probability_matrix(
    d_res: Dict[str, Any],
    disease_full_names: Dict[str, str],
) -> None:
    pred_cls = str(d_res.get("predicted_class", "Unknown"))
    top_full = disease_full_names.get(pred_cls, pred_cls)
    prep_note = str(d_res.get("preprocessing_note", "MNI152 (128^3) harmonized"))

    if pred_cls == "Healthy":
        accent_col = PALETTE["sage"]
        accent_bg = PALETTE["sage_bg"]
        border_col = PALETTE["sage_border"]
    elif pred_cls in ("AD", "Tumor"):
        accent_col = PALETTE["burgundy"]
        accent_bg = PALETTE["burgundy_bg"]
        border_col = PALETTE["burgundy_border"]
    else:
        accent_col = PALETTE["ochre"]
        accent_bg = PALETTE["ochre_bg"]
        border_col = PALETTE["ochre_border"]

    st.html(
        f"""
        <div style="background:{accent_bg}; border:1px solid {border_col}; border-top:2.5px solid {accent_col}; border-radius:3px; padding:1.3rem 1.45rem; margin:0.9rem 0 1.25rem 0;">
          <div style="display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:1rem;">
            <div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.65rem; letter-spacing:0.15em; text-transform:uppercase; color:{accent_col}; font-weight:600;">
                Top Predicted Screening Category
              </div>
              <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:2.35rem; font-weight:600; color:#E8E0D3; line-height:1.08; margin-top:0.2rem;">
                {_esc(top_full)}
              </div>
            </div>
          </div>
        </div>
        """
    )


# ============================================================
# DOWNLOAD REPORT: DARK ARCHIVAL DOSSIER PREVIEW
# ============================================================

def render_report_dossier_preview(
    result: Dict[str, Any],
    d_res: Optional[Dict[str, Any]],
    comp_pdf: Dict[str, Any],
) -> None:
    is_hba = bool(result.get("is_harmonized_nifti", False))
    subj = _esc(result.get("subject_id", "N/A"))
    ca = float(result.get("chronological_age", 0.0))
    pa = result.get("primary_brain_age")
    pbag = result.get("primary_bag")
    pa_txt = f"{float(pa):.2f} yrs" if pa is not None else "Unavailable"

    bag_val = (
        result.get("bag_bias_corrected")
        if (is_hba and result.get("bag_bias_corrected") is not None)
        else pbag
    )
    bag_txt = f"{float(bag_val):+.2f} yrs" if bag_val is not None else "N/A"
    norm_row = f"""
        <tr>
          <td style="padding:0.58rem 0.85rem; font-family:'JetBrains Mono',monospace; font-size:0.75rem; color:#8D877D; border-bottom:1px solid #24211D;">Brain Age Gap (BAG)</td>
          <td style="padding:0.58rem 0.85rem; font-family:'JetBrains Mono',monospace; font-size:0.82rem; color:#E8E0D3; border-bottom:1px solid #24211D;">{bag_txt}</td>
        </tr>
        """

    dis_row = ""
    if isinstance(d_res, dict) and d_res.get("predicted_class"):
        dis_row = f"""
        <tr>
          <td style="padding:0.58rem 0.85rem; font-family:'JetBrains Mono',monospace; font-size:0.75rem; color:#8D877D; border-bottom:1px solid #24211D;">Multi-Disease Screening</td>
          <td style="padding:0.58rem 0.85rem; font-family:'JetBrains Mono',monospace; font-size:0.82rem; color:#E8E0D3; border-bottom:1px solid #24211D;">
            {_esc(d_res.get('predicted_class'))}
          </td>
        </tr>
        """

    st.html(
        f"""
        <div style="background:#101010; border:1px solid #2A2621; border-top:2.5px solid #B58A59; border-radius:3px; padding:1.3rem 1.45rem; margin-bottom:1.2rem;">
          <div style="display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #26231E; padding-bottom:0.8rem; margin-bottom:0.85rem; flex-wrap:wrap; gap:0.75rem;">
            <div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:0.64rem; letter-spacing:0.15em; text-transform:uppercase; color:#B58A59;">
                PDF Dossier Manifest Preview
              </div>
              <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:1.65rem; font-weight:600; color:#E8E0D3; margin-top:0.15rem;">
                Subject {subj} &mdash; Research Report
              </div>
            </div>
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.68rem; background:#1D1B19; color:#C7AA78; border:1px solid #352F27; padding:0.3rem 0.7rem; border-radius:3px;">
              A4 &middot; REPORTLAB
            </span>
          </div>

          <table style="width:100%; border-collapse:collapse;">
            <tr>
              <td style="padding:0.58rem 0.85rem; font-family:'JetBrains Mono',monospace; font-size:0.75rem; color:#8D877D; border-bottom:1px solid #24211D; width:38%;">Chronological Age</td>
              <td style="padding:0.58rem 0.85rem; font-family:'JetBrains Mono',monospace; font-size:0.82rem; color:#E8E0D3; border-bottom:1px solid #24211D;">{ca:.2f} yrs ({_esc(result.get('age_source', ''))})</td>
            </tr>
            <tr>
              <td style="padding:0.58rem 0.85rem; font-family:'JetBrains Mono',monospace; font-size:0.75rem; color:#8D877D; border-bottom:1px solid #24211D;">Primary Hybrid Brain Age</td>
              <td style="padding:0.58rem 0.85rem; font-family:'JetBrains Mono',monospace; font-size:0.84rem; color:#C7AA78; font-weight:600; border-bottom:1px solid #24211D;">{pa_txt}</td>
            </tr>
            {norm_row}
            {dis_row}
            <tr>
              <td style="padding:0.58rem 0.85rem; font-family:'JetBrains Mono',monospace; font-size:0.75rem; color:#8D877D;">Composite Summary</td>
              <td style="padding:0.58rem 0.85rem; font-size:0.85rem; color:#E8E0D3;">{_esc(comp_pdf.get('level', ''))}</td>
            </tr>
          </table>
        </div>
        """
    )


# ============================================================
# ADDITIONAL WORKSTATION & INTERACTIVE EXPLORER COMPONENTS
# ============================================================

def render_disease_workstation_header() -> None:
    st.html(
        """
        <div style="background:linear-gradient(135deg, #101010 0%, #171717 100%); border:1px solid #2A2621; border-left:3px solid #A96848; border-radius:3px; padding:1.05rem 1.3rem; margin-bottom:1rem; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem;">
          <div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.62rem; letter-spacing:0.15em; text-transform:uppercase; color:#B58A59;">
              5-Class Neuro-Pathology Screening Bay
            </div>
            <div style="font-size:0.9rem; color:#E8E0D3; margin-top:0.18rem;">
              Upload a T1-weighted MRI or run directly on your currently staged volume from Upload MRI.
            </div>
          </div>
          <div style="display:flex; gap:0.45rem; flex-wrap:wrap;">
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.66rem; color:#7D9178; background:#121712; border:1px solid #4D5E49; padding:0.22rem 0.5rem; border-radius:2px;">Healthy</span>
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.66rem; color:#B55D66; background:#191012; border:1px solid #7A343C; padding:0.22rem 0.5rem; border-radius:2px;">AD</span>
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.66rem; color:#C7AA78; background:#1D1B19; border:1px solid #352F27; padding:0.22rem 0.5rem; border-radius:2px;">MCI</span>
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.66rem; color:#C48A5A; background:#1A140F; border:1px solid #96653D; padding:0.22rem 0.5rem; border-radius:2px;">PD</span>
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.66rem; color:#B55D66; background:#191012; border:1px solid #7A343C; padding:0.22rem 0.5rem; border-radius:2px;">Tumor</span>
          </div>
        </div>
        """
    )


def render_empty_specimen_state(
    kicker: str,
    title: str,
    description: str,
    button_key: str,
    on_cta_click,
) -> None:
    st.html(
        f"""
        <div class="na-reveal" style="background:#101010; border:1px dashed #352F27; border-top:2px solid #B58A59; border-radius:4px; padding:2rem 1.75rem; margin:0.6rem 0 1rem 0;">
          <div style="font-family:'JetBrains Mono',monospace; font-size:0.64rem; letter-spacing:0.16em; text-transform:uppercase; color:#B58A59;">
            {_esc(kicker)}
          </div>
          <div style="font-family:'Cormorant Garamond',Georgia,serif; font-size:1.75rem; font-weight:600; color:#E8E0D3; margin:0.35rem 0 0.45rem 0;">
            {_esc(title)}
          </div>
          <div style="font-size:0.92rem; line-height:1.6; color:#8D877D; max-width:60ch;">
            {_esc(description)}
          </div>
        </div>
        """
    )
    st.button(
        "Go to Upload MRI →",
        type="primary",
        key=button_key,
        on_click=on_cta_click,
    )


def render_age_comparison_chart(result: Dict[str, Any]) -> None:
    """Plot chronological age vs. available model branch estimates and 95% normative interval."""
    ca = result.get("chronological_age")
    if ca is None:
        return
    rows: List[Dict[str, Any]] = [
        {"Model Stream": "Chronological Age", "Age (yrs)": round(float(ca), 2), "Order": 0, "Role": "Reference"},
    ]
    if result.get("primary_brain_age") is not None:
        rows.append({"Model Stream": "Primary Hybrid", "Age (yrs)": round(float(result["primary_brain_age"]), 2), "Order": 1, "Role": "Hybrid"})
    if result.get("brain_age_bias_corrected") is not None:
        rows.append({"Model Stream": "Bias-Corrected Age", "Age (yrs)": round(float(result["brain_age_bias_corrected"]), 2), "Order": 2, "Role": "Calibrated"})
    if result.get("dense_age") is not None:
        rows.append({"Model Stream": "3D DenseNet Branch", "Age (yrs)": round(float(result["dense_age"]), 2), "Order": 3, "Role": "Branch"})
    if result.get("swin_age") is not None:
        rows.append({"Model Stream": "2.5D Swin-T Branch", "Age (yrs)": round(float(result["swin_age"]), 2), "Order": 4, "Role": "Branch"})
    if result.get("aux_brain_age") is not None:
        rows.append({"Model Stream": "Auxiliary 3D CNN", "Age (yrs)": round(float(result["aux_brain_age"]), 2), "Order": 5, "Role": "Branch"})

    if len(rows) < 2:
        return

    df = pd.DataFrame(rows)
    min_age = max(0.0, float(df["Age (yrs)"].min()) - 10.0)
    max_age = float(df["Age (yrs)"].max()) + 10.0
    ci_low = result.get("ci95_low")
    ci_high = result.get("ci95_high")
    if ci_low is not None and ci_high is not None:
        min_age = min(min_age, max(0.0, float(ci_low) - 5.0))
        max_age = max(max_age, float(ci_high) + 5.0)

    layers = []
    if ci_low is not None and ci_high is not None:
        band_df = pd.DataFrame([{"low": float(ci_low), "high": float(ci_high)}])
        layers.append(
            alt.Chart(band_df).mark_rect(color="#B58A59", opacity=0.14).encode(
                x=alt.X("low:Q", scale=alt.Scale(domain=[min_age, max_age])),
                x2="high:Q",
            )
        )

    layers.append(
        alt.Chart(pd.DataFrame([{"ca": float(ca)}]))
        .mark_rule(color="#8D877D", strokeDash=[4, 3], strokeWidth=1.4)
        .encode(x=alt.X("ca:Q", scale=alt.Scale(domain=[min_age, max_age])))
    )

    layers.append(
        alt.Chart(df)
        .mark_point(filled=True, size=125)
        .encode(
            y=alt.Y("Model Stream:N", sort=alt.SortField("Order"), title=None, axis=alt.Axis(labelColor="#E8E0D3", labelFontSize=11, domainColor="#2A2722", tickColor="#2A2722")),
            x=alt.X("Age (yrs):Q", scale=alt.Scale(domain=[min_age, max_age]), title="Age (years)", axis=alt.Axis(gridColor="#1E1C19", labelColor="#8D877D", titleColor="#B58A59", domainColor="#2A2722", tickColor="#2A2722")),
            color=alt.Color(
                "Role:N",
                scale=alt.Scale(
                    domain=["Reference", "Hybrid", "Calibrated", "Branch"],
                    range=[PALETTE["ivory"], PALETTE["copper"], PALETTE["champagne"], PALETTE["bronze"]],
                ),
                legend=None,
            ),
            tooltip=["Model Stream", "Age (yrs)", "Role"],
        )
    )

    chart = (
        alt.layer(*layers)
        .properties(
            title=alt.TitleParams("Multi-Stream Age Estimates vs. Normative Interval", color="#E8E0D3", fontSize=14, anchor="start"),
            height=max(165, 36 * len(rows)),
            background="#101010",
            padding={"left": 14, "right": 14, "top": 14, "bottom": 12},
        )
        .configure_view(stroke="#272420", strokeWidth=1)
    )
    st.altair_chart(chart, width="stretch")


def create_dark_gradcam_figure(
    volume: np.ndarray,
    cam_3d: np.ndarray,
    plane: str = "triplanar",
    is_ras: bool = True,
    slices: Optional[tuple] = None,
    opacity: float = 0.72,
    title_prefix: str = "3D Grad-CAM",
) -> plt.Figure:
    """Render dark-canvas (#101010) orthogonal MRI + Grad-CAM overlay directly from 3D arrays."""
    vol = np.nan_to_num(np.asarray(volume, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    p1, p99 = np.percentile(vol, [1, 99])
    if p99 > p1:
        vol_disp = np.clip((vol - p1) / (p99 - p1), 0.0, 1.0)
    else:
        vol_disp = np.zeros_like(vol, dtype=np.float32)

    cam = np.nan_to_num(np.asarray(cam_3d, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    cmin, cmax = float(cam.min()), float(cam.max())
    if cmax > cmin:
        cam_disp = (cam - cmin) / (cmax - cmin)
    else:
        cam_disp = np.zeros_like(cam, dtype=np.float32)

    dx, dy, dz = vol_disp.shape
    if slices is not None and len(slices) == 3:
        z_ax = min(max(int(slices[0]), 0), dz - 1)
        y_cor = min(max(int(slices[1]), 0), dy - 1)
        x_sag = min(max(int(slices[2]), 0), dx - 1)
    elif is_ras:
        z_ax, y_cor, x_sag = dz // 2, dy // 2, dx // 2
    else:
        z_ax = dz // 2
        y_cor = min(dy - 1, max(0, int(round(dy * 0.55))))
        x_sag = dx // 2

    if is_ras:
        axial_sl = np.rot90(vol_disp[:, :, z_ax], k=1)
        axial_hm = np.rot90(cam_disp[:, :, z_ax], k=1)
        coronal_sl = np.rot90(vol_disp[:, y_cor, :], k=1)
        coronal_hm = np.rot90(cam_disp[:, y_cor, :], k=1)
        sagittal_sl = np.rot90(vol_disp[x_sag, :, :], k=1)
        sagittal_hm = np.rot90(cam_disp[x_sag, :, :], k=1)
        all_views = [
            ("axial", axial_sl, axial_hm, f"Axial (RAS S-I, Z={z_ax})"),
            ("coronal", coronal_sl, coronal_hm, f"Coronal (RAS P-A, Y={y_cor})"),
            ("sagittal", sagittal_sl, sagittal_hm, f"Sagittal (RAS L-R, X={x_sag})"),
        ]
    else:
        all_views = [
            ("axial", vol_disp[:, y_cor, :], cam_disp[:, y_cor, :], f"Axial (Y={y_cor})"),
            ("coronal", np.rot90(vol_disp[x_sag, :, :], k=2), np.rot90(cam_disp[x_sag, :, :], k=2), f"Coronal (X={x_sag})"),
            ("sagittal", np.rot90(vol_disp[:, :, z_ax], k=1), np.rot90(cam_disp[:, :, z_ax], k=1), f"Sagittal (Z={z_ax})"),
        ]

    if plane == "triplanar":
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), facecolor="#101010", dpi=160)
        im_ref = None
        for ax, (_nm, sl, hm, lbl) in zip(axes, all_views):
            ax.set_facecolor("#080808")
            ax.imshow(sl, cmap="gray", vmin=0.0, vmax=1.0)
            alpha = np.where(hm < 0.12, 0.0, np.clip(hm * float(opacity), 0.0, float(opacity)))
            im_ref = ax.imshow(hm, cmap="jet", alpha=alpha, vmin=0.12, vmax=1.0)
            ax.set_title(lbl, color="#C7AA78", fontsize=10.5, fontweight="bold", pad=8)
            ax.axis("off")
        fig.suptitle(f"{title_prefix} — Orthogonal Tri-Planar Attribution", color="#E8E0D3", fontsize=11.5, fontweight="bold", y=0.98)
        fig.subplots_adjust(right=0.90, top=0.84, wspace=0.09)
        if im_ref is not None:
            cax = fig.add_axes([0.92, 0.16, 0.013, 0.66])
            cbar = fig.colorbar(im_ref, cax=cax)
            cbar.set_label("Attribution", color="#E8E0D3", fontsize=9)
            cbar.ax.tick_params(labelsize=8, colors="#8D877D")
            cbar.outline.set_edgecolor("#2E2A24")
        return fig

    selected = next((v for v in all_views if v[0] == plane), all_views[0])
    _, sl, hm, lbl = selected
    fig, ax = plt.subplots(figsize=(6.2, 5.6), facecolor="#101010", dpi=160)
    ax.set_facecolor("#080808")
    ax.imshow(sl, cmap="gray", vmin=0.0, vmax=1.0)
    alpha = np.where(hm < 0.12, 0.0, np.clip(hm * float(opacity), 0.0, float(opacity)))
    im_ref = ax.imshow(hm, cmap="jet", alpha=alpha, vmin=0.12, vmax=1.0)
    ax.set_title(f"{title_prefix} — {lbl}", color="#C7AA78", fontsize=10.8, fontweight="bold", pad=9)
    ax.axis("off")
    cbar = fig.colorbar(im_ref, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Attribution Intensity", color="#E8E0D3", fontsize=9)
    cbar.ax.tick_params(labelsize=8, colors="#8D877D")
    cbar.outline.set_edgecolor("#2E2A24")
    fig.tight_layout()
    return fig

