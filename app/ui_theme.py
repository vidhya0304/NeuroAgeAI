"""
NeuroAgeAI — Dark Cinematic 2040 Neuroscience Design System.
Strict presentation layer: Absolute Black (#080808), Deep Charcoal (#101010),
Graphite (#171717), Elevated Dark (#1D1B19), Antique Bronze (#B58A59),
Muted Copper (#A96848), Champagne Gold (#C7AA78), Warm Ivory (#E8E0D3).
"""

from __future__ import annotations
import streamlit as st

PALETTE = {
    "black": "#080808",
    "charcoal": "#101010",
    "graphite": "#171717",
    "elevated": "#1D1B19",
    "elevated_soft": "#24211E",
    "bronze": "#B58A59",
    "copper": "#A96848",
    "champagne": "#C7AA78",
    "ivory": "#E8E0D3",
    "stone": "#8D877D",
    "stone_dim": "#5E5951",
    "hairline": "#282521",
    "hairline_bronze": "rgba(181, 138, 89, 0.28)",
    # Restrained dark-adapted status tones (zero neon, zero blue/cyan/purple)
    "sage": "#7D9178",
    "sage_bg": "#121712",
    "sage_border": "#4D5E49",
    "ochre": "#C48A5A",
    "ochre_bg": "#1A140F",
    "ochre_border": "#96653D",
    "burgundy": "#B55D66",
    "burgundy_bg": "#191012",
    "burgundy_border": "#7A343C",
}


def inject_neuroage_theme() -> None:
    """Inject the dark cinematic neuroscience laboratory stylesheet."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;0,700;1,500&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {
            --na-black: #080808;
            --na-charcoal: #101010;
            --na-graphite: #171717;
            --na-elevated: #1D1B19;
            --na-elevated-soft: #25221E;
            --na-bronze: #B58A59;
            --na-copper: #A96848;
            --na-champagne: #C7AA78;
            --na-ivory: #E8E0D3;
            --na-stone: #8D877D;
            --na-stone-dim: #5F5A52;
            --na-hairline: #272420;
            --na-hairline-bronze: rgba(181, 138, 89, 0.30);

            --na-font-serif: 'Cormorant Garamond', Georgia, 'Times New Roman', serif;
            --na-font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            --na-font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        }

        /* ---------- Motion Keyframes (Restrained & Intentional) ---------- */
        @keyframes naReveal {
            from { opacity: 0.92; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @keyframes naSynapseFlow {
            0% { stroke-dashoffset: 220; }
            100% { stroke-dashoffset: 0; }
        }
        @keyframes naSignalBreathe {
            0%, 100% { opacity: 0.32; }
            50% { opacity: 0.85; }
        }

        /* ---------- Base Dark Canvas ---------- */
        html, body, .stApp {
            font-family: var(--na-font-sans);
            color: var(--na-ivory) !important;
            background-color: var(--na-black) !important;
        }

        .stApp {
            background:
                radial-gradient(ellipse 65% 45% at 84% 6%, rgba(181, 138, 89, 0.065) 0%, transparent 65%),
                radial-gradient(ellipse 55% 45% at 12% 94%, rgba(169, 104, 72, 0.045) 0%, transparent 65%),
                #080808 !important;
        }

        header[data-testid="stHeader"] {
            background: rgba(8, 8, 8, 0.86) !important;
            backdrop-filter: blur(10px);
            border-bottom: 1px solid #1E1C19 !important;
        }

        [data-testid="stAppSkeleton"] div {
            background-color: #1D1B19 !important;
            border-color: #2A2520 !important;
        }

        .block-container {
            padding-top: 3.85rem !important;
            padding-bottom: 4rem !important;
            max-width: 1260px !important;
        }

        /* ---------- Typography Hierarchy ---------- */
        h1, h2, h3, .na-serif {
            font-family: var(--na-font-serif) !important;
            color: var(--na-ivory) !important;
            letter-spacing: -0.015em !important;
        }
        h1 {
            font-weight: 600 !important;
            font-size: clamp(2.2rem, 3.5vw, 3.05rem) !important;
            line-height: 1.05 !important;
        }
        h2 {
            font-weight: 600 !important;
            font-size: clamp(1.5rem, 2.2vw, 2.0rem) !important;
            line-height: 1.15 !important;
        }
        h3 {
            font-weight: 600 !important;
            font-size: 1.32rem !important;
            line-height: 1.24 !important;
        }
        p, li, label, span, .stMarkdown {
            font-family: var(--na-font-sans);
            color: var(--na-ivory);
        }
        code {
            font-family: var(--na-font-mono) !important;
            background: var(--na-graphite) !important;
            color: var(--na-champagne) !important;
            border: 1px solid #2D2924 !important;
            border-radius: 3px;
            padding: 0.12rem 0.38rem;
            font-size: 0.82em;
        }

        hr {
            border: none !important;
            border-top: 1px solid var(--na-hairline) !important;
            margin: 1.5rem 0 !important;
        }

        /* ---------- Dark Institutional Sidebar ---------- */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0D0C0B 0%, #101010 55%, #0A0A09 100%) !important;
            border-right: 1px solid #25221D !important;
        }
        [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
            padding-top: 1.25rem;
        }
        [data-testid="stSidebar"] hr {
            border-top: 1px solid #24211C !important;
            margin: 0.95rem 0 !important;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] > label {
            font-family: var(--na-font-mono) !important;
            font-size: 0.64rem !important;
            letter-spacing: 0.16em !important;
            text-transform: uppercase !important;
            color: var(--na-stone) !important;
            margin-bottom: 0.5rem !important;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
            gap: 0.25rem !important;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label,
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {
            background: transparent;
            border: 1px solid transparent;
            border-left: 2px solid transparent;
            border-radius: 3px;
            padding: 0.58rem 0.82rem !important;
            margin: 0 !important;
            transition: background-color 0.2s ease, border-color 0.2s ease, transform 0.2s ease;
            width: 100%;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover,
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover {
            background: rgba(181, 138, 89, 0.08);
            border-left-color: rgba(199, 170, 120, 0.55);
            transform: translateX(2px);
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked),
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
            background: linear-gradient(90deg, rgba(181, 138, 89, 0.14) 0%, rgba(29, 27, 25, 0.65) 100%) !important;
            border-color: rgba(181, 138, 89, 0.24) !important;
            border-left: 2.5px solid var(--na-bronze) !important;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label p,
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] p {
            font-size: 0.9rem !important;
            letter-spacing: 0.015em;
            color: var(--na-stone) !important;
            transition: color 0.18s ease;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover p,
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover p {
            color: var(--na-ivory) !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p,
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {
            color: var(--na-ivory) !important;
            font-weight: 600 !important;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child,
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
            border-color: rgba(181, 138, 89, 0.45) !important;
            background-color: transparent !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) > div:first-child,
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) > div:first-child {
            border-color: var(--na-champagne) !important;
            background-color: var(--na-bronze) !important;
        }

        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="collapsedControl"] button {
            color: var(--na-champagne) !important;
        }

        /* ---------- Native Streamlit Controls (Dark Surfaces) ---------- */
        .stButton > button,
        .stDownloadButton > button {
            font-family: var(--na-font-sans) !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            letter-spacing: 0.03em !important;
            border-radius: 3px !important;
            padding: 0.72rem 1.45rem !important;
            white-space: normal !important;
            height: auto !important;
            min-height: 2.85rem !important;
            line-height: 1.3 !important;
            text-align: center !important;
            transition: all 0.22s cubic-bezier(0.22, 1, 0.36, 1) !important;
        }
        .stButton > button p,
        .stDownloadButton > button p {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            line-height: 1.3 !important;
        }

        .stButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"],
        .stDownloadButton > button[kind="primary"],
        .stDownloadButton > button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, #B58A59 0%, #8E5B3A 100%) !important;
            color: #0B0A09 !important;
            border: 1px solid #C7AA78 !important;
        }
        .stButton > button[kind="primary"] p,
        .stButton > button[data-testid="stBaseButton-primary"] p,
        .stDownloadButton > button[kind="primary"] p,
        .stDownloadButton > button[data-testid="stBaseButton-primary"] p {
            color: #0B0A09 !important;
            font-weight: 700 !important;
        }
        .stButton > button[kind="primary"]:hover:not(:disabled),
        .stButton > button[data-testid="stBaseButton-primary"]:hover:not(:disabled),
        .stDownloadButton > button[kind="primary"]:hover:not(:disabled),
        .stDownloadButton > button[data-testid="stBaseButton-primary"]:hover:not(:disabled) {
            background: linear-gradient(135deg, #C7AA78 0%, #A96848 100%) !important;
            border-color: #E8E0D3 !important;
            transform: translateY(-1px);
        }
        .stButton > button[kind="primary"]:disabled,
        .stButton > button[data-testid="stBaseButton-primary"]:disabled {
            background: #1D1B19 !important;
            color: #5F5A52 !important;
            border-color: #2A2622 !important;
        }
        .stButton > button[kind="primary"]:disabled p,
        .stButton > button[data-testid="stBaseButton-primary"]:disabled p {
            color: #5F5A52 !important;
        }

        .stButton > button[kind="secondary"],
        .stButton > button[data-testid="stBaseButton-secondary"],
        .stDownloadButton > button[kind="secondary"],
        .stDownloadButton > button[data-testid="stBaseButton-secondary"] {
            background: var(--na-graphite) !important;
            color: var(--na-ivory) !important;
            border: 1px solid #35302A !important;
        }
        .stButton > button[kind="secondary"]:hover,
        .stButton > button[data-testid="stBaseButton-secondary"]:hover {
            border-color: var(--na-bronze) !important;
            background: var(--na-elevated) !important;
        }

        button:focus-visible,
        input:focus-visible,
        [tabindex]:focus-visible {
            outline: 2px solid var(--na-champagne) !important;
            outline-offset: 2px !important;
        }

        /* File Uploader Workstation Dropzone */
        [data-testid="stFileUploaderDropzone"] {
            background: linear-gradient(180deg, #121110 0%, #0E0E0D 100%) !important;
            border: 1px dashed rgba(181, 138, 89, 0.45) !important;
            border-radius: 4px !important;
            padding: 1.45rem 1.5rem !important;
            transition: border-color 0.22s ease, background-color 0.22s ease;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--na-champagne) !important;
            background: #171513 !important;
        }
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzone"] span {
            color: var(--na-stone) !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background: var(--na-elevated) !important;
            color: var(--na-champagne) !important;
            border: 1px solid rgba(181, 138, 89, 0.45) !important;
            border-radius: 3px !important;
            font-size: 0.8rem !important;
        }
        [data-testid="stFileUploaderDropzone"] button:hover {
            border-color: var(--na-champagne) !important;
            background: #282420 !important;
        }

        /* Inputs, Checkboxes, Toggles, Expanders */
        [data-testid="stNumberInput"] > div > div {
            background: var(--na-graphite) !important;
            border: 1px solid #302C26 !important;
            border-radius: 3px !important;
            color: var(--na-ivory) !important;
        }
        [data-testid="stNumberInput"] input {
            color: var(--na-ivory) !important;
            font-family: var(--na-font-mono) !important;
        }
        [data-testid="stNumberInput"] > div > div:focus-within {
            border-color: var(--na-bronze) !important;
        }

        [data-testid="stCheckbox"] label p {
            color: var(--na-ivory) !important;
            font-size: 0.9rem !important;
        }

        [data-testid="stExpander"] {
            background: var(--na-charcoal) !important;
            border: 1px solid var(--na-hairline) !important;
            border-radius: 4px !important;
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
            border-bottom: 1px solid var(--na-hairline) !important;
            background: transparent;
        }
        .stTabs [data-baseweb="tab"] {
            font-family: var(--na-font-mono) !important;
            font-size: 0.76rem !important;
            letter-spacing: 0.06em !important;
            text-transform: uppercase !important;
            color: var(--na-stone) !important;
            background: transparent !important;
            border: none !important;
            padding: 0.7rem 0.95rem !important;
        }
        .stTabs [data-baseweb="tab"]:hover {
            color: var(--na-ivory) !important;
        }
        .stTabs [aria-selected="true"] {
            color: var(--na-champagne) !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            background-color: var(--na-bronze) !important;
            height: 2px !important;
        }

        /* Native Metrics */
        [data-testid="stMetric"] {
            background: var(--na-charcoal) !important;
            border: 1px solid var(--na-hairline) !important;
            border-top: 2px solid var(--na-bronze) !important;
            border-radius: 4px !important;
            padding: 1rem 1.15rem !important;
        }
        [data-testid="stMetricLabel"] p {
            font-family: var(--na-font-mono) !important;
            font-size: 0.7rem !important;
            text-transform: uppercase !important;
            letter-spacing: 0.1em !important;
            color: var(--na-stone) !important;
        }
        [data-testid="stMetricValue"] {
            font-family: var(--na-font-serif) !important;
            font-size: 2.05rem !important;
            font-weight: 600 !important;
            color: var(--na-ivory) !important;
        }

        /* Bordered Containers */
        div[data-testid="stVerticalBlockBorderWrapper"],
        div[data-testid="stVerticalBlock"][style*="border"] {
            background: var(--na-charcoal) !important;
            border-color: var(--na-hairline) !important;
            border-radius: 4px !important;
        }

        /* Alerts */
        [data-testid="stAlert"],
        [data-testid="stAlert"] > div {
            background: var(--na-graphite) !important;
            border: 1px solid #2E2A25 !important;
            border-left: 3px solid var(--na-bronze) !important;
            border-radius: 3px !important;
            color: var(--na-ivory) !important;
        }
        [data-testid="stAlert"] > div {
            border: none !important;
            border-left: none !important;
        }
        [data-testid="stAlert"] p {
            color: var(--na-ivory) !important;
        }

        /* ---------- Reusable Dark Editorial Classes ---------- */
        .na-reveal {
            animation: naReveal 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
        }

        .na-masthead {
            border-bottom: 1px solid var(--na-hairline);
            padding-bottom: 1.15rem;
            margin-bottom: 1.6rem;
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            gap: 1.25rem;
            flex-wrap: wrap;
        }
        .na-kicker {
            font-family: var(--na-font-mono);
            font-size: 0.68rem;
            font-weight: 500;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            color: var(--na-bronze);
            margin-bottom: 0.4rem;
        }
        .na-page-title {
            font-family: var(--na-font-serif);
            font-size: clamp(2.15rem, 3.5vw, 3.0rem);
            font-weight: 600;
            line-height: 1.04;
            color: var(--na-ivory);
            margin: 0;
        }
        .na-page-subtitle {
            font-family: var(--na-font-sans);
            font-size: 0.95rem;
            line-height: 1.58;
            color: var(--na-stone);
            margin-top: 0.45rem;
            max-width: 68ch;
        }
        .na-header-badge {
            font-family: var(--na-font-mono);
            font-size: 0.7rem;
            letter-spacing: 0.08em;
            color: var(--na-champagne);
            background: var(--na-graphite);
            border: 1px solid #2E2A24;
            border-left: 2.5px solid var(--na-bronze);
            padding: 0.44rem 0.85rem;
            border-radius: 3px;
            white-space: nowrap;
        }

        .na-section-bar {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            border-bottom: 1px solid var(--na-hairline);
            padding-bottom: 0.55rem;
            margin: 1.75rem 0 1.05rem 0;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .na-section-bar h2, .na-section-bar h3 {
            margin: 0 !important;
        }
        .na-section-meta {
            font-family: var(--na-font-mono);
            font-size: 0.68rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: var(--na-stone);
        }

        .na-editorial-note {
            background: var(--na-graphite);
            border: 1px solid var(--na-hairline);
            border-left: 3px solid var(--na-bronze);
            border-radius: 3px;
            padding: 0.95rem 1.2rem;
            font-size: 0.87rem;
            line-height: 1.58;
            color: #D5CEC2;
            margin: 0.8rem 0;
        }

        /* ---------- Responsive Grid Layouts ---------- */
        .na-grid-4 {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
        }
        .na-grid-5 {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.85rem;
        }
        .na-grid-3-hero {
            display: grid;
            grid-template-columns: 1fr 1.2fr 1fr;
            gap: 1rem;
        }
        .na-prob-row {
            display: grid;
            grid-template-columns: 235px 1fr 74px;
            align-items: center;
            gap: 0.9rem;
            padding: 0.72rem 1rem;
            border-bottom: 1px solid #24211D;
        }
        .na-prob-row:last-child {
            border-bottom: none;
        }

        /* Below-the-Fold Asymmetrical Ledger & Architectural Pipeline */
        .na-ledger-wrap {
            display: grid;
            grid-template-columns: 1.05fr 1.45fr;
            border-top: 1px solid #352F27;
            border-bottom: 1px solid #282521;
            background: linear-gradient(135deg, #0D0C0B 0%, #11100F 100%);
            margin: 0.45rem 0 2rem 0;
        }
        .na-ledger-focal {
            padding: 1.75rem 1.85rem;
            border-right: 1px solid #282521;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            background: radial-gradient(circle at 18% 20%, rgba(181, 138, 89, 0.09) 0%, transparent 65%);
        }
        .na-ledger-rows {
            display: grid;
            grid-template-rows: repeat(3, 1fr);
        }
        .na-ledger-row {
            display: grid;
            grid-template-columns: 1.15fr 1fr;
            align-items: center;
            gap: 1.25rem;
            padding: 1.15rem 1.65rem;
            border-bottom: 1px solid #221F1B;
            transition: background-color 0.2s ease;
        }
        .na-ledger-row:last-child {
            border-bottom: none;
        }
        .na-ledger-row:hover {
            background: rgba(181, 138, 89, 0.045);
        }

        .na-arch-pipeline {
            border-top: 1px solid #352F27;
            margin: 0.5rem 0 1.6rem 0;
        }
        .na-arch-step {
            display: grid;
            grid-template-columns: 110px 260px 1fr 220px;
            align-items: baseline;
            gap: 1.25rem;
            padding: 1.15rem 0.65rem;
            border-bottom: 1px solid #221F1B;
            transition: background-color 0.2s ease, border-color 0.2s ease;
        }
        .na-arch-step:hover {
            background: rgba(181, 138, 89, 0.04);
            border-bottom-color: rgba(181, 138, 89, 0.35);
        }

        @media (max-width: 1024px) {
            .na-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .na-grid-5 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .na-grid-3-hero { grid-template-columns: 1fr; }
            .na-ledger-wrap { grid-template-columns: 1fr; }
            .na-ledger-focal { border-right: none; border-bottom: 1px solid #282521; }
            .na-arch-step { grid-template-columns: 90px 1fr; gap: 0.55rem 1rem; }
        }
        @media (max-width: 640px) {
            .block-container { padding-top: 3.5rem !important; }
            .na-grid-4 { grid-template-columns: 1fr; }
            .na-grid-5 { grid-template-columns: 1fr; }
            .na-prob-row { grid-template-columns: 1fr; gap: 0.35rem; }
            .na-ledger-row { grid-template-columns: 1fr; gap: 0.45rem; padding: 1rem 1.1rem; }
            .na-arch-step { grid-template-columns: 1fr; gap: 0.35rem; padding: 1rem 0.25rem; }
        }

        /* ---------- Reduced Motion Support ---------- */
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: 0.001ms !important;
                animation-iteration-count: 1 !important;
                transition-duration: 0.001ms !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
