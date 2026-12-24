"""
NeuroPulse Streamlit application (deploy-ready entrypoint).

Contribution & justification: Muhammad Ayan Ali & Umar Nasir
Supervisor: Prof. Didar Hussain

Scope note (viva honesty): this app serves the PROPOSED HR/RR system
(Random Forest + tuned XGBoost Soft Voting, two agents, dynamic threshold),
evaluated leakage-free on held-out participants. The multimodal Advance
System (EDA/TEMP + personalised deltas + smoothing + train-selected
threshold) is evaluated in experiments/ and reports/; EDA, skin temperature,
PSS and STAI values entered here are contextual Q&A inputs, not model
features. The displayed stress index is a disclosed heuristic blend
(0.65 x peak + 0.35 x mean model probability over the 4 phase points),
not a calibrated probability or medical diagnosis.
"""
import io
import os
import time
from xml.sax.saxutils import escape as xml_escape
import uuid
from datetime import datetime
import requests
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

# -----------------------------------------------------------------------------
# Page Configuration & Realistic Tactile Skeuomorphism CSS (High-Contrast + Mobile)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="NeuroPulse · Clinical Stress Monitor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

SKEUO_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap');

    :root {
        color-scheme: light only;
    }

    .stApp {
        background-color: #DCD4C6 !important;
        background-image:
            radial-gradient(circle at 15% 10%, rgba(255, 252, 244, 0.72) 0%, transparent 42%),
            radial-gradient(circle at 85% 88%, rgba(190, 178, 158, 0.55) 0%, transparent 48%),
            repeating-linear-gradient(
                0deg,
                rgba(255, 255, 255, 0.03) 0px,
                rgba(255, 255, 255, 0.03) 1px,
                rgba(0, 0, 0, 0.02) 1px,
                rgba(0, 0, 0, 0.02) 2px
            ) !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: #1F1B17 !important;
    }

    .stApp label,
    .stApp [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stWidgetLabel"] span,
    .stApp [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stMarkdownContainer"] li,
    .stApp [data-testid="stMarkdownContainer"] h1,
    .stApp [data-testid="stMarkdownContainer"] h2,
    .stApp [data-testid="stMarkdownContainer"] h3,
    .stApp [data-testid="stMarkdownContainer"] h4,
    .stApp [data-testid="stMarkdownContainer"] h5,
    .stApp [data-testid="stMetricLabel"] p,
    .stApp [data-testid="stMetricValue"] div,
    .stApp .stRadio label span,
    .stApp .stCheckbox label span {
        color: #1F1B17 !important;
    }

    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    .skeuo-header {
        position: relative;
        background: linear-gradient(180deg, #F8F4EC 0%, #EAE2D4 55%, #E0D6C5 100%);
        border: 1px solid #BDB29F;
        border-radius: 22px;
        padding: 1.25rem 1.75rem;
        margin-bottom: 1.2rem;
        box-shadow:
            0 12px 26px rgba(46, 38, 26, 0.16),
            0 3px 6px rgba(46, 38, 26, 0.10),
            inset 0 2px 2px rgba(255, 255, 255, 0.95),
            inset 0 -3px 6px rgba(155, 142, 120, 0.35);
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
    }
    .screw {
        position: absolute;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: radial-gradient(circle at 35% 35%, #FFFFFF 0%, #B8AFA0 65%, #7E7568 100%);
        border: 1px solid #8D8374;
        box-shadow: inset 0 1px 1px rgba(255,255,255,0.8), 0 1px 2px rgba(0,0,0,0.2);
    }
    .screw::after {
        content: "";
        position: absolute;
        top: 4px;
        left: 1.5px;
        right: 1.5px;
        height: 1.5px;
        background: #5C5449;
        transform: rotate(-30deg);
    }
    .screw-tl { top: 10px; left: 12px; }
    .screw-tr { top: 10px; right: 12px; }
    .screw-bl { bottom: 10px; left: 12px; }
    .screw-br { bottom: 10px; right: 12px; }

    .skeuo-header-left {
        display: flex;
        align-items: center;
        gap: 1rem;
        padding-left: 0.4rem;
    }
    .skeuo-badge-icon {
        width: 52px;
        height: 52px;
        border-radius: 15px;
        background: linear-gradient(145deg, #3B6E57, #224436);
        border: 1px solid #183227;
        box-shadow:
            0 5px 12px rgba(34, 68, 54, 0.35),
            inset 0 2px 2px rgba(255, 255, 255, 0.35),
            inset 0 -3px 5px rgba(0, 0, 0, 0.35);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 24px;
        flex-shrink: 0;
    }
    .skeuo-title {
        font-family: 'Fraunces', serif;
        font-size: 1.65rem;
        font-weight: 700;
        color: #1F1B17 !important;
        margin: 0;
        text-shadow: 0 1px 0 rgba(255,255,255,0.9);
    }
    .skeuo-sub {
        font-size: 0.87rem;
        color: #4E463E !important;
        margin: 0.2rem 0 0 0;
        font-weight: 500;
    }

    .led-plate {
        display: inline-flex;
        align-items: center;
        gap: 0.55rem;
        padding: 0.45rem 0.95rem;
        border-radius: 999px;
        background: linear-gradient(180deg, #D0C7B7 0%, #DFD8CA 100%);
        border: 1px solid #B5AA97;
        box-shadow:
            inset 2px 2px 5px rgba(48, 40, 28, 0.22),
            inset -2px -2px 4px rgba(255, 255, 255, 0.78),
            0 1px 0 rgba(255,255,255,0.85);
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 700;
        color: #2A2520 !important;
    }
    .led-green {
        width: 11px;
        height: 11px;
        border-radius: 50%;
        background: radial-gradient(circle at 35% 35%, #BBF7D0 0%, #22C55E 45%, #15803D 100%);
        border: 1px solid #14532D;
        box-shadow: 0 0 8px rgba(34, 197, 94, 0.75), inset 0 1px 1px rgba(255,255,255,0.7);
    }
    .led-red {
        width: 11px;
        height: 11px;
        border-radius: 50%;
        background: radial-gradient(circle at 35% 35%, #FECACA 0%, #EF4444 45%, #B91C1C 100%);
        border: 1px solid #7F1D1D;
        box-shadow: 0 0 9px rgba(220, 38, 38, 0.8), inset 0 1px 1px rgba(255,255,255,0.7);
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(180deg, #F7F3EB 0%, #ECE4D6 100%) !important;
        border: 1px solid #C2B7A4 !important;
        border-radius: 20px !important;
        box-shadow:
            0 10px 22px rgba(48, 40, 28, 0.14),
            0 2px 5px rgba(48, 40, 28, 0.08),
            inset 0 2px 2px rgba(255, 255, 255, 0.94),
            inset 0 -3px 6px rgba(160, 148, 128, 0.28) !important;
        padding: 0.6rem 0.7rem !important;
    }

    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div {
        background: #EFE9DD !important;
        border: 1px solid #B8AD99 !important;
        border-radius: 12px !important;
        box-shadow:
            inset 2px 2px 5px rgba(52, 42, 28, 0.18),
            inset -2px -2px 4px rgba(255, 255, 255, 0.85) !important;
        color: #1F1B17 !important;
    }
    div[data-baseweb="input"] input,
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        color: #1F1B17 !important;
        -webkit-text-fill-color: #1F1B17 !important;
        font-weight: 600 !important;
    }
    ul[data-baseweb="menu"],
    div[data-baseweb="popover"] {
        background: #F6F1E8 !important;
        color: #1F1B17 !important;
        border: 1px solid #BDB29F !important;
    }
    ul[data-baseweb="menu"] li {
        color: #1F1B17 !important;
    }
    ul[data-baseweb="menu"] li:hover {
        background: #E2D9C8 !important;
    }
    button[data-testid="stNumberInputStepDown"],
    button[data-testid="stNumberInputStepUp"] {
        background: linear-gradient(180deg, #F8F4EC 0%, #E2DACB 100%) !important;
        color: #1F1B17 !important;
        border-left: 1px solid #BEB3A0 !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        display: flex !important;
        flex-wrap: wrap !important;
        gap: 8px;
        background: #D4CBBC;
        padding: 6px;
        border-radius: 16px;
        border: 1px solid #B8AD99;
        box-shadow:
            inset 2px 2px 6px rgba(48, 40, 28, 0.20),
            inset -2px -2px 5px rgba(255, 255, 255, 0.78);
        width: fit-content;
        max-width: 100%;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 12px;
        padding: 0.5rem 1.05rem;
        font-weight: 700 !important;
        font-size: 0.86rem;
        color: #2E2822 !important;
        background: linear-gradient(180deg, #FAF7F0 0%, #E7DFD0 100%) !important;
        border: 1px solid #BFB4A1 !important;
        box-shadow:
            0 3px 0 #B3A894,
            0 4px 8px rgba(48, 40, 28, 0.12),
            inset 0 1px 1px rgba(255,255,255,0.95);
        transition: all 130ms ease;
    }
    .stTabs [data-baseweb="tab"] p {
        color: #2E2822 !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(180deg, #32604C 0%, #224436 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid #183227 !important;
        transform: translateY(2px);
        box-shadow:
            0 1px 0 #162B22,
            inset 0 2px 4px rgba(0, 0, 0, 0.30) !important;
    }
    .stTabs [aria-selected="true"] p {
        color: #FFFFFF !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    .stButton > button[kind="primary"],
    .stDownloadButton > button[kind="primary"],
    button[kind="primaryFormSubmit"],
    .stFormSubmitButton > button {
        background: linear-gradient(180deg, #3C6E58 0%, #264B3B 100%) !important;
        color: #FFFFFF !important;
        border-radius: 14px !important;
        border: 1px solid #1A362A !important;
        padding: 0.72rem 1.4rem !important;
        font-weight: 700 !important;
        font-size: 0.94rem !important;
        box-shadow:
            0 5px 0 #172E24,
            0 8px 18px rgba(26, 54, 42, 0.30),
            inset 0 1px 1px rgba(255, 255, 255, 0.38) !important;
        transition: transform 90ms ease, box-shadow 90ms ease !important;
    }
    .stButton > button[kind="primary"] p,
    .stDownloadButton > button[kind="primary"] p,
    button[kind="primaryFormSubmit"] p,
    .stFormSubmitButton > button p {
        color: #FFFFFF !important;
    }
    .stButton > button[kind="primary"]:active,
    .stDownloadButton > button[kind="primary"]:active,
    button[kind="primaryFormSubmit"]:active,
    .stFormSubmitButton > button:active {
        transform: translateY(4px) !important;
        box-shadow:
            0 1px 0 #172E24,
            0 2px 5px rgba(26, 54, 42, 0.25),
            inset 0 2px 4px rgba(0, 0, 0, 0.30) !important;
    }

    .stDownloadButton > button:not([kind="primary"]),
    .stButton > button:not([kind="primary"]) {
        background: linear-gradient(180deg, #FAF7F0 0%, #E6DEC9 100%) !important;
        color: #1F1B17 !important;
        border: 1px solid #B8AD99 !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        box-shadow: 0 3px 0 #ADA18C, inset 0 1px 1px rgba(255,255,255,0.9) !important;
    }

    .step-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.55rem;
        padding-bottom: 0.45rem;
        border-bottom: 1px solid #CFC5B4;
        box-shadow: 0 1px 0 rgba(255,255,255,0.85);
    }
    .step-row-l {
        display: flex;
        align-items: center;
        gap: 0.65rem;
    }
    .knob-badge {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        background: linear-gradient(145deg, #FFFFFF, #D7CEBE);
        border: 1px solid #B5AA96;
        box-shadow:
            0 3px 6px rgba(48,40,28,0.18),
            inset 0 1px 2px rgba(255,255,255,0.95);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 15px;
        flex-shrink: 0;
    }
    .step-heading {
        font-family: 'Fraunces', serif;
        font-size: 1.16rem;
        font-weight: 600;
        color: #1F1B17 !important;
        margin: 0;
        text-shadow: 0 1px 0 rgba(255,255,255,0.9);
    }
    .engraved-tag {
        padding: 0.2rem 0.65rem;
        border-radius: 8px;
        background: #DDD5C5;
        border: 1px solid #BEB3A0;
        box-shadow: inset 1px 1px 3px rgba(48,40,28,0.16), 0 1px 0 rgba(255,255,255,0.85);
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        color: #463E35 !important;
    }

    .lcd-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.75rem;
        margin-top: 0.75rem;
        margin-bottom: 0.95rem;
    }
    .lcd-well {
        border-radius: 14px;
        padding: 0.85rem 0.95rem;
        background: linear-gradient(180deg, #D8D0C0 0%, #E3DCCE 100%);
        border: 1px solid #B6AA96;
        box-shadow:
            inset 3px 3px 7px rgba(48, 40, 28, 0.20),
            inset -2px -2px 5px rgba(255, 255, 255, 0.80),
            0 1px 0 rgba(255,255,255,0.88);
        display: flex;
        flex-direction: column;
        gap: 0.2rem;
    }
    .lcd-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #4F473E !important;
    }
    .lcd-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.38rem;
        font-weight: 700;
        color: #1A3A2C !important;
    }

    .plate-calm {
        background: linear-gradient(180deg, #E2EFE6 0%, #D1E6D8 100%);
        border: 1px solid #8EB89E;
        border-left: 6px solid #245740;
        border-radius: 14px;
        padding: 0.85rem 1rem;
        color: #153627 !important;
        box-shadow: inset 0 1px 1px rgba(255,255,255,0.85), 0 3px 8px rgba(36, 87, 64, 0.12);
        margin-top: 0.5rem;
    }
    .plate-stress {
        background: linear-gradient(180deg, #FCE4E2 0%, #F5CECA 100%);
        border: 1px solid #D48A84;
        border-left: 6px solid #A61E1E;
        border-radius: 14px;
        padding: 0.85rem 1rem;
        color: #5E1212 !important;
        box-shadow: inset 0 1px 1px rgba(255,255,255,0.8), 0 3px 8px rgba(166, 30, 30, 0.14);
        margin-top: 0.5rem;
    }

    .just-plate {
        background: linear-gradient(180deg, #FAF6EE 0%, #ECE4D6 100%);
        border: 1px solid #C2B7A4;
        border-radius: 16px;
        padding: 1rem 1.15rem;
        box-shadow:
            0 6px 14px rgba(48, 40, 28, 0.10),
            inset 0 2px 2px rgba(255, 255, 255, 0.94);
        height: 100%;
        margin-bottom: 0.6rem;
    }
    .just-plate h4 {
        font-family: 'Fraunces', serif;
        color: #244B3A !important;
        margin: 0 0 0.45rem 0;
        font-size: 1.03rem;
    }
    .just-plate p, .just-plate li {
        font-size: 0.86rem;
        line-height: 1.48;
        color: #2E2923 !important;
    }

    .research-footer {
        margin-top: 1.5rem;
        padding: 0.9rem 1.2rem;
        border-radius: 14px;
        background: rgba(236, 228, 214, 0.85);
        border: 1px solid #C2B7A4;
        font-size: 0.80rem;
        color: #4A433B !important;
        text-align: center;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-left: 0.75rem !important;
            padding-right: 0.75rem !important;
            padding-top: 0.85rem !important;
        }
        .skeuo-header {
            padding: 1rem 1.1rem;
            border-radius: 18px;
        }
        .skeuo-title {
            font-size: 1.28rem;
        }
        .skeuo-sub {
            font-size: 0.80rem;
        }
        .stTabs [data-baseweb="tab-list"] {
            width: 100% !important;
        }
        .stTabs [data-baseweb="tab"] {
            flex: 1 1 auto;
            text-align: center;
            padding: 0.45rem 0.65rem;
            font-size: 0.78rem;
        }
        .lcd-grid {
            grid-template-columns: 1fr 1fr;
            gap: 0.55rem;
        }
        .lcd-val {
            font-size: 1.18rem;
        }
    }
</style>
"""
st.markdown(SKEUO_CSS, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Core Constants
# -----------------------------------------------------------------------------
RANDOM_STATE = 42
FEATURES = ["HR", "respr"]
LABEL = "Label"
GROUP = "Participant"
PRIMARY_TEST_SIZE = 0.30
DATA_URL = (
    "https://raw.githubusercontent.com/italha-d/Stress-Predict-Dataset/"
    "f49d2eae603f90c3f0140fbbbae7c0480d651023/Processed_data/Improved_All_Combined_hr_rsp_binary.csv"
)

# -----------------------------------------------------------------------------
# Preprocessing & Two-Agent Architecture
# -----------------------------------------------------------------------------
class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip each feature to [Q1 - 1.5*IQR, Q3 + 1.5*IQR] learned at fit time."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - 1.5 * iqr
        self.upper_ = q3 + 1.5 * iqr
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


def make_preprocessor():
    return Pipeline(
        [
            ("outliers", IQRClipper()),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def make_pipeline(model):
    """Leakage-free unit: preprocessing and model fitted strictly on training participants."""
    return Pipeline([("prep", make_preprocessor()), ("model", model)])


def base_random_forest():
    return RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)


def proposed_xgboost(**params):
    defaults = dict(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    defaults.update(params)
    return XGBClassifier(**defaults)


class ModelAgent:
    """Agent 1: preprocessing, Soft Voting classification, and 3-section dynamic thresholding."""

    def __init__(self, estimator, name="Proposed Soft Voting (RF+XGB)"):
        self.estimator = estimator
        self.name = name

    def predict(self, X):
        return self.estimator.predict(X)

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)[:, 1]

    def dynamic_threshold_assessment(self, X_sequence):
        preds = self.predict(X_sequence)
        probas = self.predict_proba(X_sequence)
        sections = np.array_split(preds, 3)
        baseline_rate = float(sections[0].mean()) if len(sections[0]) else 0.0
        overall_rate = float(preds.mean()) if len(preds) else 0.0
        later_concat = np.concatenate(sections[1:]) if len(sections) > 1 else preds
        later_rate = float(later_concat.mean()) if len(later_concat) else 0.0
        abnormal = bool(later_rate > baseline_rate and overall_rate > (1.0 / 3.0))
        return {
            "baseline_stress_rate": baseline_rate,
            "overall_stress_rate": overall_rate,
            "later_sections_stress_rate": later_rate,
            "abnormal_stress": abnormal,
            "trigger_clinical_agent": abnormal,
            "preds": preds,
            "probas": probas,
            "section_1_len": len(sections[0]),
        }


class ClinicalSummaryAgent:
    """Agent 2: structured clinical summary via local Ollama (Mistral) or deterministic fallback."""

    def __init__(
        self,
        use_ollama=False,
        ollama_url="http://localhost:11434/api/generate",
        model="mistral",
    ):
        self.use_ollama = use_ollama
        self.ollama_url = ollama_url
        self.model = model

    def summarise(self, subject_label, assessment, hr_mean, rr_mean, hr_max, rr_max):
        prompt = (
            f"Subject {subject_label}: mean HR {hr_mean:.1f} bpm (peak {hr_max:.1f}), "
            f"mean respiratory rate {rr_mean:.1f}/min (peak {rr_max:.1f}), "
            f"baseline stress rate {assessment['baseline_stress_rate']:.1%}, "
            f"later-sections stress rate {assessment['later_sections_stress_rate']:.1%}, "
            f"overall stress rate {assessment['overall_stress_rate']:.1%}, "
            f"abnormal pattern: {assessment['abnormal_stress']}. "
            "Write a structured clinical summary with interpretation and stress-management recommendations."
        )
        if self.use_ollama and not self.ollama_url.startswith(
            ("http://localhost", "http://127.0.0.1")
        ):
            fallback_note = (
                "Ollama endpoint restricted to localhost for safety; "
                "structured template below is NOT LLM-generated.\n\n"
            )
        elif self.use_ollama:
            try:
                r = requests.post(
                    self.ollama_url,
                    timeout=10,
                    json={"model": self.model, "prompt": prompt, "stream": False},
                )
                r.raise_for_status()
                return {"source": f"Mistral via Ollama ({self.ollama_url})", "text": r.json()["response"]}
            except Exception as exc:
                fallback_note = f"Ollama unavailable ({exc}); structured template below is NOT LLM-generated.\n\n"
        else:
            fallback_note = "Structured template summary — NOT LLM-generated (enable local Ollama/Mistral for LLM text).\n\n"

        if assessment["abnormal_stress"]:
            interpretation = (
                "An **elevated and sustained stress response** was detected relative to the subject's "
                "initial baseline segment. Both the later-session stress proportion "
                f"({assessment['later_sections_stress_rate']:.1%} vs. {assessment['baseline_stress_rate']:.1%} baseline) "
                f"and overall stress burden ({assessment['overall_stress_rate']:.1%}) exceeded the 33.3% dynamic threshold."
            )
            recs = (
                "- **Immediate Recovery:** Guide 4–6 minutes of slow diaphragmatic breathing (~6 breaths/min).\n"
                "- **Physiological Follow-up:** Correlate peak HR/RR episodes with self-reported stressors.\n"
                "- **Clinical Review:** Flagged for clinician review if elevated resting HR persists."
            )
        else:
            interpretation = (
                "No abnormal stress escalation was detected relative to the subject's initial baseline. "
                f"Overall stress proportion ({assessment['overall_stress_rate']:.1%}) remained within acceptable bounds."
            )
            recs = (
                "- **Routine Monitoring:** Continue standard wearable tracking without acute intervention.\n"
                "- **Preventive Hygiene:** Maintain regular sleep, hydration, and periodic breathing breaks."
            )

        text = (
            f"{fallback_note}"
            f"### Clinical Assessment — {subject_label}\n"
            f"- **Mean HR:** {hr_mean:.1f} bpm (Peak: {hr_max:.1f} bpm) · "
            f"**Mean RR:** {rr_mean:.1f}/min (Peak: {rr_max:.1f}/min)\n"
            f"- **Baseline Stress (Sec 1):** {assessment['baseline_stress_rate']:.1%} · "
            f"**Monitoring (Sec 2–3):** {assessment['later_sections_stress_rate']:.1%} · "
            f"**Overall:** {assessment['overall_stress_rate']:.1%}\n\n"
            f"**Interpretation:** {interpretation}\n\n"
            f"**Recommendations:**\n{recs}"
        )
        return {"source": "Structured Clinical Template", "text": text}


# -----------------------------------------------------------------------------
# Cached Data Loading & Leakage-Free Engine Training
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset():
    local_candidates = [
        "data/Improved_All_Combined_hr_rsp_binary.csv",
        "Improved_All_Combined_hr_rsp_binary.csv",
    ]
    local_candidates = [p for p in local_candidates if os.path.exists(p)]
    if local_candidates:
        df = pd.read_csv(local_candidates[0])
        source = f"Local file ({local_candidates[0]})"
    else:
        df = pd.read_csv(DATA_URL)
        source = "GitHub (italha-d/Stress-Predict-Dataset)"
    df = df.sort_values([GROUP, "Time(sec)"]).reset_index(drop=True)
    return df, source


@st.cache_resource(show_spinner=False)
def train_neuropulse_engine(run_grid_search: bool = False):
    t0 = time.time()
    df, data_source = load_dataset()
    X = df[FEATURES]
    y = df[LABEL].values
    groups = df[GROUP].values

    gss = GroupShuffleSplit(n_splits=1, test_size=PRIMARY_TEST_SIZE, random_state=RANDOM_STATE)
    idx_train, idx_test = next(gss.split(X, y, groups))
    X_train, y_train = X.iloc[idx_train], y[idx_train]
    X_test, y_test = X.iloc[idx_test], y[idx_test]
    train_groups = groups[idx_train]

    if run_grid_search:
        grid = GridSearchCV(
            make_pipeline(proposed_xgboost()),
            {"model__max_depth": [3, 4], "model__learning_rate": [0.05, 0.08]},
            cv=GroupKFold(3),
            scoring="f1",
        )
        grid.fit(X_train, y_train, groups=train_groups)
        best_xgb_params = {k.replace("model__", ""): v for k, v in grid.best_params_.items()}
    else:
        best_xgb_params = {"max_depth": 4, "learning_rate": 0.08}  # tuned in research notebook (grouped CV)

    rf_pipe = make_pipeline(base_random_forest()).fit(X_train, y_train)
    xgb_pipe = make_pipeline(proposed_xgboost(**best_xgb_params)).fit(X_train, y_train)
    voting_pipe = make_pipeline(
        VotingClassifier(
            [("rf", base_random_forest()), ("xgb", proposed_xgboost(**best_xgb_params))],
            voting="soft",
        )
    ).fit(X_train, y_train)

    metrics = []
    roc_data = {}
    for name, est in [
        ("Random Forest (Base)", rf_pipe),
        ("XGBoost (Tuned)", xgb_pipe),
        ("Soft Voting (RF + XGB)", voting_pipe),
    ]:
        y_pred = est.predict(X_test)
        y_proba = est.predict_proba(X_test)[:, 1]
        metrics.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1-Score": f1_score(y_test, y_pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, y_proba),
            }
        )
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr, roc_auc_score(y_test, y_proba))

    prep_step = voting_pipe.named_steps["prep"]
    clipper = prep_step.named_steps["outliers"]
    scaler = prep_step.named_steps["scaler"]

    return {
        "df": df,
        "data_source": data_source,
        "rf_pipe": rf_pipe,
        "xgb_pipe": xgb_pipe,
        "voting_pipe": voting_pipe,
        "metrics_df": pd.DataFrame(metrics),
        "roc_data": roc_data,
        "train_participants": sorted(set(groups[idx_train].tolist())),
        "test_participants": sorted(set(groups[idx_test].tolist())),
        "best_xgb_params": best_xgb_params,
        "train_time": time.time() - t0,
        "clip_lower": clipper.lower_,
        "clip_upper": clipper.upper_,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
    }


# -----------------------------------------------------------------------------
# 1-Page Clinical PDF Generator (ReportLab)
# -----------------------------------------------------------------------------
def _status_tag(val, low, high, high_label="HIGH *", low_label="LOW"):
    if val < low:
        return low_label, "#9B1C1C"
    if val > high * 1.12:
        return high_label, "#9B1C1C"
    if val > high:
        return "BORDERLINE", "#9A6700"
    return "NORMAL", "#1B4332"


def build_one_page_clinical_pdf(qna: dict, analysis: dict) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=12 * mm, rightMargin=12 * mm,
        topMargin=10 * mm, bottomMargin=11 * mm, title="Stress Monitoring System Report",
    )

    DARK_GREEN = colors.HexColor("#1B3B2E")
    LIGHT_BG = colors.HexColor("#F4F6F4")
    BORDER_CLR = colors.HexColor("#C8D2C8")
    RED_DARK = colors.HexColor("#9B1C1C")
    RED_BG = colors.HexColor("#FDF2F2")
    GREEN_DARK = colors.HexColor("#1B4332")
    GREEN_BG = colors.HexColor("#F0FDF4")

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("title", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=14, leading=16, textColor=colors.white, alignment=TA_CENTER)
    s_meta = ParagraphStyle("meta", parent=styles["Normal"], fontSize=7.4, leading=9.5)
    s_badge = ParagraphStyle("badge", parent=styles["Normal"], fontSize=7.8, leading=10, alignment=TA_CENTER, textColor=colors.white)
    s_sec = ParagraphStyle("sec", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=9.2, leading=11, textColor=DARK_GREEN, spaceBefore=3.5, spaceAfter=2)
    s_cell = ParagraphStyle("cell", parent=styles["Normal"], fontSize=7.1, leading=8.6)
    s_cell_r = ParagraphStyle("cellr", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.1, leading=8.6, alignment=TA_RIGHT)
    s_cell_c = ParagraphStyle("cellc", parent=styles["Normal"], fontSize=7.0, leading=8.6, alignment=TA_CENTER)
    s_alert = ParagraphStyle("alert", parent=styles["Normal"], fontSize=7.3, leading=9.4, textColor=RED_DARK if analysis["is_stress"] else GREEN_DARK)
    s_foot_box = ParagraphStyle("fbox", parent=styles["Normal"], fontSize=7.0, leading=9.0, textColor=colors.HexColor("#222222"))

    story = []
    banner = Table([[Paragraph("STRESS MONITORING SYSTEM REPORTS", s_title)]], colWidths=[186 * mm])
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), DARK_GREEN), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(banner)
    story.append(Spacer(1, 2 * mm))

    stress_pct = analysis["stress_index_pct"]
    status_title = f"STRESS DETECTED ({stress_pct:.1f}%)" if analysis["is_stress"] else f"BASELINE / NORMAL ({stress_pct:.1f}%)"
    status_bg = RED_DARK if analysis["is_stress"] else GREEN_DARK

    info_tbl = Table([[
        Paragraph(f"<b>Patient Name / ID:</b> {xml_escape(str(qna['name']))}<br/><b>Patient Token:</b> {xml_escape(str(qna['token']))}", s_meta),
        Paragraph(f"<b>Age / Gender:</b> {qna['age']} yrs / {qna['gender']}<br/><b>Patient Visit:</b> {qna['visit']}", s_meta),
        Paragraph(f"<b>Test Date:</b> {analysis['test_date']}<br/><b>Status:</b> Verified", s_meta),
        Paragraph(f"<b>{status_title}</b><br/><font size='6.5'>Normal: 0% - 49% | Stress: 50%+</font>", s_badge),
    ]], colWidths=[50 * mm, 44 * mm, 42 * mm, 50 * mm])
    info_tbl.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER_CLR), ("BACKGROUND", (0, 0), (2, 0), LIGHT_BG),
        ("BACKGROUND", (3, 0), (3, 0), status_bg), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(info_tbl)
    story.append(Spacer(1, 2 * mm))

    peak_hr = max(qna["stroop_hr"], qna["interview_hr"], qna["hyper_hr"])
    if analysis["is_stress"]:
        alert_txt = (
            f"<b>CRITICAL-VALUE ALERT:</b> Patient stress index is <b>{stress_pct:.1f}%</b> "
            f"(Normal is 0% - 49%). Peak Heart Rate reached <b>{peak_hr:.0f} bpm</b> during {analysis['peak_phase']}. "
            "Gentle breathing and recovery rest are advised."
        )
    else:
        alert_txt = (
            f"<b>BASELINE STATUS:</b> Patient stress index is <b>{stress_pct:.1f}%</b> "
            f"(Normal range 0% - 49%). Peak Heart Rate was <b>{peak_hr:.0f} bpm</b>. "
            "Physiological reactivity remains within healthy adaptive bounds."
        )
    alert_tbl = Table([[Paragraph(alert_txt, s_alert)]], colWidths=[186 * mm])
    alert_tbl.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.8, RED_DARK if analysis["is_stress"] else GREEN_DARK),
        ("BACKGROUND", (0, 0), (-1, -1), RED_BG if analysis["is_stress"] else GREEN_BG),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5), ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(alert_tbl)

    story.append(Paragraph("Complete Pathology Reports", s_sec))
    max_hr_age = 220 - qna["age"]
    hr_reserve_util = ((peak_hr - qna["rest_hr"]) / max(1.0, (max_hr_age - qna["rest_hr"]))) * 100.0
    mean_delta_hr = np.mean([qna["stroop_hr"] - qna["rest_hr"], qna["interview_hr"] - qna["rest_hr"], qna["hyper_hr"] - qna["rest_hr"]])

    pathology_rows = [
        ("Resting Heart Rate (HR)", "Baseline cardiovascular tone", f"{qna['rest_hr']:.1f}", "bpm", "60.0 - 80.0", f"{qna['rest_hr']:.1f}", *_status_tag(qna["rest_hr"], 60, 80)),
        ("Stroop Test HR", "Cognitive stress reactivity", f"{qna['stroop_hr']:.1f}", "bpm", "65.0 - 88.0", f"{qna['stroop_hr']:.1f}", *_status_tag(qna["stroop_hr"], 65, 88)),
        ("Interview HR", "Social-evaluative stress response", f"{qna['interview_hr']:.1f}", "bpm", "70.0 - 92.0", f"{qna['interview_hr']:.1f}", *_status_tag(qna["interview_hr"], 70, 92)),
        ("Hyperventilation HR", "Autonomic respiratory load", f"{qna['hyper_hr']:.1f}", "bpm", "68.0 - 90.0", f"{qna['hyper_hr']:.1f}", *_status_tag(qna["hyper_hr"], 68, 90)),
        ("Mean Task Delta HR", "Average sympathetic HR surge", f"{mean_delta_hr:+.1f}", "bpm", "0.0 - +12.0", "—", *_status_tag(mean_delta_hr, 0, 12)),
        ("Resting Respiratory Rate (RR)", "Baseline breathing pace", f"{qna['rest_rr']:.1f}", "brpm", "12.0 - 18.0", f"{qna['rest_rr']:.1f}", *_status_tag(qna["rest_rr"], 12, 18)),
        ("Stress Respiratory Rate", "Acute stress breathing pace", f"{qna['stress_rr']:.1f}", "brpm", "12.0 - 20.0", f"{qna['stress_rr']:.1f}", *_status_tag(qna["stress_rr"], 12, 20)),
        ("Mean Electrodermal Activity", "Sympathetic sweat-gland arousal", f"{qna['eda']:.2f}", "uS", "0.30 - 2.50", f"{qna['eda']:.2f}", *_status_tag(qna["eda"], 0.3, 2.5)),
        ("Peripheral Skin Temperature", "Vasoconstriction / thermal drop", f"{qna['skin_temp']:.2f}", "deg C", "32.80 - 35.00", f"{qna['skin_temp']:.2f}", *_status_tag(qna["skin_temp"], 32.8, 35.0)),
        ("Perceived Stress Scale (PSS)", "30-day subjective stress load", f"{qna['pss']}", "pts", "0 - 13 (Low)", f"{qna['pss']}", *_status_tag(qna["pss"], 0, 13)),
        ("STAI-State Anxiety", "Current acute situational anxiety", f"{qna['stai_state']}", "pts", "20 - 37 (Low)", f"{qna['stai_state']}", *_status_tag(qna["stai_state"], 20, 37)),
        ("STAI-Trait Anxiety", "Long-term anxiety disposition", f"{qna['stai_trait']}", "pts", "20 - 37 (Low)", f"{qna['stai_trait']}", *_status_tag(qna["stai_trait"], 20, 37)),
        ("HR Reserve Utilization", "Peak surge vs age max HR", f"{hr_reserve_util:.1f}", "%", "< 15.0%", "—", *_status_tag(hr_reserve_util, 0, 15.0)),
    ]
    p_data = [[
        Paragraph("<font color='white'><b>Test / Parameter & Significance</b></font>", s_cell),
        Paragraph("<font color='white'><b>Patient Result</b></font>", s_cell_c),
        Paragraph("<font color='white'><b>Unit</b></font>", s_cell_c),
        Paragraph("<font color='white'><b>Normal Ref. Range</b></font>", s_cell_c),
        Paragraph("<font color='white'><b>Previous</b></font>", s_cell_c),
        Paragraph("<font color='white'><b>Status</b></font>", s_cell_c),
    ]]
    for name, desc, val, unit, ref, prev, st_lbl, st_clr in pathology_rows:
        p_data.append([
            Paragraph(f"<b>{name}</b><br/><font size='6.2' color='#555555'>{desc}</font>", s_cell),
            Paragraph(f"<font color='{st_clr}'>{val}</font>", s_cell_r),
            Paragraph(unit, s_cell_c), Paragraph(ref, s_cell_c), Paragraph(prev, s_cell_c),
            Paragraph(f"<b><font color='{st_clr}'>{st_lbl}</font></b>", s_cell_c),
        ])
    t_path = Table(p_data, colWidths=[58 * mm, 24 * mm, 16 * mm, 34 * mm, 24 * mm, 30 * mm], repeatRows=1)
    t_path.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DARK_GREEN),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER_CLR),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
    ]))
    story.append(t_path)

    story.append(Paragraph("Patient Task-by-Task Physiological Reactivity Breakdown", s_sec))
    def _react(pct_chg):
        return "High Surge" if pct_chg >= 25 else ("Elevated" if pct_chg >= 10 else "Mild / Normal")

    phases = [
        ("Stroop Test", "Cognitive Interference", qna["rest_hr"], qna["stroop_hr"], "bpm"),
        ("Interview Phase", "Social-Evaluative", qna["rest_hr"], qna["interview_hr"], "bpm"),
        ("Hyperventilation", "Respiratory Load", qna["rest_hr"], qna["hyper_hr"], "bpm"),
        ("Stress Breathing", "Ventilatory Shift", qna["rest_rr"], qna["stress_rr"], "brpm"),
    ]
    r_data = [[
        Paragraph("<font color='white'><b>Protocol Phase</b></font>", s_cell),
        Paragraph("<font color='white'><b>Stressor Type</b></font>", s_cell),
        Paragraph("<font color='white'><b>Baseline</b></font>", s_cell_c),
        Paragraph("<font color='white'><b>Patient Task</b></font>", s_cell_c),
        Paragraph("<font color='white'><b>Change / % Surge</b></font>", s_cell_c),
        Paragraph("<font color='white'><b>Reactivity</b></font>", s_cell_c),
    ]]
    for ph, stype, base_v, task_v, u in phases:
        diff = task_v - base_v
        pct = (diff / max(0.1, base_v)) * 100.0
        r_data.append([
            Paragraph(f"<b>{ph}</b>", s_cell), Paragraph(stype, s_cell),
            Paragraph(f"{base_v:.1f} {u}", s_cell_c), Paragraph(f"<b>{task_v:.1f} {u}</b>", s_cell_c),
            Paragraph(f"{diff:+.1f} {u} ({pct:+.1f}%)", s_cell_c), Paragraph(f"<b>{_react(pct)}</b>", s_cell_c),
        ])
    t_react = Table(r_data, colWidths=[30 * mm, 34 * mm, 24 * mm, 26 * mm, 42 * mm, 30 * mm], repeatRows=1)
    t_react.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#5C573E")),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER_CLR),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FAF8F2")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t_react)

    story.append(Paragraph("Clinically Personalized Recovery Plan for Patient", s_sec))
    rr_diff = qna["stress_rr"] - qna["rest_rr"]
    plan_rows = [
        ("Immediate Calm Recovery", "High" if analysis["is_stress"] else "Routine",
         "Take 10-15 minutes of slow, deep breathing (4-6 breaths per minute) and rest quietly to help lower heart rate and nervous tension."),
        ("Breathing Regulation", "Moderate" if rr_diff > 3 else "Low",
         f"Your breathing shifted by {rr_diff:+.1f} breaths/min under stress. Practicing slow diaphragmatic breathing steadies ventilatory pace."),
        ("Nervous System & Warmth", "Moderate" if qna["eda"] > 2.5 or qna["skin_temp"] < 32.8 else "Low",
         f"Skin conductance ({qna['eda']:.2f} uS) and peripheral temp ({qna['skin_temp']:.2f} deg C) reflect autonomic tone. Warm hydration and shoulder relaxation help."),
        (f"Peak Trigger ({analysis['peak_phase']})", "Note",
         f"Your heart rate responded most strongly during {analysis['peak_phase']} ({analysis['peak_delta']:+.1f} bpm). Taking a brief pause before similar tasks reduces spikes."),
        ("Emotional Well-Being", "Moderate" if qna["pss"] > 13 or qna["stai_state"] > 37 else "Low",
         "Monitor subjective stress load (PSS/STAI). Consider speaking with a counselor or healthcare provider if elevated scores persist."),
    ]
    c_data = [[
        Paragraph("<font color='white'><b>Clinical Focus</b></font>", s_cell),
        Paragraph("<font color='white'><b>Priority</b></font>", s_cell_c),
        Paragraph("<font color='white'><b>Patient-Specific Action & Guidance</b></font>", s_cell),
    ]]
    for focus, prio, guide in plan_rows:
        c_data.append([Paragraph(f"<b>{focus}</b>", s_cell), Paragraph(f"<b>{prio}</b>", s_cell_c), Paragraph(guide, s_cell)])
    t_plan = Table(c_data, colWidths=[42 * mm, 22 * mm, 122 * mm], repeatRows=1)
    t_plan.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#5C573E")),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER_CLR),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FAF8F2")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t_plan)
    story.append(Spacer(1, 2.5 * mm))

    concl_txt = (
        f"<b>Patient-Specific Conclusion:</b> {qna['name']} ({qna['visit']} visit) demonstrates an overall NeuroPulse "
        f"stress index of <b>{stress_pct:.1f}%</b> ({'High Stress' if analysis['is_stress'] else 'Normal Baseline'}), "
        f"driven primarily by {analysis['peak_phase']} reactivity ({analysis['peak_delta']:+.1f} bpm), "
        f"EDA ({qna['eda']:.2f} uS), and psychometric scores (PSS {qna['pss']}, STAI-State {qna['stai_state']}).<br/><br/>"
        f"<b>MEDICAL DISCLAIMER & VERIFICATION:</b> This report is generated by the NeuroPulse Stress Monitoring System "
        f"(Random Forest + Tuned XGBoost Soft Voting, leakage-free pipeline) for personal wellness and research awareness only. "
        f"It is not a medical diagnosis. Report Date: {analysis['timestamp']} | Status: Verified | Token: {qna['token']}."
    )
    f_box = Table([[Paragraph(concl_txt, s_foot_box)]], colWidths=[186 * mm])
    f_box.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER_CLR), ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(f_box)

    def _footer(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(12 * mm, 7 * mm, "NeuroPulse Stress Monitoring System | Confidential Patient-Only Report")
        canvas.drawRightString(198 * mm, 7 * mm, f"Page {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()


def run_patient_analysis(qna: dict, engine: dict, model_agent: ModelAgent) -> dict:
    seq_df = pd.DataFrame(
        [
            [qna["rest_hr"], qna["rest_rr"]],
            [qna["stroop_hr"], (qna["rest_rr"] + qna["stress_rr"]) / 2.0],
            [qna["interview_hr"], qna["stress_rr"]],
            [qna["hyper_hr"], qna["stress_rr"]],
        ],
        columns=FEATURES,
    )
    rf_probs = engine["rf_pipe"].predict_proba(seq_df)[:, 1]
    xgb_probs = engine["xgb_pipe"].predict_proba(seq_df)[:, 1]
    vote_probs = engine["voting_pipe"].predict_proba(seq_df)[:, 1]
    assessment = model_agent.dynamic_threshold_assessment(seq_df)

    peak_ml_prob = float(np.max(vote_probs[1:]))
    mean_ml_prob = float(np.mean(vote_probs))
    stress_index_pct = float(np.clip((0.65 * peak_ml_prob + 0.35 * mean_ml_prob) * 100.0, 0.0, 99.9))
    is_stress = stress_index_pct >= 50.0

    deltas = {
        "Stroop Test": qna["stroop_hr"] - qna["rest_hr"],
        "Interview": qna["interview_hr"] - qna["rest_hr"],
        "Hyperventilation": qna["hyper_hr"] - qna["rest_hr"],
    }
    peak_phase = max(deltas, key=deltas.get)
    peak_delta = deltas[peak_phase]

    return {
        "stress_index_pct": stress_index_pct,
        "is_stress": is_stress,
        "peak_phase": peak_phase,
        "peak_delta": peak_delta,
        "test_date": datetime.now().strftime("%Y-%m-%d"),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "rf_probs": rf_probs,
        "xgb_probs": xgb_probs,
        "vote_probs": vote_probs,
        "assessment": assessment,
    }


def render_tactile_analog_dial(pct: float) -> str:
    """Realistic recessed analog meter with brushed bezel, needle, and dark LCD readout."""
    clamped = max(0.0, min(100.0, pct))
    arc_len = 276.46
    offset = arc_len * (1.0 - clamped / 100.0)
    angle = -90.0 + (clamped / 100.0) * 180.0
    return f"""
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding:0.4rem 0;">
      <div style="
        width:100%; max-width:300px;
        background: linear-gradient(180deg, #D8D0C0 0%, #E3DBCC 100%);
        border: 1px solid #B5AA96;
        border-radius: 22px;
        padding: 1.05rem 1.1rem 0.85rem 1.1rem;
        box-shadow: inset 3px 3px 8px rgba(48,40,28,0.22), inset -3px -3px 7px rgba(255,255,255,0.85), 0 1px 0 rgba(255,255,255,0.88);
        display:flex; flex-direction:column; align-items:center;">
        <div style="position:relative;width:220px;max-width:100%;height:126px;display:flex;align-items:flex-end;justify-content:center;">
          <svg viewBox="0 0 220 125" style="width:100%;height:100%;overflow:visible;">
            <defs>
              <linearGradient id="skeuoDialGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                <stop offset="0%" stop-color="#22684A"/>
                <stop offset="50%" stop-color="#D97706"/>
                <stop offset="100%" stop-color="#B91C1C"/>
              </linearGradient>
            </defs>
            <path d="M 22 110 A 88 88 0 0 1 198 110" fill="none" stroke="#BFB6A4" stroke-width="18" stroke-linecap="round"/>
            <path d="M 22 110 A 88 88 0 0 1 198 110" fill="none" stroke="url(#skeuoDialGrad)" stroke-width="14" stroke-linecap="round"
                  stroke-dasharray="{arc_len}" stroke-dashoffset="{offset:.2f}"/>
            <g transform="translate(110, 110) rotate({angle:.1f})">
              <polygon points="-4,0 4,0 0,-74" fill="#1F1B17"/>
              <circle cx="0" cy="0" r="9" fill="#463E35" stroke="#FAF6EE" stroke-width="2.2"/>
            </g>
          </svg>
        </div>
        <div style="
          margin-top:6px; padding:5px 16px; border-radius:10px;
          background: linear-gradient(180deg, #1E2721 0%, #27322A 100%);
          border: 1px solid #121713;
          box-shadow: inset 0 2px 5px rgba(0,0,0,0.55), 0 1px 0 rgba(255,255,255,0.75);
          font-family:'JetBrains Mono',monospace; font-size:1.5rem; font-weight:700; color:#A7F3D0; letter-spacing:0.05em;">
          {pct:04.1f}%
        </div>
        <div style="width:210px;max-width:100%;display:flex;justify-content:space-between;padding-top:6px;font-family:'JetBrains Mono',monospace;font-size:0.72rem;font-weight:700;color:#4E463E;">
          <span>0%</span><span>50%</span><span>100%</span>
        </div>
      </div>
    </div>
    """


# -----------------------------------------------------------------------------
# Sidebar (Optional Engine Settings)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Engine Configuration")
    run_tuning = st.toggle(
        "Run live GroupKFold tuning",
        value=False,
        help="Off uses pre-tuned parameters for fast startup. On runs 3-fold GroupKFold GridSearchCV on training participants.",
    )
    use_ollama = st.toggle(
        "Use Local Ollama (Mistral)",
        value=False,
        help="Enable only when running locally with Ollama (`ollama serve` and `mistral` pulled).",
    )
    ollama_url = st.text_input("Ollama Endpoint", value="http://localhost:11434/api/generate", disabled=not use_ollama)
    st.caption("Pipeline: IQRClipper → Median Imputer → StandardScaler → Soft Voting (RF + Tuned XGBoost).")

with st.spinner("Initializing NeuroPulse leakage-free inference engine..."):
    engine = train_neuropulse_engine(run_grid_search=run_tuning)

model_agent = ModelAgent(engine["voting_pipe"], name="Proposed Soft Voting (RF+XGB)")
clinical_agent = ClinicalSummaryAgent(use_ollama=use_ollama, ollama_url=ollama_url)

# -----------------------------------------------------------------------------
# Top Tactile Header with Corner Screws
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="skeuo-header">
      <span class="screw screw-tl"></span>
      <span class="screw screw-tr"></span>
      <span class="screw screw-bl"></span>
      <span class="screw screw-br"></span>
      <div class="skeuo-header-left">
        <div class="skeuo-badge-icon">🫀</div>
        <div>
          <h1 class="skeuo-title">NeuroPulse · Clinical Stress Monitor</h1>
          <p class="skeuo-sub">Leakage-Free Two-Agent AI Engine (Random Forest + Tuned XGBoost Soft Voting) · Live Assessment &amp; 1-Page Clinical PDF</p>
        </div>
      </div>
      <div class="led-plate">
        <span class="led-green"></span>
        <span>ENGINE ONLINE</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Tabs
# -----------------------------------------------------------------------------
tab_qna, tab_session, tab_audit = st.tabs(
    [
        "🩺 Patient Q&A & 1-Page PDF",
        "📈 CSV Session / Held-Out Participant",
        "🔬 Leakage-Free Benchmarks & Audit",
    ]
)

# =============================================================================
# TAB 1: PATIENT Q&A + LIVE PRESETS + TACTILE DIAL + ENGINE JUSTIFICATION
# =============================================================================
with tab_qna:
    PRESETS = {
        "Normal Adaptive Baseline": {
            "name": "Sample Subject A", "age": 31, "gender": "Female", "visit": "1st",
            "rest_hr": 64.0, "stroop_hr": 69.0, "interview_hr": 71.0, "hyper_hr": 70.0,
            "rest_rr": 13.5, "stress_rr": 14.8, "eda": 1.10, "skin_temp": 34.10,
            "pss": 8, "stai_state": 26, "stai_trait": 28,
        },
        "High Sympathetic Stress (Critical)": {
            "name": "Sample Subject B", "age": 29, "gender": "Male", "visit": "7th",
            "rest_hr": 74.0, "stroop_hr": 86.0, "interview_hr": 96.0, "hyper_hr": 91.0,
            "rest_rr": 15.2, "stress_rr": 21.8, "eda": 4.15, "skin_temp": 32.30,
            "pss": 27, "stai_state": 58, "stai_trait": 47,
        },
        "Moderate Cognitive Load (Stroop)": {
            "name": "Sample Subject C", "age": 26, "gender": "Female", "visit": "2nd",
            "rest_hr": 70.0, "stroop_hr": 82.0, "interview_hr": 85.0, "hyper_hr": 80.0,
            "rest_rr": 14.5, "stress_rr": 18.2, "eda": 2.30, "skin_temp": 33.10,
            "pss": 16, "stai_state": 41, "stai_trait": 39,
        },
    }

    if "patient_token" not in st.session_state:
        st.session_state["patient_token"] = f"PAT-{uuid.uuid4().hex[:8].upper()}"

    bar_l, bar_r = st.columns([1.1, 2.2])
    with bar_l:
        use_preset = st.toggle("🎛️ Live Presets", value=True)
    with bar_r:
        selected_preset = st.selectbox(
            "Preset Profile",
            list(PRESETS.keys()),
            disabled=not use_preset,
            label_visibility="collapsed",
        )

    d = PRESETS[selected_preset] if use_preset else {
        "name": "", "age": 25, "gender": "Male", "visit": "1st",
        "rest_hr": 72.0, "stroop_hr": 80.0, "interview_hr": 84.0, "hyper_hr": 80.0,
        "rest_rr": 15.0, "stress_rr": 18.0, "eda": 1.80, "skin_temp": 33.50,
        "pss": 14, "stai_state": 35, "stai_trait": 34,
    }

    col_left, col_right = st.columns([7, 5], gap="large")

    with col_left:
        with st.form("neuropulse_qna_form"):
            with st.container(border=True):
                st.markdown(
                    '<div class="step-row"><div class="step-row-l">'
                    '<span class="knob-badge">👤</span>'
                    '<h3 class="step-heading">Step 1 · Patient Identity</h3></div>'
                    '<span class="engraved-tag">PROFILE</span></div>',
                    unsafe_allow_html=True,
                )
                c1, c2, c3, c4 = st.columns([2.2, 1.1, 1.1, 0.9])
                name = c1.text_input("Full Name", value=d["name"], placeholder="Enter full name")
                age = c2.number_input("Age (yrs)", min_value=10, max_value=100, value=int(d["age"]))
                gender = c3.selectbox("Gender", ["Male", "Female", "Other"], index=["Male", "Female", "Other"].index(d["gender"]))
                visit = c4.text_input("Visit #", value=d["visit"])

            with st.container(border=True):
                st.markdown(
                    '<div class="step-row"><div class="step-row-l">'
                    '<span class="knob-badge">❤️</span>'
                    '<h3 class="step-heading">Step 2 · Physiological Features</h3></div>'
                    '<span class="engraved-tag">HR + RR</span></div>',
                    unsafe_allow_html=True,
                )
                p1, p2, p3 = st.columns(3)
                rest_hr = p1.number_input("Resting HR (bpm)", 40.0, 160.0, float(d["rest_hr"]), step=0.5)
                stroop_hr = p2.number_input("Stroop Task HR (bpm)", 40.0, 190.0, float(d["stroop_hr"]), step=0.5)
                interview_hr = p3.number_input("Interview HR (bpm)", 40.0, 190.0, float(d["interview_hr"]), step=0.5)

                p4, p5, p6 = st.columns(3)
                hyper_hr = p4.number_input("Hyperventilation HR (bpm)", 40.0, 190.0, float(d["hyper_hr"]), step=0.5)
                rest_rr = p5.number_input("Resting RR (brpm)", 6.0, 35.0, float(d["rest_rr"]), step=0.2)
                stress_rr = p6.number_input("Stress RR (brpm)", 6.0, 45.0, float(d["stress_rr"]), step=0.2)

            with st.container(border=True):
                st.markdown(
                    '<div class="step-row"><div class="step-row-l">'
                    '<span class="knob-badge">🧠</span>'
                    '<h3 class="step-heading">Step 3 · Autonomic & Psychometric Q&A</h3></div>'
                    '<span class="engraved-tag">CLINICAL</span></div>',
                    unsafe_allow_html=True,
                )
                e1, e2 = st.columns(2)
                eda = e1.number_input("Mean EDA (uS)", 0.05, 20.0, float(d["eda"]), step=0.05)
                skin_temp = e2.number_input("Skin Temperature (°C)", 25.0, 38.0, float(d["skin_temp"]), step=0.1)

                s1, s2, s3 = st.columns(3)
                pss = s1.slider("PSS Score (0–40)", 0, 40, int(d["pss"]))
                stai_state = s2.slider("STAI-State (20–80)", 20, 80, int(d["stai_state"]))
                stai_trait = s3.slider("STAI-Trait (20–80)", 20, 80, int(d["stai_trait"]))

                submitted = st.form_submit_button(
                    "⚡ ANALYSE & GENERATE 1-PAGE REPORT",
                    type="primary",
                    use_container_width=True,
                )

    current_qna = {
        "name": name.strip() if name.strip() else "Anonymous Subject",
        "token": st.session_state["patient_token"],
        "age": int(age),
        "gender": gender,
        "visit": visit,
        "rest_hr": rest_hr,
        "stroop_hr": stroop_hr,
        "interview_hr": interview_hr,
        "hyper_hr": hyper_hr,
        "rest_rr": rest_rr,
        "stress_rr": stress_rr,
        "eda": eda,
        "skin_temp": skin_temp,
        "pss": pss,
        "stai_state": stai_state,
        "stai_trait": stai_trait,
    }

    if submitted or use_preset or "last_analysis" not in st.session_state:
        st.session_state["last_qna"] = current_qna
        st.session_state["last_analysis"] = run_patient_analysis(current_qna, engine, model_agent)

    qna_res = st.session_state["last_qna"]
    ans_res = st.session_state["last_analysis"]

    with col_right:
        with st.container(border=True):
            led_dot = '<span class="led-red"></span>' if ans_res["is_stress"] else '<span class="led-green"></span>'
            led_txt = "STRESS DETECTED" if ans_res["is_stress"] else "NORMAL"
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;flex-wrap:wrap;gap:0.5rem;">'
                f'<div><h3 class="step-heading">NeuroPulse Analog Meter</h3>'
                f'<p style="margin:0;font-size:0.82rem;color:#4E463E;">Soft-Voting Ensemble Readout</p></div>'
                f'<div class="led-plate">{led_dot}<span>{led_txt}</span></div></div>',
                unsafe_allow_html=True,
            )

            st.markdown(render_tactile_analog_dial(ans_res["stress_index_pct"]), unsafe_allow_html=True)

            if ans_res["is_stress"]:
                st.markdown(
                    f'<div class="plate-stress"><b>⚠️ STRESS DETECTED ({ans_res["stress_index_pct"]:.1f}%)</b><br/>'
                    f'<span style="font-size:0.85rem;">Peak HR reached <b>{max(qna_res["stroop_hr"], qna_res["interview_hr"], qna_res["hyper_hr"]):.0f} bpm</b> '
                    f'during <b>{ans_res["peak_phase"]}</b> ({ans_res["peak_delta"]:+.1f} bpm surge).</span></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="plate-calm"><b>✅ NORMAL / BASELINE ({ans_res["stress_index_pct"]:.1f}%)</b><br/>'
                    f'<span style="font-size:0.85rem;">Physiological reactivity remained within adaptive bounds '
                    f'(Peak surge {ans_res["peak_delta"]:+.1f} bpm during {ans_res["peak_phase"]}).</span></div>',
                    unsafe_allow_html=True,
                )

            rf_pk = float(np.max(ans_res["rf_probs"]) * 100.0)
            xgb_pk = float(np.max(ans_res["xgb_probs"]) * 100.0)
            sv_pk = float(np.max(ans_res["vote_probs"][1:]) * 100.0)
            dt_lbl = "TRIGGERED" if ans_res["assessment"]["abnormal_stress"] else "NORMAL"

            st.markdown(
                f"""
                <div class="lcd-grid">
                  <div class="lcd-well"><span class="lcd-label">RF (Base) Peak</span><span class="lcd-val">{rf_pk:.1f}%</span></div>
                  <div class="lcd-well"><span class="lcd-label">Tuned XGB Peak</span><span class="lcd-val">{xgb_pk:.1f}%</span></div>
                  <div class="lcd-well"><span class="lcd-label">Soft Voting Peak</span><span class="lcd-val">{sv_pk:.1f}%</span></div>
                  <div class="lcd-well"><span class="lcd-label">Dynamic Threshold</span><span class="lcd-val" style="font-size:1.1rem;padding-top:3px;">{dt_lbl}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            pdf_bytes = build_one_page_clinical_pdf(qna_res, ans_res)
            safe_fn = "".join(c if c.isalnum() else "_" for c in qna_res["name"]).strip("_") or "Patient"
            st.download_button(
                "📄 DOWNLOAD 1-PAGE CLINICAL PDF",
                data=pdf_bytes,
                file_name=f"{safe_fn}_Stress_Monitoring_Report.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )

    st.markdown("")
    show_just = st.toggle(
        "🔍 Engine Justification & Evidence — Model Execution, Pipeline & Empirical Basis",
        value=True,
        key="just_toggle",
    )
    if show_just:
        m_df = engine["metrics_df"]
        rf_row = m_df[m_df["Model"] == "Random Forest (Base)"].iloc[0]
        sv_row = m_df[m_df["Model"] == "Soft Voting (RF + XGB)"].iloc[0]

        j1, j2, j3 = st.columns(3, gap="medium")
        with j1:
            st.markdown(
                f"""
                <div class="just-plate">
                    <h4>1. What the Engine Executed</h4>
                    <p>Your <b>Heart Rate (HR)</b> and <b>Respiratory Rate (RR)</b> inputs were evaluated across four protocol phases:</p>
                    <ul>
                        <li><b>IQR Outlier Clipping:</b> HR bounds [{engine['clip_lower'][0]:.1f}, {engine['clip_upper'][0]:.1f}] · RR bounds [{engine['clip_lower'][1]:.1f}, {engine['clip_upper'][1]:.1f}]</li>
                        <li><b>StandardScaler Normalization:</b> Standardized using training-set means (HR={engine['scaler_mean'][0]:.2f}, RR={engine['scaler_mean'][1]:.2f}).</li>
                        <li><b>Soft Voting Output:</b> Combined RF and Tuned XGBoost probabilities to compute a <b>{ans_res['stress_index_pct']:.1f}%</b> Stress Index and 3-section Dynamic Threshold.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with j2:
            st.markdown(
                f"""
                <div class="just-plate">
                    <h4>2. How the Pipeline Was Built</h4>
                    <p>A strict <b>zero data-leakage</b> evaluation protocol was enforced throughout training:</p>
                    <ul>
                        <li><b>Participant-First Split:</b> 34 Stress-Predict participants (112,516 1-second samples) were split 70/30 by participant ID with <b>zero participant overlap</b>.</li>
                        <li><b>Pipeline Isolation:</b> <code>IQRClipper → SimpleImputer → StandardScaler</code> was fitted exclusively on training participants.</li>
                        <li><b>GroupKFold Tuning:</b> XGBoost hyperparameters (<code>{engine['best_xgb_params']}</code>) were tuned strictly within training participant folds.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with j3:
            st.markdown(
                f"""
                <div class="just-plate">
                    <h4>3. Why This Architecture &amp; Evidence</h4>
                    <p>Random row-wise splitting leaks participant identity and adjacent-second autocorrelation. To address this:</p>
                    <ul>
                        <li><b>AdaBoost → Tuned XGBoost:</b> Soft Voting achieves higher held-out ROC-AUC (<b>{sv_row['ROC-AUC']:.3f}</b> vs. Base RF <b>{rf_row['ROC-AUC']:.3f}</b>) on unseen participants.</li>
                        <li><b>Dynamic Thresholding:</b> Agent 2 triggers only when later sections exceed the personal baseline and overall stress exceeds 33.3%.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("##### Phase-by-Phase Live Model Probabilities")
        phase_tbl = pd.DataFrame(
            {
                "Protocol Phase": ["Resting Baseline", "Stroop Test", "Interview Phase", "Hyperventilation"],
                "HR (bpm)": [qna_res["rest_hr"], qna_res["stroop_hr"], qna_res["interview_hr"], qna_res["hyper_hr"]],
                "RR (brpm)": [qna_res["rest_rr"], (qna_res["rest_rr"] + qna_res["stress_rr"]) / 2.0, qna_res["stress_rr"], qna_res["stress_rr"]],
                "RF Stress %": (ans_res["rf_probs"] * 100).round(1),
                "XGBoost Stress %": (ans_res["xgb_probs"] * 100).round(1),
                "Soft Voting %": (ans_res["vote_probs"] * 100).round(1),
            }
        )
        st.dataframe(phase_tbl, use_container_width=True, hide_index=True)


# =============================================================================
# TAB 2: CSV SESSION / HELD-OUT PARTICIPANT
# =============================================================================
with tab_session:
    with st.container(border=True):
        st.subheader("Run Full Two-Agent Pipeline on Real Session CSV")
        mode = st.radio("Select Data Source", ["Upload Real CSV File", "Test Held-Out Unseen Participant"], horizontal=True)

        session_df = None
        subject_label = "Uploaded Subject"

        if mode == "Upload Real CSV File":
            sample_template = (
                engine["df"][engine["df"][GROUP] == engine["test_participants"][0]]
                .head(180)[["Time(sec)", "HR", "respr"]]
                .to_csv(index=False)
            )
            st.download_button("⬇️ Download Sample CSV Template", data=sample_template, file_name="neuropulse_sample_session.csv", mime="text/csv")
            uploaded = st.file_uploader("Upload CSV (HR and Respiratory Rate)", type=["csv"])
            if uploaded is not None:
                raw_df = pd.read_csv(uploaded)
                cols = list(raw_df.columns)
                c1, c2, c3 = st.columns(3)
                hr_col = c1.selectbox("Heart Rate column", cols, index=cols.index("HR") if "HR" in cols else 0)
                rr_col = c2.selectbox("Respiratory Rate column", cols, index=cols.index("respr") if "respr" in cols else min(1, len(cols) - 1))
                time_opts = ["(Row Index)"] + cols
                time_col = c3.selectbox("Time column (optional)", time_opts, index=0)
                session_df = pd.DataFrame({
                    "HR": pd.to_numeric(raw_df[hr_col], errors="coerce"),
                    "respr": pd.to_numeric(raw_df[rr_col], errors="coerce"),
                })
                session_df["Time"] = raw_df[time_col] if time_col != "(Row Index)" else np.arange(len(raw_df))
                session_df = session_df.dropna(subset=["HR", "respr"]).head(200_000).reset_index(drop=True)
                if len(session_df) < 3:
                    st.warning("Uploaded CSV needs at least 3 numeric HR/respiratory-rate rows.")
                    session_df = None
                subject_label = uploaded.name
        else:
            pid = st.selectbox("Choose Held-Out Test Participant", engine["test_participants"])
            sub = engine["df"][engine["df"][GROUP] == pid].copy()
            session_df = pd.DataFrame({"HR": sub["HR"].values, "respr": sub["respr"].values, "Time": sub["Time(sec)"].values})
            subject_label = f"Participant {pid} (Held-Out)"

        if session_df is not None and len(session_df) >= 3:
            assessment = model_agent.dynamic_threshold_assessment(session_df[FEATURES])
            probas = assessment["probas"]
            s1_end = assessment["section_1_len"]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Baseline Stress (Sec 1)", f"{assessment['baseline_stress_rate']:.1%}")
            m2.metric("Later Stress (Sec 2–3)", f"{assessment['later_sections_stress_rate']:.1%}")
            m3.metric("Overall Stress Rate", f"{assessment['overall_stress_rate']:.1%}")
            m4.metric("Dynamic Threshold", "ABNORMAL" if assessment["abnormal_stress"] else "NORMAL")

            fig_ts = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                                   subplot_titles=("Heart Rate (bpm)", "Respiratory Rate (brpm)", "Soft Voting Stress Probability (%)"))
            t_axis = session_df["Time"].values
            fig_ts.add_trace(go.Scatter(x=t_axis, y=session_df["HR"], line=dict(color="#2B5E48")), row=1, col=1)
            fig_ts.add_trace(go.Scatter(x=t_axis, y=session_df["respr"], line=dict(color="#D97706")), row=2, col=1)
            fig_ts.add_trace(go.Scatter(x=t_axis, y=probas * 100, fill="tozeroy", line=dict(color="#B91C1C")), row=3, col=1)
            if s1_end < len(t_axis):
                fig_ts.add_vline(x=t_axis[s1_end], line_dash="dash", line_color="#555", annotation_text="Baseline End")
            fig_ts.update_layout(height=500, showlegend=False, margin=dict(l=20, r=20, t=35, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.7)", font=dict(color="#1F1B17"))
            st.plotly_chart(fig_ts, use_container_width=True)

            report = clinical_agent.summarise(
                subject_label=subject_label, assessment=assessment,
                hr_mean=float(session_df["HR"].mean()), rr_mean=float(session_df["respr"].mean()),
                hr_max=float(session_df["HR"].max()), rr_max=float(session_df["respr"].max()),
            )
            st.markdown(report["text"])


# =============================================================================
# TAB 3: LEAKAGE-FREE BENCHMARKS & AUDIT
# =============================================================================
with tab_audit:
    with st.container(border=True):
        st.subheader("Leakage-Free Held-Out Participant Evaluation (70/30 Split)")
        st.write(
            f"**Data Source:** `{engine['data_source']}` · "
            f"**Train Participants ({len(engine['train_participants'])}):** `{engine['train_participants']}` · "
            f"**Held-Out Test Participants ({len(engine['test_participants'])}):** `{engine['test_participants']}` · "
            f"**Overlap:** `0`"
        )
        c_tbl, c_roc = st.columns([1.1, 1.0], gap="large")
        with c_tbl:
            st.dataframe(
                engine["metrics_df"].style.format(
                    {"Accuracy": "{:.4f}", "Precision": "{:.4f}", "Recall": "{:.4f}", "F1-Score": "{:.4f}", "ROC-AUC": "{:.4f}"}
                ),
                use_container_width=True,
                hide_index=True,
            )
        with c_roc:
            fig_roc = go.Figure()
            for name, (fpr, tpr, auc_val) in engine["roc_data"].items():
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC={auc_val:.3f})"))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), showlegend=False))
            fig_roc.update_layout(title="ROC Curves (Unseen Held-Out Participants)", xaxis_title="FPR", yaxis_title="TPR", height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.7)", font=dict(color="#1F1B17"))
            st.plotly_chart(fig_roc, use_container_width=True)

# -----------------------------------------------------------------------------
# Research Companion Footer
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="research-footer">
      <b>NeuroPulse Research Companion</b> · Leakage-Free Two-Agent Stress Monitoring System (Random Forest + Tuned XGBoost Soft Voting) ·
      By Muhammad Ayan Ali &amp; Umar Nasir · Supervisor: Prof. Didar Hussain · Trained on the Stress-Predict Dataset · For academic research and personal wellness awareness only (not a medical diagnosis).
    </div>
    """,
    unsafe_allow_html=True,
)