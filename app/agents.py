"""
NeuroPulse AI — base-paper-aligned two-agent core.

Same stack as Iqbal, Curry & Ullah (2026), *Agentic AI System for Stress
Monitoring: A Multi-agent Healthcare Crew*:

- Real Stress-Predict HR/respiratory-rate dataset:
  https://github.com/italha-d/Stress-Predict-Dataset
  (snapshot f49d2eae603f90c3f0140fbbbae7c0480d651023,
  Processed_data/Improved_All_Combined_hr_rsp_binary.csv)
- Two primary agents: Model Agent and Clinical Summary Agent
- scikit-learn Random Forest (n_estimators=100, random_state=42) and
  AdaBoost. The paper reports AdaBoost n_estimators=50,000; that exact
  setting is selectable, while the practical default AdaBoost option is
  200 depth-2 trees and is labelled as adapted (50,000 may be very slow).
- Dynamic 3-section threshold triggering the Clinical Summary Agent
- Matplotlib/Seaborn charts, ReportLab PDF
- Clinical Summary Agent calls local Ollama Mistral
  (http://localhost:11434/api/generate, model "mistral") for an
  approximately 1000-word report, with a clearly labelled
  structured-template fallback only if Ollama is offline/unavailable.

Honest limits: pooled HR/RR models generalize poorly to unseen people
(checked held-out-participant RF accuracy 58.96%). Within-participant
results are personalized and must not be presented as new-person
performance. Research/monitoring only — not medical diagnosis.
No synthetic 600-participant data is used anywhere in this app.

User-preserved strategies (selectable, actual computed metrics only):
XGBoost, LightGBM, ExtraTrees, HistGradientBoosting, GridSearchCV tuning,
soft-voting and stacking ensembles, raw-vs-engineered causal-feature
ablation, 70/30 and 80/20 splits, and cross-validation reporting.
The user's NeuroPulse calm/private earthy design and executive/KPI/
pathology-style report language are preserved, adapted honestly to
HR/RR only — no EDA, temperature, PSS, or STAI values are invented for
this real dataset. Metrics are never hard-coded or inflated to beat the
base paper by a target margin; the app reports what it computes.
"""
from __future__ import annotations

import base64
import io
import os
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - requirements installs it
    XGBClassifier = None  # type: ignore

try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover - requirements installs it
    LGBMClassifier = None  # type: ignore

DATASET_URL = "https://github.com/italha-d/Stress-Predict-Dataset"
DATASET_SNAPSHOT = "f49d2eae603f90c3f0140fbbbae7c0480d651023"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "mistral")
FEATURES = ["HR", "respr"]
REQUIRED_COLUMNS = ["Participant", "HR", "respr", "Time(sec)", "Label"]

# User-preserved NeuroPulse calm/private earthy design language.
DESIGN = {
    "cream": "#FAF6EF", "beige": "#F2E9DB", "forest": "#213B30",
    "sage": "#4E6E58", "olive": "#738257", "terracotta": "#C2704E",
    "brown": "#6B5647", "crimson": "#A63A32", "amber": "#B07A2A",
    "ink": "#26221E", "muted": "#7E7268", "border": "#DED2C0",
}

# Test-only speed override. Defaults remain the base-paper/practical settings.
_FAST = os.environ.get("NEUROPULSE_TEST_FAST") == "1"

MODEL_OPTIONS = {
    "rf100": "Random Forest — base paper (n_estimators=100, random_state=42)",
    "ada200": "AdaBoost — practical adapted (200 depth-2 trees; NOT the paper's 50,000)",
    "ada50000": "AdaBoost — base paper exact setting (n_estimators=50,000, random_state=42; may be very slow)",
    "xgb": "XGBoost — my strategy (tuned defaults, random_state=42)",
    "xgb_grid": "XGBoost + GridSearchCV — my tuning strategy",
    "lgbm": "LightGBM — my strategy",
    "extra_trees": "ExtraTrees — my strategy",
    "hist_gb": "HistGradientBoosting — my strategy",
    "soft_voting": "Soft Voting Ensemble — my strategy (RF + XGBoost + LightGBM + AdaBoost)",
    "stacking": "Stacking Ensemble — my strategy (RF + XGBoost + LightGBM -> Logistic Regression)",
}

# Primary model can be changed here later once honest benchmark results are
# finalised. It is deliberately NOT chosen to hit a target margin.
PRIMARY_MODEL_KEY = "rf100"
PRIMARY_FEATURE_MODE = "raw"  # base-paper HR/RR; "engineered" is my strategy

FEATURE_MODES = {
    "raw": "Raw HR + RR only — base paper",
    "engineered": "Engineered causal rolling/delta HR/RR features — my strategy",
}

SPLIT_OPTIONS = {
    "70_30": "70/30 train/test — my workflow + base-paper-style reporting",
    "80_20": "80/20 train/test — my workflow",
}


def _xgb(**overrides):
    if XGBClassifier is None:
        raise ImportError("xgboost is not installed; run: pip install -r requirements.txt")
    params = dict(
        n_estimators=20 if _FAST else 300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    params.update(overrides)
    return XGBClassifier(**params)


def _lgbm(**overrides):
    if LGBMClassifier is None:
        raise ImportError("lightgbm is not installed; run: pip install -r requirements.txt")
    params = dict(
        n_estimators=20 if _FAST else 300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1,
        n_jobs=-1,
    )
    params.update(overrides)
    return LGBMClassifier(**params)


def _rf():
    return RandomForestClassifier(
        n_estimators=10 if _FAST else 100, random_state=42, n_jobs=-1
    )


def _ada200():
    return AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=2, random_state=42),
        n_estimators=10 if _FAST else 200,
        learning_rate=0.5,
        random_state=42,
    )


def make_model(model_key: str):
    """Return an unfitted sklearn pipeline for the selected model option."""
    if model_key == "rf100":
        est = _rf()
    elif model_key == "ada200":
        est = _ada200()
    elif model_key == "ada50000":
        # Exact estimator count reported in the base paper. Other AdaBoost
        # settings were not fully specified there, so sklearn defaults are
        # used apart from random_state=42.
        est = AdaBoostClassifier(n_estimators=50_000, random_state=42)
    elif model_key == "xgb":
        est = _xgb()
    elif model_key == "xgb_grid":
        # My GridSearchCV tuning strategy. Small, honest grid; scoring by
        # F1 because stress is the minority class. CV is inside training.
        grid = (
            {"max_depth": [3], "learning_rate": [0.05], "n_estimators": [20]}
            if _FAST else
            {
                "max_depth": [3, 4, 5],
                "learning_rate": [0.03, 0.05],
                "n_estimators": [200, 300],
                "subsample": [0.85, 0.95],
            }
        )
        est = GridSearchCV(
            _xgb(), grid, cv=3, scoring="f1", n_jobs=-1, refit=True
        )
    elif model_key == "lgbm":
        est = _lgbm()
    elif model_key == "extra_trees":
        est = ExtraTreesClassifier(
            n_estimators=20 if _FAST else 300, random_state=42, n_jobs=-1
        )
    elif model_key == "hist_gb":
        est = HistGradientBoostingClassifier(
            max_iter=30 if _FAST else 300, learning_rate=0.05, random_state=42
        )
    elif model_key == "soft_voting":
        est = VotingClassifier(
            estimators=[
                ("rf", _rf()),
                ("xgb", _xgb()),
                ("lgbm", _lgbm()),
                ("ada", _ada200()),
            ],
            voting="soft",
            weights=[2, 3, 2, 1],
            n_jobs=-1,
        )
    elif model_key == "stacking":
        est = StackingClassifier(
            estimators=[("rf", _rf()), ("xgb", _xgb()), ("lgbm", _lgbm())],
            final_estimator=make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
            ),
            cv=2 if _FAST else 3,
            stack_method="predict_proba",
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model_key: {model_key}")
    return make_pipeline(SimpleImputer(strategy="median"), est)


def engineer_features(
    df: pd.DataFrame, feature_mode: str = "raw", group_col: Optional[str] = None
) -> tuple[np.ndarray, list[str]]:
    """
    Return model matrix + feature names.

    raw: HR + respiratory rate only (base paper).
    engineered: my causal rolling/delta strategy. Every engineered value
    at time t uses only samples up to and including t within the same
    participant/sequence, so future samples cannot leak into the past.
    """
    if feature_mode not in FEATURE_MODES:
        raise ValueError(f"Unknown feature_mode: {feature_mode}")
    if feature_mode == "raw":
        return df[FEATURES].to_numpy(dtype=float), list(FEATURES)

    windows = (5, 15, 30, 60)
    frames: list[pd.DataFrame] = []
    if group_col and group_col in df.columns:
        groups = [g for _, g in df.groupby(group_col, sort=False)]
    else:
        groups = [df]
    for grp in groups:
        out = pd.DataFrame(index=grp.index)
        out["HR"] = grp["HR"].astype(float)
        out["respr"] = grp["respr"].astype(float)
        for col in FEATURES:
            s = grp[col].astype(float)
            out[f"{col}_diff1"] = s.diff().fillna(0.0)
            for w in windows:
                roll = s.rolling(window=w, min_periods=1)
                mean = roll.mean()
                out[f"{col}_roll{w}_mean"] = mean
                out[f"{col}_roll{w}_std"] = roll.std().fillna(0.0)
                out[f"{col}_delta_roll{w}"] = s - mean
                out[f"{col}_pct_delta_roll{w}"] = (s - mean) / (mean.abs() + 1e-6)
            # Expanding personal baseline up to current sample (causal).
            exp_mean = s.expanding(min_periods=1).mean()
            out[f"{col}_delta_personal_baseline"] = s - exp_mean
        out["HR_x_RR"] = out["HR"] * out["respr"]
        out["HR_div_RR"] = out["HR"] / (out["respr"].abs() + 1e-6)
        frames.append(out)
    feats = pd.concat(frames).reindex(df.index)
    return feats.to_numpy(dtype=float), list(feats.columns)


def load_dataset(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return validate_dataset(df)


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required Stress-Predict columns {missing}. "
            f"Expected {REQUIRED_COLUMNS}."
        )
    out = df[REQUIRED_COLUMNS].copy()
    for col in REQUIRED_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["Participant", "Label"]).sort_values(
        ["Participant", "Time(sec)"]
    ).reset_index(drop=True)
    out["Participant"] = out["Participant"].astype(int)
    out["Label"] = out["Label"].astype(int)
    if not set(out["Label"].unique()).issubset({0, 1}):
        raise ValueError("Label must be binary: 0 = baseline/non-stress, 1 = stress.")
    return out


def parse_sequence_text(text: str) -> pd.DataFrame:
    """Parse pasted/uploaded HR,RR rows (header optional) into HR/respr."""
    rows: list[tuple[float, float]] = []
    for line in (text or "").strip().splitlines():
        parts = [p.strip() for p in line.replace(";", ",").replace("\t", ",").split(",")]
        if len(parts) == 1:
            parts = line.split()
        if len(parts) < 2:
            continue
        try:
            hr, rr = float(parts[0]), float(parts[1])
        except ValueError:
            continue  # header or non-numeric line
        rows.append((hr, rr))
    if len(rows) < 9:
        raise ValueError("Please provide at least 9 HR,RR rows so the 3-section threshold can be computed.")
    return pd.DataFrame(rows, columns=FEATURES)


def dynamic_threshold(pred: np.ndarray) -> dict[str, Any]:
    """
    Base-paper 3-section dynamic threshold, transparently adapted.

    The signal is split into three sections. The first section's predicted
    stress percentage is the personal baseline. The threshold is
    max(33.33%, baseline), matching the paper's 'more than one-third
    stressed' trigger while personalizing upward from section 1.
    A clinical summary is triggered when the remaining sections' stress
    percentage exceeds the threshold.
    """
    pred = np.asarray(pred, dtype=int)
    n = len(pred)
    if n < 3:
        raise ValueError("At least 3 samples are required for 3-section thresholding.")
    sections = np.array_split(pred, 3)
    section_pct = [round(float(s.mean() * 100), 2) if len(s) else 0.0 for s in sections]
    baseline_pct = section_pct[0]
    threshold_pct = round(max(33.33, baseline_pct), 2)
    remaining = np.concatenate(sections[1:]) if n > 1 else sections[0]
    remaining_pct = round(float(remaining.mean() * 100), 2)
    overall_pct = round(float(pred.mean() * 100), 2)
    return {
        "section_stress_pct": section_pct,
        "baseline_first_section_pct": baseline_pct,
        "dynamic_threshold_pct": threshold_pct,
        "remaining_sections_stress_pct": remaining_pct,
        "overall_predicted_stress_pct": overall_pct,
        "more_than_one_third_stressed": bool(overall_pct > 33.33),
        "report_triggered": bool(remaining_pct > threshold_pct),
        "rule": (
            "threshold = max(33.33%, first-section predicted stress %); "
            "trigger if remaining-sections predicted stress % > threshold"
        ),
    }


def _downsample(df: pd.DataFrame, prob: np.ndarray, max_points: int = 1200) -> dict[str, list]:
    idx = np.linspace(0, len(df) - 1, min(len(df), max_points)).astype(int)
    idx = np.unique(idx)
    out: dict[str, list] = {
        "index": idx.tolist(),
        "HR": [None if pd.isna(v) else round(float(v), 2) for v in df["HR"].to_numpy()[idx]],
        "respr": [round(float(v), 3) for v in df["respr"].to_numpy()[idx]],
        "prob_stress": [round(float(v), 4) for v in prob[idx]],
        "pred_label": [int(v >= 0.5) for v in prob[idx]],
    }
    if "Label" in df.columns:
        out["actual_label"] = [int(v) for v in df["Label"].to_numpy()[idx]]
    return out


@dataclass
class ModelAgent:
    """Primary Agent 1: preprocessing, classification, dynamic threshold."""

    model_key: str = PRIMARY_MODEL_KEY
    feature_mode: str = PRIMARY_FEATURE_MODE
    split: str = "70_30"
    model: Any = field(default=None, repr=False)
    trained_on: str = ""

    @property
    def label(self) -> str:
        return MODEL_OPTIONS[self.model_key]

    @property
    def test_size(self) -> float:
        return 0.20 if self.split == "80_20" else 0.30

    def train_test_participant(self, df: pd.DataFrame, participant: int) -> dict[str, Any]:
        """Within-participant train/test (70/30 or 80/20), predict full sequence."""
        grp = df[df["Participant"] == int(participant)].reset_index(drop=True)
        if len(grp) < 30 or grp["Label"].nunique() < 2:
            raise ValueError(f"Participant {participant} does not have enough labelled samples.")
        X, feature_names = engineer_features(grp, self.feature_mode)
        y = grp["Label"].to_numpy(dtype=int)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=self.test_size, stratify=y, random_state=42
        )
        self.model = make_model(self.model_key).fit(X_tr, y_tr)
        split_label = "80/20" if self.split == "80_20" else "70/30"
        self.trained_on = (
            f"within-participant {split_label} train split for participant {participant} "
            f"using {FEATURE_MODES[self.feature_mode]} "
            "(personalized; not unseen-person performance)"
        )
        test_prob = self.model.predict_proba(X_te)[:, 1]
        metrics = self._metrics(y_te, test_prob)
        full_prob = self.model.predict_proba(X)[:, 1]
        return self._result(
            grp, full_prob, metrics,
            mode="within_participant",
            participant=int(participant),
            actual=y,
            feature_names=feature_names,
        )

    def train_pooled_and_predict_sequence(
        self, train_df: pd.DataFrame, sequence: pd.DataFrame
    ) -> dict[str, Any]:
        """Train on all labelled real data; predict a new unlabelled sequence."""
        X, feature_names = engineer_features(
            train_df, self.feature_mode, group_col="Participant"
        )
        y = train_df["Label"].to_numpy(dtype=int)
        self.model = make_model(self.model_key).fit(X, y)
        self.trained_on = (
            "pooled model trained on all labelled Stress-Predict participants "
            f"using {FEATURE_MODES[self.feature_mode]} "
            "(warning: generalizes poorly to unseen people)"
        )
        seq = sequence.reset_index(drop=True)
        X_seq, _ = engineer_features(seq, self.feature_mode)
        prob = self.model.predict_proba(X_seq)[:, 1]
        return self._result(
            seq, prob, metrics=None,
            mode="new_sequence_pooled", participant=None, actual=None,
            feature_names=feature_names,
        )

    @staticmethod
    def _metrics(y_true: np.ndarray, prob: np.ndarray) -> dict[str, Any]:
        pred = (prob >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        return {
            "accuracy_pct": round(float(accuracy_score(y_true, pred) * 100), 2),
            "precision_pct": round(float(precision_score(y_true, pred, zero_division=0) * 100), 2),
            "recall_pct": round(float(recall_score(y_true, pred, zero_division=0) * 100), 2),
            "f1_pct": round(float(f1_score(y_true, pred, zero_division=0) * 100), 2),
            "roc_auc": round(float(roc_auc_score(y_true, prob)), 4),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "n_test": int(len(y_true)),
        }

    def _result(self, df, prob, metrics, mode, participant, actual, feature_names=None) -> dict[str, Any]:
        pred = (prob >= 0.5).astype(int)
        dyn = dynamic_threshold(pred)
        result: dict[str, Any] = {
            "agent": "Model Agent",
            "mode": mode,
            "participant": participant,
            "model_key": self.model_key,
            "model_label": self.label,
            "feature_mode": self.feature_mode,
            "feature_mode_label": FEATURE_MODES[self.feature_mode],
            "feature_names": feature_names or list(FEATURES),
            "split": self.split,
            "trained_on": self.trained_on,
            "n_samples": int(len(df)),
            "hr_mean": round(float(np.nanmean(df["HR"])), 2),
            "hr_min": round(float(np.nanmin(df["HR"])), 2),
            "hr_max": round(float(np.nanmax(df["HR"])), 2),
            "rr_mean": round(float(np.nanmean(df["respr"])), 2),
            "rr_min": round(float(np.nanmin(df["respr"])), 2),
            "rr_max": round(float(np.nanmax(df["respr"])), 2),
            "predicted_stress_pct": dyn["overall_predicted_stress_pct"],
            "dynamic_threshold": dyn,
            "metrics": metrics,
            "series": _downsample(df, prob),
            "warnings": [
                "Research and stress monitoring only — not medical diagnosis.",
                "Pooled HR/RR models generalize poorly to unseen people "
                "(checked held-out-participant RF accuracy: 58.96%).",
                "Within-participant results are personalized and are not "
                "evidence of performance on a new person.",
                "Metrics are actual computed values; they are not adjusted "
                "to beat the base paper by any target margin.",
            ],
        }

        # --- User-preserved NeuroPulse executive / KPI / pathology style ---
        # Adapted honestly to HR/RR only. No EDA/temp/PSS/STAI are invented.
        mean_prob_pct = round(float(np.mean(prob) * 100), 2)
        if result["predicted_stress_pct"] >= 65:
            tier, tier_label = "critical", "Critical / High Stress (research tier)"
        elif result["predicted_stress_pct"] >= 50:
            tier, tier_label = "moderate", "Moderate-High Stress (research tier)"
        elif result["predicted_stress_pct"] >= 33.33:
            tier, tier_label = "mild", "Mild / Borderline Stress (research tier)"
        else:
            tier, tier_label = "normal", "Normal / Baseline (research tier)"
        result["triage_tier"] = tier
        result["triage_severity"] = tier_label
        result["mean_stress_probability_pct"] = mean_prob_pct
        result["kpi_cards"] = [
            {"label": "Predicted Stress", "value": f"{result['predicted_stress_pct']}%",
             "sub": tier_label},
            {"label": "Mean P(stress)", "value": f"{mean_prob_pct}%",
             "sub": self.label.split(" — ")[0]},
            {"label": "Mean HR", "value": f"{result['hr_mean']} bpm",
             "sub": f"range {result['hr_min']}–{result['hr_max']}"},
            {"label": "Mean Resp Rate", "value": f"{result['rr_mean']}",
             "sub": f"range {result['rr_min']}–{result['rr_max']}"},
        ]
        if metrics:
            result["kpi_cards"].append(
                {"label": "Test Accuracy (actual computed)",
                 "value": f"{metrics['accuracy_pct']}%",
                 "sub": f"F1 {metrics['f1_pct']}% · AUC {metrics['roc_auc']}"}
            )

        def _flag(value, low, high, crit):
            if value > crit:
                return "HIGH *"
            if value > high or value < low:
                return "BORDERLINE"
            return "NORMAL"

        result["pathology_panel"] = [
            {"test": "Mean Heart Rate", "significance": "Overall cardiovascular load in sequence",
             "result": result["hr_mean"], "unit": "bpm", "reference": "60.0–80.0 resting guide",
             "flag": _flag(result["hr_mean"], 60, 80, 100)},
            {"test": "Peak Heart Rate", "significance": "Highest HR sample (check artefact/task)",
             "result": result["hr_max"], "unit": "bpm", "reference": "context-dependent",
             "flag": _flag(result["hr_max"], 0, 120, 150)},
            {"test": "Mean Respiratory Rate", "significance": "Overall ventilatory pace",
             "result": result["rr_mean"], "unit": "brpm", "reference": "12.0–18.0 resting guide",
             "flag": _flag(result["rr_mean"], 12, 18, 24)},
            {"test": "Peak Respiratory Rate", "significance": "Highest RR sample (check artefact/task)",
             "result": result["rr_max"], "unit": "brpm", "reference": "context-dependent",
             "flag": _flag(result["rr_max"], 0, 24, 30)},
            {"test": "Predicted Stress Share", "significance": "Share of samples classified stress",
             "result": result["predicted_stress_pct"], "unit": "%", "reference": "<33.33 one-third guide",
             "flag": _flag(result["predicted_stress_pct"], 0, 33.33, 65)},
            {"test": "Dynamic Threshold", "significance": "Personalized 3-section trigger",
             "result": dyn["dynamic_threshold_pct"], "unit": "%", "reference": "remaining > threshold triggers",
             "flag": "HIGH *" if dyn["report_triggered"] else "NORMAL"},
        ]
        result["executive_summary"] = [
            f"{tier_label}: {result['predicted_stress_pct']}% of {result['n_samples']:,} "
            f"HR/RR samples were classified as stress by {self.label}.",
            f"Features: {FEATURE_MODES[self.feature_mode]} "
            f"({len(result['feature_names'])} features). Split: {self.split.replace('_', '/')}.",
            (f"Actual computed test accuracy {metrics['accuracy_pct']}% "
             f"(F1 {metrics['f1_pct']}%, ROC-AUC {metrics['roc_auc']}). "
             "This is the measured result — not adjusted to any target."
             if metrics else
             "No labelled test metrics for this new sequence; pooled-model warning applies."),
            ("Dynamic threshold exceeded — Clinical Summary Agent auto-triggered."
             if dyn["report_triggered"] else
             "Dynamic threshold not exceeded — report available manually."),
            "HR/RR only: no EDA, skin temperature, PSS, or STAI values exist in "
            "this real combined dataset, so none are reported or invented.",
        ]
        if actual is not None:
            result["actual_stress_pct"] = round(float(np.mean(actual) * 100), 2)
        return result



def run_strategy_benchmark(
    df: pd.DataFrame,
    participant: int,
    model_keys: Optional[list[str]] = None,
    feature_modes: Optional[list[str]] = None,
    splits: Optional[list[str]] = None,
    cv_folds: int = 5,
) -> list[dict[str, Any]]:
    """
    My-strategy benchmark within one real participant.

    Ablation: raw HR/RR vs engineered causal features.
    Splits: 70/30 and 80/20. Plus StratifiedKFold CV reporting.
    Every number is computed from the data; nothing is hard-coded.
    AdaBoost-50,000 is excluded from benchmark sweeps for runtime and
    must be run as a single explicit model choice.
    """
    model_keys = model_keys or ["rf100", "xgb", "soft_voting"]
    feature_modes = feature_modes or ["raw", "engineered"]
    splits = splits or ["70_30", "80_20"]
    grp = df[df["Participant"] == int(participant)].reset_index(drop=True)
    if len(grp) < 60 or grp["Label"].nunique() < 2:
        raise ValueError(f"Participant {participant} does not have enough labelled samples.")
    y = grp["Label"].to_numpy(dtype=int)
    rows: list[dict[str, Any]] = []
    for feature_mode in feature_modes:
        X, feature_names = engineer_features(grp, feature_mode)
        for model_key in model_keys:
            if model_key == "ada50000":
                rows.append({
                    "participant": int(participant), "model_key": model_key,
                    "model": MODEL_OPTIONS[model_key], "feature_mode": feature_mode,
                    "evaluation": "skipped_in_sweep",
                    "note": "Run AdaBoost 50,000 as a single explicit model; excluded from sweep for runtime.",
                })
                continue
            for split in splits:
                test_size = 0.20 if split == "80_20" else 0.30
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X, y, test_size=test_size, stratify=y, random_state=42
                )
                model = make_model(model_key).fit(X_tr, y_tr)
                prob = model.predict_proba(X_te)[:, 1]
                rows.append({
                    "participant": int(participant), "model_key": model_key,
                    "model": MODEL_OPTIONS[model_key], "feature_mode": feature_mode,
                    "n_features": len(feature_names),
                    "evaluation": f"within_participant_{split}",
                    **ModelAgent._metrics(y_te, prob),
                })
            # Cross-validation reporting (within-participant, stratified).
            folds = 2 if _FAST else cv_folds
            cv_prob = cross_val_predict(
                make_model(model_key), X, y,
                cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=42),
                method="predict_proba", n_jobs=-1,
            )[:, 1]
            rows.append({
                "participant": int(participant), "model_key": model_key,
                "model": MODEL_OPTIONS[model_key], "feature_mode": feature_mode,
                "n_features": len(feature_names),
                "evaluation": f"within_participant_{folds}fold_cv_oof",
                **ModelAgent._metrics(y, cv_prob),
            })
    return rows


# --------------------------------------------------------------------------
# Charts (Matplotlib / Seaborn, as in the base paper)
# --------------------------------------------------------------------------

def _fig_to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _png_data_uri(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def confusion_matrix_png(result: dict[str, Any]) -> Optional[bytes]:
    m = result.get("metrics")
    if not m:
        return None
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    fig.patch.set_facecolor(DESIGN["cream"])
    ax.set_facecolor(DESIGN["cream"])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap=sns.light_palette(DESIGN["sage"], as_cmap=True), ax=ax,
        xticklabels=["Predicted baseline", "Predicted stress"],
        yticklabels=["Actual baseline", "Actual stress"],
    )
    ax.set_title("Confusion matrix (test split)")
    return _fig_to_png_bytes(fig)


def hr_rr_chart_png(result: dict[str, Any]) -> bytes:
    s = result["series"]
    x = np.array(s["index"])
    hr = np.array([np.nan if v is None else v for v in s["HR"]], dtype=float)
    rr = np.array(s["respr"], dtype=float)
    pred = np.array(s["pred_label"])
    prob = np.array(s["prob_stress"])
    actual = np.array(s["actual_label"]) if "actual_label" in s else None

    fig, axes = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
    fig.patch.set_facecolor(DESIGN["cream"])
    for ax, values, ylabel, title in [
        (axes[0], hr, "HR (bpm)", "Heart rate — actual vs predicted stress"),
        (axes[1], rr, "Respiratory rate", "Respiratory rate — actual vs predicted stress"),
    ]:
        if actual is not None:
            ax.scatter(x[actual == 0], values[actual == 0], s=8, c=DESIGN["sage"],
                       label="Actual baseline", alpha=0.7)
            ax.scatter(x[actual == 1], values[actual == 1], s=8, c=DESIGN["terracotta"],
                       label="Actual stress", alpha=0.7)
        ax.scatter(x[pred == 1], values[pred == 1], s=22, facecolors="none",
                   edgecolors=DESIGN["crimson"], linewidths=0.7, label="Predicted stress")
        ax.set_facecolor(DESIGN["cream"])
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10, color=DESIGN["forest"], fontweight="bold")
        ax.legend(loc="best", fontsize=7, ncol=3)
        ax.grid(alpha=0.25)

    axes[2].plot(x, prob * 100, color=DESIGN["forest"], linewidth=1.2)
    axes[2].axhline(50, color="grey", linestyle="--", linewidth=1)
    # 3-section boundaries
    if len(x):
        for frac in (1 / 3, 2 / 3):
            axes[2].axvline(x.max() * frac, color=DESIGN["terracotta"], linestyle=":", linewidth=1.4)
    axes[2].set_facecolor(DESIGN["cream"])
    axes[2].set_ylabel("P(stress) %")
    axes[2].set_xlabel("Sample index (downsampled for display; orange lines = 3 sections)")
    axes[2].set_title("Predicted stress probability", fontsize=10)
    axes[2].grid(alpha=0.25)
    fig.tight_layout()
    return _fig_to_png_bytes(fig)



def gauge_strip_png(result: dict[str, Any]) -> bytes:
    """User-style pathology gauge strip, HR/RR-only honest adaptation."""
    gauges = [
        ("Predicted stress share", result["predicted_stress_pct"], 0, 100, 33.33, "%"),
        ("Mean P(stress)", result.get("mean_stress_probability_pct", 0), 0, 100, 50, "%"),
        ("Mean HR", result["hr_mean"], 40, 140, 80, "bpm"),
        ("Mean resp rate", result["rr_mean"], 5, 30, 18, "brpm"),
        ("Dynamic threshold", result["dynamic_threshold"]["dynamic_threshold_pct"], 0, 100, 33.33, "%"),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor(DESIGN["cream"])
    for i, (label, value, lo, hi, guide, unit) in enumerate(gauges):
        x = min(max((value - lo) / (hi - lo), 0), 1)
        gx = min(max((guide - lo) / (hi - lo), 0), 1)
        ax.barh(i, 1.0, height=0.42, color=DESIGN["beige"], edgecolor=DESIGN["border"])
        ax.barh(i, gx, height=0.42, color=DESIGN["sage"], alpha=0.30)
        colour = DESIGN["crimson"] if value > guide * 1.6 else (
            DESIGN["amber"] if value > guide else DESIGN["sage"])
        ax.scatter([x], [i], s=110, marker="D", color=colour,
                   edgecolor=DESIGN["forest"], zorder=5)
        ax.text(1.02, i, f"{value} {unit}", va="center", fontsize=8,
                fontweight="bold", color=DESIGN["forest"])
    ax.set_yticks(range(len(gauges)))
    ax.set_yticklabels([g[0] for g in gauges], fontsize=8.5)
    ax.set_xlim(0, 1.22)
    ax.set_xticks([])
    ax.invert_yaxis()
    ax.set_title("Visual Pathology-Style Range Strip — HR/RR only",
                 color=DESIGN["forest"], fontweight="bold")
    for spine in ax.spines.values():
        spine.set_color(DESIGN["border"])
    fig.tight_layout()
    return _fig_to_png_bytes(fig)


def chart_data_uris(result: dict[str, Any]) -> dict[str, Optional[str]]:
    cm = confusion_matrix_png(result)
    return {
        "confusion_matrix": _png_data_uri(cm) if cm else None,
        "hr_rr": _png_data_uri(hr_rr_chart_png(result)),
        "gauge_strip": _png_data_uri(gauge_strip_png(result)),
    }


# --------------------------------------------------------------------------
# Clinical Summary Agent (Ollama Mistral + labelled template fallback)
# --------------------------------------------------------------------------

@dataclass
class ClinicalSummaryAgent:
    """Primary Agent 2: structured clinical summary + ReportLab PDF."""

    ollama_url: str = OLLAMA_URL
    ollama_model: str = OLLAMA_MODEL

    def build_prompt(self, result: dict[str, Any]) -> str:
        dyn = result["dynamic_threshold"]
        metrics = result.get("metrics") or {}
        return textwrap.dedent(f"""
            You are the Clinical Summary Agent in a research stress-monitoring
            system based on Iqbal, Curry & Ullah (2026). Write an approximately
            1000-word structured clinical summary for clinician/researcher review.
            This is NOT a medical diagnosis. Do not invent values beyond those given.
            Clearly state limitations, especially poor pooled-model generalization
            to unseen people. HR/RR ONLY: do not invent or mention as measured
            any EDA, skin temperature, PSS, or STAI values — they are not in
            this real combined dataset. Report actual computed metrics only;
            never adjust numbers to beat the base paper by a target margin.
            Preserve an executive-summary, KPI, pathology-panel style.

            Dataset: real Stress-Predict HR/respiratory-rate data from
            {DATASET_URL}
            Mode: {result['mode']}; participant: {result.get('participant')}
            Model: {result['model_label']}
            Feature strategy: {result.get('feature_mode_label')}
            Split: {result.get('split')}
            Research tier: {result.get('triage_severity')}
            Executive summary points: {result.get('executive_summary')}
            KPI cards: {result.get('kpi_cards')}
            Pathology-style HR/RR panel: {result.get('pathology_panel')}
            Trained on: {result['trained_on']}
            Samples: {result['n_samples']}
            HR mean/min/max: {result['hr_mean']} / {result['hr_min']} / {result['hr_max']} bpm
            Respiratory rate mean/min/max: {result['rr_mean']} / {result['rr_min']} / {result['rr_max']}
            Actual stress % (if labelled): {result.get('actual_stress_pct', 'not available')}
            Predicted stress %: {result['predicted_stress_pct']}
            Dynamic threshold: {dyn}
            Test metrics (if labelled): {metrics}

            Use exactly these headings:
            1. Clinical Report
            2. Classification Results
            3. Abnormal Patterns
            4. Recommendations
            5. Limitations and Safety
        """).strip()

    def generate(
        self, result: dict[str, Any], use_ollama: bool = True, timeout: int = 180
    ) -> dict[str, str]:
        if use_ollama:
            try:
                response = requests.post(
                    self.ollama_url,
                    json={
                        "model": self.ollama_model,
                        "prompt": self.build_prompt(result),
                        "stream": False,
                    },
                    timeout=timeout,
                )
                response.raise_for_status()
                text = str(response.json().get("response", "")).strip()
                if text:
                    return {
                        "source": f"Local Ollama ({self.ollama_model}) via {self.ollama_url}",
                        "text": text,
                    }
                raise ValueError("Ollama returned an empty response")
            except Exception as exc:  # offline / model missing / timeout
                fallback = self.template_report(result)
                return {
                    "source": (
                        "Structured-template fallback (Ollama Mistral offline/unavailable: "
                        f"{type(exc).__name__}) — NOT LLM-generated"
                    ),
                    "text": fallback,
                }
        return {
            "source": "Structured-template fallback (Ollama disabled by user) — NOT LLM-generated",
            "text": self.template_report(result),
        }

    @staticmethod
    def template_report(result: dict[str, Any]) -> str:
        dyn = result["dynamic_threshold"]
        m = result.get("metrics")
        metrics_text = (
            f"Accuracy {m['accuracy_pct']}%, precision {m['precision_pct']}%, "
            f"recall {m['recall_pct']}%, F1 {m['f1_pct']}%, ROC-AUC {m['roc_auc']} "
            f"on {m['n_test']} held-out test samples from the same participant."
            if m else
            "No labelled test metrics are available for this new unlabelled sequence."
        )
        trigger_text = (
            "The dynamic threshold was exceeded, so this clinical summary was triggered."
            if dyn["report_triggered"] else
            "The dynamic threshold was not exceeded; this report was generated manually."
        )
        return textwrap.dedent(f"""
            1. Clinical Report
            Executive summary: {' '.join(result.get('executive_summary', []))}
            This research summary was generated locally from heart-rate and
            respiratory-rate samples in the real Stress-Predict dataset
            ({DATASET_URL}). Mode: {result['mode']}. Participant:
            {result.get('participant')}. Samples analysed: {result['n_samples']}.
            Mean HR was {result['hr_mean']} bpm (range {result['hr_min']}–{result['hr_max']});
            mean respiratory rate was {result['rr_mean']} (range
            {result['rr_min']}–{result['rr_max']}). Predicted stress covered
            {result['predicted_stress_pct']}% of samples. {trigger_text}
            This is stress monitoring for research review, not a diagnosis.

            2. Classification Results
            Model: {result['model_label']}. Trained on: {result['trained_on']}.
            {metrics_text} Actual stress percentage, where labels exist, was
            {result.get('actual_stress_pct', 'not available')}%.

            3. Abnormal Patterns
            Section-wise predicted stress percentages were
            {dyn['section_stress_pct']}. The first-section baseline was
            {dyn['baseline_first_section_pct']}%, giving a dynamic threshold of
            {dyn['dynamic_threshold_pct']}%. Remaining-sections predicted stress
            was {dyn['remaining_sections_stress_pct']}%. More than one-third of
            the full signal was predicted stressed:
            {dyn['more_than_one_third_stressed']}. Inspect the HR/RR chart for
            sustained elevations rather than isolated spikes, and check motion
            or sensor artefacts before interpreting any pattern clinically.

            4. Recommendations
            Review the original signal and task context; repeat measurement under
            comparable resting conditions; consider validated questionnaires and
            clinician assessment if symptoms persist; do not start, stop, or
            change treatment based on this prototype output. For research use,
            collect labelled calibration data from the same person before
            relying on personalized thresholds.

            5. Limitations and Safety
            Pooled HR/RR models generalize poorly to unseen people (checked
            held-out-participant Random Forest accuracy 58.96%). Within-participant
            performance is personalized and does not prove new-person accuracy.
            Heart and respiratory rates also change with exercise, caffeine,
            illness, medication, posture, and sensor contact. Seek qualified
            clinical advice for health concerns.
        """).strip()

    def make_pdf(
        self,
        result: dict[str, Any],
        summary: dict[str, str],
        benchmark: Optional[list[dict[str, Any]]] = None,
    ) -> bytes:
        """
        User-preserved NeuroPulse executive/pathology-style ReportLab PDF,
        adapted honestly to real HR/RR data only. Base-paper sections are
        retained: Clinical Report, Classification Results, Abnormal
        Patterns, Recommendations (+ Limitations and Safety).
        """
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            Image as RLImage,
            KeepTogether,
            PageBreak,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )

        FOREST = colors.HexColor(DESIGN["forest"])
        SAGE = colors.HexColor(DESIGN["sage"])
        CREAM = colors.HexColor(DESIGN["cream"])
        BEIGE = colors.HexColor(DESIGN["beige"])
        TERRA = colors.HexColor(DESIGN["terracotta"])
        CRIMSON = colors.HexColor(DESIGN["crimson"])
        AMBER = colors.HexColor(DESIGN["amber"])
        BORDER = colors.HexColor(DESIGN["border"])
        MUTED = colors.HexColor(DESIGN["muted"])

        def esc(value: Any) -> str:
            return (
                str(value).replace("&", "&amp;").replace("<", "&lt;")
                .replace(">", "&gt;").replace("—", "-").replace("–", "-")
            )

        buf = io.BytesIO()

        def page_decor(canvas, doc):
            canvas.saveState()
            canvas.setFillColor(CREAM)
            canvas.rect(0, 0, A4[0], A4[1], stroke=0, fill=1)
            canvas.setFillColor(FOREST)
            canvas.rect(0, A4[1] - 14 * mm, A4[0], 14 * mm, stroke=0, fill=1)
            canvas.setFillColor(colors.white)
            canvas.setFont("Helvetica-Bold", 10)
            canvas.drawString(15 * mm, A4[1] - 9 * mm, "NeuroPulse AI")
            canvas.setFont("Helvetica", 7.5)
            canvas.drawRightString(
                A4[0] - 15 * mm, A4[1] - 9 * mm,
                "Calm · Private · HR/RR Stress Monitoring (Research)",
            )
            canvas.setFillColor(MUTED)
            canvas.setFont("Helvetica", 7)
            canvas.drawString(
                15 * mm, 9 * mm,
                "NeuroPulse AI — private local report | Research only, not diagnosis",
            )
            canvas.drawRightString(A4[0] - 15 * mm, 9 * mm, f"Page {doc.page}")
            canvas.restoreState()

        doc = SimpleDocTemplate(
            buf, pagesize=A4,
            leftMargin=15 * mm, rightMargin=15 * mm,
            topMargin=19 * mm, bottomMargin=14 * mm,
            title="NeuroPulse Clinical Summary — Stress-Predict",
        )
        styles = getSampleStyleSheet()
        s_title = ParagraphStyle("NPTitle", parent=styles["Title"], textColor=FOREST, fontSize=19, leading=22)
        s_h = ParagraphStyle("NPHeading", parent=styles["Heading2"], textColor=FOREST, fontSize=12, leading=15, spaceBefore=6)
        s_body = ParagraphStyle("NPBody", parent=styles["BodyText"], fontSize=9.2, leading=13.2)
        s_small = ParagraphStyle("NPSmall", parent=styles["Normal"], fontSize=8, leading=10.5, textColor=MUTED)
        s_cell = ParagraphStyle("NPCell", parent=styles["Normal"], fontSize=8.2, leading=10.5)
        s_cell_b = ParagraphStyle("NPCellB", parent=s_cell, fontName="Helvetica-Bold", textColor=FOREST)

        dyn = result["dynamic_threshold"]
        tier_colour = {
            "critical": CRIMSON, "moderate": TERRA,
            "mild": AMBER, "normal": SAGE,
        }.get(result.get("triage_tier", "normal"), SAGE)

        story: list[Any] = [
            Paragraph("Executive Stress &amp; Autonomic Profile", s_title),
            Paragraph(
                "Base paper: Iqbal, Curry &amp; Ullah (2026), "
                "<i>Agentic AI System for Stress Monitoring</i> · "
                "My design/report style + XGBoost/ensemble strategies preserved.",
                s_small,
            ),
            Spacer(1, 3 * mm),
            Paragraph(f"Dataset: {esc(DATASET_URL)} (snapshot {DATASET_SNAPSHOT})", s_small),
            Paragraph(f"Summary source: {esc(summary['source'])}", s_small),
            Spacer(1, 3 * mm),
        ]

        verdict = Table(
            [[Paragraph(
                f"<b>{esc(result.get('triage_severity', 'Research tier'))}</b> — "
                f"predicted stress {result['predicted_stress_pct']}% · "
                f"dynamic threshold {dyn['dynamic_threshold_pct']}% · "
                f"report triggered: {dyn['report_triggered']}",
                ParagraphStyle("Verdict", parent=s_cell, textColor=colors.white, fontName="Helvetica-Bold"),
            )]],
            colWidths=[180 * mm],
        )
        verdict.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), tier_colour),
            ("ROUNDEDCORNERS", [4, 4, 4, 4]),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))
        story += [verdict, Spacer(1, 4 * mm)]

        # KPI cards (user design), HR/RR only.
        kpis = result.get("kpi_cards", [])
        if kpis:
            cells = []
            for kpi in kpis[:5]:
                cells.append(Paragraph(
                    f"<font color='#7E7268' size='7'><b>{esc(kpi['label']).upper()}</b></font><br/>"
                    f"<font color='#213B30' size='13'><b>{esc(kpi['value'])}</b></font><br/>"
                    f"<font color='#524942' size='7'>{esc(kpi['sub'])}</font>",
                    s_cell,
                ))
            kpi_table = Table([cells], colWidths=[180 * mm / len(cells)] * len(cells))
            kpi_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]))
            story += [kpi_table, Spacer(1, 4 * mm)]

        story.append(Paragraph("Executive Summary", s_h))
        for point in result.get("executive_summary", []):
            story.append(Paragraph(f"• {esc(point)}", s_body))
        story.append(Spacer(1, 3 * mm))

        # Classification / strategy table with actual computed metrics.
        rows = [
            [Paragraph("<b>Item</b>", s_cell_b), Paragraph("<b>Value</b>", s_cell_b)],
            ["Mode / Participant", f"{result['mode']} / {result.get('participant')}"],
            ["Agents", "Model Agent + Clinical Summary Agent (2 agents, base paper)"],
            ["Model", result["model_label"]],
            ["Feature strategy", result.get("feature_mode_label", "")],
            ["Split", str(result.get("split", "")).replace("_", "/")],
            ["Trained on", result["trained_on"]],
            ["Samples", str(result["n_samples"])],
            ["Section stress %", str(dyn["section_stress_pct"])],
        ]
        if result.get("metrics"):
            m = result["metrics"]
            rows += [
                ["Test accuracy (actual computed)", f"{m['accuracy_pct']}%"],
                ["Precision / Recall / F1", f"{m['precision_pct']}% / {m['recall_pct']}% / {m['f1_pct']}%"],
                ["ROC-AUC", str(m["roc_auc"])],
            ]
        table = Table(
            [[Paragraph(esc(c), s_cell) if isinstance(c, str) else c for c in row] for row in rows],
            colWidths=[55 * mm, 125 * mm],
        )
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), BEIGE),
            ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story += [Paragraph("Classification &amp; Strategy", s_h), table, Spacer(1, 4 * mm)]

        # Pathology-style panel (HR/RR only; no invented modalities).
        panel = result.get("pathology_panel", [])
        if panel:
            prows = [[
                Paragraph("<b>Test &amp; significance</b>", s_cell_b),
                Paragraph("<b>Result</b>", s_cell_b),
                Paragraph("<b>Unit</b>", s_cell_b),
                Paragraph("<b>Reference / guide</b>", s_cell_b),
                Paragraph("<b>Flag</b>", s_cell_b),
            ]]
            for item in panel:
                flag_colour = {"NORMAL": "#4E6E58", "BORDERLINE": "#B07A2A", "HIGH *": "#A63A32"}.get(item["flag"], "#213B30")
                prows.append([
                    Paragraph(
                        f"<b>{esc(item['test'])}</b><br/><font color='#7E7268' size='7'>{esc(item['significance'])}</font>",
                        s_cell,
                    ),
                    Paragraph(f"<b>{esc(item['result'])}</b>", s_cell),
                    Paragraph(esc(item["unit"]), s_cell),
                    Paragraph(esc(item["reference"]), s_cell),
                    Paragraph(f"<font color='{flag_colour}'><b>{esc(item['flag'])}</b></font>", s_cell),
                ])
            ptable = Table(prows, colWidths=[62 * mm, 24 * mm, 16 * mm, 48 * mm, 30 * mm])
            ptable.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), FOREST),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, CREAM]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            # Header text must stay white despite paragraph styles.
            story += [
                Paragraph("Pathology-Style HR/RR Panel", s_h),
                Paragraph(
                    "Reference guides are orientation only for sequence means/peaks. "
                    "EDA, temperature, PSS and STAI are not in this real combined "
                    "dataset and are intentionally not reported.",
                    s_small,
                ),
                Spacer(1, 2 * mm), ptable, Spacer(1, 4 * mm),
                KeepTogether([
                    Paragraph("Visual Range Strip", s_h),
                    RLImage(io.BytesIO(gauge_strip_png(result)), width=175 * mm, height=65 * mm),
                ]),
            ]

        if benchmark:
            brows = [[
                Paragraph("<b>Model</b>", s_cell_b),
                Paragraph("<b>Features</b>", s_cell_b),
                Paragraph("<b>Evaluation</b>", s_cell_b),
                Paragraph("<b>Accuracy</b>", s_cell_b),
                Paragraph("<b>F1</b>", s_cell_b),
                Paragraph("<b>AUC</b>", s_cell_b),
            ]]
            for row in benchmark:
                if "accuracy_pct" not in row:
                    continue
                brows.append([
                    Paragraph(esc(row.get("model_key", "")), s_cell),
                    Paragraph(esc(row.get("feature_mode", "")), s_cell),
                    Paragraph(esc(row.get("evaluation", "")), s_cell),
                    Paragraph(f"{row['accuracy_pct']}%", s_cell),
                    Paragraph(f"{row['f1_pct']}%", s_cell),
                    Paragraph(str(row["roc_auc"]), s_cell),
                ])
            if len(brows) > 1:
                btable = Table(brows, colWidths=[30 * mm, 28 * mm, 62 * mm, 24 * mm, 20 * mm, 16 * mm])
                btable.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), BEIGE),
                    ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]))
                story += [
                    Paragraph("My Strategy Benchmark — Ablation, Splits &amp; CV (actual computed)", s_h),
                    btable, Spacer(1, 4 * mm),
                ]

        story.append(PageBreak())
        story.append(Paragraph("Clinical Summary Agent Report", s_h))
        for paragraph in summary["text"].split("\n\n"):
            text = paragraph.strip().replace("\n", " ")
            if not text:
                continue
            style = s_h if text[:2] in {"1.", "2.", "3.", "4.", "5."} and len(text) < 70 else s_body
            story.append(Paragraph(esc(text), style))
            story.append(Spacer(1, 2 * mm))

        story.append(PageBreak())
        story.append(Paragraph("Charts — Matplotlib / Seaborn", s_h))
        story.append(RLImage(io.BytesIO(hr_rr_chart_png(result)), width=175 * mm, height=126 * mm))
        cm = confusion_matrix_png(result)
        if cm:
            story.append(Spacer(1, 5 * mm))
            story.append(RLImage(io.BytesIO(cm), width=105 * mm, height=90 * mm))
        doc.build(story, onFirstPage=page_decor, onLaterPages=page_decor)
        return buf.getvalue()
