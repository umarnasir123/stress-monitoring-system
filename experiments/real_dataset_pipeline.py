"""
NeuroPulse real-dataset replacement experiment.

Dataset: Stress-Predict (Iqbal et al.), the dataset used by the base paper
Iqbal, Curry & Ullah (2026). Processed HR/respiratory-rate samples with
binary stress labels for participants 2-35 in the released combined CSV.

Important: this is a sample-level physiological classification task.
It is NOT the synthetic 600-participant summary-row task, and it is not a
drop-in training CSV for the existing NeuroPulse app schema.

Evaluations:
1. pooled_random_70_30: random sample split (participants appear in both
   train and test; optimistic / leakage-prone, shown only for comparison)
2. participant_group_5fold: held-out participants (honest generalization)
3. within_participant_70_30: separate model per participant, averaged
   (closest to the base paper's per-participant reporting style)

Models:
- Random Forest, n_estimators=100, random_state=42 (base-paper setting)
- AdaBoost, 200 depth-2 trees, learning_rate=0.5 (practical/app setting;
  the base paper reports 50,000 estimators, which is not used here)

Features: HR and respiratory rate only, matching the base paper.
Median imputation is fitted inside each training split/fold.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "Improved_All_Combined_hr_rsp_binary.csv"
FEATURES = ["HR", "respr"]


def make_models() -> dict:
    return {
        "Random Forest (100 trees, base-paper setting)": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        ),
        "AdaBoost (200 depth-2 trees, practical setting)": make_pipeline(
            SimpleImputer(strategy="median"),
            AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=2, random_state=42),
                n_estimators=200,
                learning_rate=0.5,
                random_state=42,
            ),
        ),
    }


def metric_row(evaluation: str, model: str, y_true, y_prob) -> dict:
    y_pred = (np.asarray(y_prob) >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "evaluation": evaluation,
        "model": model,
        "accuracy_pct": round(float(accuracy_score(y_true, y_pred) * 100), 2),
        "precision_pct": round(float(precision_score(y_true, y_pred, zero_division=0) * 100), 2),
        "recall_pct": round(float(recall_score(y_true, y_pred, zero_division=0) * 100), 2),
        "f1_pct": round(float(f1_score(y_true, y_pred, zero_division=0) * 100), 2),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n_test_samples": int(len(y_true)),
    }


def dynamic_threshold_summary(df: pd.DataFrame, prob: np.ndarray) -> pd.DataFrame:
    """
    Transparent adaptation of the base paper's 3-section idea.

    For each participant: predicted stress rate in the first third is the
    personal baseline. Threshold = max(33.33%, baseline rate). A report is
    triggered when the predicted stress rate in the remaining two-thirds
    exceeds that threshold. This is labelled an adaptation because the
    base paper does not give an exact formula for combining the first
    section with the one-third rule.
    """
    work = df[["Participant", "Time(sec)", "Label"]].copy()
    work["prob_stress"] = prob
    work["pred_stress"] = (prob >= 0.5).astype(int)
    rows = []
    for pid, grp in work.sort_values("Time(sec)").groupby("Participant"):
        n = len(grp)
        first = grp.iloc[: n // 3]
        rest = grp.iloc[n // 3 :]
        baseline_rate = float(first["pred_stress"].mean() * 100)
        rest_rate = float(rest["pred_stress"].mean() * 100)
        threshold = max(33.33, baseline_rate)
        rows.append({
            "participant": int(pid),
            "n_samples": int(n),
            "actual_stress_pct": round(float(grp["Label"].mean() * 100), 2),
            "predicted_stress_pct": round(float(grp["pred_stress"].mean() * 100), 2),
            "first_third_predicted_stress_pct": round(baseline_rate, 2),
            "remaining_predicted_stress_pct": round(rest_rate, 2),
            "dynamic_threshold_pct": round(threshold, 2),
            "report_triggered": bool(rest_rate > threshold),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--skip-groupkfold", action="store_true",
                        help="Skip the slower held-out-participant evaluation")
    args = parser.parse_args()

    df = pd.read_csv(args.data).sort_values(["Participant", "Time(sec)"]).reset_index(drop=True)
    X = df[FEATURES].to_numpy(dtype=float)
    y = df["Label"].to_numpy(dtype=int)
    groups = df["Participant"].to_numpy()

    summary = {
        "dataset": str(args.data),
        "rows": int(len(df)),
        "participants": sorted(int(x) for x in df["Participant"].unique()),
        "participant_count_in_combined_csv": int(df["Participant"].nunique()),
        "label_counts": {str(k): int(v) for k, v in df["Label"].value_counts().sort_index().items()},
        "missing_hr": int(df["HR"].isna().sum()),
        "features": FEATURES,
        "note": "Participant 1 is not present in the released combined CSV; IDs run 2-35.",
    }
    print(json.dumps(summary, indent=2))

    results = []
    participant_rows = []
    group_oof_prob = {}

    for model_name, model in make_models().items():
        # 1) Pooled random split (optimistic; same participants in train/test)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.30, stratify=y, random_state=42
        )
        m = copy.deepcopy(model).fit(X_tr, y_tr)
        results.append(metric_row(
            "pooled_random_70_30 (optimistic, participant leakage)",
            model_name, y_te, m.predict_proba(X_te)[:, 1],
        ))

        # 2) Held-out participants
        if not args.skip_groupkfold:
            prob = cross_val_predict(
                copy.deepcopy(model), X, y, cv=GroupKFold(n_splits=5),
                groups=groups, method="predict_proba", n_jobs=5,
            )[:, 1]
            group_oof_prob[model_name] = prob
            results.append(metric_row(
                "participant_group_5fold (held-out participants)",
                model_name, y, prob,
            ))

        # 3) Within-participant models, averaged over participants
        per_participant = []
        for pid, grp in df.groupby("Participant"):
            Xp = grp[FEATURES].to_numpy(dtype=float)
            yp = grp["Label"].to_numpy(dtype=int)
            Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(
                Xp, yp, test_size=0.30, stratify=yp, random_state=42
            )
            mp = copy.deepcopy(model).fit(Xp_tr, yp_tr)
            prob_p = mp.predict_proba(Xp_te)[:, 1]
            row = metric_row("within_participant_70_30", model_name, yp_te, prob_p)
            row["participant"] = int(pid)
            participant_rows.append(row)
            per_participant.append(row)

        pp = pd.DataFrame(per_participant)
        results.append({
            "evaluation": "within_participant_70_30 (mean over participants)",
            "model": model_name,
            "accuracy_pct": round(float(pp["accuracy_pct"].mean()), 2),
            "precision_pct": round(float(pp["precision_pct"].mean()), 2),
            "recall_pct": round(float(pp["recall_pct"].mean()), 2),
            "f1_pct": round(float(pp["f1_pct"].mean()), 2),
            "roc_auc": round(float(pp["roc_auc"].mean()), 4),
            "tn": int(pp["tn"].sum()), "fp": int(pp["fp"].sum()),
            "fn": int(pp["fn"].sum()), "tp": int(pp["tp"].sum()),
            "n_test_samples": int(pp["n_test_samples"].sum()),
        })

    results_df = pd.DataFrame(results)
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    results_df.to_csv(out_dir / "model_results.csv", index=False)
    pd.DataFrame(participant_rows).to_csv(out_dir / "within_participant_results.csv", index=False)
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Dynamic-threshold report triggers from held-out-participant RF probabilities
    rf_name = "Random Forest (100 trees, base-paper setting)"
    if rf_name in group_oof_prob:
        dyn = dynamic_threshold_summary(df, group_oof_prob[rf_name])
        dyn.to_csv(out_dir / "dynamic_threshold_participants.csv", index=False)
        print(f"\nDynamic-threshold reports triggered: {int(dyn['report_triggered'].sum())}/{len(dyn)} participants")

    print("\n", results_df.to_string(index=False))
    print(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    main()
