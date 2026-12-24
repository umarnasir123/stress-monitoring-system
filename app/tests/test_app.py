"""Tests for the real Stress-Predict NeuroPulse Dash app.

Run from app/:
    NEUROPULSE_TEST_FAST=1 python -m pytest tests/test_app.py -q

NEUROPULSE_TEST_FAST only reduces tree counts so tests run quickly;
default app settings remain RF=100 and practical AdaBoost=200, with the
exact AdaBoost=50,000 option available. No Ollama server is required.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("NEUROPULSE_TEST_FAST", "1")

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from agents import (  # noqa: E402
    DATASET_URL,
    ClinicalSummaryAgent,
    ModelAgent,
    chart_data_uris,
    dynamic_threshold,
    load_dataset,
    make_model,
    parse_sequence_text,
)

DATA = APP_DIR.parent / "data" / "Improved_All_Combined_hr_rsp_binary.csv"


@pytest.fixture(scope="module")
def df():
    return load_dataset(DATA)


@pytest.fixture(scope="module")
def participant_result(df):
    return ModelAgent(model_key="rf100").train_test_participant(df, 2)


def test_dataset_source_and_participants(df):
    assert DATASET_URL == "https://github.com/italha-d/Stress-Predict-Dataset"
    assert sorted(df["Participant"].unique()) == list(range(2, 36))
    assert list(df.columns) == ["Participant", "HR", "respr", "Time(sec)", "Label"]


def test_model_settings_include_exact_adaboost_50000():
    rf = make_model("rf100").named_steps["randomforestclassifier"]
    assert rf.random_state == 42
    # In fast-test mode trees are reduced; without it this is 100.
    assert rf.n_estimators in (10, 100)

    ada_practical = make_model("ada200").named_steps["adaboostclassifier"]
    assert ada_practical.n_estimators in (10, 200)

    ada_exact = make_model("ada50000").named_steps["adaboostclassifier"]
    assert ada_exact.n_estimators == 50_000
    assert ada_exact.random_state == 42


def test_dynamic_threshold_triggers():
    pred = np.array([0] * 30 + [1] * 60)
    dyn = dynamic_threshold(pred)
    assert dyn["section_stress_pct"] == [0.0, 100.0, 100.0]
    assert dyn["dynamic_threshold_pct"] == 33.33
    assert dyn["report_triggered"] is True


def test_dynamic_threshold_personalized_baseline():
    pred = np.array([1] * 24 + [0] * 6 + [1] * 30 + [0] * 30)
    dyn = dynamic_threshold(pred)
    assert dyn["baseline_first_section_pct"] == 80.0
    assert dyn["dynamic_threshold_pct"] == 80.0
    assert dyn["report_triggered"] is False


def test_participant_train_test_result(participant_result):
    assert participant_result["agent"] == "Model Agent"
    assert participant_result["participant"] == 2
    assert participant_result["metrics"]["n_test"] > 0
    assert 0 <= participant_result["metrics"]["accuracy_pct"] <= 100
    assert "dynamic_threshold" in participant_result
    assert any("not medical diagnosis" in w for w in participant_result["warnings"])


def test_parse_sequence_and_reject_short():
    seq = parse_sequence_text("HR,RR\n" + "\n".join("72,12.5" for _ in range(12)))
    assert list(seq.columns) == ["HR", "respr"]
    assert len(seq) == 12
    with pytest.raises(ValueError):
        parse_sequence_text("72,12.5\n73,13")


def test_clinical_summary_fallback_is_labelled(participant_result):
    agent = ClinicalSummaryAgent(ollama_url="http://127.0.0.1:9/api/generate")
    summary = agent.generate(participant_result, use_ollama=True, timeout=2)
    assert "fallback" in summary["source"].lower()
    assert "NOT LLM-generated" in summary["source"]
    for heading in [
        "Clinical Report",
        "Classification Results",
        "Abnormal Patterns",
        "Recommendations",
    ]:
        assert heading in summary["text"]


def test_prompt_requests_1000_words_and_ollama_model(participant_result):
    agent = ClinicalSummaryAgent()
    prompt = agent.build_prompt(participant_result)
    assert "1000-word" in prompt
    assert agent.ollama_url.endswith("/api/generate")
    assert agent.ollama_model == "mistral"


def test_charts_and_pdf(participant_result):
    charts = chart_data_uris(participant_result)
    assert charts["hr_rr"].startswith("data:image/png;base64,")
    assert charts["confusion_matrix"].startswith("data:image/png;base64,")

    summary = ClinicalSummaryAgent().generate(participant_result, use_ollama=False)
    pdf = ClinicalSummaryAgent().make_pdf(participant_result, summary)
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 10_000


def test_dash_app_imports_and_layout_has_base_paper_controls():
    import app as dash_app

    layout_text = str(dash_app.app.layout)
    for expected in [
        "Model Agent",
        "Clinical Summary Agent",
        "Train / Test Model Agent",
        "Generate Clinical Report Manually",
        "https://github.com/italha-d/Stress-Predict-Dataset",
        "50,000",
    ]:
        assert expected in layout_text
    assert dash_app.server is not None


def test_my_strategy_models_exist():
    from agents import MODEL_OPTIONS, make_model

    for key in ["xgb", "xgb_grid", "lgbm", "extra_trees", "hist_gb",
                "soft_voting", "stacking"]:
        assert key in MODEL_OPTIONS
        model = make_model(key)
        assert hasattr(model, "fit")
    grid = make_model("xgb_grid").named_steps["gridsearchcv"]
    assert grid.scoring == "f1"
    voting = make_model("soft_voting").named_steps["votingclassifier"]
    assert [name for name, _ in voting.estimators] == ["rf", "xgb", "lgbm", "ada"]


def test_engineered_features_are_causal():
    from agents import engineer_features

    base = parse_sequence_text("\n".join(f"{70+i},{12+i*0.1}" for i in range(30)))
    changed_future = base.copy()
    changed_future.loc[20:, "HR"] = 180.0
    changed_future.loc[20:, "respr"] = 30.0
    x1, names = engineer_features(base, "engineered")
    x2, _ = engineer_features(changed_future, "engineered")
    assert len(names) > 20
    # Past rows must be identical: future cannot leak backwards.
    assert np.allclose(x1[:20], x2[:20], equal_nan=True)
    assert not np.allclose(x1[20:], x2[20:], equal_nan=True)


def test_xgboost_engineered_80_20_and_kpi_pathology(df):
    result = ModelAgent(
        model_key="xgb", feature_mode="engineered", split="80_20"
    ).train_test_participant(df, 2)
    assert result["feature_mode"] == "engineered"
    assert result["split"] == "80_20"
    assert len(result["feature_names"]) > 20
    assert result["kpi_cards"]
    assert result["pathology_panel"]
    assert result["executive_summary"]
    joined = " ".join(result["executive_summary"])
    assert "not adjusted" in joined
    # No invented modalities in pathology panel tests.
    panel_text = " ".join(item["test"] for item in result["pathology_panel"])
    for invented in ["EDA", "PSS", "STAI", "Temperature"]:
        assert invented not in panel_text


def test_strategy_benchmark_ablation_splits_cv(df):
    from agents import run_strategy_benchmark

    rows = run_strategy_benchmark(
        df, 2, model_keys=["rf100", "xgb"],
        feature_modes=["raw", "engineered"], splits=["70_30", "80_20"],
    )
    evaluations = {r["evaluation"] for r in rows}
    assert "within_participant_70_30" in evaluations
    assert "within_participant_80_20" in evaluations
    assert any("fold_cv" in e for e in evaluations)
    assert {r["feature_mode"] for r in rows} == {"raw", "engineered"}
    assert all(0 <= r["accuracy_pct"] <= 100 for r in rows)


def test_design_and_my_strategies_in_layout():
    import app as dash_app

    layout_text = str(dash_app.app.layout)
    for expected in [
        "XGBoost", "GridSearchCV", "Soft Voting", "Stacking",
        "Run My Strategy Ablation + CV", "70/30", "80/20",
        "NeuroPulse AI", "actual computed",
    ]:
        assert expected in layout_text
    assert "#FAF6EF" in dash_app.CSS
    assert "#213B30" in dash_app.CSS
    assert "np-kpi" in dash_app.CSS
