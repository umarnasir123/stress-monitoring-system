"""
NeuroPulse AI — Dash dashboard (base-paper stack).

Run:
    python app.py
Then open http://127.0.0.1:8050

Same things as the base paper: real Stress-Predict HR/RR dataset, Model
Agent + Clinical Summary Agent, scikit-learn RF/AdaBoost, dynamic
3-section threshold, Dash upload/train/test/manual-report controls,
Matplotlib/Seaborn charts, ReportLab PDF, local Ollama Mistral summary
with clearly labelled template fallback if Ollama is offline.
"""
from __future__ import annotations

import base64
import io
import os
from pathlib import Path

import pandas as pd
from dash import Dash, Input, Output, State, dcc, html, no_update

from agents import (
    DATASET_SNAPSHOT,
    DATASET_URL,
    DESIGN,
    FEATURE_MODES,
    MODEL_OPTIONS,
    PRIMARY_FEATURE_MODE,
    PRIMARY_MODEL_KEY,
    SPLIT_OPTIONS,
    ClinicalSummaryAgent,
    ModelAgent,
    chart_data_uris,
    load_dataset,
    parse_sequence_text,
    run_strategy_benchmark,
    validate_dataset,
)

APP_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = APP_DIR.parent / "data" / "Improved_All_Combined_hr_rsp_binary.csv"

# Server-side dataset cache (local single-user research app).
_STATE: dict = {"df": None, "source": str(DEFAULT_DATA)}


def get_df() -> pd.DataFrame:
    if _STATE["df"] is None:
        _STATE["df"] = load_dataset(DEFAULT_DATA)
    return _STATE["df"]


def participant_options(df: pd.DataFrame) -> list[dict]:
    return [
        {"label": f"Participant {int(p)}", "value": int(p)}
        for p in sorted(df["Participant"].unique())
    ]


app = Dash(__name__, title="NeuroPulse AI — Stress-Predict")
server = app.server

try:
    _initial_df = get_df()
    _participants = participant_options(_initial_df)
    _default_participant = _participants[0]["value"] if _participants else None
    _dataset_status = (
        f"Loaded real Stress-Predict data: {len(_initial_df):,} samples, "
        f"participants {int(_initial_df['Participant'].min())}–{int(_initial_df['Participant'].max())}."
    )
except Exception as exc:  # keep UI importable; user can upload the CSV
    _participants, _default_participant = [], None
    _dataset_status = f"Default dataset not loaded ({exc}). Upload the Stress-Predict CSV below."


# User-preserved NeuroPulse calm/private earthy design language.
CSS = """
body { margin:0; background: linear-gradient(155deg,#F2E9DB 0%,#FAF6EF 48%,#EDF2EC 100%);
  color:#213B30; font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","Segoe UI",Inter,system-ui,sans-serif; }
.np-topbar { position:sticky; top:14px; z-index:40; display:flex; justify-content:space-between;
  align-items:center; padding:12px 20px; border-radius:999px; background:rgba(255,252,246,.88);
  border:1px solid rgba(107,86,71,.16); box-shadow:0 4px 14px rgba(33,59,48,.06); backdrop-filter:blur(20px); }
.np-panel { background:rgba(255,252,246,.88); border:1px solid rgba(107,86,71,.16);
  border-radius:26px; box-shadow:0 18px 42px rgba(72,54,40,.085); padding:24px; margin:18px 0; }
.np-kpi-row { display:flex; gap:12px; flex-wrap:wrap; margin:14px 0; }
.np-kpi { flex:1 1 160px; background:#FFFDF9; border:1px solid #DED2C0; border-radius:20px; padding:16px; }
.np-kpi-label { font-size:.72rem; letter-spacing:.08em; color:#7E7268; font-weight:700; text-transform:uppercase; }
.np-kpi-value { font-size:1.7rem; font-weight:800; color:#213B30; }
.np-btn { background:#213B30; color:#FAF6EF; border:0; border-radius:999px; padding:11px 18px;
  font-weight:700; cursor:pointer; margin:10px 8px 10px 0; }
.np-btn-secondary { background:#F2E9DB; color:#213B30; border:1px solid #DED2C0; }
.np-upload { border:1.5px dashed #4E6E58; background:#EDF3EE; border-radius:20px;
  padding:18px; text-align:center; margin:10px 0; cursor:pointer; }
.np-table { width:100%; border-collapse:collapse; background:#FFFDF9; border-radius:14px; overflow:hidden; }
.np-table th { background:#213B30; color:#FAF6EF; text-align:left; padding:9px; }
.np-table td { border-top:1px solid #DED2C0; padding:8px; vertical-align:top; }
"""
app.index_string = """
<!DOCTYPE html><html><head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}
<style>""" + CSS + """</style></head>
<body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>
"""

app.layout = html.Div(
    style={"maxWidth": "1180px", "margin": "0 auto", "padding": "20px"},
    children=[
        html.Div(className="np-topbar", children=[
            html.Div([
                html.Div("NeuroPulse AI", style={"fontWeight": "800", "fontSize": "1.05rem"}),
                html.Div("Calm · Private · Personal Stress Sanctuary",
                         style={"fontSize": ".74rem", "color": DESIGN["muted"]}),
            ]),
            html.Div("100% local · HR/RR only · 2 agents",
                     style={"background": DESIGN["beige"], "borderRadius": "999px",
                            "padding": "7px 13px", "fontSize": ".78rem", "fontWeight": "650"}),
        ]),
        html.Div(className="np-panel", children=[
            html.Div("✦ GENTLE · PRIVATE · BASE-PAPER DATASET + MY STRATEGIES",
                     style={"letterSpacing": ".12em", "fontSize": ".74rem",
                            "color": DESIGN["sage"], "fontWeight": "800"}),
            html.H1("NeuroPulse AI — Agentic Stress Monitoring",
                    style={"color": DESIGN["forest"], "margin": "8px 0"}),
            html.P(
                "Mera design/report style aur XGBoost/ensemble strategies preserve hain; "
                "baaki sab base paper jaisa same hai: real Stress-Predict HR/RR dataset, "
                "Model Agent + Clinical Summary Agent, dynamic threshold, Dash, "
                "Matplotlib/Seaborn, ReportLab aur local Ollama Mistral."
            ),
            html.P([
                "Dataset source: ",
                html.A(DATASET_URL, href=DATASET_URL, target="_blank"),
                f" (snapshot {DATASET_SNAPSHOT}; "
                "Processed_data/Improved_All_Combined_hr_rsp_binary.csv).",
            ]),
            html.Div(
                style={"background": "#FBEFEC", "border": f"1px solid {DESIGN['terracotta']}",
                       "padding": "13px", "borderRadius": "16px"},
                children=[
                    html.Strong("Honest warnings: "),
                    "Research/monitoring only — not medical diagnosis. Metrics are actual "
                    "computed values and are never adjusted to beat the base paper by "
                    "5 points or any target. Pooled HR/RR models generalize poorly to "
                    "unseen people (checked held-out-participant RF accuracy 58.96%; "
                    "within-participant RF mean 92.10% is personalized). No synthetic "
                    "600 data, and no invented EDA/temperature/PSS/STAI values. "
                    "AdaBoost 50,000 is the exact base-paper count and may be very slow.",
                ],
            ),
        ]),
        html.Div(className="np-panel", children=[
            html.H2("1. Dataset — base paper same"),
            html.Div(id="dataset-status", children=_dataset_status),
            dcc.Upload(
                id="upload-dataset",
                children=html.Div("Upload Stress-Predict CSV (Participant, HR, respr, Time(sec), Label)"),
                className="np-upload", multiple=False,
            ),
            html.H2("2. Model Agent — meri strategies + base-paper models"),
            html.Label("Real participant"),
            dcc.Dropdown(id="participant", options=_participants, value=_default_participant),
            html.Label("Model (RF/AdaBoost base paper · XGBoost/LightGBM/ensembles meri strategy)"),
            dcc.Dropdown(
                id="model-key",
                options=[{"label": label, "value": key} for key, label in MODEL_OPTIONS.items()],
                value=PRIMARY_MODEL_KEY,
            ),
            html.Label("Feature strategy / ablation track"),
            dcc.Dropdown(
                id="feature-mode",
                options=[{"label": label, "value": key} for key, label in FEATURE_MODES.items()],
                value=PRIMARY_FEATURE_MODE,
            ),
            html.Label("Train/test split"),
            dcc.Dropdown(
                id="split",
                options=[{"label": label, "value": key} for key, label in SPLIT_OPTIONS.items()],
                value="70_30",
            ),
            html.Label([
                dcc.Checklist(
                    id="use-ollama",
                    options=[{"label": " Clinical Summary Agent: local Ollama Mistral "
                                        "(http://localhost:11434/api/generate, model mistral); "
                                        "labelled template fallback only if offline", "value": "yes"}],
                    value=["yes"],
                )
            ]),
            html.Button("Train / Test Model Agent", id="train-test", n_clicks=0, className="np-btn"),
            html.Button("Run My Strategy Ablation + CV", id="run-benchmark", n_clicks=0,
                        className="np-btn np-btn-secondary"),
            html.Button("Generate Clinical Report Manually", id="manual-report", n_clicks=0,
                        className="np-btn np-btn-secondary"),
            html.Button("Download My ReportLab PDF", id="download-pdf-btn", n_clicks=0,
                        className="np-btn np-btn-secondary"),
            dcc.Download(id="download-pdf"),
            dcc.Loading(html.Div(id="agent-status")),
            html.Div(id="kpi-cards"),
            html.Div(id="metrics"),
            html.Div(id="benchmark-output"),
            html.Img(id="gauge-chart", style={"width": "100%", "marginTop": "16px"}),
            html.Img(id="hr-rr-chart", style={"width": "100%", "marginTop": "16px"}),
            html.Img(id="confusion-chart", style={"width": "520px", "maxWidth": "100%", "marginTop": "16px"}),
        ]),
        html.Div(className="np-panel", children=[
            html.H2("Clinical Summary Agent"),
            html.Div(id="summary-source", style={"fontStyle": "italic", "color": DESIGN["muted"]}),
            html.Pre(id="summary-text",
                     style={"whiteSpace": "pre-wrap", "background": DESIGN["cream"],
                            "border": f"1px solid {DESIGN['border']}", "borderRadius": "16px",
                            "padding": "16px"}),
            html.H2("3. New HR,RR sequence"),
            html.P(
                "Paste one HR,respiratory-rate pair per line, or upload a two-column CSV. "
                "Selected model/feature strategy will be trained pooled on all real "
                "participants — unseen-person warning applies."
            ),
            dcc.Textarea(
                id="sequence-text",
                placeholder="72,12.5\n74,13.0\n88,16.2\n...",
                style={"width": "100%", "height": "140px", "borderRadius": "14px",
                       "border": f"1px solid {DESIGN['border']}", "padding": "12px"},
            ),
            dcc.Upload(
                id="upload-sequence",
                children=html.Div("Or upload HR,RR sequence CSV"),
                className="np-upload", multiple=False,
            ),
            html.Button("Analyze New Sequence", id="analyze-sequence", n_clicks=0, className="np-btn"),
        ]),
        dcc.Store(id="result-store"),
        dcc.Store(id="summary-store"),
        dcc.Store(id="benchmark-store"),
    ],
)

def _decode_upload(contents: str) -> bytes:
    _, encoded = contents.split(",", 1)
    return base64.b64decode(encoded)


def _kpi_children(result: dict) -> html.Div:
    cards = [
        html.Div(className="np-kpi", children=[
            html.Div(kpi["label"], className="np-kpi-label"),
            html.Div(kpi["value"], className="np-kpi-value"),
            html.Div(kpi["sub"], style={"color": DESIGN["muted"], "fontSize": ".82rem"}),
        ])
        for kpi in result.get("kpi_cards", [])
    ]
    return html.Div(cards, className="np-kpi-row")


def _metrics_children(result: dict) -> html.Div:
    dyn = result["dynamic_threshold"]
    rows = [
        ("Executive tier", result.get("triage_severity")),
        ("Mode", result["mode"]),
        ("Participant", result.get("participant")),
        ("Model", result["model_label"]),
        ("Feature strategy", result.get("feature_mode_label")),
        ("Features used", len(result.get("feature_names", []))),
        ("Split", str(result.get("split", "")).replace("_", "/")),
        ("Trained on", result["trained_on"]),
        ("Samples", result["n_samples"]),
        ("Predicted stress", f"{result['predicted_stress_pct']}%"),
        ("Section stress % (3 sections)", str(dyn["section_stress_pct"])),
        ("Dynamic threshold", f"{dyn['dynamic_threshold_pct']}%"),
        ("Remaining-sections stress", f"{dyn['remaining_sections_stress_pct']}%"),
        ("Clinical summary auto-triggered", str(dyn["report_triggered"])),
    ]
    if result.get("metrics"):
        m = result["metrics"]
        rows += [
            ("Test accuracy (actual computed)", f"{m['accuracy_pct']}%"),
            ("Precision / Recall / F1", f"{m['precision_pct']}% / {m['recall_pct']}% / {m['f1_pct']}%"),
            ("ROC-AUC", m["roc_auc"]),
        ]
    children = [
        html.H3("Executive Summary — mera report style"),
        html.Ul([html.Li(point) for point in result.get("executive_summary", [])]),
        html.Table(
            [html.Tr([html.Th("Item"), html.Th("Value")])] +
            [html.Tr([html.Td(str(k)), html.Td(str(v))]) for k, v in rows],
            className="np-table",
        ),
        html.H3("Pathology-Style HR/RR Panel"),
        html.P("HR/RR only — EDA, temperature, PSS aur STAI is real dataset mein nahi hain, "
               "is liye invent nahi kiye gaye."),
        html.Table(
            [html.Tr([html.Th("Test"), html.Th("Result"), html.Th("Unit"),
                      html.Th("Reference / guide"), html.Th("Flag")])] +
            [
                html.Tr([
                    html.Td([html.Strong(item["test"]), html.Br(),
                             html.Span(item["significance"],
                                       style={"color": DESIGN["muted"], "fontSize": ".8rem"})]),
                    html.Td(str(item["result"])), html.Td(item["unit"]),
                    html.Td(item["reference"]),
                    html.Td(html.Strong(item["flag"])),
                ])
                for item in result.get("pathology_panel", [])
            ],
            className="np-table",
        ),
    ]
    return html.Div(children)


def _benchmark_children(rows: list[dict]) -> html.Div:
    usable = [r for r in rows if "accuracy_pct" in r]
    if not usable:
        return html.Div("Benchmark complete; no usable metric rows.")
    return html.Div([
        html.H3("My Strategy Benchmark — Ablation (raw vs engineered), 70/30, 80/20, CV"),
        html.P("Har number actual computed hai; base paper se 5 zyada karne ke liye "
               "koi number adjust nahi kiya gaya."),
        html.Table(
            [html.Tr([html.Th("Model"), html.Th("Features"), html.Th("Evaluation"),
                      html.Th("Accuracy"), html.Th("F1"), html.Th("AUC")])] +
            [
                html.Tr([
                    html.Td(r["model_key"]), html.Td(r["feature_mode"]),
                    html.Td(r["evaluation"]), html.Td(f"{r['accuracy_pct']}%"),
                    html.Td(f"{r['f1_pct']}%"), html.Td(str(r["roc_auc"])),
                ])
                for r in usable
            ],
            className="np-table",
        ),
    ])

def _maybe_summary(result: dict, use_ollama: bool, force: bool = False):
    if force or result["dynamic_threshold"]["report_triggered"]:
        summary = ClinicalSummaryAgent().generate(result, use_ollama=use_ollama)
        return summary, summary["source"], summary["text"]
    return None, (
        "Clinical Summary Agent not auto-triggered: dynamic threshold was not exceeded. "
        "Use 'Generate Clinical Report Manually' to create a report anyway."
    ), ""


@app.callback(
    Output("dataset-status", "children"),
    Output("participant", "options"),
    Output("participant", "value"),
    Input("upload-dataset", "contents"),
    State("upload-dataset", "filename"),
    prevent_initial_call=True,
)
def on_upload_dataset(contents, filename):
    if not contents:
        return no_update, no_update, no_update
    try:
        df = validate_dataset(pd.read_csv(io.BytesIO(_decode_upload(contents))))
    except Exception as exc:
        return f"Upload rejected: {exc}", no_update, no_update
    _STATE["df"] = df
    _STATE["source"] = filename or "uploaded dataset"
    options = participant_options(df)
    return (
        f"Loaded uploaded real dataset '{filename}': {len(df):,} samples, "
        f"participants {int(df['Participant'].min())}–{int(df['Participant'].max())}.",
        options,
        options[0]["value"] if options else None,
    )


@app.callback(
    Output("agent-status", "children"),
    Output("kpi-cards", "children"),
    Output("metrics", "children"),
    Output("gauge-chart", "src"),
    Output("hr-rr-chart", "src"),
    Output("confusion-chart", "src"),
    Output("result-store", "data"),
    Output("summary-store", "data"),
    Output("summary-source", "children"),
    Output("summary-text", "children"),
    Input("train-test", "n_clicks"),
    State("participant", "value"),
    State("model-key", "value"),
    State("feature-mode", "value"),
    State("split", "value"),
    State("use-ollama", "value"),
    prevent_initial_call=True,
)
def on_train_test(n_clicks, participant, model_key, feature_mode, split, use_ollama):
    if not n_clicks or participant is None:
        return (no_update,) * 10
    try:
        result = ModelAgent(
            model_key=model_key, feature_mode=feature_mode, split=split
        ).train_test_participant(get_df(), int(participant))
    except Exception as exc:
        return f"Model Agent error: {exc}", "", "", None, None, None, None, None, "", ""
    charts = chart_data_uris(result)
    summary, source, text = _maybe_summary(result, use_ollama="yes" in (use_ollama or []))
    status = (
        f"Model Agent complete. Dynamic threshold triggered: "
        f"{result['dynamic_threshold']['report_triggered']}."
    )
    return (
        status, _kpi_children(result), _metrics_children(result),
        charts["gauge_strip"], charts["hr_rr"], charts["confusion_matrix"],
        result, summary, source, text,
    )


@app.callback(
    Output("agent-status", "children", allow_duplicate=True),
    Output("kpi-cards", "children", allow_duplicate=True),
    Output("metrics", "children", allow_duplicate=True),
    Output("gauge-chart", "src", allow_duplicate=True),
    Output("hr-rr-chart", "src", allow_duplicate=True),
    Output("confusion-chart", "src", allow_duplicate=True),
    Output("result-store", "data", allow_duplicate=True),
    Output("summary-store", "data", allow_duplicate=True),
    Output("summary-source", "children", allow_duplicate=True),
    Output("summary-text", "children", allow_duplicate=True),
    Input("analyze-sequence", "n_clicks"),
    State("sequence-text", "value"),
    State("upload-sequence", "contents"),
    State("model-key", "value"),
    State("feature-mode", "value"),
    State("split", "value"),
    State("use-ollama", "value"),
    prevent_initial_call=True,
)
def on_analyze_sequence(n_clicks, sequence_text, upload_contents, model_key, feature_mode, split, use_ollama):
    if not n_clicks:
        return (no_update,) * 10
    try:
        if upload_contents:
            text = _decode_upload(upload_contents).decode("utf-8", errors="ignore")
        else:
            text = sequence_text or ""
        sequence = parse_sequence_text(text)
        result = ModelAgent(model_key=model_key, feature_mode=feature_mode, split=split).train_pooled_and_predict_sequence(get_df(), sequence)
    except Exception as exc:
        return f"Model Agent sequence error: {exc}", "", "", None, None, None, None, None, "", ""
    charts = chart_data_uris(result)
    summary, source, text = _maybe_summary(result, use_ollama="yes" in (use_ollama or []))
    return (
        "Model Agent sequence analysis complete (pooled model — unseen-person warning applies).",
        _kpi_children(result), _metrics_children(result),
        charts["gauge_strip"], charts["hr_rr"], charts["confusion_matrix"],
        result, summary, source, text,
    )



@app.callback(
    Output("benchmark-output", "children"),
    Output("benchmark-store", "data"),
    Input("run-benchmark", "n_clicks"),
    State("participant", "value"),
    prevent_initial_call=True,
)
def on_run_benchmark(n_clicks, participant):
    if not n_clicks or participant is None:
        return no_update, no_update
    try:
        rows = run_strategy_benchmark(get_df(), int(participant))
    except Exception as exc:
        return f"Benchmark error: {exc}", None
    return _benchmark_children(rows), rows


@app.callback(
    Output("summary-store", "data", allow_duplicate=True),
    Output("summary-source", "children", allow_duplicate=True),
    Output("summary-text", "children", allow_duplicate=True),
    Input("manual-report", "n_clicks"),
    State("result-store", "data"),
    State("use-ollama", "value"),
    prevent_initial_call=True,
)
def on_manual_report(n_clicks, result, use_ollama):
    if not n_clicks:
        return no_update, no_update, no_update
    if not result:
        return None, "Run Train/Test or Analyze New Sequence first.", ""
    summary = ClinicalSummaryAgent().generate(
        result, use_ollama="yes" in (use_ollama or [])
    )
    return summary, summary["source"], summary["text"]


@app.callback(
    Output("download-pdf", "data"),
    Input("download-pdf-btn", "n_clicks"),
    State("result-store", "data"),
    State("summary-store", "data"),
    State("benchmark-store", "data"),
    prevent_initial_call=True,
)
def on_download_pdf(n_clicks, result, summary, benchmark):
    if not n_clicks or not result:
        return no_update
    if not summary:
        summary = ClinicalSummaryAgent().generate(result, use_ollama=False)
    pdf = ClinicalSummaryAgent().make_pdf(result, summary, benchmark=benchmark)
    return dcc.send_bytes(pdf, "neuropulse_clinical_summary.pdf")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8050"))
    app.run(host="127.0.0.1", port=port, debug=False)
