# NeuroPulse AI App — Real Base-Paper Dataset Version

Dataset source (exact): https://github.com/italha-d/Stress-Predict-Dataset

Snapshot used: `f49d2eae603f90c3f0140fbbbae7c0480d651023`  
File: `Processed_data/Improved_All_Combined_hr_rsp_binary.csv`, copied to
`../data/Improved_All_Combined_hr_rsp_binary.csv` (byte-identical to that
repo snapshot). Participants 2–35 are present in the combined CSV
(112,516 HR/respiratory-rate samples; participant 1 is absent from this
combined file).

No synthetic 600-participant data is used in this app.

## Same as the base paper

Iqbal, Curry & Ullah (2026), *Agentic AI System for Stress Monitoring:
A Multi-agent Healthcare Crew*:

- Same real Stress-Predict HR/respiratory-rate dataset (URL above)
- Two primary agents, named **Model Agent** and **Clinical Summary Agent**
- scikit-learn classification with HR + respiratory rate
- Random Forest `n_estimators=100`, `random_state=42`
- AdaBoost exact base-paper estimator count selectable:
  **AdaBoost — base paper exact setting (`n_estimators=50,000`,
  `random_state=42`)**
- Dynamic 3-section threshold; exceeding it triggers the
  Clinical Summary Agent
- Dash dashboard with dataset upload, Train/Test button, and manual
  report-generation button
- Matplotlib/Seaborn charts, including confusion matrix and
  HR/RR actual-vs-predicted plots
- ReportLab PDF with clinical report, classification results,
  abnormal patterns, and recommendations
- Clinical Summary Agent calls local Ollama Mistral at
  `http://localhost:11434/api/generate` with model `mistral`, prompted
  for an approximately 1000-word structured report

## Adapted / practical differences (labelled in the app)

- **Default AdaBoost option is practical, not exact:** 200 depth-2 trees,
  learning rate 0.5. It is labelled as adapted because 50,000 estimators
  may be very slow. Select the 50,000 option for the exact reported count.
  Other AdaBoost settings were not fully specified in the paper, so the
  exact-count option uses sklearn defaults apart from `random_state=42`.
- **Dynamic-threshold formula is transparently adapted:** the paper
  describes three sections, a first-section personalized baseline, and a
  more-than-one-third trigger, but not an exact combining formula. This
  app uses `threshold = max(33.33%, first-section predicted stress %)`
  and triggers when remaining-sections predicted stress exceeds it.
- **Train/test evaluation is explicit:** selected-participant analysis
  uses a within-participant stratified 70/30 split. New sequences use a
  pooled model trained on all real participants.
- **Ollama fallback:** only if Ollama/Mistral is offline or unavailable,
  a structured template is used and clearly labelled
  “NOT LLM-generated”. It is never presented as Mistral output.
- Extra honest warnings and a paste/upload HR,RR sequence box were added.

## Checked real-data results (context shown in app)

- Random Forest within-participant mean accuracy: **92.10%**
- AdaBoost (practical) within-participant mean accuracy: **84.47%**
- Random Forest pooled random split: **73.79%** (participant leakage)
- Random Forest held-out participants: **57.56% (canonical leakage-free base RF; see docs/RESULTS.md)**

Pooled models generalize poorly to unseen people. Within-participant
results are personalized. Research/monitoring only — not diagnosis.

## Run on Mac / Linux

```bash
cd app
chmod +x start_mac_linux.sh
./start_mac_linux.sh
```

Then open http://127.0.0.1:8050

Manual alternative:

```bash
cd app
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

## Optional Ollama Mistral

Install Ollama, pull/run the `mistral` model, and keep Ollama running
locally. The app posts to `http://localhost:11434/api/generate` with
model `mistral`. Override with `OLLAMA_URL` / `OLLAMA_MODEL` environment
variables if needed. If Ollama is offline, the labelled template fallback
is used instead.

## How to use

1. Keep the loaded real dataset, or upload a Stress-Predict CSV with
   columns `Participant, HR, respr, Time(sec), Label`.
2. Select a real participant (2–35) and a model.
3. Click **Train / Test Model Agent**.
4. If the dynamic threshold is exceeded, the Clinical Summary Agent is
   triggered automatically. Otherwise use
   **Generate Clinical Report Manually**.
5. Click **Download ReportLab PDF** for the structured report with charts.
6. Or paste/upload a new `HR,RR` sequence and click
   **Analyze New Sequence** (pooled-model warning applies).

## Tests

```bash
cd app
NEUROPULSE_TEST_FAST=1 python -m pytest tests/test_app.py -q
```

Tests cover model settings (including the 50,000 AdaBoost option without
training it), dynamic thresholding, participant train/test, sequence
parsing, Ollama-offline fallback labelling, PDF generation, charts, and
Dash app import/layout. They do not require Ollama.

