# Methodology

> **NeuroPulse** · Leakage-aware agentic AI stress monitoring
> **Lead Contributor:** Mr Muhammad Ayan Ali · **Co-contributor:** Umar Nasir · **Supervisor:** Prof. Didar Hussain
> **Base paper:** Iqbal, Curry & Ullah (2026), *Agentic AI System for Stress Monitoring: A Multi-agent Healthcare Crew* — [doi:10.1007/s44196-026-01215-0](https://doi.org/10.1007/s44196-026-01215-0)
> **Repository:** https://github.com/Ayyano/neuropulse-stress-monitor · **Live app:** https://neuropulse-stress-monitorg.streamlit.app


## Base system (faithful reproduction)

Following Iqbal, Curry & Ullah (2026): HR + respiratory-rate signals from
Stress-Predict, exactly two agents (Model Agent, Clinical Summary Agent),
Random Forest (`n_estimators=100`, `random_state=42`) and AdaBoost (paper-exact
`n_estimators=50,000` selectable; a labelled practical cap is used for
free-Colab runs), dynamic 3-section threshold, Dash interface,
Mistral via local Ollama with a clearly labelled non-LLM fallback, ReportLab
PDF reports.

## Proposed system (contribution 1)

AdaBoost is replaced by hyperparameter-tuned XGBoost; Random Forest is retained;
the two are combined with Soft Voting. Signals, agents, thresholding and
reporting stay identical to the base system so the model change is isolated.

## Advance System (contribution 2)

- Signals: HR, RR, EDA, TEMP (raw values plus personalised deltas)
- Personalisation: each participant's first 300 s define their baseline;
  features are deviations from that baseline
- Causal 60 s smoothing of predicted probabilities (past only — no future leak)
- Decision threshold (0.40 in the verified run) selected out-of-fold on
  training participants only, maximising F1 subject to a majority-class floor

## Evaluation design — the core of this project

| Protocol | Split | What it measures |
|---|---|---|
| Paper-style / leakage-prone | Random 70/30 row split | Performance when test rows come from already-seen participants (optimistic) |
| Leakage-free | 70/30 participant split (GroupShuffleSplit) | Generalisation to **unseen people** — the primary claim |
| Personalised | Within-participant 70/30, averaged | Performance when the model is calibrated to the same person |

Metrics throughout: Accuracy, Precision, Recall, F1-score, ROC-AUC, plus the
majority-class baseline. Leakage is only identified and measured; it is never
used for a final claim, and no result is manipulated or inflated.

---

**NeuroPulse documentation:** [Methodology](METHODOLOGY.md) · [Results](RESULTS.md) · [Reproducibility](REPRODUCIBILITY.md) · [Deployment](DEPLOYMENT.md) · [Ethics & Limitations](ETHICS_AND_LIMITATIONS.md) · [← Back to README](../README.md)

*Mr Muhammad Ayan Ali (Lead Contributor) · Umar Nasir (Co-contributor) · Supervisor: Prof. Didar Hussain. Research prototype — not a medical device.*
