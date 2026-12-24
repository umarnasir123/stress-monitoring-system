<div align="center">

<picture>
  <source media="(max-width: 640px)" srcset="assets/neuro-pulse-mobile.svg">
  <img alt="NeuroPulse — leakage-aware agentic stress monitoring" src="assets/neuro-pulse-hero.svg" width="100%">
</picture>

# NeuroPulse

**Physiological stress monitoring, measured honestly.**

<br>

[![Live App](https://img.shields.io/badge/OPEN-LIVE_APP-C6F432?style=for-the-badge&logo=streamlit&logoColor=0B0B0C)](https://neuropulse-stress-monitorg.streamlit.app)
[![Open in Colab](https://img.shields.io/badge/RUN-IN_COLAB-FFFFFF?style=for-the-badge&logo=googlecolab&logoColor=0B0B0C)](https://colab.research.google.com/github/umarnasir123/stress-monitoring-system/blob/main/experiments/notebooks/NeuroPulse_Complete_Advance_System.ipynb)
[![Base Paper](https://img.shields.io/badge/READ-BASE_PAPER-0B0B0C?style=for-the-badge&logo=doi&logoColor=C6F432)](https://doi.org/10.1007/s44196-026-01215-0)

<br>

**Muhammad Ayan Ali** · **Umar Nasir** · **Prof. Didar Hussain**

</div>

---

<table>
<tr>
<td width="33%" align="center" bgcolor="#0B0B0C">
<br>
<font color="#C6F432"><b>64.17%</b></font><br>
<font color="#FFFFFF"><b>HELD-OUT ACCURACY</b></font><br>
<sub><font color="#FFFFFF">Advance System</font></sub>
<br><br>
</td>
<td width="33%" align="center" bgcolor="#0B0B0C">
<br>
<font color="#C6F432"><b>0.452</b></font><br>
<font color="#FFFFFF"><b>LEAKAGE-FREE F1</b></font><br>
<sub><font color="#FFFFFF">Across 11 unseen people</font></sub>
<br><br>
</td>
<td width="33%" align="center" bgcolor="#0B0B0C">
<br>
<font color="#C6F432"><b>0.631</b></font><br>
<font color="#FFFFFF"><b>ROC-AUC</b></font><br>
<sub><font color="#FFFFFF">Out-of-participant evaluation</font></sub>
<br><br>
</td>
</tr>
</table>

## The question

Most stress-detection systems report how accurately they predict unseen
rows. NeuroPulse asks the harder question:

> **How much performance remains when the people themselves are unseen?**

This repository reproduces the base agentic system, separates leakage-prone
from leakage-free evaluation, and advances the result with multimodal
signals and deployable monitoring logic.

---

## Why this project is different

| | |
|:--|:--|
| **PARTICIPANT-SAFE** | 23 participants for training; 11 unseen participants for testing |
| **LEAKAGE-AWARE** | Random-split and held-out-participant regimes are reported separately |
| **MULTIMODAL** | Heart rate, respiratory rate, EDA, and skin temperature |
| **PERSON-RELATIVE** | Features use a personalised baseline from the first 300 seconds |
| **REAL-TIME READY** | Causal 60-second smoothing and a threshold selected on training data |
| **REPRODUCIBLE** | Colab notebooks, scripts, raw CSVs, reports, and figures included |

---

## Headline results

| Evaluation regime | System | Accuracy | Precision | Recall | F1 | ROC-AUC |
|:--|:--|--:|--:|--:|--:|--:|
| Held-out participants | Base Random Forest | 57.56% | 0.357 | 0.334 | 0.345 | 0.518 |
| Held-out participants | Proposed Soft Voting | 60.69% | 0.367 | 0.243 | 0.292 | 0.527 |
| **Held-out participants** | **NeuroPulse Advance System** | **64.17%** | **0.463** | **0.441** | **0.452** | **0.631** |
| Paper-style random split | Proposed Soft Voting | 74.20% | 0.695 | 0.376 | 0.488 | 0.773 |
| Within-participant mean | Random Forest / ExtraTrees | 92.10% / 92.19% | — | — | 0.877 / 0.878 | 0.970 |

<blockquote>
<b>Honest reading.</b> The Advance System beats the reproduced base Random
Forest on every leakage-free metric. Its accuracy remains below the
66.55% majority baseline, so it is not positioned as a diagnostic device.
F1 and ROC-AUC are reported beside accuracy to make that limitation visible.
</blockquote>

Full evidence: [`docs/RESULTS.md`](docs/RESULTS.md) ·
[`results/all_experiment_results.csv`](results/all_experiment_results.csv)

---

## System architecture

```mermaid
flowchart LR
    subgraph Signals["PHYSIOLOGICAL SIGNALS"]
        HR["Heart rate"]
        RR["Respiratory rate"]
        EDA["EDA"]
        TEMP["Skin temperature"]
    end

    subgraph Core["TWO-AGENT CORE"]
        MA["Model Agent<br/>RF + tuned XGBoost<br/>Soft voting"]
        CA["Clinical Summary Agent<br/>Mistral / Ollama<br/>Labelled fallback"]
    end

    HR --> MA
    RR --> MA
    EDA -. "Advance only" .-> MA
    TEMP -. "Advance only" .-> MA
    MA -->|"Probability + threshold"| CA
    CA --> UI["Streamlit / Dash"]
    CA --> PDF["Clinical PDF"]

    classDef black fill:#0B0B0C,stroke:#C6F432,color:#FFFFFF,stroke-width:2px
    classDef lime fill:#C6F432,stroke:#FFFFFF,color:#0B0B0C,stroke-width:2px
    class HR,RR,EDA,TEMP,MA,CA,UI,PDF black
    class MA lime
```

The base and proposed systems use HR + RR. EDA, TEMP, personalised baseline
deltas, causal smoothing, and the training-selected threshold belong only
to the Advance System.

---

## What was contributed

<table>
<tr>
<td width="50%" bgcolor="#0B0B0C">
<font color="#C6F432"><b>01 · LEAKAGE AUDIT</b></font><br>
<font color="#FFFFFF">One pipeline. Two evaluation regimes. The protocol gap is visible.</font>
</td>
<td width="50%" bgcolor="#0B0B0C">
<font color="#C6F432"><b>02 · ADVANCED ENSEMBLE</b></font><br>
<font color="#FFFFFF">Tuned XGBoost and soft voting replace and extend the base learner.</font>
</td>
</tr>
<tr>
<td bgcolor="#0B0B0C">
<font color="#C6F432"><b>03 · MULTIMODAL FEATURES</b></font><br>
<font color="#FFFFFF">EDA, temperature, and person-relative deltas improve transfer.</font>
</td>
<td bgcolor="#0B0B0C">
<font color="#C6F432"><b>04 · DEPLOYABLE LOGIC</b></font><br>
<font color="#FFFFFF">Causal smoothing and out-of-fold threshold selection.</font>
</td>
</tr>
<tr>
<td bgcolor="#0B0B0C">
<font color="#C6F432"><b>05 · TWO PRODUCTION UIS</b></font><br>
<font color="#FFFFFF">Streamlit and Dash interfaces plus printable clinical reports.</font>
</td>
<td bgcolor="#0B0B0C">
<font color="#C6F432"><b>06 · FULL REPRODUCIBILITY</b></font><br>
<font color="#FFFFFF">Notebooks, scripts, CSVs, PDFs, and evidence figures included.</font>
</td>
</tr>
</table>

---

## Live application

<div align="center">

[![Launch NeuroPulse](https://img.shields.io/badge/LAUNCH-NEUROPULSE-C6F432?style=for-the-badge&logo=streamlit&logoColor=0B0B0C)](https://neuropulse-stress-monitorg.streamlit.app)

</div>

- **Patient Q&A & clinical PDF** — guided assessment and printable summary
- **CSV session scoring** — score a session with the trained ensemble
- **Held-out benchmarks** — leakage-free metrics and participant lists

> The deployed app serves the proposed HR/RR system. The multimodal Advance
> System is evaluated in the notebooks and research reports.

---

## Evidence

<table>
<tr>
<td align="center" width="50%">
<img src="assets/figures/fig_base_vs_advance.png" alt="Base vs Advance comparison" width="100%">
<br><b>Base vs Advance</b>
</td>
<td align="center" width="50%">
<img src="assets/figures/fig_leakage_inflation.png?v=3" alt="Leakage inflation" width="100%">
<br><b>Leakage inflation</b>
</td>
</tr>
<tr>
<td align="center" width="50%">
<img src="assets/figures/fig_roc.png" alt="ROC curves" width="100%">
<br><b>ROC curves</b>
</td>
<td align="center" width="50%">
<img src="assets/figures/fig_confusion.png" alt="Confusion matrix" width="100%">
<br><b>Confusion matrix</b>
</td>
</tr>
</table>

Detailed reports are available in [`reports/`](reports/).

---

## Run it

### Quick start

```bash
git clone https://github.com/umarnasir123/stress-monitoring-system.git
cd stress-monitoring-system
pip install -r requirements.txt
streamlit run app.py
```

### Reproduce every number

Open the complete notebook in Google Colab, then select
**Runtime → Run all**:

**[NeuroPulse Complete Advance System](experiments/notebooks/NeuroPulse_Complete_Advance_System.ipynb)**

Or run the script:

```bash
pip install -r experiments/requirements.txt
python experiments/neuropulse_complete_advance_system.py
```

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for expected outputs.

---

## Documentation

| Document | Purpose |
|:--|:--|
| [`METHODOLOGY.md`](docs/METHODOLOGY.md) | Systems, features, splits, leakage controls, thresholds |
| [`RESULTS.md`](docs/RESULTS.md) | Full metric tables across evaluation regimes |
| [`REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | Exact rerun instructions and outputs |
| [`ETHICS_AND_LIMITATIONS.md`](docs/ETHICS_AND_LIMITATIONS.md) | Scope, calibration, and limitations |
| [`DEPLOYMENT.md`](docs/DEPLOYMENT.md) | Streamlit deployment configuration |

---

## Repository structure

```text
stress-monitoring-system/
├── app.py                  # Streamlit application
├── app/                    # Dash clinical interface
├── experiments/
│   ├── notebooks/          # Executed Colab notebooks
│   ├── neuropulse_complete_advance_system.py
│   └── real_dataset_pipeline.py
├── results/                # Raw experiment CSVs
├── reports/                # Research PDF reports
├── assets/                 # Figures and README visual assets
├── docs/                   # Methodology and evaluation notes
├── data/                   # Dataset download instructions
├── CITATION.cff
└── LICENSE
```

---

## Roadmap

- [ ] Multi-seed participant splits with confidence intervals
- [ ] Multimodal Advance System in the live app
- [ ] On-device and wearable streaming inference
- [ ] External validation on an independent cohort

---

## Citation

```bibtex
@article{iqbal2026agentic,
  title   = {Agentic AI System for Stress Monitoring: A Multi-agent Healthcare Crew},
  author  = {Iqbal, Curry and Ullah},
  journal = {International Journal of Computational Intelligence Systems},
  year    = {2026},
  doi     = {10.1007/s44196-026-01215-0}
}

@software{neuropulse2026,
  title   = {NeuroPulse: Leakage-Aware Agentic AI Stress Monitoring},
  author  = {Muhammad Ayan Ali and Umar Nasir},
  year    = {2026},
  url     = {https://github.com/umarnasir123/stress-monitoring-system}
}
```

Repository metadata: [`CITATION.cff`](CITATION.cff)

---

## Authors

| Contributor | Role |
|:--|:--|
| **Muhammad Ayan Ali** | Lead contributor — ensemble, Advance System, applications, evaluation |
| **Umar Nasir** | Co-contributor — ensemble, Advance System, applications |
| **Prof. Didar Hussain** | Supervisor |

---

## Disclaimer

> NeuroPulse is a research prototype for academic study and personal wellness
> awareness. It is **not a medical device** and does **not provide a medical
> diagnosis**. Consult a qualified clinician for health concerns.

See [`docs/ETHICS_AND_LIMITATIONS.md`](docs/ETHICS_AND_LIMITATIONS.md).

## License

Released under the [MIT License](LICENSE).

<div align="center">
<br>
<font color="#0B0B0C"><b>MEASURED HONESTLY · BUILT TO GENERALISE</b></font>
<br><br>
</div>
