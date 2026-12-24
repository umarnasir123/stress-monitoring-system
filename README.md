<div align="center">

<picture><source media="(max-width: 640px)" srcset="assets/hero-mobile.svg?v=navy-coral-cream"><img alt="NeuroPulse — Leakage-Aware Agentic Stress Monitoring" src="assets/hero-final-v3.svg?v=navy-coral-cream" width="100%"></picture>

![NeuroPulse principles](assets/typing-v4.svg?v=navy-coral-cream)

### A two-agent AI system for physiological stress monitoring — reproduced, audited for data leakage, and advanced.

**Umar Nasir** &nbsp;·&nbsp; [@umarnasir123](https://github.com/umarnasir123)
<br>
Lead Contributor: **Mr Muhammad Ayan Ali** &nbsp;·&nbsp; Co-contributor: **Umar Nasir**
<br>
Supervisor: **Prof. Didar Hussain**

<br>

[![Live App](https://img.shields.io/badge/▶_Live_App-Streamlit-FF6F61?style=for-the-badge&logo=streamlit&logoColor=white)](https://neuropulse-stress-monitorg.streamlit.app)
[![Open in Colab](https://img.shields.io/badge/▶_Run_in-Colab-102A43?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/umarnasir123/stress-monitoring-system/blob/main/experiments/notebooks/NeuroPulse_Complete_Advance_System.ipynb)
[![Base Paper](https://img.shields.io/badge/Base_Paper-DOI_10.1007%2Fs44196--026--01215--0-102A43?style=for-the-badge)](https://doi.org/10.1007/s44196-026-01215-0)

[![Python](https://img.shields.io/badge/Python-3.11-102A43?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-FF6F61?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Tuned-163A5F?style=flat-square)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF6F61?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Dash](https://img.shields.io/badge/Dash-Clinical_UI-163A5F?style=flat-square&logo=plotly&logoColor=white)](https://dash.plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-FF6F61?style=flat-square)](LICENSE)
[![Evaluation](https://img.shields.io/badge/Evaluation-Held--Out_Participants-102A43?style=flat-square)](docs/RESULTS.md)

**[Live Demo](https://neuropulse-stress-monitorg.streamlit.app)** ·
**[Results](docs/RESULTS.md)** ·
**[Methodology](docs/METHODOLOGY.md)** ·
**[Reproducibility](docs/REPRODUCIBILITY.md)** ·
**[Ethics & Limitations](docs/ETHICS_AND_LIMITATIONS.md)** ·
**[Deployment](docs/DEPLOYMENT.md)**

</div>

---

> [!IMPORTANT]
> **The question most stress-detection projects skip:** how much reported
> performance survives when the test participants have *never been seen*
> during training? NeuroPulse measures that gap instead of hiding it — then
> builds an Advance System that closes part of it, honestly.

NeuroPulse builds on Iqbal, Curry & Ullah (2026), *Agentic AI System for
Stress Monitoring: A Multi-agent Healthcare Crew*
([DOI: 10.1007/s44196-026-01215-0](https://doi.org/10.1007/s44196-026-01215-0)),
which pairs a **Model Agent** with a **Clinical Summary Agent** over
heart-rate (HR) and respiratory-rate (RR) signals from the public
[Stress-Predict dataset](https://github.com/italha-d/Stress-Predict-Dataset).
This repository reproduces that system, audits it under leakage-prone and
leakage-free evaluation, contributes a tuned-XGBoost soft-voting ensemble,
and extends it into a multimodal Advance System — with every number
computed by the included code, traceable to the result files.

<div align="center"><img src="assets/divider-v2.svg?v=navy-coral-cream" alt="" width="100%"></div>

## At a glance

<div align="center">
<img src="assets/at-a-glance-v3.svg?v=navy-coral-cream" alt="NeuroPulse at a glance — illustrated summary" width="100%">
</div>

<details>
<summary><b>At a glance as a table (text version)</b></summary>

| | |
|---|---|
| 🎯 **Problem** | Wearable stress detection that generalises to *unseen people*, not just unseen rows |
| 🤖 **System** | Model Agent + Clinical Summary Agent (exactly two agents, as in the base paper) |
| 🧪 **Evaluation** | Paper-style random split **vs** leakage-free held-out participants (23 train / 11 test, overlap = 0) |
| 📈 **Advance System** | HR + RR + EDA + TEMP, personalised baseline deltas, soft voting, causal smoothing |
| 🏆 **Best leakage-free** | **F1 0.452 · ROC-AUC 0.631** — ahead of base-paper RF on *every* metric |
| 🚀 **Deliverables** | Live Streamlit app · Dash clinical UI · Colab notebooks · PDF reports · raw result CSVs |

</details>

<div align="center"><img src="assets/divider-v2.svg?v=navy-coral-cream" alt="" width="100%"></div>

## Headline results

<div align="center">
<img src="assets/headline-v3.svg?v=navy-coral-cream" alt="Headline results — three evaluation regimes illustrated" width="100%">
</div>

Three evaluation regimes, reported separately and never mixed:

| Regime | System | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Leakage-free, held-out participants | Base paper Random Forest | 57.56% | 0.357 | 0.334 | 0.345 | 0.518 |
| Leakage-free, held-out participants | Proposed Soft Voting (RF + tuned XGBoost) | 60.69% | 0.367 | 0.243 | 0.292 | 0.527 |
| **Leakage-free, held-out participants** | **⭐ NeuroPulse Advance System** | **64.17%** | **0.463** | **0.441** | **0.452** | **0.631** |
| Paper-style random split (seen participants) | Proposed Soft Voting | 74.20% | 0.695 | 0.376 | 0.488 | 0.773 |
| Personalised within-participant (mean) | Random Forest / ExtraTrees | 92.10% / 92.19% | — | — | 0.877 / 0.878 | 0.970 |

<div align="center">
<picture><source media="(max-width: 640px)" srcset="assets/stats-mobile.svg?v=navy-coral-cream"><img alt="Animated leakage-free ROC-AUC comparison" src="assets/stats-v4.svg?v=navy-coral-cream" width="100%"></picture>
</div>

> [!NOTE]
> **Honest reading.** The Advance System beats the base-paper Random Forest
> on every leakage-free metric, yet its accuracy (64.17%) stays below the
> 66.55% majority-class baseline — which detects no stress at all (F1 = 0).
> That is exactly why this project reports F1 and ROC-AUC next to accuracy,
> and why the base paper's 97% headline (undocumented split; not reproduced
> under any documented split) is audited rather than repeated.
> Full tables: [`docs/RESULTS.md`](docs/RESULTS.md) ·
> raw values: [`results/all_experiment_results.csv`](results/all_experiment_results.csv)

<div align="center"><img src="assets/divider-v2.svg?v=navy-coral-cream" alt="" width="100%"></div>

## What we contributed

<div align="center">
<img src="assets/contributions-v3.svg?v=navy-coral-cream" alt="What we contributed — illustrated summary" width="100%">
</div>

<details>
<summary><b>Contributions as a table (text version)</b></summary>

| # | Contribution | Why it matters |
|---|---|---|
| 1 | **Leakage audit** of the base system | Same pipeline, two regimes — quantifies how much "performance" is participant memorisation |
| 2 | **Tuned XGBoost replaces AdaBoost** + **Soft Voting** with Random Forest | The proposed system; hyperparameter search on training participants only |
| 3 | **Advance System**: EDA/TEMP + personalised first-300s baseline deltas | Multimodal, person-relative features that transfer to unseen participants |
| 4 | **Causal 60s smoothing + training-selected threshold** | Deployable in real time; threshold chosen out-of-fold, never on test data |
| 5 | **Two production UIs** with 1-page clinical PDF | Streamlit live app + Dash app, Mistral/Ollama summary with labelled non-LLM fallback |
| 6 | **Full reproducibility package** | Notebooks, scripts, result CSVs, figures and PDF reports — rerun everything in Colab |

</details>

<div align="center"><img src="assets/divider-v2.svg?v=navy-coral-cream" alt="" width="100%"></div>

## System architecture

<div align="center">
<img src="assets/architecture-v3.svg?v=navy-coral-cream" alt="NeuroPulse system architecture — illustrated step by step" width="100%">
</div>

<details>
<summary><b>Architecture as Mermaid diagram (text version)</b></summary>

```mermaid
flowchart LR
    subgraph Signals["Physiological signals"]
        HR["Heart rate"]
        RR["Respiratory rate"]
        EDA["EDA"]
        TEMP["Skin temperature"]
    end
    subgraph Agents["Two-agent core"]
        MA["🤖 Model Agent<br/>RF + tuned XGBoost<br/>Soft Voting"]
        CA["🩺 Clinical Summary Agent<br/>Mistral / Ollama<br/>labelled fallback"]
    end
    HR --> MA
    RR --> MA
    EDA -. Advance only .-> MA
    TEMP -. Advance only .-> MA
    MA -->|"stress probability<br/>+ dynamic threshold"| CA
    CA --> UI["Streamlit / Dash UI"]
    CA --> PDF["1-page clinical PDF<br/>(ReportLab)"]
```

</details>

Base and proposed systems use HR + RR exactly as in the base paper.
EDA/TEMP, baseline deltas, causal smoothing and the training-selected
threshold belong **only** to the Advance System.

<details>
<summary><b>Codebase map — clickable Mermaid diagram (generated with GitDiagram)</b></summary>

```mermaid
%% Generated by https://gitdiagram.com/Ayyano/neuropulse-stress-monitor
flowchart TD

subgraph group_interfaces["User Interfaces"]
  node_streamlit["Streamlit App<br/>[app.py]"]
  node_dash["Dash Dashboard<br/>[app.py]"]
end

subgraph group_agents["Monitoring Agents"]
  node_dashcore["Dash Agent Core<br/>[agents.py]"]
  node_streamlitmodel["Streamlit Model Agent<br/>[app.py]"]
  node_streamlitsummary["Streamlit Summary Agent<br/>[app.py]"]
end

subgraph group_research["Research Pipelines"]
  node_realpipeline["Real-Data Evaluation"]
  node_advance["Advance System"]
  node_multimodal["Multimodal Features"]
  node_leakageeval["Leakage Comparisons"]
end

subgraph group_outputs["Reports And Results"]
  node_csvresults["Experiment Results"]
  node_clinicalreport["Clinical PDF<br/>[agents.py]"]
  node_dashcharts["Dashboard Charts<br/>[agents.py]"]
  node_streamlitreport["Streamlit Report<br/>[app.py]"]
end

node_user(("Clinician / Researcher"))
node_ollama{{"Ollama / Mistral"}}
node_dataset[("Stress-Predict Data")]

node_user -->|"provides data"| node_streamlit
node_user -->|"provides data"| node_dash
node_streamlit -->|"runs analysis"| node_streamlitmodel
node_streamlitmodel -->|"passes assessment"| node_streamlitsummary
node_streamlitsummary -.->|"requests summary"| node_ollama
node_streamlit -->|"renders report"| node_streamlitreport
node_dash -->|"calls agent"| node_dashcore
node_dashcore -.->|"requests summary"| node_ollama
node_dash -->|"requests PDF"| node_clinicalreport
node_dash -->|"renders charts"| node_dashcharts
node_dataset -->|"supplies samples"| node_realpipeline
node_realpipeline -->|"writes metrics"| node_csvresults
node_dataset -->|"supplies signals"| node_advance
node_advance -->|"engineers features"| node_multimodal
node_advance -->|"compares regimes"| node_leakageeval
node_advance -.->|"records results"| node_csvresults
node_dataset -.->|"loads samples"| node_dashcore

click node_streamlit "https://github.com/umarnasir123/stress-monitoring-system/blob/main/app.py"
click node_dash "https://github.com/umarnasir123/stress-monitoring-system/blob/main/app/app.py"
click node_dashcore "https://github.com/umarnasir123/stress-monitoring-system/blob/main/app/agents.py"
click node_streamlitmodel "https://github.com/umarnasir123/stress-monitoring-system/blob/main/app.py"
click node_streamlitsummary "https://github.com/umarnasir123/stress-monitoring-system/blob/main/app.py"
click node_realpipeline "https://github.com/umarnasir123/stress-monitoring-system/blob/main/experiments/real_dataset_pipeline.py"
click node_advance "https://github.com/umarnasir123/stress-monitoring-system/blob/main/experiments/neuropulse_complete_advance_system.py"
click node_multimodal "https://github.com/umarnasir123/stress-monitoring-system/blob/main/experiments/neuropulse_complete_advance_system.py"
click node_leakageeval "https://github.com/umarnasir123/stress-monitoring-system/blob/main/experiments/neuropulse_complete_advance_system.py"
click node_csvresults "https://github.com/umarnasir123/stress-monitoring-system/tree/main/results"
click node_clinicalreport "https://github.com/umarnasir123/stress-monitoring-system/blob/main/app/agents.py"
click node_dashcharts "https://github.com/umarnasir123/stress-monitoring-system/blob/main/app/agents.py"
click node_streamlitreport "https://github.com/umarnasir123/stress-monitoring-system/blob/main/app.py"

classDef toneNeutral fill:#FFF8EC,stroke:#102A43,stroke-width:1.5px,color:#0B2239
classDef toneBlue fill:#DCE8F2,stroke:#1E4A73,stroke-width:1.5px,color:#102A43
classDef toneAmber fill:#FFE3D9,stroke:#FF6F61,stroke-width:1.5px,color:#D94F43
classDef toneMint fill:#DCE8F2,stroke:#163A5F,stroke-width:1.5px,color:#102A43
classDef toneRose fill:#FFF8EC,stroke:#FF8A7A,stroke-width:1.5px,color:#FF6F61
classDef toneIndigo fill:#FFF8EC,stroke:#2C5F8A,stroke-width:1.5px,color:#163A5F
classDef toneTeal fill:#DCE8F2,stroke:#102A43,stroke-width:1.5px,color:#102A43
class node_streamlit,node_dash toneBlue
class node_dashcore,node_streamlitmodel,node_streamlitsummary,node_dataset toneAmber
class node_realpipeline,node_advance,node_multimodal,node_leakageeval toneMint
class node_csvresults,node_clinicalreport,node_dashcharts,node_streamlitreport toneRose
class node_user,node_ollama toneIndigo
```

</details>

<div align="center"><img src="assets/divider-v2.svg?v=navy-coral-cream" alt="" width="100%"></div>

## Live application

**[▶ neuropulse-stress-monitorg.streamlit.app](https://neuropulse-stress-monitorg.streamlit.app)**

- **Patient Q&A & 1-Page PDF** — guided assessment with a printable clinical summary
- **CSV Session / Held-Out Participant** — upload a session, score it with the trained ensemble
- **Leakage-Free Benchmarks & Audit** — held-out-participant metrics, participant lists, overlap = 0

> The deployed app serves the proposed HR/RR system. The multimodal Advance
> System is evaluated in the notebooks and reports.

<div align="center"><img src="assets/divider-v2.svg?v=navy-coral-cream" alt="" width="100%"></div>

## Evidence gallery

<div align="center">
<img src="assets/evidence-v3.svg?v=navy-coral-cream" alt="Evidence gallery guide — what to look for in each figure" width="100%">
</div>

<table>
<tr>
<td align="center" width="50%"><img src="assets/figures/fig_base_vs_advance.png" alt="Base vs Advance comparison"><br><b>Base vs Advance</b> — leakage-free held-out participants</td>
<td align="center" width="50%"><img src="assets/figures/fig_leakage_inflation.png?v=3" alt="Leakage inflation"><br><b>Leakage inflation</b> — random split vs held-out participants</td>
</tr>
<tr>
<td align="center"><img src="assets/figures/fig_roc.png" alt="ROC curves"><br><b>ROC curves</b> — Advance AUC 0.631 vs base RF 0.518</td>
<td align="center"><img src="assets/figures/fig_confusion.png" alt="Confusion matrix"><br><b>Confusion matrix</b> — Advance System, held-out test set</td>
</tr>
<tr>
<td align="center" colspan="2"><img src="assets/figures/fig_ablation.png?v=3" alt="Signal ablation" width="70%"><br><b>Signal ablation</b> — added signals raise F1/ROC-AUC as recall rises</td>
</tr>
</table>

📄 Full reports: [`reports/`](reports/) — Base vs Advance comparison and the
detailed advanced research report (Colab-generated PDFs).

<div align="center"><img src="assets/divider-v2.svg?v=navy-coral-cream" alt="" width="100%"></div>

## 🎬 Watch the explainer

> 🔊 Players start muted — tap unmute for the voiceover. If a player is slow on mobile, use the download links below.

**🇬🇧 English version (3:01)**

https://github.com/user-attachments/assets/6eaf732d-6786-4993-bb5f-4da6a4696580

**🇵🇰 Urdu + English voiceover version (3:07)** — Urdu explanation, English numbers and technical terms

https://github.com/user-attachments/assets/56e9f541-51d8-4750-8769-e5ec0fb3d279

Download: [English MP4](assets/NeuroPulse-Research-Sketchbook-Explainer.mp4) · [Urdu+English MP4](assets/NeuroPulse-Explainer-Urdu-English.mp4) — a hand-sketched animated walkthrough by Muhammad Ayan Ali: the base paper's 97% claim, the leakage audit (+16.24 points of pure protocol inflation), our upgrades, ablation proof, head-to-head comparison on 11 unseen participants, and the complete two-agent system. Start here if you want to understand the project before reading the code.

## 📓 Notebook — anyone can run it

<picture><source media="(max-width: 640px)" srcset="assets/notebook-mobile.svg?v=navy-coral-cream"><img alt="Notebook — anyone can run it" src="assets/notebook-v1.svg?v=navy-coral-cream" width="100%"></picture>

The complete research notebook is included in this repository and runs
end-to-end on **free Google Colab** — no setup, no paid GPU, no local
installation. Students, researchers and reviewers can open it, press
**Runtime → Run all**, and reproduce every number, figure and PDF report
in this project.

<div align="center">

[![Open in Colab](https://img.shields.io/badge/▶_Open_Notebook_in-Colab-102A43?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/umarnasir123/stress-monitoring-system/blob/main/experiments/notebooks/NeuroPulse_Complete_Advance_System.ipynb)
[![Download Notebook](https://img.shields.io/badge/⬇_Download-.ipynb-102A43?style=for-the-badge)](experiments/notebooks/NeuroPulse_Complete_Advance_System.ipynb)

</div>

![Pick your notebook](assets/notebooks-v1.svg?v=navy-coral-cream)

| Notebook | What it does |
|---|---|
| [`NeuroPulse_Complete_Advance_System.ipynb`](experiments/notebooks/NeuroPulse_Complete_Advance_System.ipynb) | Full pipeline: dataset → base system → leakage-prone vs leakage-free → proposed ensemble → Advance System → comparison table + both PDF reports (executed outputs retained) |
| [`NeuroPulse_Leakage_vs_LeakageFree_Lightweight.ipynb`](experiments/notebooks/NeuroPulse_Leakage_vs_LeakageFree_Lightweight.ipynb) | Lightweight leakage study that finishes comfortably on free Colab |

> [!TIP]
> Using **NotebookLM** or another AI study tool? Download the notebook and
> the PDF reports from [`reports/`](reports/) and upload them as sources —
> the methodology, results and limitations are all documented for citation.


## Quick start

### Run the live app locally

```bash
git clone https://github.com/umarnasir123/stress-monitoring-system.git
cd neuropulse-stress-monitor
pip install -r requirements.txt
streamlit run app.py
```

### Reproduce every number (free Colab)

Open the complete notebook and **Run all** — dataset download, base system,
leakage-prone vs leakage-free evaluation, proposed ensemble, Advance System,
comparison table and both PDF reports, end to end:

**[▶ NeuroPulse_Complete_Advance_System.ipynb](experiments/notebooks/NeuroPulse_Complete_Advance_System.ipynb)**

Or run the script version:

```bash
pip install -r experiments/requirements.txt
python experiments/neuropulse_complete_advance_system.py
```

Details and expected outputs: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)

## Repository structure

<div align="center">
<img src="assets/repo-map-v3.svg?v=navy-coral-cream" alt="Repository map — where everything lives" width="100%">
</div>

<details>
<summary><b>File tree (text version)</b></summary>

```text
neuropulse-stress-monitor/
├── app.py                  # Streamlit live app (entrypoint)
├── app/                    # Dash clinical UI (base-paper stack)
├── experiments/
│   ├── notebooks/          # Colab notebooks (executed, outputs retained)
│   ├── neuropulse_complete_advance_system.py
│   └── real_dataset_pipeline.py
├── results/                # Raw result CSVs — every headline number
├── reports/                # Colab-generated PDF reports
├── assets/                 # Banner, results chart, evidence figures
├── docs/                   # Methodology · Results · Reproducibility · Ethics · Deployment
├── data/                   # Dataset download instructions (not redistributed)
├── CITATION.cff
└── LICENSE
```

</details>

## Documentation

| Document | Contents |
|---|---|
| [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) | Systems, features, splits, leakage controls, threshold selection |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Full metric tables for all three regimes |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | Exact rerun instructions and expected outputs |
| [`docs/ETHICS_AND_LIMITATIONS.md`](docs/ETHICS_AND_LIMITATIONS.md) | Calibration disclosure, single-split limits, non-diagnosis scope |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | Streamlit deployment configuration |

## Roadmap

<div align="center">
<img src="assets/roadmap-v3.svg?v=navy-coral-cream" alt="NeuroPulse roadmap — four milestones" width="100%">
</div>

- [ ] Multi-seed participant splits with confidence intervals
- [ ] Serve the multimodal Advance System in the live app
- [ ] On-device / wearable streaming inference
- [ ] External validation on an independent cohort

<div align="center"><img src="assets/divider-v2.svg?v=navy-coral-cream" alt="" width="100%"></div>

## Citation

<div align="center">
<img src="assets/citation-v5.svg?v=navy-coral-cream" alt="How to cite — base paper, dataset and this repository" width="100%">
</div>

If you use this work, please cite the base paper, the dataset, and this repository:

```bibtex
@article{iqbal2026agentic,
  title   = {Agentic AI System for Stress Monitoring: A Multi-agent Healthcare Crew},
  author  = {Iqbal, Curry and Ullah},
  journal = {International Journal of Computational Intelligence Systems},
  volume  = {19},
  pages   = {95},
  year    = {2026},
  doi     = {10.1007/s44196-026-01215-0}
}

@article{iqbal2022stresspredict,
  title   = {Stress-Predict Dataset},
  journal = {Sensors},
  volume  = {22},
  pages   = {8135},
  year    = {2022},
  doi     = {10.3390/s22218135}
}
@software{neuropulse2026,
  title   = {NeuroPulse: Leakage-Aware Agentic AI Stress Monitoring},
  author  = {MUHAMMAD AYAN ALI and UMAR NASIR},
  year    = {2026},
  url     = {https://github.com/umarnasir123/stress-monitoring-system}
}
```

Repository citation metadata: [`CITATION.cff`](CITATION.cff)

## Authors

| | |
|---|---|
| **Umar Nasir** | **Repository owner** · Co-contributor — proposed ensemble, Advance System, applications |
| **Mr Muhammad Ayan Ali** | **Lead Contributor** — proposed ensemble, Advance System, applications, evaluation |
| **Prof. Didar Hussain** | Supervisor |

## Disclaimer

<div align="center">
<img src="assets/disclaimer-v3.svg?v=navy-coral-cream" alt="Disclaimer — research prototype, not a medical device" width="100%">
</div>

NeuroPulse is a research prototype for academic study and personal wellness
awareness. It is **not a medical device and does not provide a medical
diagnosis**. Stress estimates are probabilistic model outputs; consult a
qualified clinician for health concerns. See
[`docs/ETHICS_AND_LIMITATIONS.md`](docs/ETHICS_AND_LIMITATIONS.md).

## License

Released under the [MIT License](LICENSE). The Stress-Predict dataset and the
base paper remain under their original licences and are linked, not
redistributed.

<div align="center">

<img src="assets/footer-v3.svg?v=navy-coral-cream" alt="NeuroPulse — measured honestly, built to generalise" width="100%">
<br>
<sub>Umar Nasir (@umarnasir123) · Lead Contributor: Mr Muhammad Ayan Ali · Co-contributor: Umar Nasir · Supervisor: Prof. Didar Hussain</sub>

</div>
