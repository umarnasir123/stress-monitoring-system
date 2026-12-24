# Reproducibility

> **NeuroPulse** · Leakage-aware agentic AI stress monitoring
> **Lead Contributor:** Mr Muhammad Ayan Ali · **Co-contributor:** Umar Nasir · **Supervisor:** Prof. Didar Hussain
> **Base paper:** Iqbal, Curry & Ullah (2026), *Agentic AI System for Stress Monitoring: A Multi-agent Healthcare Crew* — [doi:10.1007/s44196-026-01215-0](https://doi.org/10.1007/s44196-026-01215-0)
> **Repository:** https://github.com/Ayyano/neuropulse-stress-monitor · **Live app:** https://neuropulse-stress-monitorg.streamlit.app


- **One-command run:** `python experiments/neuropulse_complete_advance_system.py`
  (verified end-to-end, exit 0; ≈5.5 min on the verification machine,
  ≈5–8 min expected on free Colab).
- **Colab:** upload `experiments/notebooks/NeuroPulse_Complete_Advance_System.ipynb`
  (File → Upload notebook → Runtime → Run all). A lightweight leakage-study
  notebook for free-tier limits is alongside it.
- **Data:** downloaded at runtime from the public Stress-Predict repository;
  see `data/README.md`. No synthetic data is used anywhere.
- **Seeds:** `random_state=42` throughout, matching the base paper.
- **Threshold selection:** out-of-fold on training participants only.
- **AdaBoost cap:** labelled practical cap (300) for free-Colab speed;
  set `ADABOOST_N = 50000` for the paper-exact setting.
- **Outputs:** every metric is computed in-run and written to CSV; figures and
  both PDFs are generated from those values. Nothing is hand-typed.
- **Tests:** `cd app && NEUROPULSE_TEST_FAST=1 python -m pytest tests/ -q`
  (dataset CSV required, see `data/README.md`).

## Independent Colab rerun (2026-12-15)

Muhammad Ayan Ali re-ran the complete notebook on free Google Colab
(`experiments/notebooks/NeuroPulse_Complete_Advance_System.ipynb`, outputs
retained in the notebook). All sections completed with no errors and both
PDFs generated. Results reproduced the reference run within 0.10 percentage
points (Advance System 64.07% accuracy / F1 0.438 / AUC 0.630 at threshold
0.41, vs 64.17% / 0.452 / 0.631 at threshold 0.40 in the reference run;
proposed Soft Voting paper-style 74.19% vs 74.20%). Small differences of this
size are expected across library versions; conclusions are unchanged.

---

**NeuroPulse documentation:** [Methodology](METHODOLOGY.md) · [Results](RESULTS.md) · [Reproducibility](REPRODUCIBILITY.md) · [Deployment](DEPLOYMENT.md) · [Ethics & Limitations](ETHICS_AND_LIMITATIONS.md) · [← Back to README](../README.md)

*Mr Muhammad Ayan Ali (Lead Contributor) · Umar Nasir (Co-contributor) · Supervisor: Prof. Didar Hussain. Research prototype — not a medical device.*
