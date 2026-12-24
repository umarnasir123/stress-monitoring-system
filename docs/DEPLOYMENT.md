# Deployment — Streamlit Community Cloud

> **NeuroPulse** · Leakage-aware agentic AI stress monitoring
> **Lead Contributor:** Mr Muhammad Ayan Ali · **Co-contributor:** Umar Nasir · **Supervisor:** Prof. Didar Hussain
> **Base paper:** Iqbal, Curry & Ullah (2026), *Agentic AI System for Stress Monitoring: A Multi-agent Healthcare Crew* — [doi:10.1007/s44196-026-01215-0](https://doi.org/10.1007/s44196-026-01215-0)
> **Repository:** https://github.com/Ayyano/neuropulse-stress-monitor · **Live app:** https://neuropulse-stress-monitorg.streamlit.app


The deployable app is `app.py` at the repository root
(Muhammad Ayan Ali & Umar Nasir; supervisor Prof. Didar Hussain).
It serves the proposed HR/RR two-agent system; the multimodal Advance
System evidence lives in `experiments/` and `reports/`.

**Live deployment:** https://neuropulse-stress-monitorg.streamlit.app (verified loading 2026-12-15; all three tabs render, no errors)

## Redeploy / deploy your own copy

1. Go to https://share.streamlit.io and sign in with GitHub.
2. **Create app** -> select this repository, branch `main`,
   main file path `app.py`.
3. Deploy. Dependencies install from the root `requirements.txt`;
   theme/upload settings come from `.streamlit/config.toml`.
4. First load downloads the Stress-Predict CSV (pinned snapshot) and trains
   the leakage-free engine once; it is then cached (`st.cache_resource`).
   Expect a slow first start on the free tier.

## Notes

- No secrets are required. Do not add API keys to the repo.
- Ollama/Mistral summaries only work when running locally
  (`ollama serve` + `mistral` pulled); on Streamlit Cloud the clearly
  labelled structured-template fallback is used. The endpoint is
  restricted to localhost.
- Live GroupKFold tuning is off by default (notebook-tuned XGBoost
  parameters are used) to keep free-tier startup fast.
- Research/wellness prototype only — not a medical diagnosis tool.

---

**NeuroPulse documentation:** [Methodology](METHODOLOGY.md) · [Results](RESULTS.md) · [Reproducibility](REPRODUCIBILITY.md) · [Deployment](DEPLOYMENT.md) · [Ethics & Limitations](ETHICS_AND_LIMITATIONS.md) · [← Back to README](../README.md)

*Mr Muhammad Ayan Ali (Lead Contributor) · Umar Nasir (Co-contributor) · Supervisor: Prof. Didar Hussain. Research prototype — not a medical device.*
