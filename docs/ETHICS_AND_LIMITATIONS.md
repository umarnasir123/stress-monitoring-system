# Ethics & Limitations

> **NeuroPulse** · Leakage-aware agentic AI stress monitoring
> **Lead Contributor:** Mr Muhammad Ayan Ali · **Co-contributor:** Umar Nasir · **Supervisor:** Prof. Didar Hussain
> **Base paper:** Iqbal, Curry & Ullah (2026), *Agentic AI System for Stress Monitoring: A Multi-agent Healthcare Crew* — [doi:10.1007/s44196-026-01215-0](https://doi.org/10.1007/s44196-026-01215-0)
> **Repository:** https://github.com/Ayyano/neuropulse-stress-monitor · **Live app:** https://neuropulse-stress-monitorg.streamlit.app


- **Not a medical device.** NeuroPulse is a research/monitoring prototype.
  Predictions are probabilistic and must not be used for diagnosis or treatment.
- **Generalisation is limited.** Leakage-free accuracy on unseen participants
  (64.17% for the Advance System) remains below the majority-class baseline;
  balanced metrics (F1, ROC-AUC) show real but modest signal.
- **Dataset scope.** Stress-Predict is a pilot study (35 participants;
  participants 2–35 in the released combined HR/RR file). Results may not
  transfer across populations, devices, or real-world stressors.
- **Privacy by design.** Clinical summaries run locally via Ollama/Mistral;
  when Ollama is unavailable, a template fallback is used and explicitly
  labelled NOT LLM-generated. No health data needs to leave the machine.
- **Transparency.** Leakage-prone numbers are published only to identify and
  quantify leakage. Non-improvement is reported, not hidden.

---

**NeuroPulse documentation:** [Methodology](METHODOLOGY.md) · [Results](RESULTS.md) · [Reproducibility](REPRODUCIBILITY.md) · [Deployment](DEPLOYMENT.md) · [Ethics & Limitations](ETHICS_AND_LIMITATIONS.md) · [← Back to README](../README.md)

*Mr Muhammad Ayan Ali (Lead Contributor) · Umar Nasir (Co-contributor) · Supervisor: Prof. Didar Hussain. Research prototype — not a medical device.*
