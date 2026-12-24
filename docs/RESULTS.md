# Results

> **NeuroPulse** · Leakage-aware agentic AI stress monitoring
> **Lead Contributor:** Mr Muhammad Ayan Ali · **Co-contributor:** Umar Nasir · **Supervisor:** Prof. Didar Hussain
> **Base paper:** Iqbal, Curry & Ullah (2026), *Agentic AI System for Stress Monitoring: A Multi-agent Healthcare Crew* — [doi:10.1007/s44196-026-01215-0](https://doi.org/10.1007/s44196-026-01215-0)
> **Repository:** https://github.com/Ayyano/neuropulse-stress-monitor · **Live app:** https://neuropulse-stress-monitorg.streamlit.app


Source of truth: [`../results/all_experiment_results.csv`](../results/all_experiment_results.csv),
produced by the verified end-to-end run of
`experiments/neuropulse_complete_advance_system.py`.

## Leakage-free held-out participants (primary evidence)

| System | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Base Random Forest | 57.56% | 0.357 | 0.334 | 0.345 | 0.518 |
| Base AdaBoost | 66.55% | 0.000 | 0.000 | 0.000 | 0.559 |
| Proposed tuned XGBoost | 63.48% | 0.360 | 0.118 | 0.178 | 0.539 |
| Proposed Soft Voting | 60.69% | 0.367 | 0.243 | 0.292 | 0.527 |
| **Advance System** | **64.17%** | **0.463** | **0.441** | **0.452** | **0.631** |
| Majority-class baseline | 66.55% | — | 0.000 | 0.000 | 0.500 |

The Advance System leads the base Random Forest on every metric. Its accuracy
is still below the majority baseline, which is why accuracy is never reported
alone in this project.

## Paper-style random split (leakage-prone, for identification only)

| System | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|
| Base Random Forest | 73.79% | 0.565 | 0.778 |
| Proposed Soft Voting | 74.20% | 0.488 | 0.773 |

Comparing the two protocols quantifies participant-leakage inflation
(≈ +16 points for base RF). These numbers describe seen-participant
performance and are not generalisation claims.

## Advance System ablation (leakage-free)

| Feature set | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|
| HR/RR deltas only | 62.61% | 0.286 | 0.554 |
| + EDA delta | 62.15% | 0.330 | 0.618 |
| + EDA + TEMP deltas | 61.50% | 0.375 | 0.603 |
| All raw + delta (multimodal) | 65.75% | 0.347 | 0.632 |
| Full Advance (+ smoothing + train-selected threshold) | 64.17% | 0.452 | 0.631 |

## Personalised within-participant (separate regime)

Raw HR/RR, mean over participants: ExtraTrees 92.19%, Random Forest 92.10%,
AdaBoost 84.47%, XGBoost 84.27%. Strong personalised performance does **not**
imply unseen-person performance.

## Claims discipline

- The base paper's 97% RF figure (split undocumented) was not reproduced under
  any documented split; "+10 over 97%" would be an impossible 107% and is
  never claimed.
- Engineered rolling features reached ≈99.7% on a random split but collapsed
  under chronological testing (≈55%): labelled **DO NOT CLAIM** in
  `results/user_strategy_results.csv`.
- Where a method does not outperform, this repository says so.

---

**NeuroPulse documentation:** [Methodology](METHODOLOGY.md) · [Results](RESULTS.md) · [Reproducibility](REPRODUCIBILITY.md) · [Deployment](DEPLOYMENT.md) · [Ethics & Limitations](ETHICS_AND_LIMITATIONS.md) · [← Back to README](../README.md)

*Mr Muhammad Ayan Ali (Lead Contributor) · Umar Nasir (Co-contributor) · Supervisor: Prof. Didar Hussain. Research prototype — not a medical device.*
