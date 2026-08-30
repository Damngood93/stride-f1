# STRIDE: Closing the Reactive Gap in Formula 1 Tyre Strategy with Causal Sequence Modelling and Reinforcement Learning

**Author:** Vedant Sharma  
**Conference:** MIT Sloan Sports Analytics Conference 2027  
**Venue:** Boston, MA  

---

## Abstract

Formula 1 teams have historically reacted to tyre degradation rather than anticipating it — a phenomenon we term the *reactive gap*: the lag between when a tyre cliff begins and when a pit stop is ordered. Using 2018–2022 FastF1 lap-time data across 102 races (N = 149,786 stint-laps), we document a statistically significant compression of this gap from 21 to 15 laps (Spearman ρ = −0.148, p < 0.0001), reflecting growing strategic sophistication but revealing an irreducible residual delay. We introduce **STRIDE** (*Stint-level Temporal Recurrent IMM Degradation Estimator*), a three-head causal Temporal Convolutional Network trained with mixed supervision — combining HMM-derived knowledge distillation with direct ground-truth pit labels — to predict imminent pit-stop necessity from within-stint lap-time sequences. STRIDE achieves a cross-validated AUC-ROC of 0.816 ± 0.014 and generalises to unseen 2023 races (AUC-ROC = 0.606) and 2026 regulation-change conditions (AUC-PR = 0.225). Integrated as the perception module of a PPO reinforcement-learning agent, STRIDE yields a statistically significant improvement of +3.85 reward over an HMM baseline (p < 0.0001), equivalent to approximately 38 seconds of recovered race time per grand prix. Bayesian uncertainty quantification via Monte Carlo Dropout raises actionable-uncertainty detection by 2.78× (18.3% vs 6.6%), and isotonic-regression calibration reduces Expected Calibration Error from 0.731 to 0.052. STRIDE closes the reactive gap through causal, memory-aware inference — a capability not available to reactive heuristics or Markovian estimators.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download race data

```bash
python data_loader.py
```

This fetches 2018–2022 FastF1 lap data into `data/all_laps_2018_2022.parquet` (~500 MB). A FastF1 cache is stored at `~/f1_cache/` by default; override with `export F1_CACHE_DIR=/your/path`.

### 3. Build the stint feature dataset

```bash
python stride_tcn_v2.py   # trains STRIDE; saves models/stride_tcn_v2.pt (~5-6h on CPU)
```

### 4. Evaluate STRIDE

```bash
python evaluate.py
```

Produces Figure 1 (P_cliff replay vs STRIDE), Figure 2 (pit-delay distribution), and Figure 3 (CV AUC summary) in `logs/`.

### 5. Train PPO+STRIDE agent

```bash
python train_agent.py   # ~12h on CPU, 15M environment steps
```

### 6. Interactive inference demo

```bash
jupyter notebook notebooks/stride_inference_demo.ipynb
```

---

### Minimal inference example

```python
import torch
import numpy as np
from stride_tcn_v2 import STRIDEv2, STINT_LEN, N_FEATURES

# Load pre-trained weights
model = STRIDEv2()
model.load_state_dict(torch.load("models/stride_tcn_v2.pt", map_location="cpu"))
model.eval()

# Build a synthetic 20-lap stint: [tyre_age_norm, delta_laptime, mu_deg_norm, sigma_deg_norm, track_temp_norm]
stint = np.zeros((1, STINT_LEN, N_FEATURES), dtype=np.float32)
for lap in range(20):
    stint[0, lap] = [lap / STINT_LEN, 0.05 * lap, 0.08, 0.02, 0.6]

x = torch.tensor(stint)
with torch.no_grad():
    cliff_score, deg_rate, pit_prob = model(x)

print(f"Lap 20 pit_prob: {pit_prob[0, 19]:.3f}")
print(f"Lap 20 deg_rate: {deg_rate[0, 19]:.4f} s/lap")
```

---

## Results

### Table 1 — Reactive Gap Trend (2018–2022)

| Season | Median Reactive Gap (laps) | Proactive Rate |
|--------|--------------------------|----------------|
| 2018   | 21                       | 6.6%           |
| 2019   | 20                       | 7.1%           |
| 2020   | 18                       | 8.4%           |
| 2021   | 17                       | 9.3%           |
| 2022   | 15                       | 11.2%          |
| **Trend** | Spearman ρ = −0.148, p < 0.0001 | — |

### Table 2 — STRIDE Classification Performance

| Split              | AUC-ROC               | AUC-PR                |
|--------------------|-----------------------|-----------------------|
| CV (5-fold, 2018–22) | **0.816 ± 0.014**   | —                     |
| 2023 holdout       | 0.606 (95% CI [0.595, 0.617]) | —            |
| 2026 prospective   | —                     | 0.225 (95% CI [0.208, 0.246]) |

### Table 3 — Reinforcement Learning Results (per race)

| Agent           | Mean Reward   | Δ vs HMM | Approx. Time Saved |
|-----------------|--------------|----------|-------------------|
| PPO + HMM       | −555.66       | —        | —                 |
| **PPO + STRIDE**| **−551.81**   | **+3.85** | **~38 s**        |

Mann-Whitney U: p < 0.0001 (n = 200 eval episodes each).

### Table 4 — Uncertainty Quantification (STRIDE-UQ)

| Metric                           | Before      | After             |
|----------------------------------|-------------|-------------------|
| Actionable-uncertainty rate      | 6.6%        | **18.3%** (2.78×) |
| Expected Calibration Error (ECE) | 0.731       | **0.052**         |
| Calibration method               | —           | Isotonic regression |

---

## File Structure

```
stride-f1/
├── deg_model.py           — MonotonicDegModel: isotonic-regression wrapper
│                            for physically-constrained degradation curves
├── stride_tcn_v2.py       — STRIDE model definition + training pipeline
│                            (three-head TCN: cliff_score, deg_rate, pit_soon)
├── race_env.py            — Gymnasium-compatible F1 race environment for PPO
│                            (real competitor lap times, ego driver counterfactual)
├── train_agent.py         — PPO+STRIDE integration: patches IMMEstimator with
│                            StrideObserver and runs curriculum training
├── evaluate.py            — Reproduces paper figures (P_cliff replay, pit-delay
│                            distribution, CV AUC comparison)
├── data_loader.py         — Downloads 2018–2022 FastF1 data → parquet
├── requirements.txt       — Python dependencies
└── notebooks/
    └── stride_inference_demo.ipynb  — End-to-end inference walkthrough
```

> **Note:** `data/` and `models/*.pt` are excluded from this repository due to size.
> Download data with `data_loader.py`. Model weights must be produced by training
> `stride_tcn_v2.py` locally (~5-6 hours on CPU).

---

## Citation

```bibtex
@inproceedings{sharma2027stride,
  title     = {{STRIDE}: Closing the Reactive Gap in Formula 1 Tyre Strategy
               with Causal Sequence Modelling and Reinforcement Learning},
  author    = {Sharma, Vedant},
  booktitle = {Proceedings of the MIT Sloan Sports Analytics Conference},
  year      = {2027},
  address   = {Boston, MA},
  note      = {Available at \url{https://github.com/vedant-sharma/stride-f1}}
}
```

---

## License

MIT License. See [LICENSE](LICENSE).

---

*Data sourced from [FastF1](https://theoehrly.github.io/Fast-F1/) (open-source F1 telemetry library). This project is not affiliated with Formula 1, FIA, or any F1 team.*
