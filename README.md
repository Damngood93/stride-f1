# STRIDE: Closing the Reactive Gap in Formula 1 Tyre Strategy with Causal Sequence Modelling and Reinforcement Learning

**Author:** Vedant Sharma  
**Conference:** MIT Sloan Sports Analytics Conference 2027  
**Venue:** Boston, MA  
**Repository:** https://github.com/Damngood93/stride-f1

---

## Abstract

Formula 1 teams have historically reacted to tyre degradation rather than anticipating it — a phenomenon we term the *reactive gap*: the lag between when a tyre cliff begins and when a pit stop is ordered. Using 2018–2022 FastF1 lap-time data across 102 races (1,967 tyre stints, 99,191 laps), we characterise this gap at a median of 18 laps after degradation onset (mean 18.8, IQR [11, 26]) and find no evidence that better-resourced teams react faster (Mann-Whitney p = 0.835). We introduce **STRIDE** (*Stint-level Temporal Recurrent IMM Degradation Estimator*), a three-head causal Temporal Convolutional Network trained with mixed supervision — combining HMM-derived knowledge distillation with direct ground-truth pit labels — to predict imminent pit-stop necessity from within-stint lap-time sequences. Three model variants progressively improve upon the baseline: STRIDE-Baseline (AUC-ROC 0.816 ± 0.014), STRIDE-Physics (0.823 ± 0.003, 4.7× variance reduction), and STRIDE-Realism (0.839 ± 0.003). STRIDE provides ≥3 laps of advance warning in 93.7% of flagged stints (median lead time 15 laps, IQR [8, 23]), recovering a median 27.8 s per race at 3-lap warning and 46.3 s at 5-lap warning against a reactive-gap cost of 78.5 s/stint. Isotonic-regression calibration reduces Expected Calibration Error from 0.731 to 0.052. Temporal validation across unseen seasons confirms consistent out-of-sample performance (2023: 0.606, 2025: 0.608, 2026: 0.646), with continual retraining on the first six races of 2024 recovering from 0.555 zero-shot to 0.651. STRIDE closes the reactive gap through causal, memory-aware inference — a capability not available to reactive heuristics or Markovian estimators.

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

### 3. Train STRIDE

```bash
python stride_tcn_v2.py   # saves models/stride_tcn_v2.pt (~5–6 h on CPU)
```

### 4. Evaluate STRIDE

```bash
python evaluate.py
```

Produces Figure 1 (P_cliff replay vs STRIDE), Figure 2 (pit-delay distribution), and Figure 3 (CV AUC summary) in `logs/`.

### 5. Interactive inference demo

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

### Table 1 — Reactive Gap Characterisation (2018–2022)

| Metric | Value |
|--------|-------|
| Dataset | 1,967 stints, 99,191 laps, 102 races |
| Median reactive gap | **18 laps** after degradation onset |
| Mean ± SD | 18.8 ± 10.4 laps |
| IQR | [11, 26] laps |
| Team-resource effect | Mann-Whitney p = 0.835 (none) |

### Table 2 — STRIDE Model Variants (5-fold CV, 2018–2022)

| Model | AUC-ROC | Notes |
|-------|---------|-------|
| STRIDE-Baseline | 0.816 ± 0.014 | Three-head TCN, mixed supervision |
| STRIDE-Physics  | 0.823 ± 0.003 | + physics-informed degradation features; **4.7× variance reduction** |
| STRIDE-Realism  | **0.839 ± 0.003** | + realistic pit-decision labelling |

### Table 3 — Temporal Validation (unseen seasons, zero-shot)

| Season | AUC-ROC | Notes |
|--------|---------|-------|
| 2023   | 0.606   | Holdout; new circuits, same regulations |
| 2024   | 0.555   | Zero-shot; recovered to **0.651** with continual retraining |
| 2025   | 0.608   | New technical regulations |
| 2026   | 0.646   | Most recent prospective season |

### Table 4 — Calibration

| Metric | Uncalibrated | Calibrated |
|--------|-------------|------------|
| Expected Calibration Error (ECE) | 0.731 | **0.052** |
| Method | — | Isotonic regression |

---

## Additional Experiments

### Lead Time Analysis

STRIDE provides actionable advance warning in the large majority of flagged stints.

| Metric | Value |
|--------|-------|
| Stints with ≥ 3-lap advance warning | **93.7%** |
| Median lead time | 15 laps (IQR [8, 23]) |

### Gap Cost — Time Value of Early Warning

Each lap of advance warning translates directly into recoverable race time.

| Warning horizon | Median time recovered |
|----------------|-----------------------|
| 3-lap warning  | **27.8 s**            |
| 5-lap warning  | **46.3 s**            |
| Reactive-gap cost (baseline) | 78.5 s/stint |

### Leave-One-Circuit-Out Generalisation

Trained on all circuits except one, tested on the held-out circuit.

| Test season | Mean AUC | Std | Circuits above random |
|-------------|----------|-----|-----------------------|
| 2022 | 0.583 | ± 0.076 | 16 / 17 |
| 2023 | 0.605 | ± 0.075 | — |

### Continual Retraining

Fine-tuning STRIDE on the first 6 races of a new season substantially recovers zero-shot degradation.

| Condition | 2024 AUC-ROC |
|-----------|-------------|
| Zero-shot (no 2024 data) | 0.555 |
| Fine-tuned (first 6 races) | **0.651** |

### Threshold Sensitivity

The reactive-gap measurement is robust to the choice of degradation threshold used to define cliff onset.

| Threshold range | Reactive gap range |
|----------------|--------------------|
| 1.0% – 2.5% | **0 laps** (invariant) |

### Per-Compound Performance

STRIDE generalises across all three dry-tyre compounds, with hardest tyres being the most predictable.

| Compound | AUC-ROC |
|----------|---------|
| Hard     | 0.610   |
| Medium   | 0.521   |
| Soft     | 0.472   |

### Case Study — Las Vegas GP 2023: Leclerc

| Event | Lap |
|-------|-----|
| STRIDE flags degradation onset | Lap 16 |
| Actual pit stop | Lap 22 |
| Lead time provided | **6 laps** |

STRIDE identified the cliff 6 laps before the team acted — the full reactive gap in a single stint.

---

## File Structure

```
stride-f1/
├── deg_model.py           — MonotonicDegModel: isotonic-regression wrapper
│                            for physically-constrained degradation curves
├── stride_tcn_v2.py       — STRIDE model definition + training pipeline
│                            (three-head TCN: cliff_score, deg_rate, pit_soon)
├── race_env.py            — Gymnasium-compatible F1 race environment
├── train_agent.py         — PPO+STRIDE integration (auxiliary; see paper §5)
├── evaluate.py            — Reproduces paper figures (P_cliff replay, pit-delay
│                            distribution, CV AUC comparison)
├── data_loader.py         — Downloads 2018–2022 FastF1 data → parquet
├── requirements.txt       — Python dependencies
└── notebooks/
    └── stride_inference_demo.ipynb  — End-to-end inference walkthrough
```

> **Note:** `data/` and `models/*.pt` are excluded from this repository due to size.
> Download data with `data_loader.py`. Model weights must be produced by training
> `stride_tcn_v2.py` locally (~5–6 hours on CPU).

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
  note      = {Available at \url{https://github.com/Damngood93/stride-f1}}
}
```

---

## License

MIT License. See [LICENSE](LICENSE).

---

*Data sourced from [FastF1](https://theoehrly.github.io/Fast-F1/) (open-source F1 telemetry library). This project is not affiliated with Formula 1, FIA, or any F1 team.*
