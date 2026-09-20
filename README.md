# STRIDE: Closing the Reactive Gap in Formula 1 Tyre Strategy

**Causal Sequence Modelling, Physics-Informed Learning, and Reinforcement Learning**

**Author:** Vedant Sharma · South Asian University / IIT Hyderabad  
**Conference:** MIT Sloan Sports Analytics Conference 2027  
**GitHub:** https://github.com/Damngood93/stride-f1

---

## What is STRIDE?

**STRIDE** (Sequential Tyre Rate & Incident Detection Engine) is a causal machine-learning system that detects impending F1 tyre degradation before it becomes operationally obvious — and before pit-wall engineers typically respond.

Using 1,967 tyre stints and 99,191 laps across 102 races (2018–2022), we first establish a **model-free reactive gap**: teams pit a median of **18 laps after detectable cliff onset** (mean 18.8, IQR [11, 26]), declining from 21 laps (2018) to 15 laps (2022). This gap is uniform across all team resource tiers (Mann-Whitney p = 0.835) — it is a signal-detection problem, not a budget problem.

STRIDE addresses this with a causal dilated TCN architecturally prohibited from accessing future observations, trained with mixed supervision from HMM signals, physics priors, and ground-truth pit decisions.

---

## Results at a Glance

### Detection Performance (2018–2022, 5-fold CV)

| Method | AUC-ROC | Std | vs STRIDE |
|---|---|---|---|
| Fixed-window heuristic | 0.588 | — | −22.8pp |
| Delta-threshold heuristic | 0.519 | — | −29.7pp |
| IMM-HMM P_cliff | 0.673 | — | −14.3pp |
| STRIDE (baseline) | 0.816 | ±0.014 | — |
| STRIDE-Physics (E2+E3) | 0.823 | ±0.003 | +0.7pp |
| STRIDE-Physics (E1+E2+E3) | 0.823 | ±0.003 | +0.7pp |
| **STRIDE-Realism (all 5 options)** | **0.839** | **±0.003** | **+2.3pp** |

Physics constraints reduce cross-fold variance 4.7× (±0.014 → ±0.003). Regulation era encoding dominates the Realism gain (+1.62pp of the +2.3pp total).

### Temporal Validation (Prospective)

| Era | N Laps | AUC-ROC | AUC-PR | Notes |
|---|---|---|---|---|
| 2018–2022 (CV) | 99,191 | 0.839 ± 0.003 | — | Training |
| 2023 (held-out) | 23,173 | 0.606 [0.595, 0.617] | 0.205 | Near-OOD |
| 2024 (prospective) | 18,675 | 0.555 [0.544, 0.567] | 0.207 | Adaptation year |
| 2025 (prospective) | 18,771 | 0.608 [0.597, 0.619] | 0.243 | Stabilising |
| 2026 (prospective) | 12,571 | 0.646 [0.632, 0.660] | 0.225 | New regs, 1.76× random |

### Uncertainty Quantification (STRIDE-UQ)

| Metric | Before | After |
|---|---|---|
| Expected Calibration Error | 0.731 | **0.052** |
| High-confidence pit rate | — | **18.3%** |
| Low-confidence pit rate | — | 6.6% |
| Precision lift | — | **2.78×** |

---

## Additional Experiments

### Lead Time Analysis

STRIDE flags degradation early enough to be operationally useful.

| Metric | Value |
|---|---|
| Stints with ≥3-lap advance warning | **93.7%** |
| Median lead time | 15 laps (IQR [8, 23]) |

### Gap Cost — Time Value of Early Warning

Each lap of advance warning translates directly into recoverable race time.

| Warning horizon | Median time recovered |
|---|---|
| 3-lap warning | **27.8 s** |
| 5-lap warning | **46.3 s** |
| Reactive-gap cost (no warning) | 78.5 s/stint |

### Leave-One-Circuit-Out Generalisation

Trained on all circuits except one, evaluated on the held-out circuit.

| Test season | Mean AUC | Std | Circuits above random |
|---|---|---|---|
| 2022 | 0.583 | ±0.076 | 16 / 17 |
| 2023 | 0.605 | ±0.075 | — |

### Continual Retraining

Fine-tuning on the first 6 races of a new season substantially recovers from zero-shot degradation.

| Condition | 2024 AUC-ROC |
|---|---|
| Zero-shot | 0.555 |
| Fine-tuned (first 6 races) | **0.651** |

### Threshold Sensitivity

The reactive-gap measurement is robust to the choice of degradation threshold.

| Threshold range | Reactive gap variance |
|---|---|
| 1.0% – 2.5% | **0 laps** (invariant) |

### Per-Compound Performance

| Compound | AUC-ROC |
|---|---|
| Hard | 0.610 |
| Medium | 0.521 |
| Soft | 0.472 |

### Case Study — Las Vegas GP 2023: Leclerc

| Event | Lap |
|---|---|
| STRIDE flags degradation onset | 16 |
| Actual pit stop | 22 |
| Lead time provided | **6 laps** |

STRIDE identified the cliff 6 laps before the team acted — the full reactive gap captured in a single stint.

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

Downloads 2018–2022 FastF1 lap data → `data/all_laps_2018_2022.parquet` (~500 MB).  
Cache stored at `~/f1_cache/` by default; override with `export F1_CACHE_DIR=/your/path`.

### 3. Build feature datasets (STRIDE-Realism)

```bash
python feature_01_sc_filter.py        # SC/VSC intensity labels
python feature_02_03_era_tyreset.py   # Regulation era + effective tyre age
python feature_05_rubber_evolution.py # Rubber evolution index
```

### 4. Train STRIDE-Realism

```bash
python stride_realism_train.py   # AUC 0.839; saves models/stride_realism.pt
                                 # ~3-4h on GPU (Kaggle P100), longer on CPU
```

Or train baseline STRIDE:

```bash
python stride_tcn_v2.py   # AUC 0.816; saves models/stride_tcn_v2.pt
```

### 5. Run ablation study

```bash
python stride_ablation_laptop.py   # Per-layer ablation M0→M5
```

### 6. Temporal validation (2024–2026)

```bash
python stride_2024_2025_eval_laptop.py   # Prospective eval on 2024+2025
```

### 7. SHAP feature importance

```bash
pip install shap
python stride_shap_analysis.py   # ~5 minutes on CPU
```

### 8. Train PPO+STRIDE agent

```bash
python train_agent.py   # ~12h on CPU, 15M environment steps
```

### 9. Evaluate

```bash
python evaluate.py
```

---

## Minimal Inference Example

```python
import torch
import numpy as np
from stride_tcn_v2 import STRIDEv2, STINT_LEN, N_FEATURES

model = STRIDEv2()
model.load_state_dict(torch.load("models/stride_tcn_v2.pt", map_location="cpu"))
model.eval()

# Synthetic 20-lap stint
# Features: [tyre_age_norm, delta_laptime, mu_deg_norm, sigma_deg_norm, track_temp_norm]
stint = np.zeros((1, STINT_LEN, N_FEATURES), dtype=np.float32)
for lap in range(20):
    stint[0, lap] = [lap / STINT_LEN, 0.05 * lap, 0.08, 0.02, 0.6]

x = torch.tensor(stint)
with torch.no_grad():
    cliff_score, deg_rate, pit_prob = model(x)

print(f"Lap 20 pit_prob:  {pit_prob[0, 19]:.3f}")
print(f"Lap 20 deg_rate:  {deg_rate[0, 19]:.4f} s/lap")
```

---

## File Structure

```
stride-f1/
├── data_loader.py                  — Downloads FastF1 data → parquet
├── deg_model.py                    — MonotonicDegModel: physics-constrained degradation
├── stride_tcn_v2.py                — STRIDE baseline (AUC 0.816)
├── stride_realism_train.py         — STRIDE-Realism training (AUC 0.839)
├── stride_ablation_laptop.py       — Per-layer ablation M0→M5
├── stride_human_bias_v2.py         — Human reaction delay analysis
├── stride_shap_analysis.py         — SHAP feature importance (KernelSHAP)
├── stride_2024_2025_eval_laptop.py — Temporal validation 2024/2025
├── feature_01_sc_filter.py         — SC/VSC filter labels (Option 1)
├── feature_02_03_era_tyreset.py    — Regulation era + tyre set age (Options 2+3)
├── feature_05_rubber_evolution.py  — Rubber evolution index (Option 5)
├── race_env.py                     — Gymnasium-compatible F1 race environment
├── train_agent.py                  — PPO+STRIDE curriculum training
├── evaluate.py                     — Reproduces paper figures
├── requirements.txt                — Python dependencies
└── notebooks/
    └── stride_inference_demo.ipynb — End-to-end inference walkthrough
```

> `data/` and `models/*.pt` are excluded due to size.  
> Download data with `data_loader.py`. Trained weights must be produced locally.

---

## Key Design Decisions

**Causality:** At lap t, the model can only access laps 1…t. Future observations are architecturally inaccessible via causal convolutions — not a training convention. This makes inference equivalent to real-time use.

**Physics (E2+E3):** Monotonic degradation constraint (thermal damage is irreversible) + residual learning from a frozen physics prior. Reduces cross-fold variance 4.7× without sacrificing mean AUC.

**Regulation era encoding:** Single most important feature in STRIDE-Realism (+1.62pp of the total +2.3pp gain). Encodes macro-level regulatory context that lap-level features cannot capture.

**Calibration:** Raw ECE = 0.731 (pos_weight=10 training pushes probabilities to extremes). Isotonic regression post-hoc correction → ECE = 0.052. Essential for operational use.

---

## Honest Limitations

- Raw uncertainty estimates require isotonic calibration before operational use
- TCN, MC Dropout, PPO, physics-informed learning are established techniques; novelty is integration
- 2024 AUC = 0.555 confirms distribution shift during regulatory adaptation years
- 2026 evaluation covers 11 races only (Spain/Italy unavailable at evaluation time)
- Per-compound AUC is lowest for Soft tyres (0.472), where degradation patterns are most variable

---

## Citation

```bibtex
@inproceedings{sharma2027stride,
  title     = {{STRIDE}: Closing the Reactive Gap in Formula 1 Tyre Strategy
               with Causal Sequence Modelling, Physics-Informed Learning,
               and Reinforcement Learning},
  author    = {Sharma, Vedant},
  booktitle = {Proceedings of the MIT Sloan Sports Analytics Conference},
  year      = {2027},
  address   = {Boston, MA},
  note      = {\url{https://github.com/Damngood93/stride-f1}}
}
```

---

## References

- van den Oord et al. (2016). WaveNet. arXiv:1609.03499.
- Gal & Ghahramani (2016). Dropout as Bayesian Approximation. ICML.
- Raissi et al. (2019). Physics-Informed Neural Networks. J. Comp. Physics.
- Zadrozny & Elkan (2002). Transforming classifier scores. KDD.
- Schulman et al. (2017). PPO Algorithms. arXiv:1707.06347.
- Basciftci et al. (2021). Stochastic optimization of F1. EJOR.
- FastF1 v3.8. https://theoehrly.github.io/Fast-F1/

---

*Data sourced from FastF1 (open-source F1 telemetry library). Not affiliated with Formula 1, FIA, or any F1 team.*
