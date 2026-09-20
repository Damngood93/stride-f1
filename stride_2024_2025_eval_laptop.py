"""
stride_2024_2025_eval_laptop.py
================================
Prospective evaluation of STRIDE-Realism on 2024 and 2025 seasons.
Laptop version — uses local FastF1 cache.

Run:
    cd ~/Desktop/IIT_PROJECT/pythonProject
    python stride_2024_2025_eval_laptop.py

Requires:
    - models/stride_realism.pt  (download from Kaggle output)
    - models/degradation_models_full.pkl
    - FastF1 cache at ~/f1_cache

Expected runtime: ~2-3 hours (downloading uncached races)
Output: logs/stride_2024_2025/
"""

import os, sys, warnings, pickle, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import fastf1

warnings.filterwarnings("ignore")

# ── PATHS ─────────────────────────────────────────────────────
BASE         = os.path.expanduser("~/Desktop/IIT_PROJECT/pythonProject")
MODEL_PATH   = os.path.join(BASE, "models", "stride_realism.pt")
DEG_PATH     = os.path.join(BASE, "models", "degradation_models_full.pkl")
PHYSICS_PATH = os.path.join(BASE, "logs", "stride_physics",
                             "lap_physics_features.parquet")
OUT_DIR      = os.path.join(BASE, "logs", "stride_2024_2025")
CACHE_DIR    = os.path.expanduser("~/f1_cache")
os.makedirs(OUT_DIR, exist_ok=True)

fastf1.Cache.enable_cache(CACHE_DIR)

sys.path.insert(0, BASE)
from deg_model import MonotonicDegModel  # noqa: F401

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

N_FEATURES = 10
SEQ_LEN    = 40
ERA_MAP    = {2018:0, 2019:1, 2020:1, 2021:1, 2022:2,
              2023:2, 2024:2, 2025:2}


# ── MODEL ─────────────────────────────────────────────────────

class CausalConvBlock(nn.Module):
    def __init__(self, ic, oc, ks, d, dr):
        super().__init__()
        self._p   = (ks-1)*d
        self.conv = nn.Conv1d(ic, oc, ks, dilation=d, padding=self._p)
        self.norm = nn.LayerNorm(oc)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dr)
        self.res  = nn.Conv1d(ic, oc, 1) if ic != oc else nn.Identity()
    def forward(self, x):
        o = self.conv(x)
        if self._p: o = o[:,:,:-self._p]
        o = self.norm(o.transpose(1,2)).transpose(1,2)
        return self.drop(self.act(o)) + self.res(x)


class STRIDERealism(nn.Module):
    def __init__(self, n_features=N_FEATURES, dropout=0.1):
        super().__init__()
        self.input_proj    = nn.Linear(n_features, 64)
        self.tcn           = nn.ModuleList([
            CausalConvBlock(64, 64, 3, d, dropout)
            for d in [1, 2, 4]
        ])
        self.cliff_head    = nn.Linear(64, 1)
        self.residual_head = nn.Linear(64, 1)
        self.pit_head      = nn.Linear(64, 1)

    def forward(self, x):
        h = self.input_proj(x).transpose(1,2)
        for block in self.tcn: h = block(h)
        h = h.transpose(1,2)
        p_cliff  = torch.sigmoid(self.cliff_head(h)).squeeze(-1)
        residual = self.residual_head(h).squeeze(-1)
        mu_deg   = F.softplus(x[:,:,2] + residual)
        p_pit    = torch.sigmoid(self.pit_head(h)).squeeze(-1)
        return p_cliff, mu_deg, p_pit, residual


def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: {MODEL_PATH} not found")
        print("Download stride_realism.pt from Kaggle output and place in models/")
        sys.exit(1)
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    n_feat = ckpt.get("n_features", N_FEATURES)
    model  = STRIDERealism(n_features=n_feat).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"Model loaded: val_auc={ckpt.get('val_auc',0):.4f} "
          f"features={n_feat}")
    return model


def get_norm_stats():
    stats = {"a_y_mean": 0.0, "a_y_std": 1.0}
    if os.path.exists(PHYSICS_PATH):
        phys = pd.read_parquet(PHYSICS_PATH)
        stats["a_y_mean"] = float(phys["a_y_bar_mean"].median())
        stats["a_y_std"]  = float(phys["a_y_bar_mean"].std() + 1e-6)
        print(f"Physics norm: mean={stats['a_y_mean']:.4f} "
              f"std={stats['a_y_std']:.4f}")
    return stats


def load_deg_models():
    with open(DEG_PATH, "rb") as f:
        return pickle.load(f)


def deg_pred(deg_models, compound, age):
    mo = deg_models.get(str(compound).upper())
    if mo is None: return 0.08
    try:
        af = float(age)
        la = mo.anchor_ages[-1]; lp = mo.anchor_preds[-1]
        if af <= la:
            return max(float(np.interp(af, mo.anchor_ages,
                                       mo.anchor_preds)), 0.0)
        return max(float(lp + mo._tail_slope*(af-la)), 0.0)
    except: return 0.08


# ── DATA LOADING ──────────────────────────────────────────────

def load_season(year, deg_models, norm_stats):
    print(f"\n{'='*50}")
    print(f"Loading {year} season...")

    try:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        races    = schedule[schedule["EventFormat"] == "conventional"]
    except Exception as e:
        print(f"Failed to get schedule: {e}")
        return []

    all_sequences = []
    n_races = len(races)
    era_norm = ERA_MAP.get(year, 2) / 2.0

    for ri, (_, event) in enumerate(races.iterrows()):
        race_name = str(event["EventName"])
        round_num = int(event["RoundNumber"])
        print(f"  [{ri+1}/{n_races}] {race_name}...", end=" ", flush=True)

        try:
            session = fastf1.get_session(year, round_num, "R")
            session.load(laps=True, telemetry=False, weather=True)
            laps = session.laps
            if laps is None or len(laps) == 0:
                print("no laps"); continue
        except Exception as e:
            print(f"failed: {e}"); continue

        # SC intensity
        sc_intensity = 0.0
        try:
            rcm = session.race_control_messages
            if rcm is not None:
                sc_msgs = rcm[rcm["Message"].str.contains(
                    "SAFETY CAR|VIRTUAL SAFETY CAR",
                    case=False, na=False)]
                sc_intensity = float(np.clip(len(sc_msgs)*2/20, 0, 1))
        except: pass

        for driver in laps["Driver"].unique():
            d_laps = laps[laps["Driver"] == driver].copy()
            if len(d_laps) < 3: continue

            for stint_num in d_laps["Stint"].unique():
                s_laps = d_laps[d_laps["Stint"] == stint_num]\
                         .sort_values("LapNumber").reset_index(drop=True)
                if len(s_laps) < 3: continue

                compound = str(s_laps["Compound"].iloc[0]).upper()
                if compound not in ["SOFT","MEDIUM","HARD"]: continue

                n = len(s_laps)
                pit_indices = set(range(max(0, n-3-1), n))
                min_tl = float(s_laps["TyreLife"].min()) \
                         if "TyreLife" in s_laps else 1.0
                quali_flag = 1.0 if (stint_num == 1 and min_tl > 1) else 0.0

                history, baseline = [], None

                for i, (_, row) in enumerate(s_laps.iterrows()):
                    lt = row.get("LapTime")
                    if pd.isna(lt): continue
                    if hasattr(lt,"total_seconds"): lt = lt.total_seconds()
                    lt = float(lt)
                    if lt <= 0 or lt > 300: continue

                    age  = float(row.get("TyreLife", i+1))
                    temp = float(row.get("TrackTemp", 30)) \
                           if not pd.isna(
                               row.get("TrackTemp", np.nan)) else 30.0
                    if baseline is None: baseline = lt
                    delta = (lt-baseline)/max(baseline,1.0)
                    if not np.isfinite(delta): delta = 0.0

                    mu_deg = deg_pred(deg_models, compound, age)
                    eff_age = np.clip((age + (min_tl-1))/55, 0, 1)

                    lap_num    = int(row.get("LapNumber", i+1))
                    total_laps = int(s_laps["LapNumber"].max())
                    rubber_idx = float(np.clip(
                        lap_num / max(total_laps*1.1, 1), 0, 1))

                    feat = np.array([
                        np.clip(eff_age, 0, 1),
                        np.clip(delta, -0.1, 0.3),
                        np.clip(mu_deg/5, 0, 2),
                        0.02,
                        np.clip((temp-20)/30, -1, 2),
                        np.clip(sc_intensity, 0, 1),
                        np.clip(era_norm, 0, 1),
                        float(quali_flag),
                        np.clip(rubber_idx, 0, 1),
                        0.0,  # a_y (no telemetry)
                    ], dtype=np.float32)

                    history.append(feat)
                    T = min(len(history), SEQ_LEN)
                    x = np.zeros((SEQ_LEN, N_FEATURES), dtype=np.float32)
                    x[:T] = np.array(history[-SEQ_LEN:])

                    pit_label = 1.0 if i in pit_indices else 0.0
                    all_sequences.append((x, pit_label,
                                          race_name, driver, T-1))

        print(f"done ({len(all_sequences)} total)")
        time.sleep(0.3)

    print(f"Season {year}: {len(all_sequences):,} sequences")
    return all_sequences


# ── EVALUATE ──────────────────────────────────────────────────

def bootstrap_ci(labels, probs, n_boot=1000, metric="roc"):
    scores = []
    rng = np.random.default_rng(42)
    for _ in range(n_boot):
        idx = rng.integers(0, len(labels), len(labels))
        lb = labels[idx]; pb = probs[idx]
        if len(set(lb)) < 2: continue
        if metric == "roc":
            scores.append(roc_auc_score(lb, pb))
        else:
            scores.append(average_precision_score(lb, pb))
    return np.percentile(scores, [2.5, 97.5])


@torch.no_grad()
def evaluate_sequences(model, sequences):
    if not sequences: return {}
    model.eval()
    all_probs, all_labels = [], []

    for start in range(0, len(sequences), 512):
        batch = sequences[start:start+512]
        x_b = torch.tensor(np.array([s[0] for s in batch])).to(device)
        t_b = torch.tensor([s[4] for s in batch]).long().to(device)
        B   = x_b.shape[0]
        _, _, pp, _ = model(x_b)
        pp_t = pp[torch.arange(B), t_b]
        all_probs.extend(pp_t.cpu().numpy())
        all_labels.extend([s[1] for s in batch])

    probs  = np.array(np.where(np.isfinite(all_probs), all_probs, 0.5))
    labels = np.array(all_labels)
    if len(set(labels)) < 2: return {}

    auc_roc = roc_auc_score(labels, probs)
    auc_pr  = average_precision_score(labels, probs)
    ci_roc  = bootstrap_ci(labels, probs, metric="roc")
    ci_pr   = bootstrap_ci(labels, probs, metric="pr")
    rand_pr = labels.mean()

    return {
        "auc_roc":   auc_roc,  "ci_roc": ci_roc,
        "auc_pr":    auc_pr,   "ci_pr":  ci_pr,
        "random_pr": rand_pr,  "lift":   auc_pr/max(rand_pr, 1e-6),
        "n":         len(sequences),
    }


# ── FIGURE ────────────────────────────────────────────────────

def save_figure(all_eras):
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#0d0d0d")
    ax.set_facecolor("#1a1a1a")

    colors = {"2018":"#3498db","2023":"#2ecc71",
              "2024":"#f39c12","2025":"#e67e22","2026":"#e74c3c"}
    labels, vals, lo, hi, cols = [], [], [], [], []

    for r in all_eras:
        if r.get("auc_roc") is None: continue
        yr = r["era"].split("-")[0].split(" ")[0][:4]
        labels.append(r["era"].split(" ")[0])
        vals.append(r["auc_roc"])
        ci = r["ci_roc"]
        lo.append(r["auc_roc"] - ci[0])
        hi.append(ci[1] - r["auc_roc"])
        cols.append(colors.get(yr, "#aaa"))

    x = np.arange(len(labels))
    bars = ax.bar(x, vals, color=cols, width=0.6,
                  edgecolor="#333", zorder=2)
    ax.errorbar(x, vals, yerr=[lo, hi],
                fmt="none", color="white", capsize=5, lw=2, zorder=3)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2,
                bar.get_height()+0.005,
                f"{v:.3f}", ha="center", color="white", fontsize=9)
    ax.axhline(0.5, color="#666", lw=1, linestyle="--",
               label="Random (0.5)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="white", fontsize=10)
    ax.set_ylabel("AUC-ROC", color="white", fontsize=11)
    ax.set_title(
        "STRIDE-Realism: Complete Temporal Validation\n"
        "2018–2022 Training → 2023 / 2024 / 2025 / 2026 Prospective",
        color="white", fontsize=12)
    ax.tick_params(colors="white")
    ax.set_ylim(0.45, 0.88)
    ax.legend(facecolor="#0d0d0d", labelcolor="white", fontsize=9)
    for s in ["top","right"]: ax.spines[s].set_visible(False)
    for s in ["bottom","left"]: ax.spines[s].set_color("#444")

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "stride_temporal_validation.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight",
                facecolor="#0d0d0d")
    plt.close()
    print(f"Figure saved: {fig_path}")


# ── MAIN ──────────────────────────────────────────────────────

def main():
    print("="*55)
    print("STRIDE-Realism: 2024 + 2025 Prospective Evaluation")
    print("="*55)

    deg_models = load_deg_models()
    norm_stats = get_norm_stats()
    model      = load_model()

    seqs_2024 = load_season(2024, deg_models, norm_stats)
    res_2024  = evaluate_sequences(model, seqs_2024)

    seqs_2025 = load_season(2025, deg_models, norm_stats)
    res_2025  = evaluate_sequences(model, seqs_2025)

    # Full temporal table including known results
    all_eras = [
        {"era": "2018-2022 (CV)", "auc_roc": 0.839,
         "ci_roc": [0.836,0.842], "auc_pr": None,
         "random_pr": 0.03, "lift": None, "n": 99191},
        {"era": "2023 (held-out)", "auc_roc": 0.606,
         "ci_roc": [0.595,0.617], "auc_pr": 0.205,
         "random_pr": 0.04, "lift": None, "n": 23173},
    ]

    for year, res in [(2024, res_2024), (2025, res_2025)]:
        if res:
            all_eras.append({
                "era":       f"{year} (prospective)",
                "auc_roc":   res["auc_roc"],
                "ci_roc":    res["ci_roc"].tolist(),
                "auc_pr":    res["auc_pr"],
                "random_pr": res["random_pr"],
                "lift":      res["lift"],
                "n":         res["n"],
            })
        else:
            all_eras.append({
                "era": f"{year} (failed)", "auc_roc": None,
                "ci_roc": [0,0], "n": 0,
            })

    all_eras.append({
        "era": "2026 (prospective)", "auc_roc": 0.646,
        "ci_roc": [0.632,0.660], "auc_pr": 0.225,
        "random_pr": 0.128, "lift": 1.76, "n": 12571,
    })

    # Print table
    print("\n" + "="*70)
    print("COMPLETE TEMPORAL VALIDATION")
    print("="*70)
    print(f"{'Era':<25} {'N':>8} {'AUC-ROC':>20} {'AUC-PR':>8} {'Lift':>6}")
    print("-"*70)
    for r in all_eras:
        if r.get("auc_roc") is None:
            print(f"{r['era']:<25} FAILED")
            continue
        ci  = r["ci_roc"]
        pr  = f"{r['auc_pr']:.3f}" if r.get("auc_pr") else "—"
        lt  = f"{r['lift']:.2f}×"  if r.get("lift")   else "—"
        print(f"{r['era']:<25} {r['n']:>8,} "
              f"{r['auc_roc']:.3f}[{ci[0]:.3f},{ci[1]:.3f}]"
              f" {pr:>8} {lt:>6}")

    # Save results
    txt = os.path.join(OUT_DIR, "stride_2024_2025_results.txt")
    with open(txt, "w") as f:
        f.write("STRIDE-Realism Complete Temporal Validation\n\n")
        for r in all_eras:
            if r.get("auc_roc") is None:
                f.write(f"{r['era']}: FAILED\n")
                continue
            ci = r["ci_roc"]
            f.write(f"{r['era']}: AUC-ROC={r['auc_roc']:.3f} "
                    f"[{ci[0]:.3f},{ci[1]:.3f}] n={r['n']:,}\n")
        if res_2024 and res_2025:
            f.write("\n=== Paper-Ready ===\n")
            f.write(
                f"STRIDE-Realism achieves AUC-ROC = "
                f"{res_2024['auc_roc']:.3f} [{res_2024['ci_roc'][0]:.3f},"
                f"{res_2024['ci_roc'][1]:.3f}] on 2024 and "
                f"{res_2025['auc_roc']:.3f} [{res_2025['ci_roc'][0]:.3f},"
                f"{res_2025['ci_roc'][1]:.3f}] on 2025, completing "
                f"temporal validation across 8 seasons spanning three "
                f"regulatory eras.\n"
            )
    print(f"\nResults saved: {txt}")

    save_figure(all_eras)
    print("\nDONE")


if __name__ == "__main__":
    main()
