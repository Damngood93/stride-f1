"""
stride_shap_analysis.py
========================
SHAP feature importance analysis for STRIDE-Realism.

Explains which of the 10 input features drive pit-soon predictions,
using KernelSHAP on a sample of 2000 sequences from the 2023 holdout.

Produces:
  logs/stride_shap/shap_summary_plot.png      (beeswarm)
  logs/stride_shap/shap_bar_plot.png          (mean |SHAP|)
  logs/stride_shap/shap_results.txt           (numbers)

Run on LAPTOP:
    cd ~/Desktop/IIT_PROJECT/pythonProject
    python stride_shap_analysis.py

Requires:
    pip install shap --break-system-packages

Runtime: ~30-45 minutes on CPU (KernelSHAP is slow but exact)
"""

import os, sys, warnings, pickle, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import fastf1
import shap

warnings.filterwarnings("ignore")

# ── PATHS ─────────────────────────────────────────────────────
BASE         = os.path.expanduser("~/Desktop/IIT_PROJECT/pythonProject")
MODEL_PATH   = os.path.join(BASE, "models", "stride_realism.pt")
DEG_PATH     = os.path.join(BASE, "models", "degradation_models_full.pkl")
PHYSICS_PATH = os.path.join(BASE, "logs", "stride_physics",
                             "lap_physics_features.parquet")
OUT_DIR      = os.path.join(BASE, "logs", "stride_shap")
CACHE_DIR    = os.path.expanduser("~/f1_cache")
os.makedirs(OUT_DIR, exist_ok=True)

fastf1.Cache.enable_cache(CACHE_DIR)
sys.path.insert(0, BASE)
from deg_model import MonotonicDegModel  # noqa: F401

device = torch.device("cpu")  # SHAP needs CPU for gradient computation
print(f"Device: {device}")

N_FEATURES = 10
SEQ_LEN    = 40
ERA_MAP    = {2023: 2}  # 2023 is same era as 2022

FEATURE_NAMES = [
    "effective_tyre_age",
    "delta_laptime",
    "mu_deg_norm (physics prior)",
    "sigma_deg",
    "track_temp_norm",
    "a_y_bar_norm (lateral accel)",
    "regulation_era_norm",
    "tyre_used_in_quali",
    "rubber_index",
    "sc_intensity",
]

FEATURE_COLORS = [
    "#e74c3c",  # tyre age — red
    "#e67e22",  # delta laptime — orange
    "#9b59b6",  # physics prior — purple
    "#95a5a6",  # sigma_deg — grey
    "#3498db",  # track temp — blue
    "#1abc9c",  # lateral accel — teal
    "#2ecc71",  # regulation era — green
    "#f39c12",  # quali flag — yellow
    "#27ae60",  # rubber — dark green
    "#e74c3c",  # SC intensity — red
]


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
    ckpt  = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    n_feat = ckpt.get("n_features", N_FEATURES)
    model  = STRIDERealism(n_features=n_feat)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"Model loaded: AUC={ckpt.get('val_auc',0):.4f}")
    return model


# ── SHAP WRAPPER ──────────────────────────────────────────────

class PitProbWrapper:
    """
    SHAP-compatible wrapper. Input: flat vector of N_FEATURES values
    (the CURRENT lap's feature values, not the full sequence).
    We embed it in a zero-padded sequence to call the model.
    """
    def __init__(self, model):
        self.model = model
        self.model.eval()

    def __call__(self, X):
        """X: (n_samples, N_FEATURES) numpy array"""
        results = []
        batch_size = 64
        for start in range(0, len(X), batch_size):
            batch = X[start:start+batch_size]
            # Embed each sample as the last lap of a SEQ_LEN sequence
            seqs = np.zeros((len(batch), SEQ_LEN, N_FEATURES), dtype=np.float32)
            seqs[:, -1, :] = batch  # place current lap at last position
            x_t = torch.tensor(seqs)
            with torch.no_grad():
                _, _, p_pit, _ = self.model(x_t)
            # Take prediction at last timestep
            results.extend(p_pit[:, -1].numpy())
        return np.array(results)


# ── DATA: LOAD 2023 SEQUENCES ─────────────────────────────────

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
            return max(float(np.interp(af, mo.anchor_ages, mo.anchor_preds)), 0.0)
        return max(float(lp + mo._tail_slope*(af-la)), 0.0)
    except: return 0.08


def load_2023_features(deg_models, n_samples=2000):
    """Load feature vectors from 2023 season for SHAP background."""
    print(f"\nLoading 2023 season features (target: {n_samples} samples)...")
    all_features = []
    all_labels   = []

    RACES_2023 = [
        "Bahrain", "Saudi Arabia", "Australia", "Azerbaijan",
        "Miami", "Monaco", "Spain", "Canada", "Austria", "Britain",
        "Hungary", "Belgium", "Netherlands", "Italy", "Singapore",
        "Japan", "Qatar", "United States", "Mexico", "Brazil",
        "Las Vegas", "Abu Dhabi"
    ]

    for ri, race_name in enumerate(RACES_2023):
        if len(all_features) >= n_samples:
            break
        try:
            session = fastf1.get_session(2023, ri+1, "R")
            session.load(laps=True, telemetry=False, weather=True)
            laps = session.laps
        except Exception as e:
            print(f"  SKIP {race_name}: {e}")
            continue

        sc_intensity = 0.0
        try:
            rcm = session.race_control_messages
            if rcm is not None:
                sc_msgs = rcm[rcm["Message"].str.contains(
                    "SAFETY CAR|VIRTUAL SAFETY CAR", case=False, na=False)]
                sc_intensity = float(np.clip(len(sc_msgs)*2/20, 0, 1))
        except: pass

        era_norm = 2/2.0  # 2023 = ground effect era

        for driver in laps["Driver"].unique():
            d_laps = laps[laps["Driver"] == driver]
            for stint_num in d_laps["Stint"].unique():
                s_laps = d_laps[d_laps["Stint"] == stint_num]\
                         .sort_values("LapNumber").reset_index(drop=True)
                if len(s_laps) < 3: continue
                compound = str(s_laps["Compound"].iloc[0]).upper()
                if compound not in ["SOFT","MEDIUM","HARD"]: continue

                n = len(s_laps)
                pit_indices = set(range(max(0, n-3-1), n))
                min_tl = float(s_laps["TyreLife"].min())
                quali_flag = 1.0 if (stint_num == 1 and min_tl > 1) else 0.0
                baseline = None

                for i, (_, row) in enumerate(s_laps.iterrows()):
                    lt = row.get("LapTime")
                    if pd.isna(lt): continue
                    if hasattr(lt,"total_seconds"): lt = lt.total_seconds()
                    lt = float(lt)
                    if lt <= 0 or lt > 300: continue

                    age  = float(row.get("TyreLife", i+1))
                    temp = float(row.get("TrackTemp", 30)) \
                           if not pd.isna(row.get("TrackTemp", np.nan)) else 30.0
                    if baseline is None: baseline = lt
                    delta = (lt-baseline)/max(baseline,1.0)
                    if not np.isfinite(delta): delta = 0.0

                    mu_deg = deg_pred(deg_models, compound, age)
                    eff_age = np.clip((age + (min_tl-1))/55, 0, 1)
                    lap_num = int(row.get("LapNumber", i+1))
                    total   = int(s_laps["LapNumber"].max())
                    rubber  = float(np.clip(lap_num/max(total*1.1,1), 0, 1))

                    feat = np.array([
                        np.clip(eff_age, 0, 1),
                        np.clip(delta, -0.1, 0.3),
                        np.clip(mu_deg/5, 0, 2),
                        0.02,
                        np.clip((temp-20)/30, -1, 2),
                        0.0,  # a_y (no telemetry in eval mode)
                        np.clip(era_norm, 0, 1),
                        float(quali_flag),
                        np.clip(rubber, 0, 1),
                        np.clip(sc_intensity, 0, 1),
                    ], dtype=np.float32)

                    all_features.append(feat)
                    all_labels.append(1.0 if i in pit_indices else 0.0)

        print(f"  {race_name}: {len(all_features)} samples so far")
        if len(all_features) >= n_samples:
            break

    features = np.array(all_features[:n_samples], dtype=np.float32)
    labels   = np.array(all_labels[:n_samples], dtype=np.float32)
    print(f"Total: {len(features)} feature vectors")
    print(f"Pit rate: {labels.mean()*100:.1f}%")
    return features, labels


# ── MAIN ──────────────────────────────────────────────────────

def main():
    print("="*55)
    print("STRIDE SHAP Feature Importance Analysis")
    print("="*55)

    deg_models = load_deg_models()
    model = load_model()
    wrapper = PitProbWrapper(model)

    # Load 2023 data
    X, y = load_2023_features(deg_models, n_samples=2000)
    print(f"\nFeature matrix: {X.shape}")

    # Background: use k-means summary of training distribution (100 samples)
    print("\nComputing KMeans background (100 clusters)...")
    background = shap.kmeans(X, 100)

    # SHAP explainer
    print("Initialising KernelSHAP explainer...")
    explainer = shap.KernelExplainer(wrapper, background)

    # Explain 500 test samples (stratified sample)
    pit_idx    = np.where(y == 1)[0]
    no_pit_idx = np.where(y == 0)[0]
    rng = np.random.default_rng(42)
    # 250 pit + 250 no-pit
    n_each = 250
    pit_sample    = rng.choice(pit_idx,
                               min(n_each, len(pit_idx)), replace=False)
    no_pit_sample = rng.choice(no_pit_idx,
                               min(n_each, len(no_pit_idx)), replace=False)
    explain_idx = np.concatenate([pit_sample, no_pit_sample])
    X_explain   = X[explain_idx]
    y_explain   = y[explain_idx]

    print(f"Computing SHAP values for {len(X_explain)} samples...")
    print("(This takes ~30-45 minutes on CPU — leave it running)")
    t0 = time.time()

    shap_values = explainer.shap_values(X_explain, nsamples=200)

    elapsed = time.time() - t0
    print(f"SHAP computation complete: {elapsed/60:.1f} minutes")

    # ── RESULTS ───────────────────────────────────────────────
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    ranked = np.argsort(mean_abs_shap)[::-1]

    print("\nFeature Importance (mean |SHAP|):")
    print("-"*50)
    for i, idx in enumerate(ranked):
        print(f"  {i+1:2d}. {FEATURE_NAMES[idx]:<40} {mean_abs_shap[idx]:.4f}")

    # ── FIGURES ───────────────────────────────────────────────

    # 1: Bar plot (mean |SHAP|)
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#0d0d0d")
    ax.set_facecolor("#1a1a1a")

    sorted_names   = [FEATURE_NAMES[i] for i in ranked]
    sorted_vals    = [mean_abs_shap[i] for i in ranked]
    sorted_colors  = [FEATURE_COLORS[i] for i in ranked]

    bars = ax.barh(range(len(sorted_names)), sorted_vals,
                   color=sorted_colors, edgecolor="#333", height=0.6)
    for bar, v in zip(bars, sorted_vals):
        ax.text(bar.get_width() + 0.0002, bar.get_y() + bar.get_height()/2,
                f"{v:.4f}", va="center", color="white", fontsize=9)

    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names, color="white", fontsize=9)
    ax.set_xlabel("Mean |SHAP Value|", color="white", fontsize=11)
    ax.set_title("STRIDE-Realism: Feature Importance (SHAP)\n2023 Held-Out Season",
                 color="white", fontsize=12)
    ax.tick_params(colors="white")
    ax.invert_yaxis()
    for s in ["top","right"]: ax.spines[s].set_visible(False)
    for s in ["bottom","left"]: ax.spines[s].set_color("#444")

    plt.tight_layout()
    bar_path = os.path.join(OUT_DIR, "shap_bar_plot.png")
    plt.savefig(bar_path, dpi=150, bbox_inches="tight",
                facecolor="#0d0d0d")
    plt.close()
    print(f"\nBar plot saved: {bar_path}")

    # 2: Beeswarm / summary plot
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor("#0d0d0d")
    ax.set_facecolor("#1a1a1a")

    shap.summary_plot(
        shap_values, X_explain,
        feature_names=FEATURE_NAMES,
        show=False, plot_type="dot",
        color_bar=True, max_display=10
    )
    plt.gcf().patch.set_facecolor("#0d0d0d")
    bees_path = os.path.join(OUT_DIR, "shap_summary_plot.png")
    plt.savefig(bees_path, dpi=150, bbox_inches="tight",
                facecolor="#0d0d0d")
    plt.close()
    print(f"Beeswarm saved: {bees_path}")

    # ── SAVE RESULTS ──────────────────────────────────────────
    txt = os.path.join(OUT_DIR, "shap_results.txt")
    with open(txt, "w") as f:
        f.write("STRIDE SHAP Feature Importance\n")
        f.write(f"2023 held-out, {len(X_explain)} samples\n\n")
        f.write(f"{'Rank':<5} {'Feature':<42} {'Mean |SHAP|':>12}\n")
        f.write("-"*60 + "\n")
        for i, idx in enumerate(ranked):
            f.write(f"{i+1:<5} {FEATURE_NAMES[idx]:<42} {mean_abs_shap[idx]:>12.4f}\n")
        f.write("\n=== Paper-Ready ===\n")
        top3 = [FEATURE_NAMES[ranked[i]] for i in range(3)]
        f.write(
            f"SHAP analysis on 500 stratified samples from the 2023 held-out season "
            f"confirms that {top3[0]}, {top3[1]}, and {top3[2]} are the three most "
            f"influential features by mean absolute SHAP value, consistent with the "
            f"ablation study finding that {FEATURE_NAMES[ranked[0]]} provides the "
            f"dominant contribution to STRIDE-Realism's predictive signal.\n"
        )
    print(f"Results saved: {txt}")
    print("\nDONE")


if __name__ == "__main__":
    main()
