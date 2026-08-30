"""
stride_evaluate.py  --  STRIDE vs HMM comparison evaluation

Produces the paper's main result figures:

  Figure 1 (Option 1): P_cliff replay on 2022 Bahrain GP, VER
    Side-by-side: HMM cliff signal vs STRIDE pit probability
    Shows STRIDE rising monotonically with tyre age; HMM decaying

  Figure 2 (Option 3): Human pit-delay distribution
    Uses STRIDE pit_prob > threshold as the "signal crossed" criterion
    Fit: 2018-2022 parquet (all 102 races)
    Reports: mean delay, proactive rate, AUC summary

  Figure 3: Cross-validation AUC summary bar chart
    pit AUC vs cliff AUC across 5 folds
    The paper's central quantitative comparison

Run:
  cd ~/Desktop/IIT_PROJECT/pythonProject
  python3 stride_evaluate.py
"""

import os, sys, json, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

STRIDE_PATH   = os.path.join(PROJECT_DIR, 'models', 'stride_tcn_v2.pt')
CV_RESULTS    = os.path.join(PROJECT_DIR, 'logs',   'stride_cv_results.json')
PARQUET_PATH  = os.path.join(PROJECT_DIR, 'data',   'all_laps_2018_2022.parquet')
FIG_DIR       = os.path.join(PROJECT_DIR, 'logs')
os.makedirs(FIG_DIR, exist_ok=True)

COMPOUND_MAP = {
    'HYPERSOFT': 'SOFT', 'ULTRASOFT': 'SOFT', 'SUPERSOFT': 'SOFT',
    'SOFT': 'SOFT', 'MEDIUM': 'MEDIUM', 'HARD': 'HARD',
}
STINT_LEN  = 40
N_FEATURES = 5
N_CHANNELS = 64
KERNEL_SIZE= 3
DILATIONS  = [1, 2, 4]
DROPOUT    = 0.1


# ===========================================================================
# STRIDE model (must match tcn_trainer_v2.py)
# ===========================================================================

class CausalConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        self._pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size,
                               dilation=dilation, padding=self._pad)
        self.norm = nn.LayerNorm(out_ch)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.res  = (nn.Conv1d(in_ch, out_ch, 1)
                     if in_ch != out_ch else nn.Identity())

    def forward(self, x):
        out = self.conv(x)
        if self._pad:
            out = out[:, :, :-self._pad]
        out = self.norm(out.transpose(1, 2)).transpose(1, 2)
        return self.drop(self.act(out)) + self.res(x)


class STRIDEv2(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_proj = nn.Linear(N_FEATURES, N_CHANNELS)
        self.tcn = nn.ModuleList([
            CausalConvBlock(N_CHANNELS, N_CHANNELS, KERNEL_SIZE, d, DROPOUT)
            for d in DILATIONS
        ])
        self.cliff_head = nn.Linear(N_CHANNELS, 1)
        self.deg_head   = nn.Linear(N_CHANNELS, 1)
        self.pit_head   = nn.Linear(N_CHANNELS, 1)

    def forward(self, x):
        h = self.input_proj(x).transpose(1, 2)
        for block in self.tcn:
            h = block(h)
        h = h.transpose(1, 2)
        cliff = torch.sigmoid(self.cliff_head(h)).squeeze(-1)
        deg   = nn.functional.softplus(self.deg_head(h)).squeeze(-1)
        pit   = torch.sigmoid(self.pit_head(h)).squeeze(-1)
        return cliff, deg, pit


def load_stride():
    ckpt  = torch.load(STRIDE_PATH, map_location='cpu', weights_only=False)
    model = STRIDEv2()
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    pit_threshold   = ckpt.get('pit_threshold',   0.80)
    cliff_threshold = ckpt.get('cliff_threshold', 0.57)
    print(f"STRIDE loaded: val_loss={ckpt['val_loss']:.4f}  "
          f"pit_threshold={pit_threshold:.3f}  "
          f"cliff_threshold={cliff_threshold:.3f}")
    return model, pit_threshold, cliff_threshold


def _deg_predict(model, age):
    if hasattr(model, 'predict_single'):
        return model.predict_single(age)
    return float(model.predict([[age]])[0])


def load_deg_models():
    path = os.path.join(PROJECT_DIR, 'models', 'degradation_models.pkl')
    with open(path, 'rb') as f:
        return pickle.load(f)


# ===========================================================================
# STRIDE inference on a driver's race
# ===========================================================================

FEATURES = ['tyre_age_norm', 'delta_laptime',
            'mu_deg_norm',   'sigma_deg_norm', 'track_temp_norm']


def run_stride_on_race(driver_laps, track_temp, deg_models, stride_model):
    """
    Run STRIDE on one driver's race lap by lap.
    Returns DataFrame with columns: LapNumber, Stint, TyreLife, Compound,
    LapTimeSeconds, stride_cliff, stride_pit
    """
    rows = []
    driver_laps = driver_laps.sort_values('LapNumber').reset_index(drop=True)

    clean = driver_laps[driver_laps['LapTimeSeconds'].notna()]
    if len(clean) < 3:
        return pd.DataFrame()
    base_lt = float(clean['LapTimeSeconds'].quantile(0.15))

    stint_history  = []
    stint_baseline = None
    prev_stint     = None

    for _, lap in driver_laps.iterrows():
        compound_raw = lap['Compound']
        if pd.isna(compound_raw) or compound_raw not in COMPOUND_MAP:
            continue
        compound = COMPOUND_MAP[compound_raw]
        tyre_age = lap['TyreLife']
        laptime  = lap['LapTimeSeconds']
        if pd.isna(laptime) or pd.isna(tyre_age) or tyre_age < 2:
            continue

        # reset on new stint
        if lap['Stint'] != prev_stint:
            stint_history  = []
            stint_baseline = None
            prev_stint     = lap['Stint']

        if stint_baseline is None:
            stint_baseline = laptime

        delta_lt = (laptime - stint_baseline) / max(stint_baseline, 1.0)
        if not np.isfinite(delta_lt):
            delta_lt = 0.0

        if compound in deg_models:
            mu_deg    = max(_deg_predict(deg_models[compound], tyre_age), 0.0)
            sigma_deg = 0.02
        else:
            mu_deg, sigma_deg = 0.08, 0.02

        feat = np.array([
            np.clip(tyre_age / 50.0, 0, 1),
            np.clip(delta_lt, -0.1, 0.3),
            np.clip(mu_deg / 5.0, 0, 2),
            np.clip(sigma_deg / 2.0, 0, 2),
            np.clip((track_temp - 20.0) / 30.0, -1, 2),
        ], dtype=np.float32)

        stint_history.append(feat)
        T = min(len(stint_history), STINT_LEN)
        x = np.zeros((STINT_LEN, N_FEATURES), dtype=np.float32)
        x[:T] = np.array(stint_history[-STINT_LEN:])

        with torch.no_grad():
            xt = torch.tensor(x).unsqueeze(0)
            cs, _, pp = stride_model(xt)
        stride_cliff = float(cs[0, T-1].item())
        stride_pit   = float(pp[0, T-1].item())

        rows.append({
            'LapNumber':      int(lap['LapNumber']),
            'Stint':          int(lap['Stint']),
            'TyreLife':       int(tyre_age),
            'Compound':       compound,
            'LapTimeSeconds': round(float(laptime), 3),
            'stride_cliff':   round(stride_cliff, 4),
            'stride_pit':     round(stride_pit, 4),
        })

    return pd.DataFrame(rows)


# ===========================================================================
# FIGURE 1: P_cliff replay -- HMM vs STRIDE side by side
# ===========================================================================

def fig1_replay(stride_model, pit_threshold, cliff_threshold, deg_models):
    print("\n--- Figure 1: P_cliff replay ---")

    import fastf1
    cache_path = os.path.join(os.path.expanduser('~'), 'f1_cache')
    fastf1.Cache.enable_cache(cache_path)

    # 2022 Bahrain GP, Verstappen -- good 2-stint race, clear degradation
    session = fastf1.get_session(2022, 1, 'R')
    session.load(laps=True, telemetry=False, weather=True, messages=False)

    driver = 'VER'
    laps   = session.laps.pick_drivers(driver).copy()
    laps   = laps.sort_values('LapNumber').reset_index(drop=True)
    laps['LapTimeSeconds'] = laps['LapTime'].dt.total_seconds()
    laps['LapNumber'] = laps['LapNumber'].astype(float)

    track_temp = float(session.weather_data['TrackTemp'].mean())
    pit_laps   = laps[laps['PitInTime'].notna()]['LapNumber'].astype(int).tolist()

    # load HMM estimator for comparison
    from imm_estimator import IMMEstimator
    clean    = laps[laps['LapTimeSeconds'].notna()]
    base_lt  = float(clean['LapTimeSeconds'].quantile(0.15))
    sc_laps  = set(clean[clean['LapTimeSeconds'] >
                         clean['LapTimeSeconds'].median() + 8]
                   ['LapNumber'].astype(int).tolist())

    hmm_records, stride_df = [], None
    est, prev_stint = None, None

    for _, lap in laps.iterrows():
        raw = lap['Compound']
        if raw not in COMPOUND_MAP: continue
        age = lap['TyreLife']
        lt  = lap['LapTimeSeconds']
        if pd.isna(lt) or pd.isna(age) or age < 2: continue

        if est is None or lap['Stint'] != prev_stint:
            try:
                est = IMMEstimator(raw, '2022_R01', track_temp)
                prev_stint = lap['Stint']
            except Exception:
                continue

        sc = int(lap['LapNumber']) in sc_laps
        try:
            _, _, p_cliff, _ = est.step(lt, age, track_temp,
                                         sc_flag=sc, base_laptime=base_lt)
            hmm_records.append({'LapNumber': int(lap['LapNumber']),
                                 'hmm_cliff': p_cliff})
        except Exception:
            pass

    hmm_df    = pd.DataFrame(hmm_records)
    stride_df = run_stride_on_race(laps, track_temp, deg_models, stride_model)

    if stride_df.empty:
        print("  No STRIDE data -- skipping Figure 1")
        return

    merged = stride_df.merge(hmm_df, on='LapNumber', how='left')

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    # STRIDE pit probability
    ax1.plot(merged['LapNumber'], merged['stride_pit'],
             color='#d62728', linewidth=2, label='STRIDE pit probability')
    ax1.axhline(pit_threshold, color='#d62728', linestyle=':', alpha=0.5,
                label=f'threshold ({pit_threshold:.2f})')
    for pl in pit_laps:
        ax1.axvline(pl, color='#1f77b4', linestyle='--', linewidth=1.5, alpha=0.8)
        ax1.text(pl + 0.2, 0.95, f'pit L{pl}', rotation=90,
                 va='top', color='#1f77b4', fontsize=8)
    ax1.set_ylabel('STRIDE pit probability', fontsize=11)
    ax1.set_ylim(-0.05, 1.05)
    ax1.legend(loc='upper left', fontsize=9)
    ax1.set_title('2022 Bahrain GP -- VER -- STRIDE vs HMM cliff detection',
                  fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # HMM cliff signal
    ax2.plot(merged['LapNumber'], merged['hmm_cliff'].fillna(method='ffill'),
             color='#ff7f0e', linewidth=2, label='HMM P_cliff signal')
    ax2.axhline(0.5, color='#ff7f0e', linestyle=':', alpha=0.5,
                label='threshold (0.50)')
    for pl in pit_laps:
        ax2.axvline(pl, color='#1f77b4', linestyle='--', linewidth=1.5, alpha=0.8)
    ax2.set_ylabel('HMM P_cliff', fontsize=11)
    ax2.set_xlabel('Lap number', fontsize=11)
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend(loc='upper left', fontsize=9)
    ax2.grid(True, alpha=0.3)

    # annotate the key finding
    ax1.annotate('STRIDE rises with\ntyre age (correct)',
                 xy=(12, merged.loc[merged['LapNumber']==12, 'stride_pit'].values[0]
                     if 12 in merged['LapNumber'].values else 0.5),
                 xytext=(20, 0.7),
                 arrowprops=dict(arrowstyle='->', color='gray'),
                 fontsize=8, color='gray')

    plt.tight_layout()
    out = os.path.join(FIG_DIR, 'stride_vs_hmm_replay.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


# ===========================================================================
# FIGURE 2: Pit delay distribution using STRIDE signal
# ===========================================================================

def fig2_pit_delay(stride_model, pit_threshold, deg_models):
    print("\n--- Figure 2: Pit delay distribution ---")

    df = pd.read_parquet(PARQUET_PATH)
    df = df.sort_index()
    df['LapNumber'] = df.groupby(['Race', 'Driver']).cumcount() + 1
    if not np.issubdtype(df['LapTime'].dtype, np.timedelta64):
        df['LapTime'] = pd.to_timedelta(df['LapTime'])
    df['LapTimeSeconds'] = df['LapTime'].dt.total_seconds()
    df['Compound'] = df['Compound'].map(COMPOUND_MAP)

    races   = sorted(df['Race'].unique())
    delays  = []
    n_proactive = 0
    n_total     = 0

    print(f"  Processing {len(races)} races...")
    for i, race_id in enumerate(races):
        race_df    = df[df['Race'] == race_id]
        track_temp = float(race_df['TrackTemp'].dropna().mean()) \
                     if race_df['TrackTemp'].notna().any() else 35.0
        pit_laps_race = set(
            race_df[race_df['PitInTime'].notna()]['LapNumber']
            .astype(int).tolist()
        )

        for driver in race_df['Driver'].unique():
            dl = race_df[race_df['Driver'] == driver].copy()
            if dl['Stint'].nunique() < 2:
                continue

            stride_df = run_stride_on_race(dl, track_temp, deg_models, stride_model)
            if stride_df.empty:
                continue

            stints = sorted(stride_df['Stint'].unique())
            for j, stint_id in enumerate(stints):
                if j == len(stints) - 1:  # last stint -- no pit follows
                    continue
                stint_df = stride_df[stride_df['Stint'] == stint_id]
                pit_lap  = int(stint_df['LapNumber'].max())
                n_total += 1

                crossed = stint_df[stint_df['stride_pit'] >= pit_threshold]
                if crossed.empty:
                    n_proactive += 1
                else:
                    signal_lap = int(crossed['LapNumber'].min())
                    delay = pit_lap - signal_lap
                    delays.append(delay)

        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(races)}] delays collected: {len(delays)}")

    proactive_rate = n_proactive / n_total * 100 if n_total else 0
    print(f"\n  Total pit events: {n_total}")
    print(f"  Proactive (no signal): {n_proactive} ({proactive_rate:.1f}%)")
    print(f"  Reactive (signal crossed): {len(delays)}")
    if delays:
        arr = np.array(delays)
        print(f"  Mean delay: {arr.mean():.2f} laps")
        print(f"  Median delay: {np.median(arr):.2f} laps")
        print(f"  Std: {arr.std():.2f} laps")

    fig, ax = plt.subplots(figsize=(9, 5))
    if delays:
        bins = np.arange(-5, 30, 1)
        ax.hist(delays, bins=bins, color='#d62728', alpha=0.75,
                density=True, label=f'Reactive pits (n={len(delays)})')
        ax.axvline(np.mean(delays), color='black', linestyle='--', linewidth=1.5,
                   label=f'Mean delay: {np.mean(delays):.1f} laps')
        ax.axvline(0, color='gray', linestyle=':', linewidth=1,
                   label='Signal = pit lap')

    ax.set_xlabel('Delay (laps): STRIDE signal to actual pit stop', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title(
        f'STRIDE pit signal → actual team decision delay\n'
        f'2018–2022, {n_total} pit events | '
        f'{proactive_rate:.0f}% proactive | '
        f'mean reactive delay = {np.mean(delays):.1f} laps',
        fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, 'stride_pit_delay.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


# ===========================================================================
# FIGURE 3: CV AUC comparison bar chart
# ===========================================================================

def fig3_cv_summary():
    print("\n--- Figure 3: CV AUC summary ---")

    with open(CV_RESULTS) as f:
        cv = json.load(f)

    folds     = [r['fold']      for r in cv]
    pit_aucs  = [r['pit_auc']   for r in cv]
    cliff_aucs= [r['cliff_auc'] for r in cv]

    x  = np.arange(len(folds))
    w  = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - w/2, pit_aucs,   w, label='STRIDE pit AUC',
                    color='#d62728', alpha=0.85)
    bars2 = ax.bar(x + w/2, cliff_aucs, w, label='HMM cliff AUC (distilled)',
                    color='#ff7f0e', alpha=0.85)

    ax.axhline(np.mean(pit_aucs),   color='#d62728', linestyle='--',
               linewidth=1, alpha=0.6,
               label=f'Mean pit AUC: {np.mean(pit_aucs):.3f} ± {np.std(pit_aucs):.3f}')
    ax.axhline(np.mean(cliff_aucs), color='#ff7f0e', linestyle='--',
               linewidth=1, alpha=0.6,
               label=f'Mean cliff AUC: {np.mean(cliff_aucs):.3f} ± {np.std(cliff_aucs):.3f}')
    ax.axhline(0.5, color='gray', linestyle=':', linewidth=1, label='Random baseline')

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)

    ax.set_xlabel('Cross-validation fold', fontsize=11)
    ax.set_ylabel('AUC-ROC', fontsize=11)
    ax.set_title('STRIDE (pit head) vs HMM (cliff head) -- 5-fold CV\n'
                 'Same input features, identical training data',
                 fontsize=11, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Fold {i}' for i in folds])
    ax.set_ylim(0.4, 1.0)
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    out = os.path.join(FIG_DIR, 'stride_cv_auc_comparison.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    print("Loading models...")
    stride_model, pit_threshold, cliff_threshold = load_stride()
    deg_models = load_deg_models()
    print(f"Deg models: {list(deg_models.keys())}")

    fig3_cv_summary()
    fig1_replay(stride_model, pit_threshold, cliff_threshold, deg_models)
    fig2_pit_delay(stride_model, pit_threshold, deg_models)

    print("\n" + "=" * 50)
    print("All figures saved to:", FIG_DIR)
    print("  stride_vs_hmm_replay.png    -- Figure 1")
    print("  stride_pit_delay.png        -- Figure 2")
    print("  stride_cv_auc_comparison.png -- Figure 3")
    print("=" * 50)


if __name__ == '__main__':
    main()
