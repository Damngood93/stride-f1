"""
make_figures.py
================
Plots paper figures strictly from paper_data/*.csv — the files written
by export_figure_data.py from real saved model outputs. No synthetic
data, no fallback values: if a CSV is missing, this script names which
export_figure_data.py output is missing and what source would produce
it, and skips that figure.

Run:
    python export_figure_data.py   # populate paper_data/ first
    python make_figures.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, 'paper_data')
FIG_DIR = os.path.join(PROJECT_DIR, 'paper_data', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


def load_or_report(filename, needed_from):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        print(f"\n[SKIP] {filename} not found in {DATA_DIR}/")
        print(f"  Generate it with: python export_figure_data.py")
        print(f"  (requires: {needed_from})")
        return None
    return pd.read_csv(path)


def print_table(df, cols=None, title=None):
    if title:
        print(f"\n{title}")
    print(df[cols].to_string(index=False) if cols else df.to_string(index=False))


# ---------------------------------------------------------------------------
# Fig 2 — Permutation importance
# ---------------------------------------------------------------------------
def fig2_perm_importance():
    df = load_or_report(
        'fig2_perm_importance.csv',
        "a permutation-importance evaluation over 22 features "
        "(logs/stride_perm_importance/ — does not currently exist)",
    )
    if df is None:
        return

    df = df.sort_values('mean_abs_dAUROC', ascending=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(df['feature'], df['mean_abs_dAUROC'], color='#1565C0')
    ax.invert_yaxis()
    ax.set_xlabel('Mean |ΔAUROC|')
    ax.set_title('Permutation Importance (22 features)')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'fig2_perm_importance.png'), dpi=150)
    plt.close()

    print_table(df, title="Fig 2 — Permutation Importance")
    print(f"\nSummary: mean delta = {df['mean_abs_dAUROC'].mean():.4f}  "
          f"max = {df['mean_abs_dAUROC'].max():.4f}  "
          f"min = {df['mean_abs_dAUROC'].min():.4f}")


# ---------------------------------------------------------------------------
# Fig 3 — Per-constructor holdout AUROC
# ---------------------------------------------------------------------------
def fig3_constructor_auroc():
    df = load_or_report(
        'fig3_constructor_auroc.csv',
        "a holdout evaluation grouped by constructor team, saving "
        "[constructor, auroc, n_sequences] for 15 constructors "
        "(no such output exists in this project)",
    )
    if df is None:
        return

    df = df.sort_values('auroc', ascending=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(df['constructor'], df['auroc'], color='#2E7D32')
    ax.axvline(0.5, ls='--', color='gray', lw=1, label='random')
    ax.invert_yaxis()
    ax.set_xlabel('AUROC')
    ax.set_title('Per-Constructor Holdout AUROC')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'fig3_constructor_auroc.png'), dpi=150)
    plt.close()

    print_table(df, title="Fig 3 — Per-Constructor Holdout AUROC")
    print(f"\nSummary across {len(df)} constructors: "
          f"mean={df['auroc'].mean():.4f}  sigma={df['auroc'].std():.4f}  "
          f"min={df['auroc'].min():.4f}  max={df['auroc'].max():.4f}")


# ---------------------------------------------------------------------------
# Fig 4 — Prospective per-race AUROC
# ---------------------------------------------------------------------------
def fig4_prospective():
    df = load_or_report(
        'fig4_prospective.csv',
        "a prospective evaluation logging per-race (year, round) "
        "identifiers with both raw_auroc and b4_auroc for 36 races "
        "(only whole-season aggregates are currently saved)",
    )
    if df is None:
        return

    df = df.sort_values(['year', 'race'])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(range(len(df)), df['raw_auroc'], marker='o', label='raw_auroc', color='#1565C0')
    ax.plot(range(len(df)), df['b4_auroc'], marker='s', label='b4_auroc', color='#E8252A')
    ax.axhline(0.5, ls='--', color='gray', lw=1)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df['race'], rotation=90, fontsize=6)
    ax.set_ylabel('AUROC')
    ax.set_title('Prospective Per-Race AUROC: raw vs b4')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'fig4_prospective.png'), dpi=150)
    plt.close()

    print_table(df, title="Fig 4 — Prospective Per-Race AUROC")
    delta = df['raw_auroc'] - df['b4_auroc']
    print(f"\nSummary across {len(df)} races: mean delta (raw-b4) = "
          f"{delta.mean():.4f}  sigma={delta.std():.4f}")


# ---------------------------------------------------------------------------
# Fig 5 — Per-episode lead times
# ---------------------------------------------------------------------------
def fig5_lead_times():
    df = load_or_report(
        'fig5_lead_times.csv',
        "per-stint lead_laps persisted to CSV by the lead-time "
        "evaluation script (currently it only writes an aggregated "
        ".txt summary over 1,100 stints, not a 2,340-row per-episode file)",
    )
    if df is None:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df['lead_laps'], bins=30, color='#E8252A', edgecolor='white')
    ax.set_xlabel('Lead time (laps)')
    ax.set_ylabel('Count')
    ax.set_title(f'Per-Episode Lead Times (n={len(df)})')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'fig5_lead_times.png'), dpi=150)
    plt.close()

    q1, med, q3 = df['lead_laps'].quantile([0.25, 0.5, 0.75])
    pct_actionable = (df['lead_laps'] >= 3).mean() * 100

    print_table(df.head(10), title="Fig 5 — Lead Times (first 10 rows)")
    print(f"\nSummary across {len(df)} episodes: median={med:.1f}  "
          f"Q1={q1:.1f}  Q3={q3:.1f}  % actionable (>=3 laps)={pct_actionable:.1f}%")


# ---------------------------------------------------------------------------
# Fig 6 — Hülkenberg Spain 2023 stint 4
# ---------------------------------------------------------------------------
def fig6_hul_spain2023():
    df = load_or_report(
        'fig6_hul_spain2023.csv',
        "a per-driver case-study extraction for driver='HUL', race='2023 "
        "Spanish GP', stint=4 (no such run exists anywhere in this project)",
    )
    if df is None:
        return

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(df['race_lap'], df['p_cliff'], color='#E8252A', lw=2, label='P(cliff)')
    ax1.set_xlabel('Race lap')
    ax1.set_ylabel('P(cliff)', color='#E8252A')
    ax2 = ax1.twinx()
    ax2.plot(df['race_lap'], df['mc_sigma'], color='#1565C0', lw=1.5, ls='--', label='MC sigma')
    ax2.set_ylabel('MC dropout sigma', color='#1565C0')
    ax1.set_title("Hülkenberg — 2023 Spanish GP, Stint 4")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'fig6_hul_spain2023.png'), dpi=150)
    plt.close()

    print_table(df, title="Fig 6 — Hülkenberg Spain 2023 Stint 4")
    print(f"\nSummary across {len(df)} laps: mean P(cliff)={df['p_cliff'].mean():.3f}  "
          f"mean MC sigma={df['mc_sigma'].mean():.3f}  "
          f"peak P(cliff) at lap {df.loc[df['p_cliff'].idxmax(), 'race_lap']}")


# ---------------------------------------------------------------------------
# Fig 7 — Calibration reliability
# ---------------------------------------------------------------------------
def fig7_reliability():
    df = load_or_report(
        'fig7_reliability.csv',
        "logs/stride_uq/stride_uq_predictions_isotonic.csv "
        "(run stride_isotonic_calibration.py if missing)",
    )
    if df is None:
        return

    valid = df.dropna(subset=['frac_pos_uncal', 'frac_pos_iso'])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], ls='--', color='gray', lw=1, label='perfect calibration')
    ax.plot(valid['bin_mid'], valid['frac_pos_uncal'], marker='o', color='#E8252A', label='uncalibrated')
    ax.plot(valid['bin_mid'], valid['frac_pos_iso'], marker='s', color='#2E7D32', label='isotonic-calibrated')
    ax.set_xlabel('Mean predicted probability (bin)')
    ax.set_ylabel('Fraction positive')
    ax.set_title('Reliability Diagram')
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'fig7_reliability.png'), dpi=150)
    plt.close()

    print_table(df, title="Fig 7 — Calibration Reliability Bins")
    delta_uncal = (valid['bin_mid'] - valid['frac_pos_uncal']).abs().mean()
    delta_iso = (valid['bin_mid'] - valid['frac_pos_iso']).abs().mean()
    print(f"\nSummary across {len(valid)} populated bins "
          f"(n={int(valid['n'].sum())} samples): "
          f"mean delta uncalibrated={delta_uncal:.4f}  "
          f"mean delta isotonic={delta_iso:.4f}")


if __name__ == '__main__':
    print("=" * 72)
    print("Plotting paper figures from paper_data/*.csv only")
    print("=" * 72)
    fig2_perm_importance()
    fig3_constructor_auroc()
    fig4_prospective()
    fig5_lead_times()
    fig6_hul_spain2023()
    fig7_reliability()
    print("\n" + "=" * 72)
    written = sorted(os.listdir(FIG_DIR)) if os.path.isdir(FIG_DIR) else []
    print(f"Done. Figures written to {FIG_DIR}/: {written if written else '(none)'}")
    print("=" * 72)
