"""
export_figure_data.py
======================
Extracts paper figure/table data strictly from SAVED model outputs.

No hardcoded, simulated, or placeholder numbers are written anywhere in
this file. Every number in paper_data/*.csv is read from a file a
training/evaluation script in this project previously wrote to disk.

If a requested output's source does not exist (or exists in a different
shape than needed), that CSV is SKIPPED — nothing is written for it —
and a message is printed naming exactly what is missing and, where
known, which script/run would produce it.

Search order: this repo's own logs/ and models/ directories first (the
convention every other script here follows), then — only if present
locally — the original development workspace that produced these
artifacts before the clean repo was published.

Run:
    python export_figure_data.py
"""

import os
import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(PROJECT_DIR, 'paper_data')
os.makedirs(OUT_DIR, exist_ok=True)

DEV_SOURCE_DIR = os.path.expanduser('~/Desktop/IIT_PROJECT/pythonProject')
SEARCH_ROOTS = [PROJECT_DIR] + ([DEV_SOURCE_DIR] if os.path.isdir(DEV_SOURCE_DIR) else [])


def find_file(*relative_candidates):
    """Return the first existing path across all search roots, else None."""
    for root in SEARCH_ROOTS:
        for rel in relative_candidates:
            p = os.path.join(root, rel)
            if os.path.exists(p):
                return p
    return None


def report_missing(name, out_file, looked_for, found_instead=None, needed_action=None):
    print(f"\n[MISSING] {name}")
    print(f"  -> {out_file} NOT WRITTEN")
    print(f"  Looked for: {looked_for}")
    if found_instead:
        print(f"  Found instead: {found_instead}")
    if needed_action:
        print(f"  To generate it: {needed_action}")


# ---------------------------------------------------------------------------
# Fig 2 — Permutation importance (22 features, mean |ΔAUROC|)
# ---------------------------------------------------------------------------
def export_fig2():
    out_file = 'fig2_perm_importance.csv'
    shap_path = find_file('logs/stride_shap/shap_results.txt')
    report_missing(
        "Permutation importance (22 features)", out_file,
        looked_for="a saved output with columns [feature, mean_abs_dAUROC] "
                   "across 22 features, from shuffling each input feature "
                   "and measuring the holdout AUROC drop",
        found_instead=(f"{shap_path} — SHAP mean |SHAP| values for only "
                        "10 features. Different method (SHAP, not "
                        "permutation) and different feature count (10, not 22)."
                        if shap_path else None),
        needed_action="no permutation-importance script exists in this repo; "
                       "write one that permutes each of the 22 input "
                       "features individually against the held-out set and "
                       "saves [feature, mean_abs_dAUROC] to logs/",
    )


# ---------------------------------------------------------------------------
# Fig 3 — Per-constructor holdout AUROC (15 constructors)
# ---------------------------------------------------------------------------
def export_fig3():
    out_file = 'fig3_constructor_auroc.csv'
    team_delay = find_file('logs/team_delay_stats.csv')
    loco = find_file('output/circuit_loo_results.txt')
    found = []
    if team_delay:
        df = pd.read_csv(team_delay)
        found.append(f"{team_delay} — per-constructor pit DELAY in laps "
                     f"({len(df)} constructor tiers), not AUROC")
    if loco:
        found.append(f"{loco} — per-CIRCUIT AUROC (17 circuits), not "
                      "per-constructor")
    report_missing(
        "Per-constructor holdout AUROC (15 constructors)", out_file,
        looked_for="a saved output with columns [constructor, auroc, "
                   "n_sequences] across 15 constructors",
        found_instead="; ".join(found) if found else None,
        needed_action="no holdout evaluation grouped by constructor exists; "
                       "run one (e.g. extend team_delay_analysis.py to "
                       "score AUROC per constructor instead of pit delay) "
                       "and save [constructor, auroc, n_sequences]",
    )


# ---------------------------------------------------------------------------
# Fig 4 — Prospective per-race AUROC (36 races: raw vs b4)
# ---------------------------------------------------------------------------
def export_fig4():
    out_file = 'fig4_prospective.csv'
    season_2324 = find_file('logs/stride_2024_2025/stride_2024_2025_results.txt')
    season_2026 = find_file('logs/stride_2026/stride_2026_summary.txt')
    b4 = find_file('logs/b4plus_results.txt')
    preds_2023 = find_file('logs/stride_2023/stride_2023_predictions.csv')

    found = []
    if season_2324:
        found.append(f"{season_2324} — whole-SEASON AUROC for "
                      "2023/2024/2025, not per-race")
    if season_2026:
        found.append(f"{season_2026} — whole-SEASON AUROC for 2026, not per-race")
    if b4:
        found.append(f"{b4} — an unrelated overfitting sanity-check "
                      "(B4_baseline / B4plus_m9 / Paper_B4 scalars); not a "
                      "per-race baseline AUROC paired with a 'raw' model")
    if preds_2023:
        cols = pd.read_csv(preds_2023, nrows=0).columns.tolist()
        found.append(f"{preds_2023} — per-lap predictions but columns are "
                      f"{cols}: no year/round/race identifier, so per-race "
                      "AUROC cannot be reconstructed from it")

    report_missing(
        "Prospective per-race AUROC, 36 races (raw_auroc vs b4_auroc)", out_file,
        looked_for="a saved output with columns [race, year, raw_auroc, "
                   "b4_auroc] across 36 races",
        found_instead="; ".join(found) if found else None,
        needed_action="re-run prospective evaluation while logging "
                       "per-race (year, round) identifiers and both AUROC "
                       "variants; only season-level aggregates are "
                       "currently saved anywhere in this project",
    )


# ---------------------------------------------------------------------------
# Fig 5 — Per-episode lead times (2,340 rows)
# ---------------------------------------------------------------------------
def export_fig5():
    out_file = 'fig5_lead_times.csv'
    agg = find_file('logs/stride_leadtime/lead_time_results.txt')
    found = None
    if agg:
        found = (f"{agg} — aggregate statistics only (median/mean lead "
                 "laps + actionability curve at 1/2/3/5/8/10/15-lap "
                 "thresholds, computed over 1,100 stints / 441 valid "
                 "warnings). No per-episode rows were persisted, and the "
                 "saved run covers 1,100 stints, not the requested 2,340.")
    report_missing(
        "Per-episode lead times (2,340 rows)", out_file,
        looked_for="a saved output with columns [episode_id, lead_laps], "
                   "one row per flagged episode",
        found_instead=found,
        needed_action="modify the lead-time evaluation script to persist "
                       "its per-stint lead_laps array to CSV instead of "
                       "only writing the aggregated .txt summary, then "
                       "re-run it against the holdout set that yields "
                       "2,340 episodes",
    )


# ---------------------------------------------------------------------------
# Fig 6 — Hülkenberg Spain 2023, stint 4 (lap-by-lap p_cliff, mc_sigma)
# ---------------------------------------------------------------------------
def export_fig6():
    out_file = 'fig6_hul_spain2023.csv'
    report_missing(
        "Hülkenberg Spain 2023 stint 4 case study", out_file,
        looked_for="a saved case-study output with columns [tyre_life, "
                   "race_lap, p_cliff, mc_sigma] for Hülkenberg, 2023 "
                   "Spanish GP, stint 4 (22 rows)",
        found_instead="no file, script, or log anywhere in this project "
                       "or the original development workspace references "
                       "Hülkenberg or a Spain 2023 case study. Existing "
                       "case studies cover Sainz (Las Vegas 2023), Leclerc "
                       "(French GP 2022, Abu Dhabi 2022), Vettel, Hamilton, "
                       "Verstappen, Bottas, Alonso, Perez",
        needed_action="run a per-driver case-study extraction (same "
                       "pattern used for the existing case studies) for "
                       "driver='HUL', race='2023 Spanish GP', stint=4, "
                       "saving per-lap p_cliff and STRIDE-UQ's MC-dropout "
                       "sigma — no such run exists",
    )


# ---------------------------------------------------------------------------
# Fig 7 — Calibration reliability bins (10 bins)
# ---------------------------------------------------------------------------
def export_fig7():
    out_file = 'fig7_reliability.csv'
    src = find_file('logs/stride_uq/stride_uq_predictions_isotonic.csv')
    if src is None:
        report_missing(
            "Calibration reliability bins (10 bins)", out_file,
            looked_for="per-sample predictions carrying both the raw and "
                       "isotonic-calibrated probability plus ground truth "
                       "(logs/stride_uq/stride_uq_predictions_isotonic.csv)",
            needed_action="run stride_isotonic_calibration.py to produce "
                           "stride_uq_predictions_isotonic.csv",
        )
        return

    df = pd.read_csv(src)
    required_cols = {'mean_prob', 'prob_iso', 'actual_pit'}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        report_missing(
            "Calibration reliability bins (10 bins)", out_file,
            looked_for=f"columns {sorted(required_cols)} in {src}",
            found_instead=f"columns present: {df.columns.tolist()}; "
                           f"missing: {sorted(missing_cols)}",
        )
        return

    df['actual_pit'] = df['actual_pit'].astype(bool).astype(int)

    n_bins = 10
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(df['mean_prob'], edges[1:-1], right=True), 0, n_bins - 1)
    df['_bin'] = bin_idx

    rows = []
    for b in range(n_bins):
        sub = df[df['_bin'] == b]
        bin_mid = (edges[b] + edges[b + 1]) / 2
        n = len(sub)
        rows.append({
            'bin_mid': round(bin_mid, 3),
            'n': n,
            'frac_pos_uncal': sub['actual_pit'].mean() if n > 0 else np.nan,
            'frac_pos_iso': sub['prob_iso'].mean() if n > 0 else np.nan,
        })

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, out_file)
    out_df.to_csv(out_path, index=False)

    print(f"\n[OK] {out_file} <- {src} ({len(df)} samples -> {n_bins} bins)")
    print("  Bins are equal-width on the raw (uncalibrated) predicted "
          "probability mean_prob. frac_pos_uncal = empirical P(pit) within "
          "that bin (the uncalibrated reliability curve). frac_pos_iso = "
          "mean isotonic-calibrated probability (prob_iso) assigned to the "
          "same samples — i.e. what isotonic regression remaps that bin to.")
    print(out_df.to_string(index=False))


if __name__ == '__main__':
    print("=" * 72)
    print("Exporting paper figure/table data from saved model outputs only")
    print("=" * 72)
    export_fig2()
    export_fig3()
    export_fig4()
    export_fig5()
    export_fig6()
    export_fig7()
    print("\n" + "=" * 72)
    written = sorted(os.listdir(OUT_DIR)) if os.path.isdir(OUT_DIR) else []
    print(f"Done. Files written to {OUT_DIR}/: {written if written else '(none)'}")
    print("=" * 72)
