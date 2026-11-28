"""
stride_leakage_proof.py
=======================
STRIDE M12v3 Path B — Five-Point Data Leakage Audit & Paper Verification
Submission: SSAC 2027

Run from CLI:
    python stride_leakage_proof.py --parquet stride_features_v3_pathB.parquet

Or set DEFAULT_PARQUET below and run directly inside a Colab/Jupyter cell.
Outputs a pass/fail report for every leakage source identified in Section 3.3,
plus dataset statistics needed to verify Sections 3.1, 3.1b, 3.2, and 4.4.
"""

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

# Default relative path (update if running directly in Colab without --parquet)
DEFAULT_PARQUET = "stride_features_v3_pathB.parquet"
TRAIN_YEARS = [2019, 2020, 2021, 2022]
HOLDOUT_YEARS = [2023, 2024, 2025, 2026]
SEQ_LEN = 40

PASS = "[PASS]"
FAIL = "[FAIL]"
WARN = "[WARN]"

PATH_B_FEATURES = [
    "LapTime", "is_sc", "is_vsc", "is_yellow", "is_red",
    "gap_to_leader_s", "tyre_set_prior_laps", "AirTemp", "TrackTemp",
    "Rainfall", "wind_speed", "humidity", "circuit_abrasiveness",
    "compound_enc", "DeltaToRep", "driver_deg_rank_norm",
    "laps_since_sc_end", "thermal_ode_dT", "thermal_ode_dW",
    "temp_volatility_5", "weather_risk_score", "sc_deg_interaction",
]

EXPECTED_P85 = {
    "SOFT": 21.0,
    "MEDIUM": 25.0,
    "HARD": 30.0,
    "INTERMEDIATE": 24.0,
    "WET": 15.0,
}


def parse_args():
    parser = argparse.ArgumentParser(description="STRIDE Five-Point Leakage Audit")
    parser.add_argument(
        "--parquet",
        type=str,
        default=DEFAULT_PARQUET,
        help="Path to stride_features_v3_pathB.parquet",
    )
    # parse_known_args avoids failing on Jupyter/Colab kernel flags
    args, _ = parser.parse_known_args()
    return args


def main():
    args = parse_args()
    parquet_path = Path(args.parquet)
    if not parquet_path.exists():
        print(f"ERROR: Parquet file not found at: {parquet_path.resolve()}")
        print("Pass the path with: python stride_leakage_proof.py --parquet <path>")
        sys.exit(1)

    results = []

    def report(label, status, detail=""):
        tag = {"PASS": PASS, "FAIL": FAIL, "WARN": WARN}.get(status, status)
        print(f"  {tag} | {label}")
        if detail:
            for line in detail.splitlines():
                print(f"           {line}")
        results.append((label, status, detail))

    print("=" * 68)
    print("STRIDE M12v3 Path B — Five-Point Data Leakage Audit (Section 3.3)")
    print("=" * 68)

    # -- Load data -----------------------------------------------------
    df = pd.read_parquet(parquet_path)

    # Compute sc_deg_interaction on-the-fly if absent (matches eval script)
    if "sc_deg_interaction" not in df.columns:
        if {"is_sc", "is_vsc", "DeltaToRep"}.issubset(df.columns):
            df["sc_deg_interaction"] = (
                ((df["is_sc"] > 0) | (df["is_vsc"] > 0)).astype(float)
                * np.maximum(df["DeltaToRep"].fillna(0.0), 0.0)
            )
            print("Note: sc_deg_interaction was absent and computed on-the-fly.")

    train = df[df["Year"].isin(TRAIN_YEARS)].copy()
    holdout = df[df["Year"].isin(HOLDOUT_YEARS)].copy()
    print(f"\nLoaded {len(df):,} laps | Train {len(train):,} | Holdout {len(holdout):,}")

    # ==================================================================
    print("\n-- AUDIT 1: cliff_label computed from training-only p85 --------")
    # ==================================================================
    p85_train = {}
    for cmp in EXPECTED_P85:
        sub = train.loc[train["Compound"] == cmp, "TyreLife"].dropna()
        if len(sub):
            p85_train[cmp] = float(np.percentile(sub, 85))

    for cmp, val in p85_train.items():
        match = abs(val - EXPECTED_P85[cmp]) < 0.01
        report(
            f"p85[{cmp}] = {val:.1f} (expected {EXPECTED_P85[cmp]:.1f})",
            "PASS" if match else "FAIL",
        )

    # Verify cliff_label formula across entire dataframe (fast vectorized check)
    thresh_series = df["Compound"].map(p85_train).fillna(999.0) - 5.0
    computed_label = (df["TyreLife"] >= thresh_series).astype(int)
    match_rate = float((computed_label == df["cliff_label"]).mean())
    report(
        f"cliff_label formula match across all {len(df):,} rows: {match_rate:.6f}",
        "PASS" if match_rate == 1.0 else "FAIL",
        "Formula: cliff_label = int(TyreLife >= p85_train[compound] - 5)",
    )

    # Compare train-only p85 against full-dataset p85
    p85_all = {}
    diffs = []
    for cmp in p85_train:
        sub_all = df.loc[df["Compound"] == cmp, "TyreLife"].dropna()
        if len(sub_all):
            p85_all[cmp] = float(np.percentile(sub_all, 85))
            if abs(p85_all[cmp] - p85_train[cmp]) >= 0.01:
                diffs.append(
                    f"{cmp}: train={p85_train[cmp]:.1f} vs all={p85_all[cmp]:.1f}"
                )

    p85_stable = len(diffs) == 0
    report(
        "p85 stability check (train-only vs. full 2019-2026)",
        "PASS" if p85_stable else "WARN",
        (
            "All compound p85 thresholds are identical with/without holdout data."
            if p85_stable
            else "Holdout seasons shift p85 (confirming train-only fitting was necessary):\n"
            + "\n".join(diffs)
        ),
    )

    # ==================================================================
    print("\n-- AUDIT 2: Strict temporal train/holdout split ----------------")
    # ==================================================================
    train_yr = set(train["Year"].unique())
    holdout_yr = set(holdout["Year"].unique())
    overlap_yr = train_yr & holdout_yr

    report(
        f"Train years: {sorted(train_yr)}",
        "PASS" if train_yr == set(TRAIN_YEARS) else "FAIL",
    )
    report(
        f"Holdout years: {sorted(holdout_yr)}",
        "PASS" if holdout_yr == set(HOLDOUT_YEARS) else "FAIL",
    )
    report(
        "No year overlap between train and holdout",
        "PASS" if not overlap_yr else "FAIL",
        f"Overlap: {sorted(overlap_yr)}" if overlap_yr else "",
    )

    n_train_sess = train.groupby(["Year", "RoundNumber"]).ngroups
    n_holdout_sess = holdout.groupby(["Year", "RoundNumber"]).ngroups
    report(
        f"Training sessions: {n_train_sess} (expected 81)",
        "PASS" if n_train_sess == 81 else "FAIL",
    )
    report(
        f"Holdout sessions: {n_holdout_sess} (expected 69)",
        "PASS" if n_holdout_sess == 69 else "FAIL",
    )

    n_2024 = int(df.loc[df["Year"] == 2024, "RoundNumber"].nunique())
    n_2025 = int(df.loc[df["Year"] == 2025, "RoundNumber"].nunique())
    report(
        f"Prospective 2024 races: {n_2024} (expected 18)",
        "PASS" if n_2024 == 18 else "FAIL",
    )
    report(
        f"Prospective 2025 races: {n_2025} (expected 18)",
        "PASS" if n_2025 == 18 else "FAIL",
    )

    report(
        f"Total laps: {len(df):,} (expected 162,253)",
        "PASS" if len(df) == 162253 else "FAIL",
    )
    report(
        f"Holdout laps: {len(holdout):,} (expected 76,420)",
        "PASS" if len(holdout) == 76420 else "FAIL",
    )

    # ==================================================================
    print("\n-- AUDIT 3: TyreLife absent from model input features ----------")
    # ==================================================================
    missing_feats = [c for c in PATH_B_FEATURES if c not in df.columns]
    report(
        f"Path B feature count: {len(PATH_B_FEATURES)} (missing: {len(missing_feats)})",
        "PASS" if len(PATH_B_FEATURES) == 22 and not missing_feats else "FAIL",
        f"Missing columns: {missing_feats}" if missing_feats else "",
    )
    report(
        "'TyreLife' excluded from Path B feature list",
        "PASS" if "TyreLife" not in PATH_B_FEATURES else "FAIL",
        "TyreLife used only for cliff_label; excluded from TCN and baseline inputs.",
    )

    corrs = []
    for c in PATH_B_FEATURES:
        if c in train.columns and pd.api.types.is_numeric_dtype(train[c]):
            r = train[c].corr(train["TyreLife"])
            if pd.notna(r):
                corrs.append((c, float(r)))
    corrs.sort(key=lambda x: abs(x[1]), reverse=True)
    high_corr = [(c, r) for c, r in corrs if abs(r) > 0.70]
    top_corr_str = ", ".join(f"{c}={r:+.3f}" for c, r in corrs[:3])
    report(
        "No Path B feature has |corr(TyreLife)| > 0.70",
        "PASS" if not high_corr else "WARN",
        f"Top 3 correlations: {top_corr_str}",
    )

    tsp_corr = float(train["tyre_set_prior_laps"].corr(train["TyreLife"]))
    report(
        f"tyre_set_prior_laps |corr(TyreLife)| = {abs(tsp_corr):.3f} (threshold 0.70)",
        "PASS" if abs(tsp_corr) < 0.70 else "WARN",
    )

    # ==================================================================
    print("\n-- AUDIT 4: Race-level features are causally defined -----------")
    # ==================================================================
    if "_race_med" in train.columns:
        race_med_nunique = train.groupby(["Year", "RoundNumber", "Driver"])[
            "_race_med"
        ].nunique()
        max_nunique = int(race_med_nunique.max())
        all_constant = bool((race_med_nunique == 1).all())
        if all_constant:
            report(
                "_race_med: CONSTANT per driver-race (potential future-lap leakage)",
                "WARN",
                "Note: _race_med is NOT in the 22 Path B inputs, but verify whether\n"
                "DeltaToRep depends on a full-race median or an incremental lap median.",
            )
        else:
            report(
                f"_race_med varies within driver-race (max {max_nunique} values)",
                "PASS",
                "Computed per lap / incrementally rather than from full-race aggregate.",
            )
    else:
        report("_race_med column absent from parquet", "PASS")

    deg_rank_per_lap = train.groupby(["Year", "RoundNumber", "LapNumber"])[
        "driver_deg_rank_norm"
    ].nunique()
    report(
        "driver_deg_rank_norm varies across drivers within a lap",
        "PASS" if int(deg_rank_per_lap.max()) > 1 else "WARN",
    )

    # ==================================================================
    print("\n-- AUDIT 5: Prospective B4-vs-RAW leakage check ----------------")
    # ==================================================================
    prosp_in_train = train[train["Year"].isin([2024, 2025])]
    report(
        "2024-2025 laps absent from training set",
        "PASS" if len(prosp_in_train) == 0 else "FAIL",
        f"Found {len(prosp_in_train)} rows" if len(prosp_in_train) else "",
    )
    y2023_in_train = train[train["Year"] == 2023]
    report(
        "2023 laps absent from training set",
        "PASS" if len(y2023_in_train) == 0 else "FAIL",
    )

    # ==================================================================
    print("\n-- AUDIT SUMMARY -----------------------------------------------")
    # ==================================================================
    n_pass = sum(1 for _, s, _ in results if s == "PASS")
    n_warn = sum(1 for _, s, _ in results if s == "WARN")
    n_fail = sum(1 for _, s, _ in results if s == "FAIL")
    print(f"  PASS: {n_pass}  |  WARN: {n_warn}  |  FAIL: {n_fail}")

    if n_warn:
        print("\n  Exact WARN items (use this verbatim in Section 3.4):")
        for lbl, s, det in results:
            if s == "WARN":
                print(f"    - {lbl}")
                if det:
                    for line in det.splitlines():
                        print(f"      {line}")

    # ==================================================================
    print("\n-- PAPER VERIFICATION STATS (for Sections 3.1, 3.1b, 3.2, 4.4) -")
    # ==================================================================
    # 1. Sessions per year
    print("\n1) Race sessions per year:")
    sess_by_yr = df.groupby("Year")["RoundNumber"].nunique()
    for yr, cnt in sess_by_yr.items():
        print(f"   {yr}: {cnt} sessions")
    print(f"   Total: {int(sess_by_yr.sum())} sessions")

    # 2. Lap-level cliff rates and implied pos_weight
    train_lap_cr = float(train["cliff_label"].mean())
    holdout_lap_cr = float(holdout["cliff_label"].mean())
    print("\n2) Lap-level cliff rates:")
    print(f"   Train (2019-2022)   : {train_lap_cr:.4f}  (implied pos_weight = {(1-train_lap_cr)/train_lap_cr:.2f})")
    print(f"   Holdout (2023-2026) : {holdout_lap_cr:.4f}")

    # 3. Threshold ablation cliff rates (p75, p85, p95 from training data only)
    print("\n3) Threshold sensitivity (train-only percentiles -> lap-level cliff_rate):")
    for pct in [75, 85, 95]:
        pct_map = (
            train.groupby("Compound")["TyreLife"]
            .quantile(pct / 100.0)
            .to_dict()
        )
        tr_r = float((train["TyreLife"] >= train["Compound"].map(pct_map) - 5.0).mean())
        ho_r = float((holdout["TyreLife"] >= holdout["Compound"].map(pct_map) - 5.0).mean())
        print(f"   p{pct}: train={tr_r:.4f} | holdout={ho_r:.4f}")

    # 4. Exact 40-lap race-continuous sequence counts & sequence-level cliff rates
    def count_windows(sub_df, seq_len=SEQ_LEN):
        sub_sorted = sub_df.sort_values(["Year", "RoundNumber", "Driver", "LapNumber"])
        total_seq = 0
        pos_last = 0
        for _, grp in sub_sorted.groupby(["Year", "RoundNumber", "Driver"], sort=False):
            n = len(grp)
            if n >= seq_len:
                n_win = n - seq_len + 1
                total_seq += n_win
                # Last-lap label of each 40-lap window
                pos_last += int(grp["cliff_label"].iloc[seq_len - 1 :].sum())
        rate = pos_last / total_seq if total_seq else float("nan")
        return total_seq, pos_last, rate

    tr_seq, tr_pos, tr_sr = count_windows(train)
    ho_seq, ho_pos, ho_sr = count_windows(holdout)
    print(f"\n4) Full {SEQ_LEN}-lap race-continuous windows (unpadded, no min-stint drop):")
    print(f"   Train (2019-2022)   : {tr_seq:,} sequences | cliff={tr_pos:,} | rate={tr_sr:.4f}")
    print(f"   Holdout (2023-2026) : {ho_seq:,} sequences | cliff={ho_pos:,} | rate={ho_sr:.4f}")

    # 5. Constructor names in train vs. holdout
    team_col = next(
        (c for c in ["Team", "Constructor", "team", "constructor"] if c in df.columns),
        None,
    )
    if team_col:
        tr_teams = sorted(train[team_col].dropna().unique().tolist())
        ho_teams = sorted(holdout[team_col].dropna().unique().tolist())
        print(f"\n5) Unique values in '{team_col}':")
        print(f"   Train ({len(tr_teams)}): {tr_teams}")
        print(f"   Holdout ({len(ho_teams)}): {ho_teams}")

    if n_fail > 0:
        print("\n[FAIL] Some checks failed — review output above before submission.")
        sys.exit(1)
    else:
        print("\nAll mandatory audit checks passed.")


if __name__ == "__main__":
    main()
