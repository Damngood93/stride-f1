"""
feature_05_rubber_evolution.py
================================
Option 5: Track rubber evolution.

As more laps are completed on a circuit, rubber builds up on the racing
line improving grip. This affects when the cliff happens — early in a
race grip is low (less rubber), later it improves.

The rubber buildup proxy:
    rubber_t = total laps completed by all drivers up to lap t / total_laps_race

This is computed per race, per lap for each driver. At lap 1, rubber=0.
At race end, rubber=1.

Why it matters:
- Early stints (low rubber): tyres degrade faster, cliff comes sooner
- Late stints (high rubber): more grip, tyres last longer
- Model currently has no sense of "where in the race are we" globally

FastF1 approach:
    For each driver lap t, count total laps completed by ALL drivers
    up to that point in real time. Normalise by 20_drivers × race_laps.

Output:
    data/rubber_evolution_features.parquet
      columns: [Year, Race, Driver, TyreLife, Stint, Compound,
                rubber_index, race_progress, total_laps_completed]

Run on LAPTOP (takes ~2-3 hours, all cached):
    cd ~/Desktop/IIT_PROJECT/pythonProject
    python feature_05_rubber_evolution.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import fastf1

warnings.filterwarnings("ignore")

BASE      = os.path.expanduser("~/Desktop/IIT_PROJECT/pythonProject")
OUT_PATH  = os.path.join(BASE, "data", "rubber_evolution_features.parquet")
LOG_PATH  = os.path.join(BASE, "data", "rubber_evolution_log.txt")
CACHE_DIR = os.path.expanduser("~/f1_cache")

fastf1.Cache.enable_cache(CACHE_DIR)

YEARS = [2018, 2019, 2020, 2021, 2022]


def compute_rubber_evolution(session_laps):
    """
    For each lap of each driver, compute:
    - total_laps_completed: total laps done by ALL drivers up to this point
    - rubber_index: total_laps_completed / (n_drivers * race_laps) normalised

    Returns DataFrame with columns:
    [Driver, LapNumber, total_laps_completed, rubber_index, race_progress]
    """
    laps = session_laps.copy()

    # Need LapNumber and LapStartTime for ordering
    required = ["Driver", "LapNumber", "LapStartTime", "LapTime"]
    for col in required:
        if col not in laps.columns:
            return None

    # Drop rows without lap number or start time
    laps = laps.dropna(subset=["LapNumber", "LapStartTime"])
    laps["LapNumber"] = laps["LapNumber"].astype(int)

    # Sort ALL laps by start time (when the lap began)
    laps_sorted = laps.sort_values("LapStartTime").reset_index(drop=True)

    # For each driver-lap, count how many total laps were started
    # before this lap's start time
    n_drivers  = laps["Driver"].nunique()
    race_laps  = laps["LapNumber"].max()
    total_race = n_drivers * race_laps

    rows = []
    for idx, row in laps_sorted.iterrows():
        driver   = row["Driver"]
        lap_num  = row["LapNumber"]
        lap_start = row["LapStartTime"]

        # Count laps started before this lap
        laps_before = (laps_sorted["LapStartTime"] < lap_start).sum()

        rubber_index  = laps_before / max(total_race, 1)
        race_progress = lap_num / max(race_laps, 1)

        rows.append({
            "Driver":               driver,
            "LapNumber":            lap_num,
            "total_laps_completed": laps_before,
            "rubber_index":         float(np.clip(rubber_index, 0, 1)),
            "race_progress":        float(np.clip(race_progress, 0, 1)),
        })

    return pd.DataFrame(rows)


def main():
    all_features = []
    log = open(LOG_PATH, "w")

    def logprint(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    for year in YEARS:
        logprint(f"\n=== Year {year} ===")

        try:
            schedule = fastf1.get_event_schedule(
                year, include_testing=False)
            races = schedule[schedule["EventFormat"] == "conventional"]
        except Exception as e:
            logprint(f"  SKIP year {year}: {e}")
            continue

        for _, event in races.iterrows():
            race_name = str(event["EventName"])
            round_num = int(event["RoundNumber"])

            try:
                session = fastf1.get_session(year, round_num, "R")
                session.load(laps=True, telemetry=False, weather=False)
                laps = session.laps
                if laps is None or len(laps) == 0:
                    logprint(f"  SKIP {race_name}: no laps")
                    continue
            except Exception as e:
                logprint(f"  SKIP {race_name}: {e}")
                continue

            # Compute rubber evolution
            rubber_df = compute_rubber_evolution(laps)
            if rubber_df is None or len(rubber_df) == 0:
                logprint(f"  SKIP {race_name}: rubber computation failed")
                continue

            # Add race metadata
            rubber_df["Year"] = year
            rubber_df["Race"] = race_name

            # Merge with original laps to get Compound, Stint, TyreLife
            laps_meta = laps[["Driver","LapNumber","Compound",
                               "Stint","TyreLife"]].copy()
            laps_meta["LapNumber"] = laps_meta["LapNumber"].astype(float)
            rubber_df["LapNumber"] = rubber_df["LapNumber"].astype(float)

            merged = rubber_df.merge(
                laps_meta, on=["Driver","LapNumber"], how="left")

            all_features.append(merged)
            logprint(f"  {race_name}: {len(merged)} laps | "
                     f"rubber range [{merged['rubber_index'].min():.3f}, "
                     f"{merged['rubber_index'].max():.3f}]")

    log.close()

    if not all_features:
        print("No features computed — check FastF1 cache")
        return

    features_df = pd.concat(all_features, ignore_index=True)
    print(f"\nTotal rows: {len(features_df):,}")

    print(f"\nRubber index distribution:")
    print(features_df["rubber_index"].describe().round(4))

    print(f"\nRace progress distribution:")
    print(features_df["race_progress"].describe().round(4))

    features_df.to_parquet(OUT_PATH, index=False)
    print(f"\nSaved: {OUT_PATH}")
    print(f"Features: rubber_index, race_progress, total_laps_completed")


if __name__ == "__main__":
    main()
