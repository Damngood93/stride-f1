"""
feature_02_03_era_tyreset.py
==============================
Option 2: Regulation era feature
Option 3: Tyre set age (qualifying usage inference)

Run on LAPTOP:
    cd ~/Desktop/IIT_PROJECT/pythonProject
    python feature_02_03_era_tyreset.py

Output:
    data/era_tyreset_features.parquet
      columns: [Year, Race, Driver, Compound, Stint,
                regulation_era, tyre_set_used_in_quali,
                tyre_fresh, stint_age_offset]

CHANGELOG:
    - Fixed race matching: parquet uses {YEAR}_R{ROUND} format
      (e.g. "2018_R01"), not race names. Now matches on RoundNumber
      from FastF1 schedule against the Round column in the parquet,
      reconstructing the key as f"{year}_R{round_num:02d}".
"""

import os
import warnings
import numpy as np
import pandas as pd
import fastf1

warnings.filterwarnings("ignore")

BASE      = os.path.expanduser("~/Desktop/IIT_PROJECT/pythonProject")
LAPS_IN   = os.path.join(BASE, "data", "all_laps_2018_2022.parquet")
OUT_PATH  = os.path.join(BASE, "data", "era_tyreset_features.parquet")
CACHE_DIR = os.path.expanduser("~/f1_cache")

fastf1.Cache.enable_cache(CACHE_DIR)

YEARS = [2018, 2019, 2020, 2021, 2022]

# ── OPTION 2: REGULATION ERA MAPPING ─────────────────────────
ERA_MAP = {
    2018: 0,   # pre-2019 (narrow front wing)
    2019: 1,   # 2019-2021 wide front wing
    2020: 1,
    2021: 1,
    2022: 2,   # ground effect
}

# ── OPTION 3: TYRE SET AGE INFERENCE ─────────────────────────
def infer_quali_usage(stint_group):
    """
    Infer whether the tyre was used in qualifying.
    Returns (quali_laps, used_in_quali).
    """
    min_tyre_life = stint_group["TyreLife"].min()
    stint_num     = stint_group["Stint"].iloc[0] \
                    if "Stint" in stint_group.columns else 1

    if stint_num == 1 and min_tyre_life > 1:
        quali_laps = int(min_tyre_life) - 1
        return quali_laps, True
    return 0, False


def get_sc_laps_for_race(session):
    """Get set of lap numbers under SC/VSC for this session."""
    sc_laps = set()
    try:
        rcm = session.race_control_messages
        if rcm is None or len(rcm) == 0:
            return sc_laps
        sc_msgs = rcm[rcm["Message"].str.contains(
            "SAFETY CAR|VIRTUAL SAFETY CAR",
            case=False, na=False)]
        end_msgs = rcm[rcm["Message"].str.contains(
            "SAFETY CAR IN|SAFETY CAR ENDING|VSC ENDING|CLEAR",
            case=False, na=False)]

        laps = session.laps
        if laps is None:
            return sc_laps

        lap_times = {}
        for _, lap in laps.iterrows():
            ln = lap.get("LapNumber")
            lt = lap.get("LapStartTime")
            if pd.notna(ln) and pd.notna(lt):
                lap_times[float(ln)] = lt

        sorted_laps = sorted(lap_times.items())

        for _, msg in sc_msgs.iterrows():
            msg_time = msg.get("Time") or msg.get("Timestamp")
            if pd.isna(msg_time):
                continue
            end_time = None
            for _, em in end_msgs.iterrows():
                et = em.get("Time") or em.get("Timestamp")
                if pd.notna(et) and et > msg_time:
                    end_time = et
                    break
            if end_time is None:
                end_time = sorted_laps[-1][1] + pd.Timedelta(minutes=10)
            for ln, lt in sorted_laps:
                if lt >= msg_time and lt <= end_time:
                    sc_laps.add(int(ln))
    except Exception:
        pass
    return sc_laps


def main():
    print("Loading base dataset...")
    df = pd.read_parquet(LAPS_IN)
    print(f"Loaded {len(df):,} laps")
    print(f"Columns: {list(df.columns)}")

    # Confirm the Race column format from the actual data
    sample_races = df["Race"].unique()[:5]
    print(f"Sample Race values in parquet: {list(sample_races)}")

    all_features = []

    for year in YEARS:
        era = ERA_MAP[year]
        print(f"\nYear {year} (era={era})...")

        year_df = df[df["Year"] == year]
        if len(year_df) == 0:
            print(f"  SKIP year {year}: no rows in parquet")
            continue

        try:
            schedule = fastf1.get_event_schedule(
                year, include_testing=False)
            races = schedule[schedule["EventFormat"] == "conventional"]
        except Exception as e:
            print(f"  SKIP year {year}: schedule load failed: {e}")
            continue

        for _, event in races.iterrows():
            race_name = str(event["EventName"])
            round_num = int(event["RoundNumber"])

            # Parquet Race key is "{year}_R{round:02d}"
            race_key = f"{year}_R{round_num:02d}"

            race_data = year_df[year_df["Race"] == race_key].copy()
            if len(race_data) == 0:
                # Also try the Round column directly in case Race key differs
                race_data = year_df[year_df["Round"] == round_num].copy()
                if len(race_data) == 0:
                    print(f"  SKIP {race_name} (key={race_key}): "
                          f"0 rows in parquet")
                    continue
                # Use whatever Race value is actually stored
                race_key = race_data["Race"].iloc[0]

            # Load FastF1 session for SC data
            try:
                session = fastf1.get_session(year, round_num, "R")
                session.load(laps=True, telemetry=False, weather=False)
                sc_laps = get_sc_laps_for_race(session)
            except Exception as e:
                print(f"  SKIP {race_name}: session load failed: {e}")
                continue

            race_had_sc = len(sc_laps) > 3

            # Process per driver per compound per stint
            for (driver, compound, stint), group in race_data.groupby(
                ["Driver", "Compound", "Stint"]
            ):
                if str(compound).upper() not in ["SOFT", "MEDIUM", "HARD"]:
                    continue

                quali_laps, used_in_quali = infer_quali_usage(group)

                for _, row in group.iterrows():
                    tyre_life = float(row.get("TyreLife", 1))

                    all_features.append({
                        "Year":               year,
                        "Race":               race_key,
                        "Round":              round_num,
                        "Driver":             driver,
                        "Compound":           compound,
                        "Stint":              stint,
                        "TyreLife":           tyre_life,
                        # Option 2: regulation era
                        "regulation_era":     era,
                        "regulation_era_norm": era / 2.0,
                        # Option 3: tyre set age
                        "tyre_used_in_quali":  int(used_in_quali),
                        "quali_laps_on_tyre":  quali_laps,
                        "quali_laps_norm":     np.clip(quali_laps / 5, 0, 1),
                        "effective_tyre_age":  tyre_life + quali_laps,
                        "effective_age_norm":  np.clip(
                            (tyre_life + quali_laps) / 55, 0, 1),
                        # Option 1: SC flag
                        "race_had_sc":        int(race_had_sc),
                        "n_sc_laps":          len(sc_laps),
                        "sc_intensity":       np.clip(len(sc_laps) / 20, 0, 1),
                    })

            print(f"  {race_name} ({race_key}): done  "
                  f"[{len(race_data)} laps, SC laps: {len(sc_laps)}]")

    features_df = pd.DataFrame(all_features)
    print(f"\nTotal feature rows: {len(features_df):,}")

    if len(features_df) == 0:
        print("\nERROR: Still 0 rows. Print df['Race'].unique() and "
              "df['Round'].unique() to debug further.")
        return

    # Summary stats
    print(f"\nRegulation era distribution:")
    print(features_df["regulation_era"].value_counts().sort_index())

    print(f"\nQualifying tyre usage:")
    print(f"  Used in quali: {features_df['tyre_used_in_quali'].sum():,} "
          f"({features_df['tyre_used_in_quali'].mean() * 100:.1f}%)")
    quali_mask = features_df["tyre_used_in_quali"] == 1
    if quali_mask.any():
        print(f"  Mean quali laps on tyre: "
              f"{features_df.loc[quali_mask, 'quali_laps_on_tyre'].mean():.1f}")

    print(f"\nSC activity:")
    n_sc = features_df.groupby(["Year", "Race"])["race_had_sc"].first().sum()
    print(f"  Races with SC: {n_sc}")

    features_df.to_parquet(OUT_PATH, index=False)
    print(f"\nSaved: {OUT_PATH}")
    print(f"New features: regulation_era_norm, effective_age_norm, "
          f"tyre_used_in_quali, sc_intensity")


if __name__ == "__main__":
    main()