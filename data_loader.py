import fastf1
import numpy as np
import pandas as pd
import os
import time
from datetime import datetime

CACHE_DIR = os.environ.get('F1_CACHE_DIR', os.path.expanduser('~/f1_cache'))
fastf1.Cache.enable_cache(CACHE_DIR)

SEASONS = {
    2018: 21,
    2019: 21,
    2020: 17,
    2021: 22,
    2022: 22,
}

LOG_FILE = 'overnight_log.txt'

def log(msg):
    timestamp = datetime.now().strftime('%H:%M:%S')
    line = f"[{timestamp}] {msg}"
    print(line)
    with open(LOG_FILE, 'a') as f:
        f.write(line + '\n')

def load_race_laps(year, rnd):
    for attempt in range(5):
        try:
            session = fastf1.get_session(year, rnd, 'R')
            session.load(laps=True, telemetry=False, weather=True, messages=False)
            laps = session.laps[['Driver', 'Stint', 'Compound', 'TyreLife',
                                  'LapTime', 'PitOutTime', 'PitInTime']].copy()
            laps['Year']  = year
            laps['Round'] = rnd
            laps['Race']  = f"{year}_R{rnd:02d}"
            weather = session.weather_data
            if weather is not None and not weather.empty:
                laps['TrackTemp'] = weather['TrackTemp'].mean()
                laps['AirTemp']   = weather['AirTemp'].mean()
                laps['Rainfall']  = int(weather['Rainfall'].any())
            else:
                laps['TrackTemp'] = np.nan
                laps['AirTemp']   = np.nan
                laps['Rainfall']  = 0
            return laps
        except Exception as e:
            if '500 calls/h' in str(e):
                log(f"  [RATE LIMIT] Waiting 35 min before retry {attempt+1}/5...")
                time.sleep(35 * 60)
            else:
                log(f"  [WARN] {year} R{rnd}: {e}")
                return None
    return None

os.makedirs('data', exist_ok=True)
parquet_path = 'data/all_laps_2018_2022.parquet'

already_loaded = set()
if os.path.exists(parquet_path):
    existing = pd.read_parquet(parquet_path)
    already_loaded = set(zip(existing['Year'], existing['Round']))
    log(f"Found existing parquet: {len(existing)} laps, {len(already_loaded)} races done.")
    all_laps = [existing]
else:
    log("No existing parquet. Starting fresh.")
    all_laps = []

total  = sum(SEASONS.values())
loaded = len(already_loaded)
failed = []

log(f"Starting download. {loaded}/{total} races already done.")

for year, num_rounds in SEASONS.items():
    log(f"Season {year}...")
    for rnd in range(1, num_rounds + 1):
        if (year, rnd) in already_loaded:
            log(f"  [{loaded}/{total}] {year} R{rnd} — skipping")
            continue
        df = load_race_laps(year, rnd)
        if df is not None:
            all_laps.append(df)
            loaded += 1
            log(f"  [{loaded}/{total}] {year} R{rnd} ✓")
            pd.concat(all_laps, ignore_index=True).to_parquet(parquet_path, index=False)
            log(f"  Saved.")
        else:
            failed.append((year, rnd))
            log(f"  [{loaded}/{total}] {year} R{rnd} ✗")
        log(f"  Waiting 90s...")
        time.sleep(90)

final = pd.concat(all_laps, ignore_index=True)
final.to_parquet(parquet_path, index=False)
log(f"DONE. {loaded}/{total} races. {len(final)} laps.")
if failed:
    log(f"Failed: {failed}")