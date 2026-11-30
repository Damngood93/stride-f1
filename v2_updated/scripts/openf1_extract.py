# =====================================================================================================
# STRIDE — per-lap CAR TELEMETRY features for the 2023-2026 races from the free OpenF1 API (https://openf1.org, historical data, no login).
# Runs on YOUR LAPTOP (home internet). Saves ONE SMALL PARQUET PER RACE (resumable: re-run the script and it skips finished races).
# Real public data. Features are the same distributional summaries as the FastF1 extractor (speed, throttle, brake, RPM, gear, DRS, accelerations), computed per lap.
# Setup (once):   pip install requests pandas numpy pyarrow
# Run:            python openf1_extract.py                  (about 60-90 min for ~90 races; keep the laptop awake; you can stop with Ctrl+C and restart later)
# Smoke test:     python openf1_extract.py --quick          (one race, 3 drivers, ~2 min)  -> check the printed lap counts, then run the full thing
# Output:         ./openf1_out/openf1_<year>_<session_key>.parquet  and  ./openf1_out/openf1_lap_features.parquet (all races merged)
# Then upload the folder 'openf1_out' to Google Drive (LAB_FILES_F1).
# =====================================================================================================
import os, sys, time, json, glob, math
import numpy as np, pandas as pd, requests

BASE = "https://api.openf1.org/v1"
OUT = os.environ.get("OPENF1_OUT", "openf1_out"); os.makedirs(OUT, exist_ok=True)
QUICK = "--quick" in sys.argv
YEARS = [int(x) for x in os.environ.get("OPENF1_YEARS", "2023,2024,2025,2026").split(",")]
PAUSE = float(os.environ.get("OPENF1_PAUSE", "2.3"))   # seconds between requests (the free tier allows roughly 30 requests/minute)
S = requests.Session(); S.headers["User-Agent"] = "stride-research/1.0"
_last = [0.0]

def get_json(path, params="", tries=6, timeout=120):
    """GET with a polite pause, retries, and exponential backoff on 429/5xx/timeouts. Returns a list of records, or None on persistent failure."""
    url = f"{BASE}/{path}" + (f"?{params}" if params else "")
    for k in range(tries):
        wait = PAUSE - (time.time() - _last[0])
        if wait > 0: time.sleep(wait)
        try:
            r = S.get(url, timeout=timeout); _last[0] = time.time()
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:          # OpenF1 uses 404 for 'no results'
                return []
            print(f"   HTTP {r.status_code} for {path}?{params[:80]} (try {k+1}/{tries})", flush=True)
        except Exception as e:
            _last[0] = time.time(); print(f"   {type(e).__name__} for {path}?{params[:80]} (try {k+1}/{tries})", flush=True)
        time.sleep(min(60, 4 * 2 ** k))
    return None

def iso(t):  # naive UTC string accepted by the API filters
    return pd.Timestamp(t).tz_convert("UTC").tz_localize(None).strftime("%Y-%m-%dT%H:%M:%S.%f")

def lap_feats(g):
    """features of one lap from OpenF1 car-data samples (columns: date, speed, throttle, brake, rpm, n_gear, drs); same definitions as the FastF1 extractor"""
    n = len(g); o = {"tele_n": float(n)}
    if n < 30: return o
    spd = g.speed.astype(float).values; thr = g.throttle.astype(float).values; brk = g.brake.astype(float).values
    rpm = g.rpm.astype(float).values; gear = g.n_gear.astype(float).values; drs = g.drs.astype(float).values
    t = g.date.astype("int64").values / 1e9; dt = np.diff(t); ok = dt > 1e-3; acc = np.diff(spd)[ok] / 3.6 / dt[ok]
    o.update(tele_spd_mean=spd.mean(), tele_spd_max=spd.max(), tele_spd_p10=np.percentile(spd, 10), tele_spd_p25=np.percentile(spd, 25),
             tele_thr_mean=thr.mean(), tele_full_thr=(thr >= 98).mean(), tele_brake_share=(brk > 0).mean(), tele_coast=((thr < 5) & (brk == 0)).mean(),
             tele_rpm_mean=rpm.mean(), tele_rpm_p90=np.percentile(rpm, 90), tele_gear_changes=float((np.diff(gear) != 0).sum()), tele_drs_share=(drs >= 10).mean(),
             tele_low_spd_thr=float(thr[spd < 120].mean()) if (spd < 120).sum() > 5 else np.nan,
             tele_acc_p95=float(np.percentile(acc, 95)) if len(acc) > 20 else np.nan, tele_dec_p05=float(np.percentile(acc, 5)) if len(acc) > 20 else np.nan)
    # --- energy-limited acceleration at full throttle (2026 regulations): no deployment channel is public, so we measure its observable footprint
    ts_ = (thr >= 98) & (brk == 0) & (spd >= 200)
    if len(spd) >= 5:
        dts = t[2:] - t[:-2]; accs = np.where(dts > 1e-3, (spd[2:] - spd[:-2]) / 3.6 / np.maximum(dts, 1e-3), np.nan)   # centred 3-sample acceleration, m/s^2
        m = ts_[1:-1] & np.isfinite(accs)
        o.update(fa_n=float(m.sum()), fa_acc=float(accs[m].mean()) if m.sum() >= 10 else np.nan,
                 fa_flat=float((accs[m] < 0.5).mean()) if m.sum() >= 10 else np.nan, fa_neg=float((accs[m] < -0.5).mean()) if m.sum() >= 10 else np.nan)
    return o

def car_data(sk, dn, t0, t1):
    """full-race car data for one driver; falls back to 3 time chunks if the single request fails"""
    rec = get_json("car_data", f"session_key={sk}&driver_number={dn}&date>={iso(t0)}&date<{iso(t1)}", timeout=300)
    if rec is None:
        rec = []; edges = pd.date_range(t0, t1, periods=4)
        for a, b in zip(edges[:-1], edges[1:]):
            part = get_json("car_data", f"session_key={sk}&driver_number={dn}&date>={iso(a)}&date<{iso(b)}", timeout=300)
            if part is None: return None
            rec += part
    return pd.DataFrame(rec)

def race_sessions():
    rows = []
    for y in YEARS:
        r = get_json("sessions", f"year={y}&session_name=Race")
        if r is None: print(f"could not list sessions for {y}"); continue
        for s in r:
            if s.get("session_name") == "Race" and int(s.get("year", y)) == y and not s.get("is_cancelled", False):
                rows.append(dict(year=y, session_key=int(s["session_key"]), meeting_key=int(s["meeting_key"]), date_start=s["date_start"], date_end=s["date_end"], location=s.get("location"), circuit=s.get("circuit_short_name")))
    return pd.DataFrame(rows).sort_values("date_start").reset_index(drop=True)

def do_race(row, max_drivers=None):
    part = f"{OUT}/openf1_{row.year}_{row.session_key}.parquet"
    if os.path.exists(part): return "skip"
    sk = row.session_key; t0 = pd.Timestamp(row.date_start); t1 = pd.Timestamp(row.date_end)
    drv = get_json("drivers", f"session_key={sk}"); laps = get_json("laps", f"session_key={sk}")
    if not drv or not laps: print(f"   no drivers/laps for session {sk}"); return "fail"
    dmap = {int(d["driver_number"]): d.get("name_acronym") for d in drv}; L = pd.DataFrame(laps)
    L["date_start"] = pd.to_datetime(L.date_start, utc=True, errors="coerce", format="ISO8601"); L = L.dropna(subset=["date_start", "lap_number"])
    rows = []
    for k, (dn, acr) in enumerate(sorted(dmap.items())):
        if max_drivers and k >= max_drivers: break
        ld = L[L.driver_number == dn].sort_values("lap_number")
        if len(ld) == 0: continue
        cd = car_data(sk, dn, t0, t1)
        if cd is None or len(cd) == 0: print(f"   no car data for {acr}"); continue
        cd["date"] = pd.to_datetime(cd.date, utc=True, errors="coerce", format="ISO8601"); cd = cd.dropna(subset=["date"]).sort_values("date")
        ts = cd.date.values.astype("datetime64[ns]"); starts = ld.date_start.values.astype("datetime64[ns]")
        ends = np.append(starts[1:], starts[-1] + np.timedelta64(int(1.2 * 1e9 * float(ld.lap_duration.dropna().median() if ld.lap_duration.notna().any() else 90.0)), "ns"))
        for i, (a, b) in enumerate(zip(starts, ends)):
            lo, hi = np.searchsorted(ts, a), np.searchsorted(ts, b); g = cd.iloc[lo:hi]
            d = lap_feats(g); d.update(year=int(row.year), session_key=int(sk), race_date=str(pd.Timestamp(row.date_start).date()), location=row.location, driver=acr, driver_number=int(dn), lap_number=int(ld.lap_number.iloc[i]),
                                       lap_duration=float(ld.lap_duration.iloc[i]) if pd.notna(ld.lap_duration.iloc[i]) else np.nan, is_pit_out_lap=bool(ld.is_pit_out_lap.iloc[i]) if "is_pit_out_lap" in ld else False)
            rows.append(d)
    if not rows: return "fail"
    out = pd.DataFrame(rows); out.to_parquet(part, index=False)
    print(f"   saved {len(out)} laps ({out.tele_spd_mean.notna().mean()*100:.0f}% with features), {out.driver.nunique()} drivers", flush=True)
    return "ok"

if __name__ == "__main__":
    print("listing race sessions ..."); R = race_sessions(); print(len(R), "races:", R.groupby("year").size().to_dict())
    if QUICK: R = R.iloc[[0]]
    t00 = time.time(); fails = []
    for i, row in enumerate(R.itertuples()):
        t0 = time.time(); print(f"[{i+1}/{len(R)}] {row.year} {row.location} (session {row.session_key})", flush=True)
        try: res = do_race(row, max_drivers=3 if QUICK else None)
        except KeyboardInterrupt: print("stopped; re-run to resume"); break
        except Exception as e: print(f"   FAILED {type(e).__name__}: {str(e)[:150]}"); res = "fail"
        if res == "fail": fails.append((row.year, row.session_key))
        print(f"   {res} in {time.time()-t0:.0f}s (elapsed {(time.time()-t00)/60:.0f} min)", flush=True)
    parts = sorted(glob.glob(f"{OUT}/openf1_20*_*.parquet"))
    if parts:
        A = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True); A.to_parquet(f"{OUT}/openf1_lap_features.parquet", index=False)
        print("\nMERGED", A.shape, "| laps per year:", A.groupby("year").size().to_dict(), "| share of laps with features:", f"{A.tele_spd_mean.notna().mean()*100:.0f}%")
    if fails: print("FAILED races (re-run the script to retry them):", fails)
    json.dump(dict(fails=fails, n_parts=len(parts)), open(f"{OUT}/run_status.json", "w"))
