# =====================================================================================================
# STRIDE — per-lap CAR TELEMETRY features from the public FastF1 cache (speed, throttle, brake, RPM, gear, DRS).  Real public data; no simulation.
# Output: telemetry_lap_features.parquet  keyed by (Year, RoundNumber, Driver, LapNumber).  Resumable: one small parquet per race is saved and skipped on re-run.
# Colab: needs the FastF1 cache folder (your f1_cache.zip). Put the zip in Drive, then this script unzips it to /content/f1_cache.  Colab has internet, so any missing cache entry is fetched.
# NOTE: new FastF1 versions cannot download car telemetry without an F1 account, so this reads the telemetry already stored in YOUR cache. Use the same FastF1 version that built the cache: set F1_VERSION (run `pip show fastf1` on the laptop).
# Run:  !python /content/stride_telemetry_extract.py        (QUICK=1 -> first 3 races only, for a smoke test).   No GPU.   ~1-2 h for 150 races.
# =====================================================================================================
import os, sys, glob, time, zipfile, shutil, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
QUICK=bool(int(os.environ.get("QUICK","0"))); OUTDIR=os.environ.get("TELE_OUT","/content/telemetry_parts"); os.makedirs(OUTDIR,exist_ok=True)
CACHE=os.environ.get("F1_CACHE","/content/f1_cache"); PQ="/content/stride_features_v3_pathB.parquet" if os.path.exists("/content/stride_features_v3_pathB.parquet") else os.environ.get("PQ","stride_features_v3_pathB.parquet")
def lap_feats(tel):
    """car-side features of one lap from a FastF1 car-data frame; returns dict (NaN where not computable)"""
    n=len(tel); o={'tele_n':float(n)}
    if n<30: return o
    spd=tel['Speed'].astype(float).values; thr=tel['Throttle'].astype(float).values; brk=tel['Brake'].astype(float).values; rpm=tel['RPM'].astype(float).values; gear=tel['nGear'].astype(float).values
    drs=tel['DRS'].astype(float).values if 'DRS' in tel else np.zeros(n)
    tcol='SessionTime' if 'SessionTime' in tel else 'Time'; t=pd.to_timedelta(tel[tcol]).dt.total_seconds().values
    dt=np.diff(t); ok=dt>1e-3; acc=np.diff(spd)[ok]/3.6/dt[ok]
    o.update(tele_spd_mean=spd.mean(),tele_spd_max=spd.max(),tele_spd_p10=np.percentile(spd,10),tele_spd_p25=np.percentile(spd,25),tele_thr_mean=thr.mean(),tele_full_thr=(thr>=98).mean(),tele_brake_share=(brk>0).mean(),
             tele_coast=((thr<5)&(brk==0)).mean(),tele_rpm_mean=rpm.mean(),tele_rpm_p90=np.percentile(rpm,90),tele_gear_changes=float((np.diff(gear)!=0).sum()),tele_drs_share=(drs>=10).mean(),
             tele_low_spd_thr=float(thr[spd<120].mean()) if (spd<120).sum()>5 else np.nan,tele_acc_p95=float(np.percentile(acc,95)) if len(acc)>20 else np.nan,tele_dec_p05=float(np.percentile(acc,5)) if len(acc)>20 else np.nan)
    return o
def unzip_cache():
    if os.path.isdir(CACHE) and len(os.listdir(CACHE))>0: return
    zs=glob.glob("/content/drive/**/f1_cache*.zip",recursive=True)+glob.glob("/content/f1_cache*.zip")
    if not zs: print("No cache folder or f1_cache zip found: FastF1 will download sessions (slower, may rate-limit)."); os.makedirs(CACHE,exist_ok=True); return
    print("unzipping",zs[0]); zipfile.ZipFile(zs[0]).extractall(os.path.dirname(CACHE) or "/content")
    if not os.path.isdir(CACHE):
        cand=[p for p in glob.glob("/content/**/f1_cache",recursive=True) if os.path.isdir(p)]
        if cand: shutil.move(cand[0],CACHE)
if __name__=="__main__":
    try:
        from google.colab import drive; drive.mount('/content/drive')
        if not os.path.exists("/content/stride_features_v3_pathB.parquet"):
            h=glob.glob("/content/drive/**/stride_features_v3_pathB.parquet",recursive=True)
            if h: shutil.copy(h[0],"/content/stride_features_v3_pathB.parquet"); PQ="/content/stride_features_v3_pathB.parquet"
    except ImportError: pass
    v=os.environ.get("F1_VERSION"); os.system(f"{sys.executable} -m pip install -q " + (f"fastf1=={v}" if v else "fastf1") + " pyarrow")
    import fastf1; unzip_cache(); fastf1.Cache.enable_cache(CACHE)
    base=pd.read_parquet(PQ,columns=['Year','RoundNumber','Driver','LapNumber']); races=sorted(set(zip(base.Year.astype(int),base.RoundNumber.astype(int))))
    YRS=os.environ.get('YEARS'); 
    if YRS: ys={int(x) for x in YRS.split(',')}; races=[r for r in races if r[0] in ys]
    if QUICK: races=races[:3]
    print(len(races),"races to process"); t00=time.time()
    for k,(Y,Rd) in enumerate(races):
        part=f"{OUTDIR}/tele_{Y}_{Rd:02d}.parquet"
        if os.path.exists(part): continue
        t0=time.time(); rows=[]
        try:
            ses=fastf1.get_session(Y,Rd,'R'); ses.load(laps=True,telemetry=True,weather=False,messages=False)
            for drv in ses.drivers:
                laps=ses.laps.pick_drivers(drv)
                for _,lap in laps.iterlaps():
                    try: tel=lap.get_car_data()
                    except Exception: continue
                    if tel is None or len(tel)==0: continue
                    d=lap_feats(tel); d.update(Year=Y,RoundNumber=Rd,Driver=str(lap['Driver']),LapNumber=float(lap['LapNumber'])); rows.append(d)
            if len(rows)==0: raise RuntimeError('no telemetry in cache for this race (needs F1 account or a cache built with telemetry)')
            pd.DataFrame(rows).to_parquet(part); print(f"[{k+1}/{len(races)}] {Y} R{Rd}: {len(rows)} laps in {time.time()-t0:.0f}s (total {(time.time()-t00)/60:.0f} min)",flush=True)
        except Exception as e:
            print(f"[{k+1}/{len(races)}] {Y} R{Rd}: FAILED {type(e).__name__}: {str(e)[:120]}",flush=True)
    parts=sorted(glob.glob(f"{OUTDIR}/tele_*.parquet")); T=pd.concat([pd.read_parquet(p) for p in parts],ignore_index=True)
    old=glob.glob('/content/drive/**/telemetry_lap_features.parquet',recursive=True)+glob.glob('/content/telemetry_lap_features.parquet')
    if YRS and old: O=pd.read_parquet(old[0]); O=O[~O.Year.isin(sorted({int(x) for x in YRS.split(',')}))]; T=pd.concat([O,T],ignore_index=True); print('merged with existing file',old[0],'->',T.shape)
    T.to_parquet("/content/telemetry_lap_features.parquet"); print("saved /content/telemetry_lap_features.parquet",T.shape)
    m=base.merge(T[['Year','RoundNumber','Driver','LapNumber','tele_spd_mean']],on=['Year','RoundNumber','Driver','LapNumber'],how='left'); print(f"coverage of the study's laps: {m.tele_spd_mean.notna().mean()*100:.1f}%")
    try: shutil.copy("/content/telemetry_lap_features.parquet","/content/drive/MyDrive/telemetry_lap_features.parquet"); print("copied to Drive")
    except Exception: pass
