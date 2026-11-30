# STRIDE - ENERGY-CLIPPING FOOTPRINT ON ALL CIRCUITS (extension of E1; no Path B join, so no coverage loss).
# Declared before running: laps = OpenF1 laps with fa_* present, not pit-out laps, lap_duration <= 1.07 x the session median (drops slow/safety-car laps).  Circuit key = OpenF1 'location' (Monaco and Monte Carlo are one circuit).
# Per circuit and year: mean of fa_flat, fa_neg, fa_acc.  Paired 2026-2025 difference over circuits present in both years; bootstrap over circuits (2000).  Pass = CI excludes 0.
# Standalone: needs openf1_clip_lap_features.parquet.  Run: !python /content/stride_energy_allcircuits.py   (path via CLIP env var)
import os, json, numpy as np, pandas as pd
CL=os.environ.get('CLIP','/content/openf1_clip_lap_features.parquet'); O=pd.read_parquet(CL); O=O[O.year.isin([2025,2026])&O.fa_flat.notna()&(O.is_pit_out_lap!=True)].copy()
O['loc']=O.location.replace({'Monte Carlo':'Monaco'}); O['med']=O.groupby('session_key').lap_duration.transform('median'); V=O[O.lap_duration<=1.07*O.med]
print('laps kept',len(V),'of',len(O),'| sessions',V.session_key.nunique())
G=V.groupby(['loc','year'])[['fa_flat','fa_neg','fa_acc']].mean().unstack('year'); both=G.dropna().index; print('circuits in both years:',len(both),sorted(both))
RES={'n_circuits':int(len(both))}
for m in ('fa_flat','fa_neg','fa_acc'):
    a=G[m][2025][both].values; b=G[m][2026][both].values; dd=b-a; rg=np.random.RandomState(0); bs=[dd[rg.randint(0,len(dd),len(dd))].mean() for _ in range(2000)]
    ci=np.percentile(bs,[2.5,97.5]); RES[m]=dict(y2025=float(a.mean()),y2026=float(b.mean()),diff=float(dd.mean()),ci=[float(ci[0]),float(ci[1])],n_up=int((dd>0).sum()) if m!='fa_acc' else int((dd<0).sum()))
    print(f"{m}: 2025 {a.mean():.3f} -> 2026 {b.mean():.3f} | diff {dd.mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] | CI excludes 0: {ci[0]>0 or ci[1]<0} | circuits moving the same way: {RES[m]['n_up']} of {len(dd)}")
print('CAUTION: speed-derived proxy; 2025 vs 2026 cars and tyres differ; drag-limited top speed also looks flat; lap-time screen is a proxy for green running.')
json.dump(RES,open(os.environ.get('OUT','/content/energy_allcircuits.json'),'w'),indent=1); print('\n=== PASTE_BACK ==='); print(json.dumps(RES,indent=1))
