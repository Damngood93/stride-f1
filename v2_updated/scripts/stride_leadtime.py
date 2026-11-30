# =====================================================================================================
# STRIDE - LEAD TIME OF THE ONSET WARNING (the abstract's 'warning before the observed stop' metric, recomputed on real data).
# Onset = 2 consecutive green laps >1.5% over the stint baseline (median green laps 3-7), onset lap>=8. Decision rows = pre-onset green laps>=8.
# Model: LightGBM on causal pace-history features (last 5 lap-time ratios to baseline), target = onset within next 3 laps; trained on years<=2021, threshold set on 2022 so that 3% of decision rows are flagged, then frozen.
# Test: 2023-26 stints. Alert = first decision row with score>threshold. Lead time = team stop lap - alert lap.  Reported: among stints WITH onset: share flagged, share with lead>=3,5,8 laps, median lead; and the reactive gap (stop - onset) for comparison; false-alert share among stints without onset.
# Threshold and window are fixed here; nothing is tuned on the test years.  Standalone: stride_features_v3_pathB.parquet.   Run: !python /content/stride_leadtime.py
# =====================================================================================================
import os, json, numpy as np, pandas as pd, lightgbm as lgb
PQ=next(p for p in ["/content/stride_features_v3_pathB.parquet",os.environ.get("PQ","stride_features_v3_pathB.parquet")] if os.path.exists(p)); RES={}
cols=['Year','RoundNumber','Driver','LapNumber','Stint','LapTime','is_sc','is_vsc','is_yellow','is_red','Compound']
d=pd.read_parquet(PQ,columns=cols).sort_values(['Year','RoundNumber','Driver','LapNumber']).reset_index(drop=True); d['rnd']=d.Year*100+d.RoundNumber
ts=lambda x: x.dt.total_seconds() if pd.api.types.is_timedelta64_dtype(x) else pd.to_numeric(x,errors='coerce')
d['lt']=ts(d.LapTime); g=d.groupby(['rnd','Driver'])
for c in ('is_sc','is_vsc','is_yellow','is_red'): d[c]=d[c].fillna(0)
d['green']=((d.is_sc+d.is_vsc+d.is_yellow+d.is_red)==0)&d['lt'].notna(); d['sk']=d.rnd.astype(str)+'_'+d.Driver+'_'+d.Stint.astype(str)
rows=[]; stints=[]
for sk,gg in d.groupby('sk',sort=False):
    gg=gg.reset_index(drop=True); n=len(gg)
    if n<12: continue
    ln=gg.LapNumber.values; lt=gg['lt'].values; gr=gg.green.values
    bm=gr&(np.arange(n)>=2)&(np.arange(n)<7)&np.isfinite(lt)
    if bm.sum()<3: continue
    b=np.median(lt[bm]); ex=(lt>1.015*b)&gr&np.isfinite(lt); on=-1
    for i in range(7,n-1):
        if ex[i] and ex[i+1]: on=i; break
    stop=ln[-1]; yr=int(gg.Year.iloc[0]); stints.append(dict(sk=sk,year=yr,rnd=int(gg.rnd.iloc[0]),stop=stop,onset=ln[on] if on>=0 else np.nan))
    for i in range(7,n-3):
        if on>=0 and i>=on: break
        if not gr[i]: continue
        h=lt[max(0,i-4):i+1]/b
        if len(h)<5 or not np.all(np.isfinite(h)): continue
        rows.append(dict(sk=sk,year=yr,lap=ln[i],y=int(on>=0 and i<on<=i+3),r0=h[-1],r1=h[-2],r2=h[-3],r3=h[-4],r4=h[-5],mean5=h.mean(),slope=h[-1]-h[0]))
S=pd.DataFrame(rows); T=pd.DataFrame(stints); F=['r0','r1','r2','r3','r4','mean5','slope']
tr=S[S.year<=2021]; va=S[S.year==2022]; te=S[S.year>=2023].copy()
m=lgb.LGBMRegressor(objective='binary',n_estimators=300,learning_rate=.05,num_leaves=31,subsample=.8,colsample_bytree=.8,verbose=-1).fit(tr[F],tr.y) if False else lgb.LGBMClassifier(n_estimators=300,learning_rate=.05,num_leaves=31,subsample=.8,colsample_bytree=.8,verbose=-1).fit(tr[F],tr.y)
thr=float(np.quantile(m.predict_proba(va[F])[:,1],0.97)); te['sc']=m.predict_proba(te[F])[:,1]; RES['threshold']=thr
al=te[te.sc>thr].sort_values('lap').groupby('sk').head(1)[['sk','lap']].rename(columns={'lap':'alert'})
Tt=T[T.year>=2023].merge(al,on='sk',how='left'); W=Tt[Tt.onset.notna()].copy(); W['lead']=W.stop-W.alert; W['gap']=W.stop-W.onset; fl=W[W.alert.notna()]
print(f"test stints {len(Tt)} | with onset {len(W)} | flagged among onset stints {len(fl)} ({len(fl)/len(W)*100:.1f}%)")
for k in (3,5,8): print(f"   flagged onset stints with >= {k} laps of warning before the stop: {(fl.lead>=k).mean()*100:.1f}%  (of all onset stints: {(W.lead>=k).sum()/len(W)*100:.1f}%)")
print(f"   median lead {fl.lead.median():.0f} laps | median reactive gap (stop - onset) {W.gap.median():.0f} laps | alert before onset in {(fl.alert<fl.onset).mean()*100:.1f}% of flagged")
no=Tt[Tt.onset.isna()]; print(f"   stints WITHOUT onset that were flagged: {no.alert.notna().mean()*100:.1f}% of {len(no)}")
RES.update(n_test=int(len(Tt)),n_onset=int(len(W)),flagged=int(len(fl)),lead_ge3=float((fl.lead>=3).mean()),lead_ge5=float((fl.lead>=5).mean()),lead_ge8=float((fl.lead>=8).mean()),median_lead=float(fl.lead.median()),median_gap=float(W.gap.median()),false_flag_rate=float(no.alert.notna().mean()))
print("\nCAUTION: lead time is measured against the team's actual stop, and onset is defined from the same lap times the model sees; this is warning in laps, not time saved.")
json.dump(RES,open(os.environ.get('OUT','/content/leadtime.json'),'w'),indent=1); print('\n=== PASTE_BACK ==='); print(json.dumps(RES,indent=1))
