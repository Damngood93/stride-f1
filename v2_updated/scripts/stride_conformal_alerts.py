# =====================================================================================================
# STRIDE — CONFORMAL ALERTS.  Alert a stop only when a CALIBRATED lower bound on remaining pace loss S exceeds the pit loss.
# Declared before running:  S(t)=sum of green-lap excess pace from t to the team's stop (decision laps >=41).  Gain of an alert at t = S(t) - PIT (stop now instead of at the team's stop;
# BEFORE the replacement-tyre wear charge, which this cell does not model).  First alert per stint only.  PIT = 22.6 s (measured median) and 18 s (sensitivity).
# Method: LightGBM quantile (q=1-alpha) on train years; split-conformal (CQR) correction on a later calibration year; lower bound LB(t)=Q_alpha(t)-correction.  Alert when LB > PIT.
# Protocols:  P1 train<=2021, calibrate 2022, test 2023-26.  P2 train<=2022, calibrate 2023, test 2024-26.   alpha in {0.2,0.1,0.05}.  Race-cluster bootstrap 95% CI on gain per stint.
# Reading: gain CI lower > 0 => a conformal alert rule shows a demonstrated gain (before wear charge); else report null.  Also reports the realised false-alert rate (alert with S<PIT) vs alpha.
# CPU ~3-6 min.  Standalone: needs only stride_features_v3_pathB.parquet.   Run: !python /content/stride_conformal_alerts.py    Paste back after '=== PASTE_BACK'.
# =====================================================================================================
import os, json, numpy as np, pandas as pd, lightgbm as lgb
PQ=next((p for p in ["/content/stride_features_v3_pathB.parquet","/content/drive/MyDrive/stride_features_v3_pathB.parquet",os.environ.get("PQ","stride_features_v3_pathB.parquet")] if os.path.exists(p)),None)
assert PQ, "put stride_features_v3_pathB.parquet in /content or MyDrive"
OUT=os.environ.get("OUT","/content/conformal_alerts.json"); NB=int(os.environ.get("NB","500")); RES={}
cols=['Year','RoundNumber','Driver','LapNumber','Stint','TyreLife','Compound','DeltaToRep','is_sc','is_vsc','is_yellow','is_red']
d=pd.read_parquet(PQ,columns=cols).sort_values(['Year','RoundNumber','Driver','LapNumber']).reset_index(drop=True); d['rnd']=d.Year*100+d.RoundNumber
g=d.groupby(['rnd','Driver']); pit=((d.Stint!=g.Stint.shift(1))&g.Stint.shift(1).notna())|((d.Stint!=g.Stint.shift(-1))&g.Stint.shift(-1).notna())
d['green']=((d.is_sc+d.is_vsc+d.is_yellow+d.is_red)==0)&d.DeltaToRep.notna()&~pit&(d.LapNumber>1)&d.Compound.isin(['SOFT','MEDIUM','HARD'])
d['sk']=d.rnd.astype(str)+'_'+d.Driver+'_'+d.Stint.astype(str); rows=[]
for sk,gg in d.groupby('sk'):
    gg=gg.reset_index(drop=True); gr=gg.green.values
    if gr.sum()<10: continue
    dd=gg.DeltaToRep.values.astype(float); base=np.median(dd[gr][:6]); ex=np.where(gr,np.clip(dd-base,0,None),0.); cs=np.cumsum(ex[::-1])[::-1]
    ln=gg.LapNumber.values; tl=gg.TyreLife.values.astype(float); cmp={'SOFT':0,'MEDIUM':1,'HARD':2}[gg.Compound.iloc[0]]
    for i in range(6,len(gg)-1):
        if ln[i]<41 or not gr[i]: continue
        rec=dd[max(0,i-3):i].mean()-base; r5=dd[max(0,i-5):i].mean()-base
        rows.append(dict(rnd=int(gg.rnd.iloc[0]),year=int(gg.Year.iloc[0]),sk=sk,lap=ln[i],S=cs[i],age=tl[i],cmp=cmp,rec=rec,r5=r5,lapsleft=len(gg)-1-i))
R=pd.DataFrame(rows).dropna(); F=['age','cmp','lap','rec','r5']
print(f"decision rows {len(R)} | stints {R.sk.nunique()} | years {sorted(R.year.unique())}")
def cboot(fun,df_,n=NB,seed=0):
    r=df_.rnd.values; U=np.unique(r); ix={u:np.where(r==u)[0] for u in U}; rg=np.random.RandomState(seed); o=[]
    for _ in range(n): o.append(fun(df_.iloc[np.concatenate([ix[u] for u in rg.choice(U,len(U))])]))
    return [float(np.percentile(o,2.5)),float(np.percentile(o,97.5))]
def run(trn_max,cal_y,test_lo,alpha,PIT):
    tr=R[R.year<=trn_max]; ca=R[R.year==cal_y]; te=R[R.year>=test_lo].copy()
    m=lgb.LGBMRegressor(objective='quantile',alpha=1-alpha,n_estimators=300,learning_rate=.05,num_leaves=15,min_child_samples=40,colsample_bytree=.8,random_state=0,verbose=-1).fit(tr[F],tr.S)
    # CQR for a LOWER bound: use the (alpha)-quantile model as lower; conformity = q - S (positive when S falls below q); shift down by its (1-alpha) empirical quantile
    lo=lgb.LGBMRegressor(objective='quantile',alpha=alpha,n_estimators=300,learning_rate=.05,num_leaves=15,min_child_samples=40,colsample_bytree=.8,random_state=0,verbose=-1).fit(tr[F],tr.S)
    sc=lo.predict(ca[F])-ca.S.values; k=int(np.ceil((len(sc)+1)*(1-alpha))); corr=float(np.sort(sc)[min(k,len(sc))-1])
    te['LB']=lo.predict(te[F])-corr; te['alert']=te.LB>PIT
    first=te[te.alert].sort_values('lap').groupby('sk').head(1); first=first.assign(gain=first.S-PIT)
    allst=te.groupby('sk').agg(rnd=('rnd','first')).reset_index(); G=allst.merge(first[['sk','gain','S']],on='sk',how='left'); G['gain']=G.gain.fillna(0.); G['alerted']=G.S.notna()
    f=lambda x: x.gain.mean()
    cov=float((te.S>=te.LB).mean())
    return dict(n_stints=int(len(G)),n_alerts=int(G.alerted.sum()),alert_share=float(G.alerted.mean()),gain_per_stint=float(f(G)),ci=cboot(f,G),hit_rate=float((first.S>PIT).mean()) if len(first) else None,
                false_alert_rate=float((first.S<PIT).mean()) if len(first) else None,mean_gain_per_alert=float(first.gain.mean()) if len(first) else None,coverage_of_lower_bound=cov,nominal=1-alpha,corr=corr)
for pn,(trn,cal,tlo) in {'P1 train<=2021 cal 2022 test 2023-26':(2021,2022,2023),'P2 train<=2022 cal 2023 test 2024-26':(2022,2023,2024)}.items():
    for PIT in (22.6,18.0):
        for a in (0.2,0.1,0.05):
            r=run(trn,cal,tlo,a,PIT); RES[f"{pn}|PIT{PIT}|alpha{a}"]=r
            print(f"{pn} | PIT {PIT} | alpha {a:.2f}: alerts {r['n_alerts']} ({r['alert_share']*100:.1f}% of {r['n_stints']} stints) | gain/stint {r['gain_per_stint']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] | hit {r['hit_rate'] if r['hit_rate'] is None else round(r['hit_rate'],2)} | LB coverage {r['coverage_of_lower_bound']:.2f} vs nominal {r['nominal']:.2f}")
print("\nCAUTION: gain is BEFORE the replacement-tyre wear charge; hindsight S defines the gain of an early stop; first alert per stint; not a race-simulator result.")
json.dump(RES,open(OUT,'w'),indent=1,default=float); print("\n=== PASTE_BACK ==="); print(json.dumps(RES,indent=1,default=float))
