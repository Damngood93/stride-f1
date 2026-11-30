# =====================================================================================================
# STRIDE — IS THE "TYRE LOSS" REALLY TYRE?  Traffic contamination of the severity target S.
# Question (declared before running): the severity S(t) = sum of green-lap excess pace from t to the team's stop is read as tyre wear. But a lap is also slow when the car is stuck
# behind another one. (1) What share of S is following loss?  (2) Does removing it change how predictable S is?  (3) Does the traffic state, known from PRIOR laps, add forecast skill?
# Method: following penalty by gap bin estimated with stint fixed effects + tyre-age slopes on TRAIN years (<=2022) only; gap to car ahead from lap-end Time.
#   share = sum(traffic term over the S window) / sum(S), race-cluster bootstrap.  Forecast: LightGBM on decision rows (race lap>=41), train<=2022 -> test 2023-26,
#   arms: A tyre age+compound+pace history | B + traffic state (prior laps only) ; targets: raw S and traffic-adjusted S_tyre = S - traffic term.  Paired dR2 with race-cluster CI.
# Pre-declared reading:  share >= 20% with CI above 10% => "a fifth of the tyre loss is traffic" (finding).  B beats A on raw S with CI>0 => traffic state is a missing forecast input.
#   Otherwise report null.  Exploratory re-analysis (not the frozen protocol).  CPU, ~3-6 min.   Run: !python /content/stride_traffic_contamination.py   Paste back after '=== PASTE_BACK'.
# =====================================================================================================
import os, json, numpy as np, pandas as pd, lightgbm as lgb
PQ="/content/stride_features_v3_pathB.parquet" if os.path.exists("/content/stride_features_v3_pathB.parquet") else os.environ.get("PQ","stride_features_v3_pathB.parquet")
OUT=os.environ.get("OUT","/content/traffic_contam.json"); NB=int(os.environ.get("NB","500")); RES={}
cols=['Year','RoundNumber','Driver','LapNumber','Stint','TyreLife','Compound','LapTime','DeltaToRep','Position','Time','gap_to_leader_s','is_sc','is_vsc','is_yellow','is_red']
d=pd.read_parquet(PQ,columns=cols).sort_values(['Year','RoundNumber','Driver','LapNumber']).reset_index(drop=True); d['rnd']=d.Year*100+d.RoundNumber
ts=lambda x: x.dt.total_seconds() if pd.api.types.is_timedelta64_dtype(x) else x.astype(float)
d['clock']=ts(d.Time); d=d.sort_values(['rnd','LapNumber','Position']); gp=d.groupby(['rnd','LapNumber'])
d['gap']=gp.clock.diff(); d.loc[(d.gap<=0)|(gp.Position.diff()!=1)|(d.gap>60),'gap']=np.nan
d=d.sort_values(['rnd','Driver','LapNumber']).reset_index(drop=True); g=d.groupby(['rnd','Driver'])
pit=((d.Stint!=g.Stint.shift(1))&g.Stint.shift(1).notna())|((d.Stint!=g.Stint.shift(-1))&g.Stint.shift(-1).notna())
d['green']=((d.is_sc+d.is_vsc+d.is_yellow+d.is_red)==0)&d.DeltaToRep.notna()&~pit&(d.LapNumber>1)&d.Compound.isin(['SOFT','MEDIUM','HARD'])
BINS=[(0,.5),(.5,1),(1,2),(2,3)]
for k,(a,b) in enumerate(BINS): d[f'b{k}']=((d.gap>=a)&(d.gap<b)).astype(float)
d['sk']=d.rnd.astype(str)+'_'+d.Driver+'_'+d.Stint.astype(str)
# ---- penalties on train years
v=d[d.green&(d.Year<=2022)].copy(); v=v[v.groupby('sk').DeltaToRep.transform('count')>=8]
for c in ('SOFT','MEDIUM','HARD'): v[f'a_{c}']=np.where(v.Compound==c,v.TyreLife,0.)
X=['a_SOFT','a_MEDIUM','a_HARD']+[f'b{k}' for k in range(4)]
Z=v[X+['DeltaToRep']]-v[X+['DeltaToRep']].groupby(v.sk).transform('mean'); beta=np.linalg.lstsq(Z[X].values,Z.DeltaToRep.values,rcond=None)[0]
bb=np.clip(beta[3:],0,None); RES['beta_train']=dict(zip(['<0.5','0.5-1','1-2','2-3'],map(float,beta[3:])))
print("following penalties (train <=2022), s/lap:",{k:round(x,3) for k,x in RES['beta_train'].items()})
d['trf']=sum(d[f'b{k}']*bb[k] for k in range(4))
# ---- per-stint S tables: S(t)=sum green excess from t to the last green lap before the stop; same window for the traffic term
rows=[]
for sk,gg in d.groupby('sk'):
    gg=gg.reset_index(drop=True); gr=gg.green.values
    if gr.sum()<10: continue
    dd=gg.DeltaToRep.values.astype(float); base=np.median(dd[gr][:6]); ex=np.where(gr,np.clip(dd-base,0,None),0.); tr=np.where(gr,gg.trf.values,0.)
    ln=gg.LapNumber.values; gap=gg.gap.values; tl=gg.TyreLife.values.astype(float); cmp=gg.Compound.iloc[0]
    cs=np.cumsum(ex[::-1])[::-1]; ct=np.cumsum(tr[::-1])[::-1]
    for i in range(6,len(gg)-1):
        if ln[i]<41 or not gr[i]: continue
        p=slice(max(0,i-5),i); gp_=gap[p]; trp=np.nanmean(gg.b0.values[p]+gg.b1.values[p]) if len(gp_) else np.nan
        rec=dd[max(0,i-3):i].mean()-base if i>=3 else np.nan
        rows.append(dict(rnd=int(gg.rnd.iloc[0]),year=int(gg.Year.iloc[0]),sk=sk,S=cs[i],Str=ct[i],age=tl[i],cmp={'SOFT':0,'MEDIUM':1,'HARD':2}[cmp],lap=ln[i],rec=rec,
                         gap_now=gap[i-1] if i>=1 else np.nan,t1=trp,t3=np.nanmean(gg.b0.values[max(0,i-15):i]+gg.b1.values[max(0,i-15):i]),gap_med5=np.nanmedian(gp_) if len(gp_) and not np.isnan(gp_).all() else np.nan))
R=pd.DataFrame(rows); R['Stire']=R.S-R.Str; R=R[R.year>=2000]
print(f"decision rows {len(R)}, stints {R.sk.nunique()}, test rows {int((R.year>=2023).sum())}")
te=R[R.year>=2023]
def cb(f,df_,n=NB,seed=0):
    r=df_.rnd.values; U=np.unique(r); ix={u:np.where(r==u)[0] for u in U}; rg=np.random.RandomState(seed); o=[]
    for _ in range(n): o.append(f(df_.iloc[np.concatenate([ix[u] for u in rg.choice(U,len(U))])]))
    return [float(np.percentile(o,2.5)),float(np.percentile(o,97.5))]
share=lambda x: x.Str.sum()/x.S.sum()
RES['share_traffic_of_S_2023_26']=dict(point=float(share(te)),ci=cb(share,te),mean_S=float(te.S.mean()),mean_traffic=float(te.Str.mean()))
print(f"\n(1) TRAFFIC SHARE of severity S (2023-26 decision rows): {share(te)*100:.1f}% {[round(x*100,1) for x in RES['share_traffic_of_S_2023_26']['ci']]} | mean S {te.S.mean():.1f} s, traffic part {te.Str.mean():.1f} s")
for nm,(lo,hi) in {'S<10 s':(0,10),'10-30 s':(10,30),'>=30 s':(30,1e9)}.items():
    m=te[(te.S>=lo)&(te.S<hi)]
    if len(m)>50: RES.setdefault('share_by_S',{})[nm]=float(share(m)); print(f"    share in rows with {nm}: {share(m)*100:.1f}%  (n={len(m)})")
# ---- forecast arms
FA=['age','cmp','lap','rec']; FB=FA+['gap_now','t1','t3','gap_med5']
tr=R[R.year<=2022]
def fit(cols_,y,n=300): return lgb.LGBMRegressor(n_estimators=n,learning_rate=.05,num_leaves=15,min_child_samples=40,colsample_bytree=.8,random_state=0,verbose=-1).fit(tr[cols_],tr[y])
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
out={}
for y in ('S','Stire'):
    pa=fit(FA,y).predict(te[FA]); pb=fit(FB,y).predict(te[FB]); T=te.assign(pa=pa,pb=pb)
    f=lambda x,y=y: r2(x[y],x.pb)-r2(x[y],x.pa)
    out[y]=dict(r2_A=float(r2(te[y],pa)),r2_B=float(r2(te[y],pb)),dR2=float(f(T)),ci=cb(f,T)); print(f"(2/3) target {y:6s}: R2 A (tyre+pace) {out[y]['r2_A']:.3f} | B (+traffic state) {out[y]['r2_B']:.3f} | paired dR2 {out[y]['dR2']:+.3f} {[round(x,3) for x in out[y]['ci']]}")
RES['forecast']=out
# does the traffic state of PRIOR laps predict the traffic term of the FUTURE window?
pa=fit(FA,'Str').predict(te[FA]); pb=fit(FB,'Str').predict(te[FB]); T=te.assign(pa=pa,pb=pb); f=lambda x: r2(x.Str,x.pb)-r2(x.Str,x.pa)
RES['traffic_term_forecast']=dict(r2_A=float(r2(te.Str,pa)),r2_B=float(r2(te.Str,pb)),dR2=float(f(T)),ci=cb(f,T)); print(f"     forecast of the traffic term itself: R2 A {r2(te.Str,pa):.3f} -> B {r2(te.Str,pb):.3f}")
print("\nCAUTION: simplified LightGBM, not the frozen model; the traffic term is a model-based estimate (clipped penalties); a stop changes future traffic, so this is NOT the saving from stopping.")
json.dump(RES,open(OUT,'w'),indent=1,default=float); print("\n=== PASTE_BACK ==="); print(json.dumps(RES,indent=1,default=float))
