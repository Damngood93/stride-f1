# =====================================================================================================
# STRIDE — ENERGY-LIMITED ACCELERATION UNDER THE 2026 REGULATIONS: what public telemetry can and cannot show.
# MGU-K deployment is NOT in public telemetry, so we do not model it.  We measure its observable footprint: at full throttle, no brake, speed >= 200 km/h, the share of samples with
#   centred acceleration < 0.5 m/s^2 ("flat", fa_flat) and < -0.5 m/s^2 ("losing speed at full throttle", fa_neg), from OpenF1 car data (extractor columns fa_*).
# Two PRE-DECLARED questions (nothing else is added after seeing results):
#   E1  regime shift: same circuits, green laps, 2026 minus 2025 in fa_flat and fa_neg; bootstrap over circuits.  Reported as "present" only if the 95% CI excludes 0.
#   E2  contamination of the tyre-pace target: in 2026 (and 2025 as comparison), within-stint lap-time excess (DeltaToRep, stint fixed effects) is regressed on tyre-age slopes (model A) and
#       tyre-age slopes + fa_flat + fa_neg (model B).  dR2 = R2_B - R2_A with race-cluster 95% CI.  "Contaminates" only if the 2026 dR2 CI lower bound > 0 AND exceeds the 2025 point estimate.
# Caveats printed with the results: a speed-derived proxy sampled at ~3.7 Hz, not measured deployment; 2025 vs 2026 cars and tyres differ (circuit-matching does not remove that);
# clipping by drag at top speed also yields flat acceleration, so only the year contrast and the within-stint association are interpretable.
# Needs: /content/stride_features_v3_pathB.parquet and /content/openf1_clip_lap_features.parquet (run: OPENF1_OUT=openf1_clip_out OPENF1_YEARS=2025,2026 python openf1_extract.py on the laptop).
# CPU, ~2 min.   Run: run("stride_energy_clipping")   Paste back everything after '=== PASTE_BACK'.
# =====================================================================================================
import os, json, numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
PQ="/content/stride_features_v3_pathB.parquet" if os.path.exists("/content/stride_features_v3_pathB.parquet") else os.environ.get("PQ","stride_features_v3_pathB.parquet")
CL=os.environ.get("CLIP","/content/openf1_clip_lap_features.parquet"); OUT=os.environ.get("OUT","/content/energy_clipping.json"); NB=int(os.environ.get("NB","500")); RES={}
d=pd.read_parquet(PQ,columns=['Year','RoundNumber','Driver','LapNumber','Stint','TyreLife','Compound','DeltaToRep','is_sc','is_vsc','is_yellow','is_red']).sort_values(['Year','RoundNumber','Driver','LapNumber']).reset_index(drop=True)
O=pd.read_parquet(CL); O=O[O.year.isin([2025,2026])&O.fa_flat.notna()].copy(); print("OpenF1 laps with fa_*:",O.groupby('year').size().to_dict(),"| sessions:",O.groupby('year').session_key.nunique().to_dict())
# --- match OpenF1 sessions to (Year, RoundNumber) by per-driver max lap number (Hungarian)
mx=d.groupby(['Year','RoundNumber','Driver']).LapNumber.max(); mp={}
for Y in sorted(O.year.unique()):
    sess=sorted(O[O.year==Y].session_key.unique()); rounds=sorted(d[d.Year==Y].RoundNumber.unique())
    if not rounds: continue
    C=np.full((len(sess),len(rounds)),99.)
    for a,sk in enumerate(sess):
        om=O[(O.year==Y)&(O.session_key==sk)].groupby('driver').lap_number.max()
        for b,Rd in enumerate(rounds):
            dm=mx.loc[(Y,Rd)]; com=om.index.intersection(dm.index)
            if len(com)>=3: C[a,b]=np.abs(om[com].values-dm[com].values).mean()
    ri,ci=linear_sum_assignment(C)
    for a,b in zip(ri,ci):
        if C[a,b]<=3.0: mp[(Y,sess[a])]=(Y,rounds[b])
print(f"matched sessions: {len(mp)} of {O.groupby(['year','session_key']).ngroups}")
O['rk']=[mp.get((y,s)) for y,s in zip(O.year,O.session_key)]; O=O[O.rk.notna()].copy(); O['Year']=[r[0] for r in O.rk]; O['RoundNumber']=[r[1] for r in O.rk]
O=O.rename(columns={'driver':'Driver','lap_number':'LapNumber'})
M=d.merge(O[['Year','RoundNumber','Driver','LapNumber','location','fa_flat','fa_neg','fa_acc','fa_n']],on=['Year','RoundNumber','Driver','LapNumber'],how='inner')
M['green']=((M.is_sc+M.is_vsc+M.is_yellow+M.is_red)==0)&M.DeltaToRep.notna()&M.fa_flat.notna()&(M.fa_n>=30)&M.Compound.isin(['SOFT','MEDIUM','HARD'])&(M.LapNumber>1)
M['sk']=M.Year.astype(str)+'_'+M.RoundNumber.astype(str)+'_'+M.Driver+'_'+M.Stint.astype(str)
# drop in/out laps (stint boundaries)
g=M.groupby(['Year','RoundNumber','Driver']); M['edge']=(M.Stint!=g.Stint.shift(1))|(M.Stint!=g.Stint.shift(-1)); M.loc[M.edge.fillna(True),'green']=False
V=M[M.green].copy(); print(f"merged green laps: {V.groupby('Year').size().to_dict()}")
RES['coverage']=dict(matched_sessions=len(mp),green_laps=V.groupby('Year').size().to_dict())
rg=np.random.RandomState(0)
# ---------------- E1 regime shift
race=V.groupby(['Year','location']).agg(flat=('fa_flat','mean'),neg=('fa_neg','mean'),acc=('fa_acc','mean'),n=('fa_flat','size')).reset_index()
a=race[race.Year==2025].set_index('location'); b=race[race.Year==2026].set_index('location'); com=a.index.intersection(b.index)
RES['E1']={'n_circuits':int(len(com))}
print(f"\nE1  circuits present in both years: {len(com)}")
for k,nm in (('flat','share flat/decelerating at full throttle'),('neg','share losing speed at full throttle'),('acc','mean acceleration m/s^2')):
    diff=(b.loc[com,k]-a.loc[com,k]).values
    if len(diff)<3: continue
    bs=[diff[rg.randint(0,len(diff),len(diff))].mean() for _ in range(NB)]; ci=[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))]
    RES['E1'][k]=dict(y2025=float(a.loc[com,k].mean()),y2026=float(b.loc[com,k].mean()),diff=float(diff.mean()),ci=ci,present=bool(ci[0]>0 or ci[1]<0))
    print(f"    {nm}: 2025 {a.loc[com,k].mean():.3f} -> 2026 {b.loc[com,k].mean():.3f} | diff {diff.mean():+.3f} {np.round(ci,3)} | CI excludes 0: {ci[0]>0 or ci[1]<0}")
# ---------------- E2 contamination
def r2fit(df,cols,n=NB):
    df=df[df.groupby('sk').DeltaToRep.transform('count')>=8]
    Z=df[cols+['DeltaToRep']]-df[cols+['DeltaToRep']].groupby(df.sk).transform('mean'); st={}
    for r,zz in Z.groupby(df.Year.astype(str)+'_'+df.RoundNumber.astype(str)):
        A=zz[cols].values; y_=zz.DeltaToRep.values; st[r]=(A.T@A,A.T@y_,float(y_@y_))
    return st
def r2_of(st,rs,k):
    XtX=sum(st[r][0][:k,:k] for r in rs); Xty=sum(st[r][1][:k] for r in rs); yy=sum(st[r][2] for r in rs); b=np.linalg.solve(XtX+1e-9*np.eye(k),Xty); return 1-(yy-b@Xty)/yy
RES['E2']={}
for Y in (2026,2025):
    W=V[V.Year==Y].copy()
    if len(W)<500: print(f"E2 {Y}: too few laps ({len(W)})"); continue
    for c in ('SOFT','MEDIUM','HARD'): W[f'a_{c}']=np.where(W.Compound==c,W.TyreLife,0.)
    cols=['a_SOFT','a_MEDIUM','a_HARD','fa_flat','fa_neg']; st=r2fit(W,cols); R=np.array(sorted(st))
    rA=r2_of(st,R,3); rB=r2_of(st,R,5); bs=[]
    for _ in range(NB): rs=rg.choice(R,len(R)); bs.append(r2_of(st,rs,5)-r2_of(st,rs,3))
    XtX=sum(st[r][0] for r in R); Xty=sum(st[r][1] for r in R); beta=np.linalg.solve(XtX+1e-9*np.eye(5),Xty)
    RES['E2'][str(Y)]=dict(R2_A=float(rA),R2_B=float(rB),dR2=float(rB-rA),ci=[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))],beta_flat=float(beta[3]),beta_neg=float(beta[4]),n_laps=int(len(W)),n_races=int(len(R)))
    print(f"E2 {Y}: within-stint lap-time R2: tyre age only {rA:.3f} -> + clipping footprint {rB:.3f} | dR2 {rB-rA:+.4f} {np.round(RES['E2'][str(Y)]['ci'],4)} | beta_flat {beta[3]:+.2f} s per unit share, beta_neg {beta[4]:+.2f} | {len(W)} laps, {len(R)} races")
e26,e25=RES['E2'].get('2026'),RES['E2'].get('2025')
if e26: RES['E2']['contaminates_2026']=bool(e26['ci'][0]>0 and (e25 is None or e26['dR2']>e25['dR2']))
print("\nCAUTION: speed-derived proxy at ~3.7 Hz, not measured deployment; year contrast confounded by car and tyre changes; drag-limited top speed also looks flat.")
json.dump(RES,open(OUT,'w'),indent=1,default=float); print("\n=== PASTE_BACK ==="); print(json.dumps(RES,indent=1,default=float))
