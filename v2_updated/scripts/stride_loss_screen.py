# =====================================================================================================
# STRIDE — PRE-DECLARED LOSS SCREEN: where, other than tyre timing and stop execution, do teams lose race time?
# CPU only, ~3-6 min.  Run: !python /content/stride_loss_screen.py     (paste back everything after '=== PASTE_BACK')
# Sources screened (declared before running; nothing else is added after seeing results):
#   S1  Following loss ("dirty air"): lap-time penalty when within 0.5 / 1 / 2 / 3 s of the car ahead, tyre age and stint pace removed by stint fixed effects,
#       field-median lap time removes fuel, track evolution and weather.  Seconds lost per car-race.
#   S2  Pit-exit traffic: share of stops that rejoin within 1 s of a car, and the following loss over the 5 laps after the out-lap, per stop.
# Pre-declared criteria for calling a source a "finding":  (a) mean loss per car-race (or per stop) with race-cluster 95% CI whose lower bound is >= 0.5 s;
#   (b) team-level persistence (2023-24 vs 2025-26, Spearman, >= 8 teams) with p < 0.025 (Holm over the two sources);  (c) team identity explains more variance than the
#   permutation 95th percentile.  A source meeting (a) only is reported as "a large, non-team-specific loss"; one meeting none is reported as null.
# Caveats printed in results: the loss is observational (car pace, grid position and race pace drive traffic exposure), so team differences are NOT evidence of poor decisions.
# =====================================================================================================
import os, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
PQ="/content/stride_features_v3_pathB.parquet" if os.path.exists("/content/stride_features_v3_pathB.parquet") else os.environ.get("PQ","stride_features_v3_pathB.parquet")
OUT=os.environ.get("OUT","/content/loss_screen.json"); RES={}; NB=int(os.environ.get("NB","500"))
cols=['Year','RoundNumber','Driver','Team','LapNumber','Stint','TyreLife','Compound','LapTime','Position','gap_to_leader_s','is_sc','is_vsc','is_yellow','is_red']
import pyarrow.parquet as pq_
AVAIL=set(pq_.ParquetFile(PQ).schema.names); print("columns with time/gap info:",[c for c in AVAIL if any(k in c.lower() for k in ('time','gap','interval','lapstart'))])
tcol=[c for c in ('Time','LapStartTime') if c in AVAIL]
d=pd.read_parquet(PQ,columns=cols+tcol).sort_values(['Year','RoundNumber','Driver','LapNumber']).reset_index(drop=True)
d['rnd']=d.Year*100+d.RoundNumber; g=d.groupby(['rnd','Driver'])
pit=(d.Stint!=g.Stint.shift(1))&g.Stint.shift(1).notna() | (d.Stint!=g.Stint.shift(-1))&g.Stint.shift(-1).notna()
d['green']=((d.is_sc+d.is_vsc+d.is_yellow+d.is_red)==0)&d.LapTime.notna()&~pit&(d.LapNumber>1)&d.Compound.isin(['SOFT','MEDIUM','HARD'])
# gap to the car ahead. gap_to_leader_s is empty in the real parquet, so rebuild it from race time:
# preferred = lap-end session Time (or LapStartTime+LapTime); fallback = cumulative LapTime (lap-1 NaN filled by the race median).
def tsec(x): return x.dt.total_seconds() if pd.api.types.is_timedelta64_dtype(x) else (x.astype(float) if pd.api.types.is_numeric_dtype(x) else pd.to_timedelta(x).dt.total_seconds())
if d.gap_to_leader_s.notna().mean()>0.5 and d.gap_to_leader_s.std()>0: d['clock']=d.gap_to_leader_s; src='gap_to_leader_s'
elif 'Time' in d and d.Time.notna().mean()>0.5: d['clock']=tsec(d.Time); src='Time (lap end)'
elif 'LapStartTime' in d and d.LapStartTime.notna().mean()>0.5: d['clock']=tsec(d.LapStartTime)+d.LapTime; src='LapStartTime+LapTime'
else:
    lt=d.LapTime.copy(); lt=lt.fillna(d.groupby(['rnd','LapNumber']).LapTime.transform('median')); d['clock']=lt.groupby([d.rnd,d.Driver]).cumsum(); src='cumulative LapTime (approx.)'
print("gap source:",src)
d=d.sort_values(['rnd','LapNumber','Position']); gp=d.groupby(['rnd','LapNumber'])
d['gap_ahead']=gp.clock.diff(); d.loc[(d.gap_ahead<=0)|(gp.Position.diff()!=1)|(d.gap_ahead>60),'gap_ahead']=np.nan
RES['gap_source']=src
print("gap-ahead quantiles (s) 5/25/50/75/95:",[round(float(x),2) for x in d.gap_ahead.quantile([.05,.25,.5,.75,.95])])
print(f"laps {len(d)}, valid green non-pit laps {int(d.green.sum())}, gap-ahead available on {d.gap_ahead.notna().mean()*100:.0f}% of laps")
RES['coverage']=dict(laps=int(len(d)),valid=int(d.green.sum()),gap_ahead_share=float(d.gap_ahead.notna().mean()))
v=d[d.green].copy(); n=v.groupby(['rnd','LapNumber']).LapTime.transform('count'); v['fm']=v.groupby(['rnd','LapNumber']).LapTime.transform('median'); v=v[n>=8]; v['fr']=v.LapTime-v.fm
BINS=[(0,0.5),(0.5,1.0),(1.0,2.0),(2.0,3.0)]
for k,(a,b) in enumerate(BINS): v[f'b{k}']=((v.gap_ahead>=a)&(v.gap_ahead<b)).astype(float)
for c in ('SOFT','MEDIUM','HARD'): v[f'age_{c}']=np.where(v.Compound==c,v.TyreLife,0.0)
v['sk']=v.rnd.astype(str)+'_'+v.Driver+'_'+v.Stint.astype(str); cnt=v.groupby('sk').fr.transform('count'); v=v[cnt>=8]
X=['age_SOFT','age_MEDIUM','age_HARD']+[f'b{k}' for k in range(4)]
Z=v[X+['fr']].copy(); Z=Z-Z.groupby(v.sk).transform('mean'); Z['rnd']=v.rnd.values
# per-race sufficient statistics (stint FE absorbed by demeaning) -> fast race-cluster bootstrap
st={}
for r,zz in Z.groupby('rnd'):
    A=zz[X].values; y_=zz.fr.values; st[r]=(A.T@A,A.T@y_)
R=np.array(sorted(st)); XtX=sum(st[r][0] for r in R); Xty=sum(st[r][1] for r in R); beta=np.linalg.solve(XtX+1e-9*np.eye(len(X)),Xty)
def bsolve(rs):
    A=sum(st[r][0] for r in rs); b=sum(st[r][1] for r in rs); return np.linalg.solve(A+1e-9*np.eye(len(X)),b)
rg=np.random.RandomState(0); BB=np.array([bsolve(rg.choice(R,len(R))) for _ in range(NB)])
names=['within 0.5 s','0.5-1 s','1-2 s','2-3 s']
print("\nS1  following penalty (s per lap vs >=3 s / free air), all years, race-cluster 95% CI:")
RES['S1_beta']={}
for k,nm in enumerate(names):
    lo,hi=np.percentile(BB[:,3+k],[2.5,97.5]); RES['S1_beta'][nm]=[float(beta[3+k]),float(lo),float(hi)]; print(f"   {nm:14s} {beta[3+k]:+.3f} s [{lo:+.3f},{hi:+.3f}]")
bb=np.clip(beta[3:],0,None)
# loss per car-race, 2023-26
w=v[v.Year>=2023].copy(); w['loss']=sum(w[f'b{k}']*bb[k] for k in range(4))
cr=w.groupby(['rnd','Driver','Team']).loss.sum().reset_index()
def boot_cr(df_,col,n=NB):
    rr=df_.rnd.values; idx={r:np.where(rr==r)[0] for r in np.unique(rr)}; U=np.array(list(idx)); o=[]; x=df_[col].values; r2=np.random.RandomState(1)
    for _ in range(n): o.append(x[np.concatenate([idx[r] for r in r2.choice(U,len(U))])].mean())
    return [float(np.percentile(o,2.5)),float(np.percentile(o,97.5))]
RES['S1_per_car_race']=dict(mean=float(cr.loss.mean()),ci=boot_cr(cr,'loss'),median=float(cr.loss.median()),n=int(len(cr)),share_laps_within_1s=float(((w.b0+w.b1)>0).mean()))
print(f"\nS1  following loss per car-race (2023-26): mean {cr.loss.mean():.2f} s {RES['S1_per_car_race']['ci']} | median {cr.loss.median():.2f} | n={len(cr)} | laps within 1 s: {RES['S1_per_car_race']['share_laps_within_1s']*100:.1f}%")
def team_tests(df_,col,label,id_):
    t=df_.assign(year=df_.rnd//100); tab=df_.groupby('Team')[col].agg(['mean','count']); tab=tab[tab['count']>=30].sort_values('mean')
    a=t[t.year<=2024].groupby('Team')[col].agg(['mean','count']); b=t[t.year>=2025].groupby('Team')[col].agg(['mean','count']); j=a.join(b,lsuffix='_a',rsuffix='_b',how='inner'); j=j[(j.count_a>=20)&(j.count_b>=20)]
    out={}
    if len(j)>=5: rho,p=spearmanr(j.mean_a,j.mean_b); out['persistence']=dict(n_teams=int(len(j)),spearman=float(rho),p=float(p)); print(f"{id_} {label}: team persistence 2023-24 vs 2025-26 Spearman {rho:+.2f}, p={p:.3f}, n={len(j)} teams")
    tt=df_[df_.Team.isin(tab.index)]; x=tt[col].values; m=x.mean()
    def eta(gv): gm=pd.Series(x).groupby(gv).transform('mean').values; return ((gm-m)**2).sum()/((x-m)**2).sum()
    e=eta(tt.Team.values); pr=[eta(np.random.RandomState(i).permutation(tt.Team.values)) for i in range(200)]; out['eta2']=dict(eta2=float(e),perm_mean=float(np.mean(pr)),perm_p95=float(np.percentile(pr,95)))
    print(f"{id_} {label}: team share of variance {e*100:.1f}% (chance mean {np.mean(pr)*100:.1f}%, 95th pct {np.percentile(pr,95)*100:.1f}%)")
    out['teams']={k_:float(r['mean']) for k_,r in tab.iterrows()}; print("   team means:",{k_:round(x_,2) for k_,x_ in out['teams'].items()})
    return out
RES['S1_team']=team_tests(cr,'loss','following loss per car-race','S1')
# ---- S2 pit-exit traffic
v2=d.copy(); v2=v2.merge(v[['rnd','Driver','LapNumber','fr']],on=['rnd','Driver','LapNumber'],how='left'); rows=[]
for (r,D,T_),gg in d.groupby(['rnd','Driver','Team']):
    if r//100<2023: continue
    gg=gg.sort_values('LapNumber'); st_=gg.Stint.values; ln=gg.LapNumber.values; ga=gg.gap_ahead.values; ok=gg.green.values
    for i in range(1,len(gg)-6):
        if st_[i]!=st_[i-1]:            # out-lap index i
            seg=slice(i+1,i+6); gs=ga[seg]; os=ok[seg]
            if np.isnan(gs).all(): continue
            loss=0.0; nb=0
            for gv,o in zip(gs,os):
                if not o or np.isnan(gv): continue
                for k,(a,b) in enumerate(BINS):
                    if a<=gv<b: loss+=bb[k]; nb+=1
            first=ga[i+1]; rows.append(dict(rnd=r,Driver=D,Team=T_,loss=loss,in_traffic=float((not np.isnan(first)) and first<1.0),laps_in_bins=nb))
ex=pd.DataFrame(rows)
if len(ex):
    RES['S2']=dict(n_stops=int(len(ex)),mean_loss_per_stop=float(ex.loss.mean()),ci=boot_cr(ex,'loss'),share_rejoin_within_1s=float(ex.in_traffic.mean()),ci_share=boot_cr(ex,'in_traffic'))
    print(f"\nS2  pit-exit: {len(ex)} stops | rejoin within 1 s of a car on lap 2 after the stop: {ex.in_traffic.mean()*100:.1f}% {RES['S2']['ci_share']} | following loss over 5 laps after the out-lap: mean {ex.loss.mean():.2f} s {RES['S2']['ci']} per stop")
    RES['S2_team']=team_tests(ex,'loss','pit-exit following loss per stop','S2')
print("\nCAUTION: observational; traffic exposure follows car pace and grid position. Team differences are not evidence of poor decisions.")
json.dump(RES,open(OUT,'w'),indent=1,default=float)
print("\n=== PASTE_BACK ==="); print(json.dumps(RES,indent=1,default=float))
