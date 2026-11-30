# =====================================================================================================
# STRIDE — SIDE ANALYSIS: where else do teams lose race time?  Pit-stop execution (slow stops) next to tyre-timing regret.  CPU only, ~1 min.
# Reads stride_features_v3_pathB.parquet (same file as the other scripts). Run: !python /content/stride_other_losses.py    (paste back everything after '=== PASTE_BACK')
# Stop loss = in-lap + out-lap minus 2x median of 3 green laps either side (same definition as the per-race pit-loss script; green-flag stops only, 8-40 s).
# Race effect removed: excess = loss - race median. Exploratory: includes pit-box position, traffic on the out-lap and compound effects, so team differences are an upper bound on execution differences.
# =====================================================================================================
import os, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
PQ="/content/stride_features_v3_pathB.parquet" if os.path.exists("/content/stride_features_v3_pathB.parquet") else os.environ.get("PQ","stride_features_v3_pathB.parquet")
OUT=os.environ.get("OUT","/content/other_losses.json"); RES={}
df=pd.read_parquet(PQ,columns=['Year','RoundNumber','Driver','Team','LapNumber','Stint','LapTime','is_sc','is_vsc','is_yellow','is_red'])
d=df.copy(); d['green']=((d.is_sc+d.is_vsc+d.is_yellow+d.is_red)==0); rows=[]
for (Y,Rd,D),g in d.groupby(['Year','RoundNumber','Driver']):
    g=g.sort_values('LapNumber'); ln=g.LapNumber.values; st=g.Stint.values; lt=g.LapTime.values.astype(float); gr=g.green.values; tm=g.Team.values; idx={int(l):i for i,l in enumerate(ln)}
    for i in range(len(g)-1):
        if st[i+1]==st[i] or int(ln[i+1])!=int(ln[i])+1: continue
        nb=[]
        for off in (-3,-2,-1,2,3,4):
            j=idx.get(int(ln[i])+off)
            if j is not None and gr[j] and not np.isnan(lt[j]) and st[j]==(st[i] if off<0 else st[i+1]): nb.append(lt[j])
        if len(nb)<4 or not (gr[i] and gr[i+1]) or np.isnan(lt[i]) or np.isnan(lt[i+1]): continue
        loss=lt[i]+lt[i+1]-2*float(np.median(nb))
        if 8<loss<40: rows.append((int(Y),int(Y*100+Rd),D,str(tm[i]),float(loss)))
S=pd.DataFrame(rows,columns=['year','rnd','drv','team','loss'])
print(f"stops used: {len(S)} in {S.rnd.nunique()} races, {S.team.nunique()} team names")
S['race_med']=S.groupby('rnd').loss.transform('median'); S['ex']=S.loss-S.race_med
T=S[S.year>=2023].copy(); RES['n_stops_2023_26']=int(len(T))
def cboot(f,races,n=1000,seed=0):
    rg=np.random.RandomState(seed); R=np.unique(races); idx={r:np.where(races==r)[0] for r in R}; o=[]
    for _ in range(n):
        ii=np.concatenate([idx[r] for r in rg.choice(R,len(R))]); o.append(f(ii))
    return [float(np.nanpercentile(o,2.5)),float(np.nanpercentile(o,97.5))]
# ---- field-level: how much time do slow stops cost?
sd=float(T.ex.std()); ex=T.ex.values; rr=T.rnd.values
RES['field']=dict(sd_excess_s=sd,share_over_2s=float((ex>2).mean()),share_over_3s=float((ex>3).mean()),share_over_5s=float((ex>5).mean()),
                  mean_positive_excess_s=float(np.clip(ex,0,None).mean()),mean_positive_excess_ci=cboot(lambda ii:np.clip(ex[ii],0,None).mean(),rr))
dr=T.groupby(['rnd','drv']).ex.apply(lambda x:np.clip(x.values,0,None).sum()).reset_index(name='tax'); dr['rn']=dr.rnd
RES['per_driver_race']=dict(n=int(len(dr)),mean_s=float(dr.tax.mean()),ci=cboot(lambda ii:dr.tax.values[ii].mean(),dr.rn.values),median=float(dr.tax.median()))
print(f"2023-26: stops {len(T)} | SD of excess {sd:.2f} s | share >2 s {RES['field']['share_over_2s']*100:.1f}%  >3 s {RES['field']['share_over_3s']*100:.1f}%  >5 s {RES['field']['share_over_5s']*100:.1f}%")
RES['field']['share_faster_than_3s']=float((ex<-3).mean()); RES['field']['skew']=float(pd.Series(ex).skew()); print(f"share of stops FASTER than the race median by >3 s: {RES['field']['share_faster_than_3s']*100:.1f}% | skewness {RES['field']['skew']:.2f} (a pure symmetric spread would give ~equal tails)")
print(f"time lost to stops slower than the race median, per driver-race: mean {dr.tax.mean():.2f} s [{RES['per_driver_race']['ci'][0]:.2f},{RES['per_driver_race']['ci'][1]:.2f}] (median {dr.tax.median():.2f}); n={len(dr)}")
print("compare: tyre-timing hindsight regret per driver-race 1.5 s (22 s pit loss, uncorrected UPPER bound) and oracle +0.49..+1.02 s per stint")
# ---- team differences
def cb_arr(x,races,n=500,seed=0):
    rg=np.random.RandomState(seed); R=np.unique(races); idx={r:np.where(races==r)[0] for r in R}; o=[]
    for _ in range(n):
        ii=np.concatenate([idx[r] for r in rg.choice(R,len(R))]); o.append(x[ii].mean())
    return [float(np.percentile(o,2.5)),float(np.percentile(o,97.5))]
tab=[]
for tname,gg in T.groupby('team'):
    if len(gg)<30: continue
    tab.append(dict(team=tname,n=int(len(gg)),mean_excess=float(gg.ex.mean()),median=float(gg.ex.median()),ci=cb_arr(gg.ex.values,gg.rnd.values)))
tab=sorted(tab,key=lambda x:x['mean_excess']); RES['teams']=tab
print("\nteam mean stop excess vs race median (s), 2023-26, n>=30 stops (95% race-cluster CI):")
for r in tab: print(f"   {r['team']:22s} n {r['n']:4d} | mean {r['mean_excess']:+.2f} [{r['ci'][0]:+.2f},{r['ci'][1]:+.2f}] | median {r['median']:+.2f}")
# ---- persistence across periods (team ranking in 2023-24 vs 2025-26)
a=T[T.year<=2024].groupby('team').ex.agg(['mean','count']); b=T[T.year>=2025].groupby('team').ex.agg(['mean','count']); j=a.join(b,lsuffix='_a',rsuffix='_b',how='inner'); j=j[(j.count_a>=20)&(j.count_b>=20)]
if len(j)>=5:
    rho,p=spearmanr(j.mean_a,j.mean_b); RES['persistence']=dict(n_teams=int(len(j)),spearman=float(rho),p=float(p)); print(f"\npersistence 2023-24 vs 2025-26 (team mean excess): Spearman {rho:+.2f}, p={p:.3f}, n={len(j)} teams")
# ---- team share of variance vs chance
def eta2(x,g): 
    m=x.mean(); gm=pd.Series(x).groupby(g).transform('mean').values; return ((gm-m)**2).sum()/((x-m)**2).sum()
Tt=T[T.team.isin([r['team'] for r in tab])]; e=eta2(Tt.ex.values,Tt.team.values); rg=np.random.RandomState(0); perm=[eta2(Tt.ex.values,rg.permutation(Tt.team.values)) for _ in range(200)]
RES['team_eta2']=dict(eta2=float(e),perm_mean=float(np.mean(perm)),perm_p95=float(np.percentile(perm,95))); print(f"team share of stop-excess variance {e*100:.1f}% (chance mean {np.mean(perm)*100:.1f}%, 95th pct {np.percentile(perm,95)*100:.1f}%)")
# ---- by year
by={int(y):dict(n=int(len(x)),sd=float(x.ex.std()),share_over_3s=float((x.ex>3).mean()),mean_pos=float(np.clip(x.ex.values,0,None).mean())) for y,x in S.groupby('year')}; RES['by_year']=by
print("\nby year (all stops): ",{y:(v['n'],round(v['sd'],2),round(v['share_over_3s']*100,1)) for y,v in by.items()},"(n, SD of excess, % >3 s)")
json.dump(RES,open(OUT,'w'),indent=1,default=float)
print("\n=== PASTE_BACK ==="); print(json.dumps(RES,indent=1,default=float))
