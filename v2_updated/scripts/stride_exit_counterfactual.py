# =====================================================================================================
# STRIDE — CLEAR-AIR EXIT COUNTERFACTUAL.  Do teams time pit stops to rejoin in clear air, and what would perfect hindsight timing be worth?
# For every green-flag stop in 2023-26 we shift the stop by k = -4..+4 laps (k!=0) holding the rest of the field fixed (what the other cars actually did), rebuild where the car would
# have rejoined from lap-end race clocks, and charge (i) the following loss at that exit (5 laps x the train-year penalty of the gap bin, estimated on <=2022) and (ii) the tyre cost of the shift
# from per-compound linear wear slopes (train <=2022):  later stop by k: sum_j s_old*(a+j) - s_new*sum_{j=N-k+1..N} j ;  earlier by m: s_new*sum_{j=N+1..N+m} j - s_old*sum_{j=a-m+1..a} j.
# Pit loss = that stop's own measured loss (in-lap+out-lap - 2x median of 3 green laps either side), so k=0 reproduces the actual exit.
# PRE-DECLARED QUESTIONS AND BARS (nothing else is added after seeing results):
#   H1  hindsight gain per stop = C(0) - min_k C(k), C = following loss + tyre cost x m.  Finding if the race-cluster 95% CI lower bound >= 0.5 s at m=1 AND the mean stays >0 at m=2.
#   H2  do teams already time stops for clear air?  D = T(0) - mean_{k!=0} T(k) (T = following loss at the exit).  D<0 with CI excluding 0 => teams avoid traffic; D~0 => stop timing ignores exit traffic.
# Caveats printed with results: hindsight; fixed field (others would react); linear tyre slopes understate wear near the cliff; safety-car/yellow windows excluded; NOT a policy gain.
# CPU ~3-6 min.   Run: !python /content/stride_exit_counterfactual.py    Paste back everything after '=== PASTE_BACK'.
# =====================================================================================================
import os, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
PQ="/content/stride_features_v3_pathB.parquet" if os.path.exists("/content/stride_features_v3_pathB.parquet") else os.environ.get("PQ","stride_features_v3_pathB.parquet")
OUT=os.environ.get("OUT","/content/exit_cf.json"); NB=int(os.environ.get("NB","500")); RES={}
cols=['Year','RoundNumber','Driver','Team','LapNumber','Stint','TyreLife','Compound','LapTime','DeltaToRep','Position','Time','is_sc','is_vsc','is_yellow','is_red']
d=pd.read_parquet(PQ,columns=cols).sort_values(['Year','RoundNumber','Driver','LapNumber']).reset_index(drop=True); d['rnd']=d.Year*100+d.RoundNumber
ts=lambda x: x.dt.total_seconds() if pd.api.types.is_timedelta64_dtype(x) else x.astype(float)
d['clock']=ts(d.Time); d['flag']=((d.is_sc+d.is_vsc+d.is_yellow+d.is_red)>0)
d=d[d.Compound.isin(['SOFT','MEDIUM','HARD'])|d.Compound.isna()].copy()
# --- train-year penalties and wear slopes (stint FE, tyre-age slope per compound, gap bins)
dd=d.sort_values(['rnd','LapNumber','Position']); gp=dd.groupby(['rnd','LapNumber']); dd['gap']=gp.clock.diff(); dd.loc[(dd.gap<=0)|(gp.Position.diff()!=1)|(dd.gap>60),'gap']=np.nan
d['gap']=dd.gap.reindex(d.index); d=d.sort_values(['rnd','Driver','LapNumber']); g=d.groupby(['rnd','Driver'])
pit=((d.Stint!=g.Stint.shift(1))&g.Stint.shift(1).notna())|((d.Stint!=g.Stint.shift(-1))&g.Stint.shift(-1).notna())
d['green']=(~d.flag)&d.DeltaToRep.notna()&~pit&(d.LapNumber>1)&d.Compound.notna()
BINS=[(0,.5),(.5,1),(1,2),(2,3)]
for k,(a,b) in enumerate(BINS): d[f'b{k}']=((d.gap>=a)&(d.gap<b)).astype(float)
d['sk']=d.rnd.astype(str)+'_'+d.Driver+'_'+d.Stint.astype(str)
v=d[d.green&(d.Year<=2022)].copy(); v=v[v.groupby('sk').DeltaToRep.transform('count')>=8]
for c in ('SOFT','MEDIUM','HARD'): v[f'a_{c}']=np.where(v.Compound==c,v.TyreLife,0.)
X=['a_SOFT','a_MEDIUM','a_HARD']+[f'b{k}' for k in range(4)]
Z=v[X+['DeltaToRep']]-v[X+['DeltaToRep']].groupby(v.sk).transform('mean'); beta=np.linalg.lstsq(Z[X].values,Z.DeltaToRep.values,rcond=None)[0]
SL=dict(zip(['SOFT','MEDIUM','HARD'],np.clip(beta[:3],0,None))); BB=np.clip(beta[3:],0,None)
RES['wear_slope_s_per_lap']={k:float(x) for k,x in SL.items()}; RES['gap_penalty']=dict(zip(['<0.5','0.5-1','1-2','2-3'],map(float,BB)))
print("wear slopes (s/lap per lap of age):",{k:round(x,4) for k,x in SL.items()},"| gap penalties:",{k:round(x,3) for k,x in RES['gap_penalty'].items()})
def pen(gap): return 0.0 if (gap is None or np.isnan(gap)) else next((BB[k] for k,(a,b) in enumerate(BINS) if a<=gap<b),0.0)
# --- field clocks per (race, lap)
FIELD={}
for (r,l),gg in d[d.clock.notna()].groupby(['rnd','LapNumber']): FIELD[(r,l)]=np.sort(gg.clock.values)
# --- stops
KS=[-4,-3,-2,-1,1,2,3,4]; rows=[]
for (r,D),gg in d.groupby(['rnd','Driver']):
    if r//100<2023: continue
    gg=gg.sort_values('LapNumber').reset_index(drop=True); ln=gg.LapNumber.values; stt=gg.Stint.values; lt=gg.LapTime.values.astype(float); cl=gg.clock.values; fl=gg.flag.values; cmp=gg.Compound.values; ty=gg.TyreLife.values.astype(float)
    nlaps=int(d[d.rnd==r].LapNumber.max()) if False else int(ln.max())
    for i in range(1,len(gg)-1):
        if stt[i+1]==stt[i] or i<6 or i+4>=len(gg): continue                      # i = in-lap (last lap of the stint)
        L=int(ln[i]); a=float(ty[i]); co=cmp[i]; cn=cmp[i+1]
        if co not in SL or cn not in SL: continue
        j=i+1
        while j<len(gg) and stt[j]==stt[i+1]: j+=1
        N=j-(i+1); st0=int(ln[np.where(stt==stt[i])[0][0]])
        w=slice(max(0,i-5),min(len(gg),i+8))
        if fl[w].any(): continue
        def med3(idx): x=lt[idx]; x=x[~np.isnan(x)]; return np.median(x) if len(x)>=2 else np.nan
        m_=(med3(slice(i-3,i))+med3(slice(i+3,i+6)))/2 if True else np.nan
        Lact=lt[i]+lt[i+1]-2*m_
        if not (8<Lact<40) or np.isnan(Lact): continue
        def clock_at(m):
            k_=np.where(ln==m)[0]; return cl[k_[0]] if len(k_) and not np.isnan(cl[k_[0]]) else np.nan
        def traffic(k):
            S=L+k; m=S+2; c=clock_at(m)
            if np.isnan(c) or (r,m) not in FIELD: return np.nan
            frac=0. if m<L else (.5 if m==L else 1.)
            own=c-Lact*frac+Lact; oth=FIELD[(r,m)]; oth=oth[(oth<own-1e-6)&(oth>own-60)]
            gap=own-oth.max() if len(oth) else np.nan
            return 5*pen(gap), gap
        def tyre(k):
            if k>0:
                if N-k<5: return np.nan
                return SL[co]*sum(a+j for j in range(1,k+1))-SL[cn]*sum(range(N-k+1,N+1))
            m_=-k
            if a-m_<5: return np.nan
            return SL[cn]*sum(range(N+1,N+m_+1))-SL[co]*sum(range(int(a)-m_+1,int(a)+1))
        t0=traffic(0)
        if isinstance(t0,float): continue
        rec=dict(rnd=r,year=r//100,Driver=D,Team=gg.Team.iloc[0],T0=t0[0],gap0=t0[1],within1=float((not np.isnan(t0[1])) and t0[1]<1.0))
        for k in KS:
            tr_=traffic(k); ty_=tyre(k)
            rec[f'T{k}']=np.nan if isinstance(tr_,float) or np.isnan(ty_) else tr_[0]; rec[f'Y{k}']=ty_
        rows.append(rec)
S=pd.DataFrame(rows); print(f"\nstops analysed (green window, valid exit): {len(S)} in {S.rnd.nunique()} races")
RES['n_stops']=int(len(S)); RES['n_races']=int(S.rnd.nunique())
Tm=S[[f'T{k}' for k in KS]].values; Ym=S[[f'Y{k}' for k in KS]].values; T0=S.T0.values[:,None]
def gain(mult):
    C=np.where(np.isnan(Tm),np.inf,Tm+mult*Ym); best=np.minimum(C.min(1),T0[:,0]); return T0[:,0]-best
def cbm(x,df_,n=NB,seed=0):
    r=df_.rnd.values; U=np.unique(r); ix={u:np.where(r==u)[0] for u in U}; rg=np.random.RandomState(seed); o=[]
    for _ in range(n): o.append(np.nanmean(x[np.concatenate([ix[u] for u in rg.choice(U,len(U))])]))
    return [float(np.percentile(o,2.5)),float(np.percentile(o,97.5))]
print("\nvalid alternatives per stop (mean):",round(float(np.isfinite(Tm).sum(1).mean()),1))
RES['H1']={}
for mult in (0,1,2):
    gn=gain(mult); RES['H1'][f'tyre_x{mult}']=dict(mean=float(gn.mean()),ci=cbm(gn,S),share_gt1s=float((gn>1).mean()),share_gt3s=float((gn>3).mean()),median=float(np.median(gn)))
    print(f"H1 hindsight exit-timing gain per stop, tyre cost x{mult}: mean {gn.mean():.2f} s {np.round(RES['H1'][f'tyre_x{mult}']['ci'],2)} | median {np.median(gn):.2f} | >1 s in {np.mean(gn>1)*100:.0f}% of stops, >3 s in {np.mean(gn>3)*100:.0f}%")
print("   compare: tyre-timing hindsight oracle +0.49..+1.02 s per STINT; exit traffic at the actual stop costs",round(float(S.T0.mean()),2),"s per stop")
# H2: do teams already avoid traffic?
alt=np.nanmean(Tm,axis=1); D_=S.T0.values-alt; ok=~np.isnan(D_); S2=S[ok]; D2=D_[ok]
RES['H2']=dict(mean_T_actual=float(S2.T0.mean()),mean_T_alternatives=float(np.nanmean(alt[ok])),D=float(D2.mean()),ci=cbm(D2,S2),n=int(ok.sum()),within1_actual=float(S2.within1.mean()))
print(f"\nH2 following loss at the exit: actual stop {S2.T0.mean():.2f} s vs average of alternative stop laps {np.nanmean(alt[ok]):.2f} s | D = {D2.mean():+.2f} s {np.round(RES['H2']['ci'],2)} (D<0 => teams already time for clear air)")
prof={k:float(np.nanmean(S[f'T{k}'])) for k in KS}; prof[0]=float(S.T0.mean()); RES['profile_T']=dict(sorted(prof.items()))
print("   mean exit following loss by shift k (laps):",{k:round(x,2) for k,x in sorted(prof.items())})
# teams: do some teams time better?  persistence of D
S2=S2.assign(D=D2); a=S2[S2.year<=2024].groupby('Team').D.agg(['mean','count']); b=S2[S2.year>=2025].groupby('Team').D.agg(['mean','count']); j=a.join(b,lsuffix='_a',rsuffix='_b',how='inner'); j=j[(j.count_a>=15)&(j.count_b>=15)]
if len(j)>=5: rho,p=spearmanr(j.mean_a,j.mean_b); RES['H2_team_persistence']=dict(n_teams=int(len(j)),spearman=float(rho),p=float(p)); print(f"   team persistence of D (2023-24 vs 2025-26): Spearman {rho:+.2f}, p={p:.3f}, n={len(j)} teams")
print("\nCAUTION: hindsight, fixed field, linear tyre slopes, green windows only; the gain is NOT an achievable policy gain.")
json.dump(RES,open(OUT,'w'),indent=1,default=float); print("\n=== PASTE_BACK ==="); print(json.dumps(RES,indent=1,default=float))
