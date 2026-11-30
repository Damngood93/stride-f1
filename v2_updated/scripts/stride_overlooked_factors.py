# Three overlooked-factor tests on REAL stints: (1) do SC/VSC cautions rescue or tempt cliff stints, (2) does the compound / start compound predict cliff exposure, (3) which race conditions drive exposure.
# CPU only, ~1-2 min. Env: PQ, OUT.   Assumption in (1): a stop under SC/VSC costs CHEAP s instead of 18-22 s (sensitivity 8/11/14 s printed).
import os, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
PQ="/content/stride_features_v3_pathB.parquet" if os.path.exists("/content/stride_features_v3_pathB.parquet") else os.environ.get("PQ","stride_features_v3_pathB.parquet"); OUT=os.environ.get("OUT","/content/overlooked_results.json"); THR=1.5
df=pd.read_parquet(PQ,columns=['Year','RoundNumber','Driver','Team','Stint','LapNumber','Compound','TyreLife','TrackTemp','AirTemp','Rainfall','DeltaToRep','is_sc','is_vsc','is_yellow','is_red'])
df['green']=((df.is_sc+df.is_vsc+df.is_yellow+df.is_red)==0); df['caution']=(df.is_sc+df.is_vsc)>0
def boot(vals,races,n=1500,seed=0):
    rg=np.random.RandomState(seed); R=np.unique(races); m={r:vals[races==r] for r in R}; o=[np.mean(np.concatenate([m[r] for r in rg.choice(R,len(R))])) for _ in range(n)]; return [float(np.percentile(o,2.5)),float(np.percentile(o,97.5))]
rows=[]; res={}
nrace=df.groupby(['Year','RoundNumber','Driver']).LapNumber.max()
for (Y,Rd,D,S),g0 in df.groupby(['Year','RoundNumber','Driver','Stint']):
    g0=g0.sort_values('LapNumber'); 
    if len(g0)<14: continue
    stop_caution=bool(g0.caution.values[-2:].any())                                    # the team's stop (in-lap or the lap before) was under SC/VSC
    g=g0.iloc[1:-1]; gg=g[g.green]
    if len(gg)<12: continue
    d=gg.DeltaToRep.values.astype(float); ln=gg.LapNumber.values; base=np.median(d[:6]); ex=d-base; exc=np.clip(ex,0,None)
    hit=np.where((ex[:-1]>THR)&(ex[1:]>THR))[0]; hit=hit[hit>=6]; has=len(hit)>0; c=hit[0] if has else None
    expo=float(exc[c:].sum()) if has else 0.0
    onset_lap=int(ln[c]) if has else None; end_lap=int(g0.LapNumber.values[-1])
    # cautions between onset and the stop (excluding the stop's own in-lap)
    cw=g0[(g0.LapNumber>=onset_lap)&(g0.LapNumber<end_lap-1)&g0.caution] if has else g0.iloc[0:0]
    missed={}
    for cheap in (8.,11.,14.):
        v=0.0
        if has and len(cw)>0 and not stop_caution:
            la=int(cw.LapNumber.iloc[0]); after=exc[ln>la].sum(); v=max(0.0,float(after-cheap))   # hindsight: stop at the first caution lap in the window instead of the later green stop
        missed[cheap]=v
    rows.append(dict(year=Y,rnd=Y*100+Rd,drv=D,team=str(g0.Team.iloc[0]),stint=int(S),comp=str(g0.Compound.iloc[0]),has=has,expo=expo,stop_caution=stop_caution,caution_in_window=len(cw)>0,m8=missed[8.],m11=missed[11.],m14=missed[14.],
                     tt=float(g0.TrackTemp.mean()),at=float(g0.AirTemp.mean()),stintlen=len(g0),race_laps=int(nrace[(Y,Rd,D)])))
t=pd.DataFrame(rows); print(f"stints {len(t)} | with cliff {t.has.sum()} ({t.has.mean()*100:.1f}%)")
c=t[t.has]
print("\n=============== (1) SAFETY CARS / VSC ===============")
print(f"cliff stints whose team stop happened under SC/VSC: {c.stop_caution.mean()*100:.1f}%  (n={c.stop_caution.sum()})")
for lab,g in (('stop under caution',c[c.stop_caution]),('stop under green',c[~c.stop_caution])):
    ci=boot(g.expo.values,g.rnd.values); print(f"  exposure when {lab:20s}: mean {g.expo.mean():5.1f}s [{ci[0]:.1f},{ci[1]:.1f}] median {g.expo.median():.1f}s  n={len(g)}")
    res[f'exposure|{lab}']=[float(g.expo.mean()),ci]
cg=c[~c.stop_caution]; print(f"among cliff stints stopping under GREEN: a caution occurred between onset and the stop in {cg.caution_in_window.mean()*100:.1f}% (n={cg.caution_in_window.sum()}) -> a cheap stop was available but not taken")
for k,lab in (('m8','8 s'),('m11','11 s'),('m14','14 s')):
    all_=t[k].values; ci=boot(all_,t.rnd.values); on=c[k].values; print(f"  hindsight value of taking that cheap stop (cheap stop = {lab}): {all_.mean():.2f} s per stint over ALL stints [{ci[0]:.2f},{ci[1]:.2f}]  | {on.mean():.2f} s per cliff stint | positive in {(c[k]>0).mean()*100:.1f}% of cliff stints")
    res[f'missed_cheap_stop|{lab}']=dict(all=float(all_.mean()),ci=ci,per_cliff=float(on.mean()))
print("  (compare: hindsight regret of an extra GREEN stop at 18 s was ~1.5 s/stint on the test years — see team-regret script)")
print("\n=============== (2) COMPOUND ===============")
t['expo_rd']=t.expo-t.groupby('rnd').expo.transform('mean')                          # remove race-level conditions
for cp,g in t.groupby('comp'):
    if len(g)>=80: ci=boot(g.expo_rd.values,g.rnd.values); print(f" {cp:13s} n={len(g):4d} cliff rate {g.has.mean()*100:4.1f}% | mean exposure {g.expo.mean():5.2f}s | race-adjusted {g.expo_rd.mean():+.2f}s [{ci[0]:+.2f},{ci[1]:+.2f}]"); res[f'comp|{cp}']=dict(rate=float(g.has.mean()),adj=float(g.expo_rd.mean()),ci=ci)
first=t[t.stint==t.groupby(['rnd','drv']).stint.transform('min')][['rnd','drv','comp']].rename(columns={'comp':'start'})
later=t.merge(first,on=['rnd','drv']); later=later[later.stint>later.groupby(['rnd','drv']).stint.transform('min')]
print("later stints, grouped by the compound the driver STARTED the race on (race-adjusted exposure):")
for sc,g in later.groupby('start'):
    if len(g)>=80: ci=boot(g.expo_rd.values,g.rnd.values); print(f"  started {sc:13s} n={len(g):4d}  {g.expo_rd.mean():+.2f}s [{ci[0]:+.2f},{ci[1]:+.2f}]")
tot=t.groupby(['rnd','drv']).agg(total=('expo','sum'),n=('expo','size'),team=('team','first')).reset_index(); tot['tot_rd']=tot.total-tot.groupby('rnd').total.transform('mean')
tot=tot.merge(first,on=['rnd','drv']); print("whole-race total exposure by starting compound (race-adjusted):")
for sc,g in tot.groupby('start'):
    if len(g)>=60: ci=boot(g.tot_rd.values,g.rnd.values); print(f"  {sc:13s} n={len(g):4d}  {g.tot_rd.mean():+.2f}s [{ci[0]:+.2f},{ci[1]:+.2f}]")
print("\n=============== (3) RACE CONDITIONS ===============")
rc=t.groupby('rnd').agg(expo=('expo','mean'),rate=('has','mean'),tt=('tt','mean'),at=('at','mean'),race_laps=('race_laps','mean'),stintlen=('stintlen','mean'),n=('expo','size'),year=('year','first'),caut=('caution_in_window','mean')).reset_index(); rc=rc[rc.n>=12]
print(f"races {len(rc)}: mean exposure per stint ranges {rc.expo.min():.1f}-{rc.expo.max():.1f}s (10th-90th pct {rc.expo.quantile(.1):.1f}-{rc.expo.quantile(.9):.1f}s)")
for col,lab in (('tt','track temperature'),('at','air temperature'),('stintlen','mean stint length'),('race_laps','race length')):
    r,p=spearmanr(rc[col],rc.expo); print(f"  exposure vs {lab:20s}: Spearman {r:+.2f} (p={p:.3f}, n={len(rc)} races)"); res[f'race|{col}']=[float(r),float(p)]
# team x race-condition interaction: does a team's relative exposure depend on how hot / long the race is?
t['hot']=t.tt>t.groupby('year').tt.transform('median'); tab=[]
for tm,g in t[t.year>=2023].groupby('team'):
    if len(g)>=100: h=g[g.hot].expo_rd.mean(); co=g[~g.hot].expo_rd.mean(); tab.append((tm,float(h),float(co)))
if len(tab)>=5:
    r,p=spearmanr([a[1] for a in tab],[a[2] for a in tab]); print(f"  team ranking in hot vs cool races (race-adjusted exposure): Spearman {r:+.2f} (p={p:.3f}, {len(tab)} teams)  -> {'team ranking is stable across conditions' if r>0.6 else 'team ranking changes with conditions'}")
json.dump(res,open(OUT,'w'),indent=1,default=str)
print("\n=============== (2b) COMPOUND vs STINT LENGTH (is 'hard = more exposure' just 'hard stints run longer'?) ===============")
t['len_bin']=pd.cut(t.stintlen,[0,20,28,36,100],labels=['<=20','21-28','29-36','37+'])
for lb,g in t.groupby('len_bin',observed=True):
    s=[]
    for cp in ('SOFT','MEDIUM','HARD'):
        h=g[g.comp==cp]
        if len(h)>=40: s.append(f"{cp}: n={len(h)} cliff {h.has.mean()*100:.0f}% exp {h.expo.mean():.1f}s")
    print(f" stint length {lb:6s} | "+" | ".join(s))
print(" mean stint length by compound:",{cp:round(t[t.comp==cp].stintlen.mean(),1) for cp in ('SOFT','MEDIUM','HARD')})
