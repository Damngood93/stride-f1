# Seconds -> places.  How many finishing positions is the hindsight regret worth? Real data only (parquet), CPU, ~1 min.  UPPER BOUND: counterfactual assumes fresh tyres run at baseline pace and nobody else reacts.
# Final gaps come from summed lap times of lead-lap finishers (the parquet's gap_to_leader column is zero-filled and not used).   Env: PQ, OUT
import os, json, numpy as np, pandas as pd
PQ="/content/stride_features_v3_pathB.parquet" if os.path.exists("/content/stride_features_v3_pathB.parquet") else os.environ.get("PQ","stride_features_v3_pathB.parquet"); OUT=os.environ.get("OUT","/content/places_results.json"); THR=1.5; L=40
df=pd.read_parquet(PQ,columns=['Year','RoundNumber','Driver','Team','Stint','LapNumber','LapTime','DeltaToRep','is_sc','is_vsc','is_yellow','is_red']); df['green']=((df.is_sc+df.is_vsc+df.is_yellow+df.is_red)==0)
def boot(vals,races,n=1500,seed=0):
    rg=np.random.RandomState(seed); R=np.unique(races); m={r:vals[races==r] for r in R}; o=[np.mean(np.concatenate([m[r] for r in rg.choice(R,len(R))])) for _ in range(n)]; return [float(np.percentile(o,2.5)),float(np.percentile(o,97.5))]
# ---- hindsight regret per stint, decision laps only from race-lap index >= L (same convention as the oracle analysis)
reg={18.0:{},22.0:{}}
for (Y,Rd,D),gd in df.groupby(['Year','RoundNumber','Driver']):
    gd=gd.sort_values('LapNumber'); lap_idx=dict(zip(gd.LapNumber.values,range(len(gd))))
    for S,g0 in gd.groupby('Stint'):
        g=g0.iloc[1:-1]; g=g[g.green]
        if len(g)<12: continue
        d=g.DeltaToRep.values.astype(float); ln=g.LapNumber.values; base=np.median(d[:6]); exc=np.clip(d-base,0,None)
        ok=np.array([lap_idx[l]>=L for l in ln])
        if not ok.any(): continue
        j0=np.argmax(ok); cum=float(exc[j0:].sum())
        for pit in reg: reg[pit].setdefault((Y,Rd,D),0.0); reg[pit][(Y,Rd,D)]+=max(0.0,cum-pit)
# ---- final order and gaps among lead-lap finishers
rows=[]
for (Y,Rd),g in df.groupby(['Year','RoundNumber']):
    a=g.groupby('Driver').agg(laps=('LapNumber','max'),T=('LapTime','sum'),team=('Team','first')).reset_index(); lead=a.laps.max(); a=a[a.laps>=0.9*lead].sort_values(['laps','T'],ascending=[False,True]).reset_index(drop=True)   # classified (>=90% of race distance)
    if len(a)<10: continue
    for i,r in a.iterrows():
        same=a[(a.laps==r.laps)&(a.index<i)]                              # cars ahead on the same lap count (the only ones a time gain can reach)
        rows.append(dict(year=Y,rnd=Y*100+Rd,drv=r.Driver,team=r.team,pos=i+1,laps=int(r.laps),T=float(r['T']),gap_ahead=float(r['T']-same['T'].max()) if len(same) else np.inf))
f=pd.DataFrame(rows); f['key']=list(zip(f.year,f.rnd%100,f.drv))
print(f"{len(f)} classified finishes in {f.rnd.nunique()} races")
res={}
for pit in (18.0,22.0):
    f[f'reg{int(pit)}']=[reg[pit].get(k,0.0) for k in f.key]
t=f[f.year>=2023].copy(); print(f"test years 2023-26: {len(t)} driver-races | mean hindsight regret per driver-race: PIT18 {t.reg18.mean():.1f}s, PIT22 {t.reg22.mean():.1f}s")
# adjacent-gap distribution (points-paying fight vs whole field)
for lo,hi,lab in ((2,10,'P2-P10'),(2,20,'P2-P20')):
    gg=t[(t.pos>=lo)&(t.pos<=hi)].gap_ahead.values; gg=gg[np.isfinite(gg)]; res[f'gap|{lab}']={q:float(np.quantile(gg,q)) for q in (.1,.25,.5,.75,.9)}; print(f"gap to car ahead {lab}: "+", ".join(f"q{int(q*100)} {v:.1f}s" for q,v in res[f'gap|{lab}'].items()))
# places a car would gain if ONLY it recovered its regret: cars ahead whose final gap to it is below the regret (cars ahead on the lead lap)
def places(row,grp):
    ahead=grp[(grp.pos<row.pos)&(grp.laps==row.laps)]
    return {18:int((ahead['T'].values>row['T']-row.reg18).sum()),22:int((ahead['T'].values>row['T']-row.reg22).sum())}
P18=[];P22=[]
t=t.sort_values(['rnd','pos'])
for rnd_,grp in t.groupby('rnd',sort=False):
    for _,r in grp.iterrows():
        p=places(r,grp); P18.append(p[18]); P22.append(p[22])
t=t.sort_values(['rnd','pos']); t['places18']=P18; t['places22']=P22
for pit in (18,22):
    c=f'places{pit}'; ci=boot(t[c].values,t.rnd.values); share=(t[c]>=1).mean(); res[f'places|PIT{pit}']=dict(mean=float(t[c].mean()),ci=ci,share_gaining_at_least_one=float(share))
    print(f"PIT {pit}s: mean places a car would gain if it alone recovered its regret: {t[c].mean():.2f} [{ci[0]:.2f},{ci[1]:.2f}] | share of finishes that gain >=1 place: {share*100:.1f}%")
    top=t[t.pos<=10]; ci2=boot(top[c].values,top.rnd.values); print(f"   among the top-10 finishers: {top[c].mean():.2f} places [{ci2[0]:.2f},{ci2[1]:.2f}], {(top[c]>=1).mean()*100:.1f}% gain >=1")
    # team view: places per team-race (two cars), scaled by the share of regret an actual model recovers (~1/3 of oracle)
    tm=t.groupby(['team','rnd'])[c].sum().reset_index().groupby('team')[c].mean().sort_values(ascending=False); print("   places per team-race (hindsight upper bound):",{k:round(v,2) for k,v in tm.head(5).items()},"... lowest:",{k:round(v,2) for k,v in tm.tail(3).items()})
    print(f"   rough model-recoverable share (about one third of the oracle gain): ~{t[c].mean()/3:.2f} places per driver-race, ~{t[c].mean()*2/3:.2f} per team-race")
res['note']="UPPER BOUND, hindsight, only decision laps >= 41, other cars assumed not to react"
json.dump(res,open(OUT,'w'),indent=1,default=str)
