# Where does tyre-related time go? Warm-up loss (first push laps after a stop) vs post-cliff exposure. Real data only. CPU, ~1 min.  Env: PQ, OUT
import os, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
PQ="/content/stride_features_v3_pathB.parquet" if os.path.exists("/content/stride_features_v3_pathB.parquet") else os.environ.get("PQ","stride_features_v3_pathB.parquet"); OUT=os.environ.get("OUT","/content/warmup_results.json"); THR=1.5
df=pd.read_parquet(PQ,columns=['Year','RoundNumber','Driver','Team','Stint','LapNumber','Compound','TyreLife','DeltaToRep','is_sc','is_vsc','is_yellow','is_red']); df['green']=((df.is_sc+df.is_vsc+df.is_yellow+df.is_red)==0)
def boot(vals,races,n=1500,seed=0):
    rg=np.random.RandomState(seed); R=np.unique(races); m={r:vals[races==r] for r in R}; o=[np.nanmean(np.concatenate([m[r] for r in rg.choice(R,len(R))])) for _ in range(n)]; return [float(np.percentile(o,2.5)),float(np.percentile(o,97.5))]
rows=[]
for (Y,Rd,D,S),g in df.groupby(['Year','RoundNumber','Driver','Stint']):
    g=g.sort_values('LapNumber').iloc[1:-1]; g=g[g.green]                       # drop out-lap / in-lap / non-green
    if len(g)<14: continue
    d=g.DeltaToRep.values.astype(float); base=np.median(d[:6]); ex=d-base
    # warm-up: mean excess of the first 3 push laps over the median of laps 4-8 (same tyres, a few laps later)
    ref=np.median(d[3:8]); warm=float(np.sum(d[:3]-ref)); 
    hit=np.where((ex[:-1]>THR)&(ex[1:]>THR))[0]; hit=hit[hit>=6]
    cliff=float(np.clip(ex,0,None)[hit[0]:].sum()) if len(hit) else 0.0
    rows.append(dict(year=Y,rnd=Y*100+Rd,team=str(g.Team.iloc[0]),comp=str(g.Compound.iloc[0]),warm=warm,cliff=cliff,has_cliff=len(hit)>0,n=len(g)))
t=pd.DataFrame(rows); print(f"stints {len(t)}"); res={}
print(f"\nWARM-UP LOSS (first 3 push laps vs laps 4-8): mean {t.warm.mean():+.2f}s  median {t.warm.median():+.2f}s | share of stints losing >1 s: {(t.warm>1).mean()*100:.0f}%")
print(f"CLIFF EXPOSURE per stint (all stints, 0 if no cliff): mean {t.cliff.mean():.2f}s  | among cliff stints {t[t.has_cliff].cliff.mean():.2f}s")
print(f"=> warm-up loss is {t.warm.mean()/max(t.cliff.mean(),1e-9)*100:.0f}% of the mean cliff exposure, and every stint pays it (cliff only {t.has_cliff.mean()*100:.0f}% of stints)")
print("\nBy compound (mean warm-up loss s, 95% race-cluster CI):")
for c,g in t.groupby('comp'):
    if len(g)>=60: ci=boot(g.warm.values,g.rnd.values); res[f'comp|{c}']=[float(g.warm.mean()),ci]; print(f" {c:13s} n={len(g):4d}  {g.warm.mean():+.2f}s [{ci[0]:+.2f},{ci[1]:+.2f}]")
print("\nBy team, 2023-26:"); tt=t[t.year>=2023]; tab=[]
for tm,g in tt.groupby('team'):
    if len(g)>=60: ci=boot(g.warm.values,g.rnd.values); tab.append((tm,len(g),g.warm.mean(),ci[0],ci[1]))
for r in sorted(tab,key=lambda r:-r[2]): print(f" {r[0]:18s} n={r[1]:4d}  {r[2]:+.2f}s [{r[3]:+.2f},{r[4]:+.2f}]")
res['team_warm']=tab
for lab,col in (('warm-up','warm'),('cliff exposure','cliff')):
    a=tt[tt.year<=2024].groupby('team')[col].mean(); b=tt[tt.year>=2025].groupby('team')[col].mean(); j=pd.concat([a,b],axis=1,keys=['a','b']).dropna(); rho,_=spearmanr(j.a,j.b)
    rg=np.random.RandomState(0); p=float(np.mean([abs(spearmanr(j.a,rg.permutation(j.b.values))[0])>=abs(rho) for _ in range(5000)])); gm=tt[col].mean(); eta=sum(len(g)*(g[col].mean()-gm)**2 for _,g in tt.groupby('team'))/np.sum((tt[col]-gm)**2)
    print(f"persistence of team {lab}: Spearman {rho:+.2f} (n={len(j)}, permutation p={p:.3f}) | team explains {eta*100:.1f}% of stint variance"); res[f'persist_{col}']=dict(rho=float(rho),p=p,eta2=float(eta))
# warm-up loss also by compound within team-year to separate "hard tyres are slow to warm" from team effects
tt=tt.copy(); tt['warm_rel']=tt.warm-tt.groupby('comp').warm.transform('mean'); a=tt[tt.year<=2024].groupby('team').warm_rel.mean(); b=tt[tt.year>=2025].groupby('team').warm_rel.mean(); j=pd.concat([a,b],axis=1,keys=['a','b']).dropna(); rho,_=spearmanr(j.a,j.b)
print(f"persistence of team warm-up after removing compound means: Spearman {rho:+.2f} (n={len(j)})"); res['persist_warm_compound_adj']=float(rho)
json.dump(res,open(OUT,'w'),indent=1,default=str)
