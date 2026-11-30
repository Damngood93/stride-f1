# =====================================================================================================
# STRIDE - THE ABSTRACT'S OWN METHOD TERMS, TESTED ON THE OBSERVABLE SEVERITY TARGET.  Real data, one pass, reported whatever it shows.
# Target S (remaining green excess pace, decision laps>=41).  Baseline arm A: LightGBM on stint-relative pace history + age + compound + lap (R2 ~0.4 on frozen features).  Train<=2022 -> test 2023-26.  Race-cluster 95% CI on paired dR2 vs A.
#  M1 monotonic constraints: LightGBM with monotone_constraints (+) on age, rec, r5 (remaining loss does not fall as the tyre gets older or the current excess grows).
#  M2 compound-specific Gaussian-process prior: for each compound, a GP (RBF+White) fitted on TRAIN stints' excess pace vs tyre age; its prior mean and slope at the current age are added to A as features.
#  M3 Monte-Carlo dropout: a small MLP (2x64, dropout 0.2) on A's features, 50 stochastic passes; reports R2 vs A and the coverage of its 80% predictive interval on the test set.
# Variants: exactly these three (disclose).   CPU ~5-10 min.   Standalone: needs stride_features_v3_pathB.parquet.   Run: !python /content/stride_old_methods.py
# =====================================================================================================
import os, json, numpy as np, pandas as pd, lightgbm as lgb, torch
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
PQ=next(p for p in ["/content/stride_features_v3_pathB.parquet",os.environ.get("PQ","stride_features_v3_pathB.parquet")] if os.path.exists(p)); RES={}
cols=['Year','RoundNumber','Driver','LapNumber','Stint','TyreLife','Compound','DeltaToRep','is_sc','is_vsc','is_yellow','is_red']
d=pd.read_parquet(PQ,columns=cols).sort_values(['Year','RoundNumber','Driver','LapNumber']).reset_index(drop=True); d['rnd']=d.Year*100+d.RoundNumber
g=d.groupby(['rnd','Driver']); pit=((d.Stint!=g.Stint.shift(1))&g.Stint.shift(1).notna())|((d.Stint!=g.Stint.shift(-1))&g.Stint.shift(-1).notna())
d['green']=((d.is_sc+d.is_vsc+d.is_yellow+d.is_red)==0)&d.DeltaToRep.notna()&~pit&(d.LapNumber>1)&d.Compound.isin(['SOFT','MEDIUM','HARD'])
d['sk']=d.rnd.astype(str)+'_'+d.Driver+'_'+d.Stint.astype(str); rows=[]; gp_pts=[]
for sk,gg in d.groupby('sk'):
    gg=gg.reset_index(drop=True); gr=gg.green.values
    if gr.sum()<10: continue
    dd=gg.DeltaToRep.values.astype(float); base=np.median(dd[gr][:6]); ex=np.where(gr,np.clip(dd-base,0,None),0.); cs=np.cumsum(ex[::-1])[::-1]; tl=gg.TyreLife.values.astype(float); cmp=gg.Compound.iloc[0]
    if gg.Year.iloc[0]<=2022:
        for i in range(len(gg)):
            if gr[i]: gp_pts.append((cmp,tl[i],ex[i]))
    for i in range(6,len(gg)-1):
        if gg.LapNumber.values[i]<41 or not gr[i]: continue
        rows.append(dict(rnd=int(gg.rnd.iloc[0]),year=int(gg.Year.iloc[0]),S=cs[i],age=tl[i],cn={'SOFT':0,'MEDIUM':1,'HARD':2}[cmp],cmp=cmp,lap=gg.LapNumber.values[i],rec=dd[max(0,i-3):i].mean()-base,r5=dd[max(0,i-5):i].mean()-base))
R=pd.DataFrame(rows).dropna(); FA=['age','cn','lap','rec','r5']; tr=R[R.year<=2022].copy(); te=R[R.year>=2023].copy(); print(len(tr),'train',len(te),'test rows')
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
def cb(f,df_,n=1000):
    r=df_.rnd.values; U=np.unique(r); ix={u:np.where(r==u)[0] for u in U}; rg=np.random.RandomState(0); o=[]
    for _ in range(n): o.append(f(df_.iloc[np.concatenate([ix[u] for u in rg.choice(U,len(U))])]))
    return np.percentile(o,[2.5,97.5]).round(3).tolist()
P=dict(n_estimators=300,learning_rate=.05,num_leaves=15,min_child_samples=40,colsample_bytree=.8,random_state=0,verbose=-1)
pa=lgb.LGBMRegressor(**P).fit(tr[FA],tr.S).predict(te[FA]); te['pa']=pa; print(f"A baseline R2 {r2(te.S,pa):.3f}"); RES['A_r2']=float(r2(te.S,pa))
def report(name,pb,extra=''):
    t=te.assign(pb=pb); f=lambda x: r2(x.S,x.pb)-r2(x.S,x.pa); v=float(f(t)); ci=cb(f,t); RES[name]=dict(r2=float(r2(te.S,pb)),dR2=v,ci=ci)
    print(f"{name}: R2 {r2(te.S,pb):.3f} | dR2 vs A {v:+.4f} {ci} {extra}")
# M1
mc=[1 if c in ('age','rec','r5') else 0 for c in FA]
pm=lgb.LGBMRegressor(**P,monotone_constraints=mc).fit(tr[FA],tr.S).predict(te[FA]); report('M1 monotonic',pm)
# M2
G=pd.DataFrame(gp_pts,columns=['cmp','age','ex']); gps={}
for c in ('SOFT','MEDIUM','HARD'):
    s=G[G.cmp==c].sample(min(1500,(G.cmp==c).sum()),random_state=0)
    gps[c]=GPR(C(1.)*RBF(10.)+WhiteKernel(.5),normalize_y=True,random_state=0).fit(s[['age']].values,s.ex.values)
def gpf(df_):
    m=np.zeros(len(df_)); sl=np.zeros(len(df_))
    for c in gps:
        k=(df_.cmp==c).values
        if k.any():
            a=df_.age.values[k][:,None]; m[k]=gps[c].predict(a); sl[k]=(gps[c].predict(a+1)-gps[c].predict(a-1))/2
    return np.c_[m,sl]
trg=tr.copy(); teg=te.copy(); trg[['gp_m','gp_s']]=gpf(tr); teg[['gp_m','gp_s']]=gpf(te); FG=FA+['gp_m','gp_s']
pg=lgb.LGBMRegressor(**P).fit(trg[FG],trg.S).predict(teg[FG]); report('M2 compound GP prior',pg)
# M3
torch.manual_seed(0); mu,sd=tr[FA].mean(),tr[FA].std()+1e-9; Xt=torch.tensor(((tr[FA]-mu)/sd).values,dtype=torch.float32); yt=torch.tensor(tr.S.values,dtype=torch.float32)[:,None]; Xe=torch.tensor(((te[FA]-mu)/sd).values,dtype=torch.float32)
net=torch.nn.Sequential(torch.nn.Linear(len(FA),64),torch.nn.ReLU(),torch.nn.Dropout(.2),torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Dropout(.2),torch.nn.Linear(64,1)); opt=torch.optim.Adam(net.parameters(),1e-3,weight_decay=1e-4)
for ep in range(60):
    net.train(); perm=torch.randperm(len(Xt))
    for i in range(0,len(Xt),256):
        b=perm[i:i+256]; opt.zero_grad(); torch.nn.functional.smooth_l1_loss(net(Xt[b]),yt[b]).backward(); opt.step()
net.train(); draws=np.stack([net(Xe).detach().numpy()[:,0] for _ in range(50)]); pm_=draws.mean(0); lo,hi=np.percentile(draws,[10,90],axis=0)
cov=float(((te.S.values>=lo)&(te.S.values<=hi)).mean()); RES['M3_cov80']=cov; report('M3 MC-dropout MLP',pm_,f'| 80% interval coverage {cov:.2f} (nominal 0.80), mean width {float((hi-lo).mean()):.1f} s')
json.dump(RES,open(os.environ.get('OUT','/content/old_methods.json'),'w'),indent=1); print('\\n=== PASTE_BACK ==='); print(json.dumps(RES,indent=1))
