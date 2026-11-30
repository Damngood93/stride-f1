# STRIDE - DOES PHYSICS HELP WHERE THE DATA DON'T COVER THE CONDITIONS?  One pre-declared test, reported whatever it shows.
# Target S (remaining green excess pace, decision laps>=41). Arm A: stint-relative pace history + age + compound + lap. Arm B: A + physics (TrackTemp, AirTemp, thermal_ode_dT, thermal_ode_dW, temp_volatility_5, circuit_abrasiveness, age*TrackTemp).
# T1 standard: train<=2022 -> test 2023-26.  T2 extrapolation: train on rows with race-mean TrackTemp in the middle 60% of the <=2022 range, test 2023-26 rows in the outer 40% (hot or cold).  Metric: paired dR2 (B-A), race-cluster 95% CI.
# Pass = T2 dR2 CI lower > 0.   Variants tried: this one (disclose in paper).   Standalone: needs stride_features_v3_pathB.parquet.
import os, numpy as np, pandas as pd, lightgbm as lgb
PQ=next(p for p in ["/content/stride_features_v3_pathB.parquet",os.environ.get("PQ","stride_features_v3_pathB.parquet")] if os.path.exists(p))
cols=['Year','RoundNumber','Driver','LapNumber','Stint','TyreLife','Compound','DeltaToRep','is_sc','is_vsc','is_yellow','is_red','TrackTemp','AirTemp','thermal_ode_dT','thermal_ode_dW','temp_volatility_5','circuit_abrasiveness']
d=pd.read_parquet(PQ,columns=cols).sort_values(['Year','RoundNumber','Driver','LapNumber']).reset_index(drop=True); d['rnd']=d.Year*100+d.RoundNumber
g=d.groupby(['rnd','Driver']); pit=((d.Stint!=g.Stint.shift(1))&g.Stint.shift(1).notna())|((d.Stint!=g.Stint.shift(-1))&g.Stint.shift(-1).notna())
d['green']=((d.is_sc+d.is_vsc+d.is_yellow+d.is_red)==0)&d.DeltaToRep.notna()&~pit&(d.LapNumber>1)&d.Compound.isin(['SOFT','MEDIUM','HARD'])
d['sk']=d.rnd.astype(str)+'_'+d.Driver+'_'+d.Stint.astype(str); rows=[]
for sk,gg in d.groupby('sk'):
    gg=gg.reset_index(drop=True); gr=gg.green.values
    if gr.sum()<10: continue
    dd=gg.DeltaToRep.values.astype(float); base=np.median(dd[gr][:6]); ex=np.where(gr,np.clip(dd-base,0,None),0.); cs=np.cumsum(ex[::-1])[::-1]
    for i in range(6,len(gg)-1):
        if gg.LapNumber.values[i]<41 or not gr[i]: continue
        r=gg.iloc[i]
        rows.append(dict(rnd=int(gg.rnd.iloc[0]),year=int(gg.Year.iloc[0]),S=cs[i],age=r.TyreLife,cmp={'SOFT':0,'MEDIUM':1,'HARD':2}[gg.Compound.iloc[0]],lap=r.LapNumber,rec=dd[max(0,i-3):i].mean()-base,r5=dd[max(0,i-5):i].mean()-base,
            tt=r.TrackTemp,at=r.AirTemp,dT=r.thermal_ode_dT,dW=r.thermal_ode_dW,vol=r.temp_volatility_5,abr=r.circuit_abrasiveness,agett=r.TyreLife*r.TrackTemp))
R=pd.DataFrame(rows).dropna(); FA=['age','cmp','lap','rec','r5']; FB=FA+['tt','at','dT','dW','vol','abr','agett']
print(len(R),'rows'); R['rt']=R.groupby('rnd').tt.transform('mean')
def fit(tr,F): return lgb.LGBMRegressor(n_estimators=300,learning_rate=.05,num_leaves=15,min_child_samples=40,colsample_bytree=.8,random_state=0,verbose=-1).fit(tr[F],tr.S)
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
def cb(f,df_,n=1000):
    r=df_.rnd.values; U=np.unique(r); ix={u:np.where(r==u)[0] for u in U}; rg=np.random.RandomState(0); o=[]
    for _ in range(n): o.append(f(df_.iloc[np.concatenate([ix[u] for u in rg.choice(U,len(U))])]))
    return np.percentile(o,[2.5,97.5]).round(3)
def run(tr,te,name):
    te=te.assign(pa=fit(tr,FA).predict(te[FA]),pb=fit(tr,FB).predict(te[FB])); f=lambda x: r2(x.S,x.pb)-r2(x.S,x.pa)
    print(f"{name}: n_train {len(tr)} n_test {len(te)} races {te.rnd.nunique()} | R2 A {r2(te.S,te.pa):.3f} B {r2(te.S,te.pb):.3f} | dR2 {f(te):+.4f} {cb(f,te)}")
tr=R[R.year<=2022]; te=R[R.year>=2023]; run(tr,te,'T1 standard train<=2022 -> 2023-26')
lo,hi=tr.rt.quantile([.2,.8]); mid=tr[(tr.rt>=lo)&(tr.rt<=hi)]; out=te[(te.rt<lo)|(te.rt>hi)]; print(f"track-temp band for training {lo:.1f}-{hi:.1f} C; outer test rows {len(out)}")
run(mid,out,'T2 train mid-temp -> test hot/cold (outer 40%)')
out2=R[(R.rt<lo)|(R.rt>hi)]; out2=out2[out2.year>=2023]; run(tr[(tr.rt>=lo)&(tr.rt<=hi)],te[(te.rt>hi)],'T2b hot only'); run(tr[(tr.rt>=lo)&(tr.rt<=hi)],te[(te.rt<lo)],'T2c cold only')

# Variant 2 (declared AFTER seeing that trees cannot extrapolate): same arms with a model class that can, ridge on standardised features.  Disclose both variants.
from sklearn.linear_model import Ridge; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
def fitr(tr,F): return make_pipeline(StandardScaler(),Ridge(alpha=10.)).fit(tr[F],tr.S)
def runr(tr,te,name):
    te=te.assign(pa=fitr(tr,FA).predict(te[FA]),pb=fitr(tr,FB).predict(te[FB])); f=lambda x: r2(x.S,x.pb)-r2(x.S,x.pa)
    print(f"[ridge] {name}: R2 A {r2(te.S,te.pa):.3f} B {r2(te.S,te.pb):.3f} | dR2 {f(te):+.4f} {cb(f,te)}")
runr(tr,te,'T1 standard'); runr(mid,out,'T2 mid-temp -> hot/cold'); runr(mid,te[te.rt>hi],'T2b hot only'); runr(mid,te[te.rt<lo],'T2c cold only')
