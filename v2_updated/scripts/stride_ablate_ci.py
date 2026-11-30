# Race-cluster bootstrap CIs for the leakage ablation. PQ=<parquet> python stride_ablate_ci.py
import os,numpy as np,pandas as pd,lightgbm as lgb
from sklearn.metrics import roc_auc_score
PQ=os.environ["PQ"]; K=20; B=1000
df=pd.read_parquet(PQ).sort_values(['Year','RoundNumber','Driver','LapNumber']).reset_index(drop=True)
BASE=['compound_enc','LapTime','DeltaToRep','weather_risk_score','temp_volatility_5','driver_deg_rank_norm','TrackTemp','AirTemp','Rainfall','is_sc','is_vsc','is_yellow','is_red','laps_since_sc_end','wind_speed','humidity','gap_to_leader_s','tyre_set_prior_laps','circuit_abrasiveness','sc_deg_interaction','thermal_ode_dT','thermal_ode_dW']
g=df.groupby(['Year','RoundNumber','Driver'])
def build(feats): return np.column_stack([g[f].shift(l).values.astype(np.float32) for f in feats for l in range(K)])
y=df.cliff_label.values; tr=(df.Year<=2022).values; te=~tr
def fit(X,mask_tr,seed=0): return lgb.LGBMClassifier(n_estimators=400,learning_rate=.05,num_leaves=63,subsample=.8,subsample_freq=1,colsample_bytree=.5,random_state=seed,verbose=-1,n_jobs=2).fit(X[mask_tr],y[mask_tr])
XA=build(BASE); mA=fit(XA,tr); pA=mA.predict_proba(XA)[:,1]
XB=build([b for b in BASE if b!='tyre_set_prior_laps']); mB=fit(XB,tr); pB=mB.predict_proba(XB)[:,1]
full=~np.isnan(XA).any(1); mC=fit(XA,tr&full); pC=mC.predict_proba(XA)[:,1]
race=(df.Year.astype(str)+"-"+df.RoundNumber.astype(str)).values
idx_te=np.where(te)[0]; idx_fe=np.where(te&full)[0]
def groups(idx): 
    d={}; 
    for i in idx: d.setdefault(race[i],[]).append(i)
    return {k:np.array(v) for k,v in d.items()}
G1=groups(idx_te); G2=groups(idx_fe); k1=list(G1); k2=list(G2); rng=np.random.RandomState(0)
def auc(p,i): return roc_auc_score(y[i],p[i])
pt=dict(A=auc(pA,idx_te),B=auc(pB,idx_te),C=auc(pC,idx_fe)); bs=dict(A=[],B=[],D=[],C=[])
for b in range(B):
    s=rng.choice(len(k1),len(k1)); i=np.concatenate([G1[k1[j]] for j in s]); a=auc(pA,i); bb=auc(pB,i); bs['A'].append(a); bs['B'].append(bb); bs['D'].append(a-bb)
    s=rng.choice(len(k2),len(k2)); i=np.concatenate([G2[k2[j]] for j in s]); bs['C'].append(auc(pC,i))
q=lambda v:np.percentile(v,[2.5,97.5])
print(f"races in test: {len(k1)}")
print(f"All 22 features:            {pt['A']:.4f}  95% CI [{q(bs['A'])[0]:.4f}, {q(bs['A'])[1]:.4f}]")
print(f"Without tyre_set_prior_laps: {pt['B']:.4f}  95% CI [{q(bs['B'])[0]:.4f}, {q(bs['B'])[1]:.4f}]")
print(f"Difference (all - without):  {pt['A']-pt['B']:+.4f}  95% CI [{q(bs['D'])[0]:+.4f}, {q(bs['D'])[1]:+.4f}]")
print(f"Full-window rows only:       {pt['C']:.4f}  95% CI [{q(bs['C'])[0]:.4f}, {q(bs['C'])[1]:.4f}]  (races {len(k2)})")
