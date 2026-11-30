# Ablation requested by reviewers: does the sequence-style result survive without tyre_set_prior_laps?
# 20 live features (+2 ODE rates), race-continuous 20-lap flat windows per driver-race, LightGBM, train<=2022, test 2023-26. Run: PQ=<parquet> python stride_ablate_priorlaps.py
import os,numpy as np,pandas as pd,lightgbm as lgb
from sklearn.metrics import roc_auc_score
PQ=os.environ.get("PQ","stride_features_v3_pathB.parquet"); K=20
df=pd.read_parquet(PQ).sort_values(['Year','RoundNumber','Driver','LapNumber']).reset_index(drop=True)
BASE=['compound_enc','LapTime','DeltaToRep','weather_risk_score','temp_volatility_5','driver_deg_rank_norm','TrackTemp','AirTemp','Rainfall','is_sc','is_vsc','is_yellow','is_red','laps_since_sc_end','wind_speed','humidity','gap_to_leader_s','tyre_set_prior_laps','circuit_abrasiveness','sc_deg_interaction','thermal_ode_dT','thermal_ode_dW']
g=df.groupby(['Year','RoundNumber','Driver'])
def build(feats):
    cols=[];names=[]
    for f in feats:
        for l in range(K):
            cols.append(g[f].shift(l).values.astype(np.float32)); names.append(f"{f}_l{l}")
    return np.column_stack(cols),names
y=df.cliff_label.values; tr=(df.Year<=2022).values; te=~tr
def run(feats,seed=0):
    X,_=build(feats); ok=~np.isnan(X[:,:K*len(feats):K]).any(1) if False else np.ones(len(X),bool)
    m=lgb.LGBMClassifier(n_estimators=400,learning_rate=.05,num_leaves=63,subsample=.8,subsample_freq=1,colsample_bytree=.5,random_state=seed,verbose=-1,n_jobs=2).fit(X[tr],y[tr])
    p=m.predict_proba(X[te])[:,1]; return roc_auc_score(y[te],p), {yy:roc_auc_score(y[te&(df.Year==yy).values][:0] if False else y[(df.Year==yy).values],m.predict_proba(X[(df.Year==yy).values])[:,1]) for yy in (2023,2024,2025,2026)}
print("tyre_set_prior_laps: min/max/mean",df.tyre_set_prior_laps.min(),df.tyre_set_prior_laps.max(),round(df.tyre_set_prior_laps.mean(),3),"; corr with TyreLife",round(df[['TyreLife','tyre_set_prior_laps']].corr().iloc[0,1],3))
for nm,f in (("all 22 features",BASE),("WITHOUT tyre_set_prior_laps",[b for b in BASE if b!='tyre_set_prior_laps'])):
    a,by=run(f); print(f"{nm:32s} test AUROC 2023-26 = {a:.4f}   per year "+"  ".join(f"{k}:{v:.4f}" for k,v in by.items()),flush=True)
# zero-padding check: same windows, but drop any row whose full K-lap window is not available (no padded/NaN history)
X,_=build(BASE); full=~np.isnan(X).any(1)
m=lgb.LGBMClassifier(n_estimators=400,learning_rate=.05,num_leaves=63,subsample=.8,subsample_freq=1,colsample_bytree=.5,random_state=0,verbose=-1,n_jobs=2).fit(X[tr&full],y[tr&full])
print(f"full-window rows only (no padding/NaN history): test AUROC = {roc_auc_score(y[te&full],m.predict_proba(X[te&full])[:,1]):.4f}  (n={int((te&full).sum())})")
