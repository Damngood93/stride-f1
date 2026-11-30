# STRIDE Stage 7 — try to IMPROVE the B4 model under the honest protocol (leave-RACE-out 5-fold + temporal 2023). ONE Colab cell, CPU, Drive mounted. ~15-20 min.
# Variants: (a) regularised trees (race-specific noise is the enemy), (b) drop tyre_age/cum_deg (their meaning shifts between races), (c) stint-structure features,
# (d) past-only field context (SC / track-evolution proxies).  All features use ONLY laps up to the current lap (no future information).
import sympy, sympy.logic.boolalg, json, re, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from pathlib import Path
from google.colab import drive; drive.mount('/content/drive')
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
DRIVE_DIR=Path('/content/drive/MyDrive/stride_phys_v2_output'); OUT='/content/stage7_results.json'; LABEL='will_cliff_in_5'; QUICK=False
df=pd.read_parquet(DRIVE_DIR/'main_df_b4.parquet')
ren={'Season':'year','Driver':'driver','LapNumber':'lap','roll10_mu_mean':'mu_deg_roll10_mean','roll10_mu_std':'mu_deg_roll10_std'}
for a,b in ren.items():
    if a in df.columns and b not in df.columns: df[b]=df[a]
df['race']=df['year'].astype(int).astype(str)+'_'+df['EventName'].astype(str)
df=df.dropna(subset=['mu_deg',LABEL]).sort_values(['race','driver','lap']).reset_index(drop=True)
print("rows",len(df),"races",df.race.nunique(),"label rate %.3f"%df[LABEL].mean())
B4=['mu_deg','mu_deg_lag1','mu_deg_lag2','mu_deg_lag3','mu_deg_roll10_mean','mu_deg_roll10_std','lap_time_fc','lap_time_fc_lag1','lap_time_fc_lag2','lap_time_fc_lag3','lap_time_vs_field','deg_rate_3','deg_rate_5','cum_deg','compound_enc','tyre_age']
# ---------- past-only engineered features
g=df.groupby(['race','driver','Stint'],sort=False)
df['laps_in_stint']=g.cumcount()
b5=g['lap_time_fc'].transform(lambda s: s.iloc[:5].median() if len(s)>=5 else np.nan); df['ltfc_rel_stint']=np.where(df.laps_in_stint>=5,df.lap_time_fc-b5,np.nan)
df['ltfc_accel']=df.lap_time_fc-2*df.lap_time_fc_lag1+df.lap_time_fc_lag2; df['ltfc_d1']=df.lap_time_fc-df.lap_time_fc_lag1; df['ltfc_d3']=df.lap_time_fc-df.lap_time_fc_lag3
df['vsfield_roll3']=df.groupby(['race','driver'],sort=False)['lap_time_vs_field'].transform(lambda s:s.rolling(3,min_periods=1).mean())
fm=df.groupby(['race','lap']).lap_time_fc.median().rename('fm').reset_index().sort_values(['race','lap'])
fm['fm_prev5']=fm.groupby('race')['fm'].transform(lambda s:s.shift(1).rolling(5,min_periods=2).median())
fm['field_slow']=fm.fm/fm.fm_prev5-1; fm['field_trend5']=fm.fm-fm.groupby('race')['fm'].shift(5)
fm['field_slow_l1']=fm.groupby('race')['field_slow'].shift(1)
df=df.merge(fm[['race','lap','field_slow','field_trend5','field_slow_l1']],on=['race','lap'],how='left')
STINT=['laps_in_stint','ltfc_rel_stint','ltfc_accel','ltfc_d1','ltfc_d3','vsfield_roll3']; FIELD=['field_slow','field_trend5','field_slow_l1']
NOAGE=[f for f in B4 if f not in ('tyre_age','cum_deg')]
FS={'F0 B4-16 (paper)':B4,'F1 B4 minus tyre_age,cum_deg':NOAGE,'F2 B4 + stint structure':B4+STINT,'F3 B4 + stint + field context':B4+STINT+FIELD,'F4 age-free + stint + field':NOAGE+[s for s in STINT if s!='laps_in_stint']+FIELD}
P_OLD=dict(n_estimators=800,learning_rate=0.05,num_leaves=63,max_depth=6,subsample=0.8,colsample_bytree=0.8)
P_REG=dict(n_estimators=300 if not QUICK else 60,learning_rate=0.05,num_leaves=15,max_depth=4,min_child_samples=200,subsample=0.7,subsample_freq=1,colsample_bytree=0.7,reg_lambda=10)
if QUICK: P_OLD['n_estimators']=60
yv=df[LABEL].values.astype(float); race=df.race.values; yr=df.year.values
def fit(X,y,P):
    pw=(1-y.mean())/(y.mean()+1e-6); return lgb.LGBMClassifier(scale_pos_weight=pw,random_state=42,n_jobs=-1,verbose=-1,**P).fit(X,y)
def per_race_auc(p,mask):
    out={}
    for r in np.unique(race[mask]):
        k=mask&(race==r)
        if 0<yv[k].mean()<1: out[r]=roc_auc_score(yv[k],p[k])
    return out
def boot(v,n=4000,seed=0):
    v=np.asarray(v,float); rg=np.random.RandomState(seed); b=[v[rg.randint(0,len(v),len(v))].mean() for _ in range(n)]; return float(np.percentile(b,2.5)),float(np.percentile(b,97.5))
folds=list(GroupKFold(n_splits=5).split(df,yv,groups=race)); RES={}; OOF={}
def run(name,cols,P,tag):
    X=df[cols].values.astype(np.float32); oof=np.zeros(len(df))
    for tr,te in folds: oof[te]=fit(X[tr],yv[tr],P).predict_proba(X[te])[:,1]
    tr=yr<2023; te=yr==2023; p23=np.zeros(len(df)); p23[te]=fit(X[tr],yv[tr],P).predict_proba(X[te])[:,1]
    pr=per_race_auc(oof,np.ones(len(df),bool)); pt=per_race_auc(p23,te)
    r=dict(features=name,params=tag,leave_race_out_pooled=float(roc_auc_score(yv,oof)),leave_race_out_per_race_mean=float(np.mean(list(pr.values()))),temporal2023_pooled=float(roc_auc_score(yv[te],p23[te])),temporal2023_per_race_mean=float(np.mean(list(pt.values()))),temporal2023_per_race_ci=boot(list(pt.values())),n_features=len(cols))
    RES[f"{name} | {tag}"]=r; OOF[f"{name} | {tag}"]=pr
    print(f"{name:34s} {tag:6s} leave-race-out pooled {r['leave_race_out_pooled']:.4f} (per-race mean {r['leave_race_out_per_race_mean']:.4f}) | temporal-2023 pooled {r['temporal2023_pooled']:.4f}, per-race mean {r['temporal2023_per_race_mean']:.4f} CI {np.round(r['temporal2023_per_race_ci'],3)}")
    json.dump(RES,open(OUT,'w'),indent=1,default=float)
run('F0 B4-16 (paper)',FS['F0 B4-16 (paper)'],P_OLD,'old')
for nm,cols in FS.items(): run(nm,cols,P_REG,'reg')
run('F3 B4 + stint + field context',FS['F3 B4 + stint + field context'],P_OLD,'old')
# ---------- paired comparison of every variant against the paper's baseline (per held-out race, leave-race-out)
base=OOF['F0 B4-16 (paper) | old']; ks=sorted(base); print("\npaired leave-race-out per-race AUROC difference vs paper baseline (races: %d):"%len(ks))
for k,pr in OOF.items():
    if k=='F0 B4-16 (paper) | old': continue
    d=np.array([pr[r]-base[r] for r in ks if r in pr]); RES[k]['paired_vs_baseline']=dict(mean=float(d.mean()),ci=boot(d),wins=int((d>0).sum()),n=len(d)); print(f"  {k:46s} {d.mean():+.4f} CI {np.round(boot(d),4)}  wins {int((d>0).sum())}/{len(d)}")
best=max(RES,key=lambda k:RES[k]['leave_race_out_pooled']); print("\nBEST by leave-race-out pooled AUROC:",best,RES[best]['leave_race_out_pooled'])
json.dump(RES,open(OUT,'w'),indent=1,default=float); print("\n=== PASTE_BACK (send me this block) ==="); print(json.dumps(RES,indent=1,default=float))
