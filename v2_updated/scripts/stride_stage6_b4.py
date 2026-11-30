# STRIDE Stage 6 — re-verify the B4 pipeline (physical label will_cliff_in_5) from main_df_b4.parquet on Drive. ONE Colab cell, CPU is fine.
#  (1) temporal holdout 2023 (+per-circuit mean)  (2) leave-constructor-out with CI  (3) leave-year-out  (4) CONTROLS: persistence baselines & tyre-age-only
import sympy, sympy.logic.boolalg, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from pathlib import Path
from google.colab import drive; drive.mount('/content/drive')
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb
DRIVE_DIR=Path('/content/drive/MyDrive/stride_phys_v2_output'); OUT='/content/stage6_results.json'; LABEL='will_cliff_in_5'; QUICK=False
NEST=60 if QUICK else 800
B4_FEATURES=['mu_deg','mu_deg_lag1','mu_deg_lag2','mu_deg_lag3','mu_deg_roll10_mean','mu_deg_roll10_std','lap_time_fc','lap_time_fc_lag1','lap_time_fc_lag2','lap_time_fc_lag3','lap_time_vs_field','deg_rate_3','deg_rate_5','cum_deg','compound_enc','tyre_age']
DRIVER_TEAM = {
    # 2018
    ('HAM',2018):'Mercedes',('BOT',2018):'Mercedes',
    ('VET',2018):'Ferrari',('RAI',2018):'Ferrari',
    ('VER',2018):'Red Bull',('RIC',2018):'Red Bull',
    ('SAI',2018):'Renault',('HUL',2018):'Renault',
    ('OCO',2018):'Force India',('PER',2018):'Force India',
    ('ALO',2018):'McLaren',('VAN',2018):'McLaren',
    ('GRO',2018):'Haas',('MAG',2018):'Haas',
    ('LEC',2018):'Sauber',('ERI',2018):'Sauber',
    ('GAS',2018):'Toro Rosso',('HAR',2018):'Toro Rosso',
    ('SIR',2018):'Williams',('STR',2018):'Williams',('LAT',2018):'Williams',
    # 2019
    ('HAM',2019):'Mercedes',('BOT',2019):'Mercedes',
    ('VET',2019):'Ferrari',('LEC',2019):'Ferrari',
    ('VER',2019):'Red Bull',('GAS',2019):'Red Bull',
    ('RIC',2019):'Renault',('HUL',2019):'Renault',
    ('PER',2019):'Racing Point',('STR',2019):'Racing Point',
    ('SAI',2019):'McLaren',('NOR',2019):'McLaren',
    ('GRO',2019):'Haas',('MAG',2019):'Haas',
    ('KVY',2019):'AlphaTauri',('ALB',2019):'AlphaTauri',
    ('KUB',2019):'Williams',('RUS',2019):'Williams',
    ('RAI',2019):'Alfa Romeo',('GIO',2019):'Alfa Romeo',
    # 2020
    ('HAM',2020):'Mercedes',('BOT',2020):'Mercedes',
    ('VET',2020):'Ferrari',('LEC',2020):'Ferrari',
    ('VER',2020):'Red Bull',('ALB',2020):'Red Bull',
    ('RIC',2020):'Renault',('OCO',2020):'Renault',
    ('PER',2020):'Racing Point',('STR',2020):'Racing Point',
    ('SAI',2020):'McLaren',('NOR',2020):'McLaren',
    ('GRO',2020):'Haas',('MAG',2020):'Haas',
    ('KVY',2020):'AlphaTauri',('GAS',2020):'AlphaTauri',
    ('LAT',2020):'Williams',('RUS',2020):'Williams',
    ('RAI',2020):'Alfa Romeo',('GIO',2020):'Alfa Romeo',
    # 2021
    ('HAM',2021):'Mercedes',('BOT',2021):'Mercedes',
    ('VER',2021):'Red Bull',('PER',2021):'Red Bull',
    ('LEC',2021):'Ferrari',('SAI',2021):'Ferrari',
    ('NOR',2021):'McLaren',('RIC',2021):'McLaren',
    ('ALO',2021):'Alpine',('OCO',2021):'Alpine',
    ('GAS',2021):'AlphaTauri',('TSU',2021):'AlphaTauri',
    ('STR',2021):'Aston Martin',('VET',2021):'Aston Martin',
    ('RAI',2021):'Alfa Romeo',('GIO',2021):'Alfa Romeo',('BOT',2021):'Alfa Romeo',
    ('MSC',2021):'Haas',('MAZ',2021):'Haas',
    ('RUS',2021):'Williams',('LAT',2021):'Williams',
    # 2022
    ('HAM',2022):'Mercedes',('RUS',2022):'Mercedes',
    ('VER',2022):'Red Bull',('PER',2022):'Red Bull',
    ('LEC',2022):'Ferrari',('SAI',2022):'Ferrari',
    ('NOR',2022):'McLaren',('RIC',2022):'McLaren',('MSC',2022):'McLaren',
    ('ALO',2022):'Alpine',('OCO',2022):'Alpine',
    ('GAS',2022):'AlphaTauri',('TSU',2022):'AlphaTauri',
    ('STR',2022):'Aston Martin',('VET',2022):'Aston Martin',
    ('BOT',2022):'Alfa Romeo',('ZHO',2022):'Alfa Romeo',
    ('MSC',2022):'Haas',('MAG',2022):'Haas',
    ('ALB',2022):'Williams',('LAT',2022):'Williams',
}
df=pd.read_parquet(DRIVE_DIR/'main_df_b4.parquet'); print("RAW COLUMNS:",list(df.columns),"| index:",df.index.names)
df=df.reset_index() if any(n is not None for n in df.index.names) else df
ren={'Season':'year','Driver':'driver','LapNumber':'lap','roll10_mu_mean':'mu_deg_roll10_mean','roll10_mu_std':'mu_deg_roll10_std'}
for _a,_b in ren.items():
    if _a in df.columns and _b not in df.columns: df[_b]=df[_a]
if 'EventName' in df.columns and 'year' in df.columns: df['race']=df['year'].astype(int).astype(str)+'_'+df['EventName'].astype(str)
import re
def _year(d):
    for c in ['year','Year','season','Season','YEAR']:
        if c in d.columns: return d[c].astype(int).values
    for c in ['race','Race','event','EventName','race_id','gp','session']:
        if c in d.columns:
            y_=d[c].astype(str).str.extract(r'((?:19|20)\d\d)')[0]
            if y_.notna().mean()>0.95: return y_.fillna(0).astype(int).values
    return None
_Y=_year(df)
if _Y is None: raise SystemExit("No year column found. Send me the RAW COLUMNS line printed above and I will adapt the script.")
df['year']=_Y
for a,b in [('driver','Driver'),('race','Race')]:
    if a not in df.columns and b in df.columns: df[a]=df[b]
if 'driver' not in df.columns: df['driver']='UNK'
df=df.dropna(subset=['mu_deg',LABEL]).reset_index(drop=True)
print("rows",len(df),"years",sorted(df.year.unique()),"label rate %.3f"%df[LABEL].mean()); print("columns:",list(df.columns))
feats=[f for f in B4_FEATURES if f in df.columns]; print("features used:",len(feats),"/",len(B4_FEATURES),[f for f in B4_FEATURES if f not in df.columns])
RES={}
def save(): json.dump(RES,open(OUT,'w'),indent=1,default=lambda o:float(o) if isinstance(o,(np.floating,np.integer)) else str(o))
def fit(Xtr,ytr,n=NEST):
    pw=(1-ytr.mean())/(ytr.mean()+1e-6)
    return lgb.LGBMClassifier(n_estimators=n,learning_rate=0.05,num_leaves=63,max_depth=6,subsample=0.8,colsample_bytree=0.8,scale_pos_weight=pw,random_state=42,n_jobs=-1,verbose=-1).fit(Xtr,ytr)
def boot(vals,n=4000,seed=0):
    vals=np.asarray(vals,float); rg=np.random.RandomState(seed); b=[vals[rg.randint(0,len(vals),len(vals))].mean() for _ in range(n)]; return float(np.percentile(b,2.5)),float(np.percentile(b,97.5))
X=df[feats].fillna(0).values; yv=df[LABEL].values.astype(float); yr=df.year.values; race=df['race'].astype(str).values if 'race' in df.columns else (df.year.astype(str)+'-'+df.get('round',pd.Series(0,index=df.index)).astype(str)).values
# ---------------- (1) temporal holdout: train on years < 2023, test 2023
if (yr==2023).any() and (yr<2023).any():
    tr=yr<2023; te=yr==2023; m=fit(X[tr],yv[tr]); p=m.predict_proba(X[te])[:,1]; a=roc_auc_score(yv[te],p)
    rr=race[te]; races=np.unique(rr); per={r:roc_auc_score(yv[te][rr==r],p[rr==r]) for r in races if 0<yv[te][rr==r].mean()<1}
    d=np.array(list(per.values())); RES['holdout2023']=dict(n_train=int(tr.sum()),n_test=int(te.sum()),pooled_auroc=float(a),per_race_mean=float(d.mean()),per_race_ci=boot(d),per_race=per,pos_rate=float(yv[te].mean()))
    print(f"(1) holdout 2023 (train<2023): pooled AUROC {a:.4f} | per-race mean {d.mean():.4f} CI {boot(d)} over {len(d)} races")
    # controls on the SAME split
    ctrl={}
    for nm in ['mu_deg','deg_rate_3','deg_rate_5','tyre_age','cum_deg','lap_time_vs_field']:
        if nm in df.columns: ctrl[f'single:{nm}']=float(roc_auc_score(yv[te],df[nm].fillna(0).values[te]))
    ta=[c for c in ['tyre_age','compound_enc'] if c in df.columns]; mA=fit(df[ta].fillna(0).values[tr],yv[tr],200); ctrl['LGB tyre_age+compound only']=float(roc_auc_score(yv[te],mA.predict_proba(df[ta].fillna(0).values[te])[:,1]))
    nt=[f for f in feats if f not in ('tyre_age','cum_deg')]; mN=fit(df[nt].fillna(0).values[tr],yv[tr]); ctrl['LGB B4 minus tyre_age,cum_deg']=float(roc_auc_score(yv[te],mN.predict_proba(df[nt].fillna(0).values[te])[:,1]))
    RES['controls_holdout2023']=ctrl; print("    controls:",{k:round(v,4) for k,v in ctrl.items()})
save()
# ---------------- (2) leave-constructor-out (same protocol as stride_final_all.py)
cons=None
for c in ['constructor','Team','team']:
    if c in df.columns: cons=df[c].astype(str).values; break
if cons is None:
    cons=np.array([DRIVER_TEAM.get((str(d).upper()[:3],int(y_)),'Unknown') for d,y_ in zip(df['driver'],df['year'])])
ok=cons!='Unknown'; res=[]
for c in sorted(set(cons[ok])):
    te=(cons==c)&ok; tr=(~te)&ok
    if te.sum()<50 or yv[te].sum()<5: continue
    m=fit(X[tr],yv[tr]); p=m.predict_proba(X[te])[:,1]; res.append((c,int(te.sum()),float(roc_auc_score(yv[te],p)),float(average_precision_score(yv[te],p)))); print(f"  LCO {c:16s} n={te.sum():6d} AUROC {res[-1][2]:.4f}")
a_=np.array([r[2] for r in res]); RES['LCO']=dict(per_constructor={r[0]:r[2] for r in res},mean=float(a_.mean()),std=float(a_.std(ddof=1)),min=float(a_.min()),mean_ci=boot(a_),n=len(a_)); print("(2) LCO mean %.4f ± %.4f  min %.4f  CI %s  n=%d"%(a_.mean(),a_.std(ddof=1),a_.min(),boot(a_),len(a_))); save()
# ---------------- (3) leave-year-out
ly={}
for Y in sorted(set(yr)):
    te=yr==Y; tr=~te
    if te.sum()<200 or yv[te].sum()<10: continue
    m=fit(X[tr],yv[tr]); ly[int(Y)]=float(roc_auc_score(yv[te],m.predict_proba(X[te])[:,1])); print(f"  LYO {Y}: {ly[int(Y)]:.4f}")
if ly: v=np.array(list(ly.values())); RES['LYO']=dict(per_year=ly,mean=float(v.mean()),ci=boot(v))
# ---------------- (4) how much of LCO is shared-race structure?  leave-RACE-out 5-fold vs random 5-fold (leaky reference)
from sklearn.model_selection import GroupKFold, KFold
def cv(split):
    oof=np.zeros(len(df)); fa=[]
    for tr_i,te_i in split:
        m=fit(X[tr_i],yv[tr_i]); oof[te_i]=m.predict_proba(X[te_i])[:,1]; fa.append(float(roc_auc_score(yv[te_i],oof[te_i])))
    return float(roc_auc_score(yv,oof)),fa
g=cv(GroupKFold(n_splits=5).split(X,yv,groups=race)); r_=cv(KFold(n_splits=5,shuffle=True,random_state=0).split(X))
RES['CV']=dict(leave_race_out_pooled=g[0],leave_race_out_folds=g[1],random_rows_pooled=r_[0],random_rows_folds=r_[1]); print(f"(4) 5-fold leave-RACE-out pooled AUROC {g[0]:.4f} folds {np.round(g[1],3)} | random-row 5-fold (leaky) {r_[0]:.4f}"); save()
print("\n=== PASTE_BACK (send me this block) ==="); save(); print(json.dumps(RES,indent=1,default=lambda o:float(o) if isinstance(o,(np.floating,np.integer)) else str(o)))
