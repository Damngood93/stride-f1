# STRIDE Stage 8 — does the strategy ledger actually measure forecasting skill?  Colab, Drive mounted, ~5 min.
# Same economics as the paper ledger (pit cost 22 s, 0.5 s/lap penalty, alert valid 2-5 laps before onset, train 2019-22, test 2023).
# Alert sources compared at the SAME alert rate: B4 model, RANDOM alerts, tyre-age rule, stint-relative+B4 model. Race-cluster bootstrap CIs.
import sympy, sympy.logic.boolalg, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from pathlib import Path
from google.colab import drive; drive.mount('/content/drive')
import lightgbm as lgb
D=Path('/content/drive/MyDrive/stride_phys_v2_output'); PIT=22.0; PEN=0.5; MINL,MAXL=2,5; L='will_cliff_in_5'
df=pd.read_parquet(D/'main_df_b4.parquet').dropna(subset=['mu_deg',L]).sort_values(['Season','EventName','Driver','Stint','LapNumber']).reset_index(drop=True)
B4=['mu_deg','mu_deg_lag1','mu_deg_lag2','mu_deg_lag3','roll10_mu_mean','roll10_mu_std','lap_time_fc','lap_time_fc_lag1','lap_time_fc_lag2','lap_time_fc_lag3','lap_time_vs_field','deg_rate_3','deg_rate_5','cum_deg','compound_enc','tyre_age']
k=['Season','EventName','Driver','Stint']; g=df.groupby(k,sort=False)
df['laps_in_stint']=g.cumcount(); b5=g['lap_time_fc'].transform(lambda s:s.iloc[:5].median() if len(s)>=5 else np.nan)
df['rel']=np.where(df.laps_in_stint>=5,df.lap_time_fc-b5,0); df['d1']=df.lap_time_fc-df.lap_time_fc_lag1
tr=df.Season<2023; te=~tr; T=df[te].copy(); tl=df.groupby(['Season','EventName','Driver']).LapNumber.max().rename('tl').reset_index(); T=T.merge(tl,on=['Season','EventName','Driver'])
def fit(cols):
    y=df.loc[tr,L].values; return lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=15,max_depth=4,min_child_samples=200,subsample=0.7,subsample_freq=1,colsample_bytree=0.7,reg_lambda=10,scale_pos_weight=(1-y.mean())/y.mean(),random_state=42,verbose=-1).fit(df.loc[tr,cols].fillna(0),y)
T['s_b4']=fit(B4).predict_proba(T[B4].fillna(0))[:,1]; C2=B4+['laps_in_stint','rel','d1']; T['s_b4plus']=fit(C2).predict_proba(T[C2].fillna(0))[:,1]
T['s_age']=T.tyre_age.values.astype(float)
def events(T):
    T=T.copy(); T['onset']=T.groupby(k,sort=False)[L].transform(lambda x:((x==1)&(x.shift(1,fill_value=0)==0)).astype(int)); return T[T.onset==1]
ON=events(T); print("cliff events (2023):",len(ON),"races",ON.EventName.nunique())
def run(score,rate,rng=None,seed=0):
    s=T[score].values if score!='random' else np.random.RandomState(seed).rand(len(T)); thr=np.quantile(s,1-rate); T['al']=(s>=thr).astype(int)
    amap=T[T.al==1].groupby(k,sort=False).LapNumber.apply(list).to_dict(); out=[]
    for _,r in ON.iterrows():
        a=amap.get((r.Season,r.EventName,r.Driver,r.Stint),[]); on=int(r.LapNumber); rem=max(int(r.tl)-on,0); hit=any(MINL<=on-x<=MAXL for x in a)
        out.append((r.EventName,(rem*PEN-PIT) if hit else -rem*PEN, -rem*PEN, hit))
    return pd.DataFrame(out,columns=['race','net','never','hit'])
def boot(x,race,n=3000):
    rg=np.random.RandomState(0); R=np.unique(race); m={r:x[race==r] for r in R}; b=[]
    for _ in range(n):
        s=np.concatenate([m[r] for r in rg.choice(R,len(R))]); b.append(s.mean())
    return np.percentile(b,[2.5,97.5])
RES={}
for rate in (0.05,0.10,0.20):
    print(f"\n=== alert rate {rate:.0%} of laps ===")
    rows={}
    for nm in ('s_b4','s_b4plus','s_age'): rows[nm]=run(nm,rate)
    rows['random']=pd.concat([run('random',rate,seed=sd) for sd in range(20)])
    for nm,r in rows.items():
        gain=(r.net-r.never).values; ci=boot(gain,r.race.values)
        RES[f"{rate}|{nm}"]=dict(mean_gain_vs_never=float(gain.mean()),ci=ci.tolist(),hit_rate=float(r.hit.mean()),n=int(len(r)))
        print(f"  {nm:9s} hit-rate {r.hit.mean():.3f} | mean gain vs NEVER_PIT {gain.mean():+7.2f}s CI [{ci[0]:+.1f},{ci[1]:+.1f}]")
json.dump(RES,open('/content/stage8_results.json','w'),indent=1)
print("\n=== PASTE_BACK ==="); print(json.dumps(RES,indent=1))
