# STRIDE Stage 2 — reverifies, in ONE run, every claim that can be recomputed from the parquet + checkpoint:
#  A. Baselines on the identical 22 features/holdout (LogReg, LightGBM, XGBoost) + gap to TCN
#  B. LSTM on the identical 22-feature 40-lap sequences (same recipe/validation races as the TCN ablation)
#  C. Calibration: Brier/ECE raw vs isotonic on a TEMPORAL calibration/evaluation split of the holdout
#  D. Latency of the TCN (20 drivers x 20 MC-dropout passes)
#  E. Leave-Constructor-Out (LightGBM, 22 feats, 2019-2022 train corpus, leave one team out)
# Colab: set GPU (T4) if you can. Put the parquet and m12v3_pathB_v2.pt in /content/.  Run as ONE cell.
import sympy, sympy.logic.boolalg
import time, json, numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
import lightgbm as lgb, xgboost as xgb
PQ="/content/stride_features_v3_pathB.parquet"; CK="/content/m12v3_pathB_v2.pt"
QUICK=False; LSTM_SEEDS=[0,1]; LSTM_EPOCHS=60
DEV=torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:",DEV)
BASE=['compound_enc','LapTime','DeltaToRep','weather_risk_score','temp_volatility_5','driver_deg_rank_norm','TrackTemp','AirTemp','Rainfall','is_sc','is_vsc','is_yellow','is_red','laps_since_sc_end','wind_speed','humidity','gap_to_leader_s','tyre_set_prior_laps','circuit_abrasiveness','sc_deg_interaction']
F=BASE+['thermal_ode_dT','thermal_ode_dW']; L=40; R={}
df=pd.read_parquet(PQ); tr=df[df.Year<=2022].copy(); ho=df[df.Year>=2023].copy()
sc=StandardScaler().fit(tr[F].fillna(0)); tr[F]=sc.transform(tr[F].fillna(0)); ho[F]=sc.transform(ho[F].fillna(0))
def build(sub):
    S,Z,y,rc,tm,yr=[],[],[],[],[],[]
    for (Y,Rd,_),g in sub.groupby(['Year','RoundNumber','Driver']):
        g=g.sort_values('LapNumber'); v=g[F].values.astype(np.float32); lab=g['cliff_label'].values; t=g['Team'].values
        if len(v)<=L: continue
        for i in range(L,len(v)): S.append(v[i-L:i].T); Z.append(v[i-1]); y.append(lab[i]); rc.append(Y*100+Rd); tm.append(t[i]); yr.append(Y)
    return np.array(S,np.float32),np.array(Z,np.float32),np.array(y,np.float32),np.array(rc),np.array(tm),np.array(yr)
St,Zt,yt,rt,tmt,_=build(tr); Sh,Zh,yh,rh,tmh,yrh=build(ho)
print("train seqs",len(yt),"holdout seqs",len(yh),"holdout positive rate",round(yh.mean(),4))
pw=(1-yt.mean())/yt.mean()
# ---------- A. baselines ----------
print("\n=== A. BASELINES (identical 22 features, last-lap snapshot, 2019-22 -> 2023-26) ===")
n_tree=60 if QUICK else 500
lr=LogisticRegression(max_iter=2000,class_weight='balanced').fit(Zt,yt); R['LogReg']=roc_auc_score(yh,lr.predict_proba(Zh)[:,1])
lg=lgb.LGBMClassifier(n_estimators=n_tree,scale_pos_weight=pw,random_state=0,verbose=-1).fit(Zt,yt); R['LightGBM']=roc_auc_score(yh,lg.predict_proba(Zh)[:,1])
xg=xgb.XGBClassifier(n_estimators=n_tree,scale_pos_weight=pw,random_state=0,eval_metric='logloss',n_jobs=-1).fit(Zt,yt); R['XGBoost']=roc_auc_score(yh,xg.predict_proba(Zh)[:,1])
for k in ('LogReg','LightGBM','XGBoost'): print(f"  {k:9s} AUROC {R[k]:.4f}")
# fairer tabular baselines: SAME information as the TCN = the whole flattened 40-lap x 22-feature window
Ft,Fh=St.reshape(len(St),-1),Sh.reshape(len(Sh),-1)
lgf=lgb.LGBMClassifier(n_estimators=n_tree,scale_pos_weight=pw,random_state=0,verbose=-1,colsample_bytree=0.3).fit(Ft,yt); R['LightGBM_flatwindow']=roc_auc_score(yh,lgf.predict_proba(Fh)[:,1])
xgf=xgb.XGBClassifier(n_estimators=n_tree,scale_pos_weight=pw,random_state=0,eval_metric='logloss',n_jobs=-1,colsample_bytree=0.3,tree_method='hist').fit(Ft,yt); R['XGBoost_flatwindow']=roc_auc_score(yh,xgf.predict_proba(Fh)[:,1])
for k in ('LightGBM_flatwindow','XGBoost_flatwindow'): print(f"  {k:19s} AUROC {R[k]:.4f}")
# ---------- checkpoint TCN ----------
class CDB(nn.Module):
    def __init__(s,ch,d):
        super().__init__(); s.dw=nn.Conv1d(ch,ch,3,padding=d,dilation=d,groups=ch); s.pw=nn.Conv1d(ch,ch,1); s.norm=nn.GroupNorm(1,ch); s.act=nn.GELU(); s.drop=nn.Dropout(.1)
    def forward(s,x): return x+s.drop(s.act(s.norm(s.pw(s.dw(x)))))
class M(nn.Module):
    def __init__(s,n):
        super().__init__(); s.proj=nn.Conv1d(n,128,1); s.blocks=nn.Sequential(*[CDB(128,2**i) for i in range(4)]); s.head=nn.Linear(128,1)
    def forward(s,x): return s.head(s.blocks(s.proj(x))[:,:,-1]).squeeze(-1)
tcn=M(22).to(DEV); st=torch.load(CK,map_location=DEV); tcn.load_state_dict(st.get('model_state_dict',st) if isinstance(st,dict) else st); tcn.eval()
def pr(model,X):
    model.eval(); o=[]
    with torch.no_grad():
        for i in range(0,len(X),4096): o.append(torch.sigmoid(model(torch.tensor(X[i:i+4096]).to(DEV))).cpu().numpy())
    return np.concatenate(o)
p=pr(tcn,Sh); R['TCN_checkpoint']=roc_auc_score(yh,p)
print(f"  TCN (checkpoint) AUROC {R['TCN_checkpoint']:.4f} | gap vs XGBoost {R['TCN_checkpoint']-R['XGBoost']:+.4f} | vs LightGBM {R['TCN_checkpoint']-R['LightGBM']:+.4f}")
# ---------- B. LSTM ----------
print("\n=== B. LSTM on identical sequences ===")
class LSTMm(nn.Module):
    def __init__(s,n):
        super().__init__(); s.l=nn.LSTM(n,128,num_layers=2,batch_first=True,dropout=0.1); s.h=nn.Linear(128,1)
    def forward(s,x): o,_=s.l(x.transpose(1,2)); return s.h(o[:,-1]).squeeze(-1)
rng=np.random.RandomState(1234); rs=np.unique(rt); vr=set(rng.choice(rs,size=max(1,int(.2*len(rs))),replace=False)); vm=np.array([r in vr for r in rt])
Xa,ya,Xv,yv=St[~vm],yt[~vm],St[vm],yt[vm]; R['LSTM']=[]
for seed in LSTM_SEEDS:
    torch.manual_seed(seed); np.random.seed(seed); m=LSTMm(22).to(DEV)
    crit=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(1-ya.mean())/ya.mean()],device=DEV)); opt=optim.AdamW(m.parameters(),lr=3e-4,weight_decay=1e-4)
    best,sd,ni=0,None,0
    for ep in range(2 if QUICK else LSTM_EPOCHS):
        m.train(); perm=np.random.permutation(len(Xa))
        for i in range(0,len(perm),256):
            ix=perm[i:i+256]; opt.zero_grad(); loss=crit(m(torch.tensor(Xa[ix]).to(DEV)),torch.tensor(ya[ix]).to(DEV)); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
        a=roc_auc_score(yv,pr(m,Xv))
        if a>best: best=a; sd={k:v.clone() for k,v in m.state_dict().items()}; ni=0
        else: ni+=1
        if ni>=8: break
    m.load_state_dict(sd); R['LSTM'].append(roc_auc_score(yh,pr(m,Sh))); print(f"  LSTM seed {seed}: holdout AUROC {R['LSTM'][-1]:.4f} (val {best:.4f})")
# ---------- C. calibration (temporal split of the holdout) ----------
print("\n=== C. CALIBRATION: fit isotonic on first half of holdout races (chronological), evaluate on second half ===")
def ece10(pp,yy):
    e=0
    for lo in np.linspace(0,.9,10):
        k=(pp>=lo)&(pp<lo+.1+1e-9)
        if k.sum(): e+=k.sum()/len(pp)*abs(pp[k].mean()-yy[k].mean())
    return e
rs_h=np.unique(rh); cal_r=set(rs_h[:len(rs_h)//2]); cm=np.array([r in cal_r for r in rh])
iso=IsotonicRegression(out_of_bounds='clip').fit(p[cm],yh[cm]); pe,ye=p[~cm],yh[~cm]; pi=iso.predict(pe)
R['cal']=dict(n_cal=int(cm.sum()),n_eval=int((~cm).sum()),auroc_eval=roc_auc_score(ye,pe),brier_raw=brier_score_loss(ye,pe),brier_iso=brier_score_loss(ye,pi),ece_raw=ece10(pe,ye),ece_iso=ece10(pi,ye))
print("  ",{k:(round(v,4) if isinstance(v,float) else v) for k,v in R['cal'].items()})
# ---------- D. latency ----------
print("\n=== D. LATENCY: 20 drivers x 40 laps x 22 features, 20 MC-dropout passes ===")
xb=torch.tensor(Sh[:20]).to(DEV); tcn.train(); ts=[]
for _ in range(10): 
    with torch.no_grad(): tcn(xb)
for _ in range(50):
    t0=time.perf_counter()
    with torch.no_grad():
        for _ in range(20): tcn(xb)
    if DEV.type=='cuda': torch.cuda.synchronize()
    ts.append((time.perf_counter()-t0)*1000)
tcn.eval(); R['latency_ms_median']=float(np.median(ts)); print(f"  median {R['latency_ms_median']:.1f} ms (p95 {np.percentile(ts,95):.1f}) on {DEV}  [model only; paper's 181 ms is the whole pipeline]")
# ---------- E. LCO ----------
print("\n=== E. LEAVE-CONSTRUCTOR-OUT (LightGBM, 22 feats, train corpus 2019-2022) ===")
teams=[t for t in np.unique(tmt) if (tmt==t).sum()>=300]; res=[]
for t in teams:
    k=tmt==t
    if not (0<yt[k].sum()<k.sum()): continue
    mdl=lgb.LGBMClassifier(n_estimators=n_tree//2,scale_pos_weight=pw,random_state=0,verbose=-1).fit(Zt[~k],yt[~k]); a=roc_auc_score(yt[k],mdl.predict_proba(Zt[k])[:,1]); res.append((t,a,int(k.sum()))); print(f"  {t:20s} {a:.4f} n={k.sum()}")
a=np.array([r[1] for r in res]); R['LCO']=dict(n_teams=len(a),mean=a.mean(),sd=a.std(),min=a.min(),max=a.max()); print("  ",{k:(round(v,4) if isinstance(v,float) else v) for k,v in R['LCO'].items()})
print("\n"+"="*70+"\nPASTE_BACK (send me this block):\n"+json.dumps({k:(v if not isinstance(v,(np.floating,float)) else round(float(v),4)) for k,v in R.items()},default=lambda o:round(float(o),4),indent=1))
