# TCN leakage ablation for STRIDE M12v3 Path B.  Trains the SAME TCN (4 dilated blocks, hidden 128, dropout .10, seq 40) on
#   (A) all 22 features   (B) without tyre_set_prior_laps      -> 3 seeds each, train 2019-22, test 2023-26, race-cluster bootstrap CIs.
# Also (S) sanity: loads your checkpoint m12v3_pathB_v2.pt and prints its holdout AUROC (expect ~0.9462) to prove the pipeline matches.
# Env: PQ=<parquet path>  CKPT=<checkpoint path, optional>  OUT=<output dir>  EPOCHS(default 60)  SEEDS(default 3)  QUICK=1 for a smoke test
import os,time,json,numpy as np,pandas as pd,torch,torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
PQ=os.environ["PQ"]; CKPT=os.environ.get("CKPT",""); OUT=os.environ.get("OUT","."); os.makedirs(OUT,exist_ok=True)
QUICK=int(os.environ.get("QUICK","0")); EPOCHS=2 if QUICK else int(os.environ.get("EPOCHS","60")); SEEDS=1 if QUICK else int(os.environ.get("SEEDS","3"))
dev="cuda" if torch.cuda.is_available() else "cpu"; print("device",dev,flush=True)
SEQ,HID,NB,DROP,BS,LR,PAT=40,128,4,0.10,512,3e-4,8
ALL=['compound_enc','LapTime','DeltaToRep','weather_risk_score','temp_volatility_5','driver_deg_rank_norm','TrackTemp','AirTemp','Rainfall','is_sc','is_vsc','is_yellow','is_red','laps_since_sc_end','wind_speed','humidity','gap_to_leader_s','tyre_set_prior_laps','circuit_abrasiveness','sc_deg_interaction','thermal_ode_dT','thermal_ode_dW']
df=pd.read_parquet(PQ).sort_values(['Year','RoundNumber','Driver','LapNumber']).reset_index(drop=True)
if QUICK: df=df[df.RoundNumber<=4]
class CDB(nn.Module):
    def __init__(s,ch,dil):
        super().__init__(); s.dw=nn.Conv1d(ch,ch,3,padding=dil,dilation=dil,groups=ch); s.pw=nn.Conv1d(ch,ch,1); s.norm=nn.GroupNorm(1,ch); s.act=nn.GELU(); s.drop=nn.Dropout(DROP)
    def forward(s,x): return x+s.drop(s.act(s.norm(s.pw(s.dw(x)))))
class TCN(nn.Module):
    def __init__(s,n):
        super().__init__(); s.proj=nn.Conv1d(n,HID,1); s.blocks=nn.Sequential(*[CDB(HID,2**i) for i in range(NB)]); s.head=nn.Linear(HID,1)
    def forward(s,x): return s.head(s.blocks(s.proj(x))[:,:,-1]).squeeze(-1)
def seqs(d,feats,sc):
    X,Y,R=[],[],[]
    for (yr,rd,dr),g in d.groupby(['Year','RoundNumber','Driver'],sort=False):
        v=sc.transform(g[feats].values.astype(np.float32)) if sc is not None else g[feats].values.astype(np.float32); yy=g.cliff_label.values
        for i in range(SEQ,len(v)): X.append(v[i-SEQ:i].T); Y.append(yy[i]); R.append(f"{yr}-{rd}")
    return np.asarray(X,np.float32),np.asarray(Y,np.float32),np.asarray(R)
trd=df[df.Year<=2022]; ted=df[df.Year>=2023]
def prep(feats):
    sc=StandardScaler().fit(trd[feats].values.astype(np.float32))   # scaler fit on TRAIN only
    Xtr,Ytr,Rtr=seqs(trd,feats,sc); Xte,Yte,Rte=seqs(ted,feats,sc); return Xtr,Ytr,Rtr,Xte,Yte,Rte
def predict(m,X):
    m.eval(); out=[]
    with torch.no_grad():
        for i in range(0,len(X),2048): out.append(torch.sigmoid(m(torch.from_numpy(X[i:i+2048]).to(dev))).cpu().numpy())
    return np.concatenate(out)
def train(Xtr,Ytr,Rtr,seed):
    rng=np.random.RandomState(seed); torch.manual_seed(seed); races=np.unique(Rtr); val=set(rng.choice(races,max(1,int(.15*len(races))),replace=False))   # race-grouped validation (early stopping only)
    isv=np.array([r in val for r in Rtr]); Xa,Ya,Xv,Yv=Xtr[~isv],Ytr[~isv],Xtr[isv],Ytr[isv]
    m=TCN(Xtr.shape[1]).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=1e-4); pw=torch.tensor((1-Ya.mean())/Ya.mean(),device=dev); lossf=nn.BCEWithLogitsLoss(pos_weight=pw)
    best,bs,wait=-1,None,0
    for ep in range(EPOCHS):
        m.train(); perm=rng.permutation(len(Xa))
        for i in range(0,len(perm),BS):
            b=perm[i:i+BS]; xb=torch.from_numpy(Xa[b]).to(dev); yb=torch.from_numpy(Ya[b]).to(dev); opt.zero_grad(); lossf(m(xb),yb).backward(); opt.step()
        a=roc_auc_score(Yv,predict(m,Xv))
        if a>best: best,bs,wait=a,{k:v.clone() for k,v in m.state_dict().items()},0
        else:
            wait+=1
            if wait>=PAT: break
    m.load_state_dict(bs); return m,best
def boot(p,y,R,B=1000):
    rng=np.random.RandomState(0); G={}
    for i,r in enumerate(R): G.setdefault(r,[]).append(i)
    keys=list(G); G={k:np.array(v) for k,v in G.items()}; out=[]
    for _ in range(B):
        idx=np.concatenate([G[keys[j]] for j in rng.randint(0,len(keys),len(keys))]); out.append(roc_auc_score(y[idx],p[idx]))
    return np.percentile(out,[2.5,97.5])
res={}; preds={}
# (S) sanity: your trained checkpoint
if CKPT and os.path.exists(CKPT):
    Xtr,Ytr,Rtr,Xte,Yte,Rte=prep(ALL); m=TCN(22).to(dev)
    try:
        sd=torch.load(CKPT,map_location=dev); sd=sd.get('model_state_dict',sd) if isinstance(sd,dict) else sd; m.load_state_dict(sd); p=predict(m,Xte)
        print(f"[S] your checkpoint on this pipeline: holdout AUROC {roc_auc_score(Yte,p):.4f} (n={len(Yte)})  <- expect about 0.9462",flush=True); res['checkpoint']=float(roc_auc_score(Yte,p))
    except Exception as e: print("[S] could not load checkpoint into this architecture:",str(e)[:200],flush=True)
for name,feats in (("A_all22",ALL),("B_without_tyre_set_prior_laps",[f for f in ALL if f!='tyre_set_prior_laps'])):
    Xtr,Ytr,Rtr,Xte,Yte,Rte=prep(feats); ps=[]; t0=time.time()
    for s in range(SEEDS):
        m,v=train(Xtr,Ytr,Rtr,s); p=predict(m,Xte); ps.append(p); print(f"{name} seed {s}: val AUROC {v:.4f}  test AUROC {roc_auc_score(Yte,p):.4f}  ({time.time()-t0:.0f}s)",flush=True)
    pm=np.mean(ps,0); preds[name]=pm; ci=boot(pm,Yte,Rte); per=[float(roc_auc_score(Yte,p)) for p in ps]
    res[name]=dict(seed_aucs=per,seed_mean=float(np.mean(per)),ensemble_auc=float(roc_auc_score(Yte,pm)),ci95=[float(ci[0]),float(ci[1])],n_test=int(len(Yte))); Yfin,Rfin=Yte,Rte
    print(f"==> {name}: mean of seeds {np.mean(per):.4f}; 3-seed ensemble {res[name]['ensemble_auc']:.4f} 95% CI [{ci[0]:.4f},{ci[1]:.4f}]",flush=True)
a,b=preds["A_all22"],preds["B_without_tyre_set_prior_laps"]; rng=np.random.RandomState(1); G={}
for i,r in enumerate(Rfin): G.setdefault(r,[]).append(i)
keys=list(G); G={k:np.array(v) for k,v in G.items()}; d=[]
for _ in range(1000):
    idx=np.concatenate([G[keys[j]] for j in rng.randint(0,len(keys),len(keys))]); d.append(roc_auc_score(Yfin[idx],a[idx])-roc_auc_score(Yfin[idx],b[idx]))
res['difference_A_minus_B']=dict(point=float(roc_auc_score(Yfin,a)-roc_auc_score(Yfin,b)),ci95=[float(x) for x in np.percentile(d,[2.5,97.5])])
print("DIFFERENCE (all minus without) %+.4f  95%% CI [%+.4f, %+.4f]"%(res['difference_A_minus_B']['point'],*res['difference_A_minus_B']['ci95']))
json.dump(res,open(f"{OUT}/tcn_ablation_results.json","w"),indent=1); print("saved",f"{OUT}/tcn_ablation_results.json")
