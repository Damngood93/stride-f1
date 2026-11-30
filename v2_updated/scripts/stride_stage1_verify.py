# STRIDE Stage 1 — reproduces every verified number in the paper from the parquet + checkpoint.
# Colab: GPU optional. Put these two files in /content/ (or edit paths):
#   stride_features_v3_pathB.parquet   and   m12v3_pathB_v2.pt
import sympy, sympy.logic.boolalg
import sys, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss
PQ="/content/stride_features_v3_pathB.parquet"; CK="/content/m12v3_pathB_v2.pt"
QUICK = False            # True = skip permutation importance (fast test)
N_BOOT, N_PERM = 1000, 5
DEV=torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:",DEV)
BASE=['compound_enc','LapTime','DeltaToRep','weather_risk_score','temp_volatility_5','driver_deg_rank_norm','TrackTemp','AirTemp','Rainfall','is_sc','is_vsc','is_yellow','is_red','laps_since_sc_end','wind_speed','humidity','gap_to_leader_s','tyre_set_prior_laps','circuit_abrasiveness','sc_deg_interaction']
F=BASE+['thermal_ode_dT','thermal_ode_dW']; L=40
df=pd.read_parquet(PQ); tr=df[df.Year<=2022]; ho=df[df.Year>=2023].copy()
sc=StandardScaler().fit(tr[F].fillna(0)); ho[F]=sc.transform(ho[F].fillna(0))
xs,ys,yr,rc,tm=[],[],[],[],[]
for (Y,R,_),g in ho.groupby(['Year','RoundNumber','Driver']):
    g=g.sort_values('LapNumber'); v=g[F].values.astype(np.float32); y=g['cliff_label'].values; t=g['Team'].values
    if len(v)<=L: continue
    for i in range(L,len(v)): xs.append(v[i-L:i].T); ys.append(y[i]); yr.append(Y); rc.append(Y*100+R); tm.append(t[i])
X=torch.tensor(np.array(xs,np.float32)); y=np.array(ys); yr=np.array(yr); rc=np.array(rc); tm=np.array(tm)
class CDB(nn.Module):
    def __init__(s,ch,d):
        super().__init__(); s.dw=nn.Conv1d(ch,ch,3,padding=d,dilation=d,groups=ch); s.pw=nn.Conv1d(ch,ch,1); s.norm=nn.GroupNorm(1,ch); s.act=nn.GELU(); s.drop=nn.Dropout(.1)
    def forward(s,x): return x+s.drop(s.act(s.norm(s.pw(s.dw(x)))))
class M(nn.Module):
    def __init__(s,n):
        super().__init__(); s.proj=nn.Conv1d(n,128,1); s.blocks=nn.Sequential(*[CDB(128,2**i) for i in range(4)]); s.head=nn.Linear(128,1)
    def forward(s,x): return s.head(s.blocks(s.proj(x))[:,:,-1]).squeeze(-1)
m=M(22).to(DEV); st=torch.load(CK,map_location=DEV); m.load_state_dict(st.get('model_state_dict',st) if isinstance(st,dict) else st); m.eval()
def pred(Xt):
    out=[]
    with torch.no_grad():
        for i in range(0,len(Xt),4096): out.append(torch.sigmoid(m(Xt[i:i+4096].to(DEV))).cpu().numpy())
    return np.concatenate(out)
p=pred(X); print("\n=== 1. OVERALL ===")
print("sequences",len(y),"| positive rate",round(y.mean(),4),"| AUROC",round(roc_auc_score(y,p),4),"| Brier",round(brier_score_loss(y,p),4))
ece=0; 
for lo in np.linspace(0,.9,10):
    k=(p>=lo)&(p<lo+.1+1e-9)
    if k.sum(): ece+=k.sum()/len(p)*abs(p[k].mean()-y[k].mean())
print("ECE (raw, 10 bins)",round(ece,3))
races=np.unique(rc); idx={r:np.where(rc==r)[0] for r in races}; rng=np.random.RandomState(0); bs=[]
for _ in range(N_BOOT):
    s=np.concatenate([idx[r] for r in rng.choice(races,len(races))]); 
    if 0<y[s].sum()<len(s): bs.append(roc_auc_score(y[s],p[s]))
print("95% CI (race-cluster bootstrap)",np.round(np.percentile(bs,[2.5,97.5]),4))
print("\n=== 2. PER YEAR ===")
for Y in (2023,2024,2025,2026): k=yr==Y; print(Y,k.sum(),round(roc_auc_score(y[k],p[k]),4))
print("\n=== 3. PER RACE (races with both classes) ===")
pr=[roc_auc_score(y[idx[r]],p[idx[r]]) for r in races if 0<y[idx[r]].sum()<len(idx[r])]
print("n races",len(pr),"| mean",round(np.mean(pr),4),"| median",round(np.median(pr),4),"| min",round(min(pr),4),"| share >=0.82:",round(np.mean(np.array(pr)>=0.82),3))
print("\n=== 4. PER CONSTRUCTOR ===")
rows=[(t,roc_auc_score(y[tm==t],p[tm==t]),(tm==t).sum()) for t in np.unique(tm) if 0<y[tm==t].sum()<(tm==t).sum()]
rows.sort(key=lambda r:r[1]); a=np.array([r[1] for r in rows]); n=np.array([r[2] for r in rows])
for t,v,k in rows: print(f"  {t:18s} {v:.4f}  n={k}")
print("unweighted mean",round(a.mean(),4),"| sd(pop)",round(a.std(),4),"| seq-weighted",round((a*n).sum()/n.sum(),4),"| min",round(a.min(),4),"| max",round(a.max(),4))
if not QUICK:
    print("\n=== 5. PERMUTATION IMPORTANCE ===")
    base=roc_auc_score(y,p); torch.manual_seed(0); res=[]
    for j,f in enumerate(F):
        d=[]
        for _ in range(N_PERM):
            Xp=X.clone(); Xp[:,j,:]=Xp[torch.randperm(len(Xp)),j,:]; d.append(base-roc_auc_score(y,pred(Xp)))
        res.append((f,np.mean(d),np.std(d)))
    res.sort(key=lambda r:-r[1]); pos=sum(max(r[1],0) for r in res)
    for f,mu,sd in res: print(f"  {f:22s} {mu:+.4f} ±{sd:.4f}  {100*max(mu,0)/pos:5.1f}%")
print("\nDONE")
