# STRIDE Stage 5 — pace-loss REGRESSION target (observable, not tyre-age-defined). Same setup as Stage 3/4. Colab: T4 GPU, put parquet + m12v3_pathB_v2.pt in /content/. Run as ONE cell.
#  P1 reproduce/re-derive the previously unverified claims on the real parquet (LYO, prospective, lead time, severity, episodes, dNET)
#  P2 what does the TCN add? (uncertainty quality, calibration under shift, decision value vs flat trees)
#  P3 why does the flat window win? (window-length + feature-group ablations, TyreLife-only diagnostic)
#  P4 more seeds (TCN, LSTM) with CIs
# Every block is try/except-guarded and results are saved to /content/stage3_results.json after each block.
import sympy, sympy.logic.boolalg
import time, json, warnings, numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim
warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
PQ="/content/stride_features_v3_pathB.parquet"; CK="/content/m12v3_pathB_v2.pt"; OUT="/content/stage5c_results.json"
QUICK=False                 # True = 5-minute smoke test
N_SEEDS=5                   # seeds for P4 (TCN & LSTM)
EPOCHS=2 if QUICK else 60
NT=40 if QUICK else 500     # trees for flat-window models
NT_LYO=30 if QUICK else 200
RUN={'C':True}
DEV=torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:",DEV)
BASE=['compound_enc','LapTime','DeltaToRep','weather_risk_score','temp_volatility_5','driver_deg_rank_norm','TrackTemp','AirTemp','Rainfall','is_sc','is_vsc','is_yellow','is_red','laps_since_sc_end','wind_speed','humidity','gap_to_leader_s','tyre_set_prior_laps','circuit_abrasiveness','sc_deg_interaction']
F=BASE+['thermal_ode_dT','thermal_ode_dW']; L=40; RES={}
RAWF=['compound_enc','LapTime','TrackTemp','AirTemp','Rainfall','wind_speed','humidity','Position','SpeedI1','SpeedI2','SpeedFL','SpeedST','is_sc','is_vsc','is_yellow','is_red','gap_to_leader_s']
def save(): json.dump(RES,open(OUT,"w"),indent=1,default=lambda o:float(o) if isinstance(o,(np.floating,np.integer)) else str(o))
def guard(name):
    def deco(fn):
        def w():
            if not RUN[name]: return
            print(f"\n{'='*20} {name} {'='*20}"); t0=time.time()
            try: fn()
            except Exception as e:
                import traceback; traceback.print_exc(); RES[name+"_ERROR"]=str(e)
            save(); print(f"[{name} done in {time.time()-t0:.0f}s]")
        return w
    return deco
# ------------------------------------------------------------------ data
df=pd.read_parquet(PQ)
for c in RAWF:
    if c in df.columns: df[c]=df[c].astype(float)
med={c:df[c].median() for c in RAWF}; 
for c in F: df[c]=df[c].fillna(0)
for c in RAWF: df[c]=df[c].fillna(med[c])
tr_rows=df[df.Year<=2022]
mu=tr_rows[F].mean().values.astype(np.float32); sd=tr_rows[F].std(ddof=0).values.astype(np.float32); sd[sd==0]=1
p85=tr_rows.groupby('Compound')['TyreLife'].quantile(.85).to_dict()
def build(cols):
    S=[];M={k:[] for k in ['y','year','rnd','drv','lap','stint','team','tl','comp','d2r','green']}
    for (Y,Rd,D),g in df.groupby(['Year','RoundNumber','Driver']):
        g=g.sort_values('LapNumber'); v=g[cols].values.astype(np.float32)
        if len(v)<=L: continue
        lab=g['cliff_label'].values; ln=g['LapNumber'].values; st=g['Stint'].values; tm=g['Team'].values; tl=g['TyreLife'].values; cp=g['Compound'].values
        d2=g['DeltaToRep'].values; gr=((g.is_sc+g.is_vsc+g.is_yellow+g.is_red)==0).values
        for i in range(L,len(v)):
            S.append(v[i-L:i].T); M['y'].append(lab[i]); M['year'].append(Y); M['rnd'].append(Y*100+Rd); M['drv'].append(f"{Y}-{Rd}-{D}"); M['lap'].append(ln[i]); M['stint'].append(st[i]); M['team'].append(tm[i]); M['tl'].append(tl[i]); M['comp'].append(cp[i]); M['d2r'].append(d2[i]); M['green'].append(gr[i])
    return np.array(S,np.float32),{k:np.array(v) for k,v in M.items()}
SA,MA=build(F); SR,_=build(RAWF)
y=MA['y'].astype(np.float32); yr=MA['year']; rnd=MA['rnd']
SAs=(SA-mu[None,:,None])/sd[None,:,None]          # scaled for neural nets
trm=yr<=2022; hom=yr>=2023
print("seqs",len(y),"train",trm.sum(),"holdout",hom.sum(),"holdout pos",round(y[hom].mean(),4))
# ------------------------------------------------------------------ models
class CDB(nn.Module):
    def __init__(s,ch,d):
        super().__init__(); s.dw=nn.Conv1d(ch,ch,3,padding=d,dilation=d,groups=ch); s.pw=nn.Conv1d(ch,ch,1); s.norm=nn.GroupNorm(1,ch); s.act=nn.GELU(); s.drop=nn.Dropout(.1)
    def forward(s,x): return x+s.drop(s.act(s.norm(s.pw(s.dw(x)))))
class TCN(nn.Module):
    def __init__(s,n):
        super().__init__(); s.proj=nn.Conv1d(n,128,1); s.blocks=nn.Sequential(*[CDB(128,2**i) for i in range(4)]); s.head=nn.Linear(128,1)
    def forward(s,x): return s.head(s.blocks(s.proj(x))[:,:,-1]).squeeze(-1)
class LSTMm(nn.Module):
    def __init__(s,n):
        super().__init__(); s.l=nn.LSTM(n,128,num_layers=2,batch_first=True,dropout=0.1); s.h=nn.Linear(128,1)
    def forward(s,x): o,_=s.l(x.transpose(1,2)); return s.h(o[:,-1]).squeeze(-1)
def pr(m,X):
    m.eval(); o=[]
    with torch.no_grad():
        for i in range(0,len(X),4096): o.append(torch.sigmoid(m(torch.tensor(X[i:i+4096]).to(DEV))).cpu().numpy())
    return np.concatenate(o)
def mc(m,X,n=20):
    m.train(); P=[]
    with torch.no_grad():
        for _ in range(n):
            o=[]
            for i in range(0,len(X),4096): o.append(torch.sigmoid(m(torch.tensor(X[i:i+4096]).to(DEV))).cpu().numpy())
            P.append(np.concatenate(o))
    m.eval(); P=np.stack(P); return P.mean(0),P.std(0)
vr_rng=np.random.RandomState(1234); _rs=np.unique(rnd[trm]); VR=set(vr_rng.choice(_rs,size=max(1,int(.2*len(_rs))),replace=False)); vmask=np.array([r in VR for r in rnd])
def train_nn(kind,seed,k=L,verbose=False):
    X=SAs[:,:,-k:]; ia=np.where(trm&~vmask)[0]; iv=np.where(trm&vmask)[0]
    torch.manual_seed(seed); np.random.seed(seed); m=(TCN if kind=='tcn' else LSTMm)(22).to(DEV)
    ya=y[ia]; crit=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(1-ya.mean())/ya.mean()],device=DEV)); opt=optim.AdamW(m.parameters(),lr=3e-4,weight_decay=1e-4)
    sch=optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS); best,bs,ni=0,None,0
    for ep in range(EPOCHS):
        m.train(); perm=np.random.permutation(ia)
        for i in range(0,len(perm),256):
            ix=perm[i:i+256]; opt.zero_grad(); loss=crit(m(torch.tensor(X[ix]).to(DEV)),torch.tensor(y[ix]).to(DEV)); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
        sch.step(); a=roc_auc_score(y[iv],pr(m,X[iv]))
        if a>best: best=a; bs={kk:v.clone() for kk,v in m.state_dict().items()}; ni=0
        else: ni+=1
        if ni>=8: break
    m.load_state_dict(bs); return m
tcn=TCN(22).to(DEV); st=torch.load(CK,map_location=DEV); tcn.load_state_dict(st.get('model_state_dict',st) if isinstance(st,dict) else st); tcn.eval()
p_tcn=pr(tcn,SAs); AU=lambda yy,pp: roc_auc_score(yy,pp)
print("checkpoint TCN holdout AUROC",round(AU(y[hom],p_tcn[hom]),4))
def flat(S,k): return S[:,:,-k:].reshape(len(S),-1)
def lgb_fit(Xtr,ytr,n=NT,**kw):
    pw=(1-ytr.mean())/ytr.mean(); return lgb.LGBMClassifier(n_estimators=n,scale_pos_weight=pw,random_state=0,verbose=-1,colsample_bytree=0.3,**kw).fit(Xtr,ytr)
# flat-window LGB (physics 22) trained 2019-22, used by P1/P2
_flat_cache={}
def flat_lgb_probs():
    if 'p' not in _flat_cache:
        m=lgb_fit(flat(SA[trm],L),y[trm]); _flat_cache['p']=m.predict_proba(flat(SA,L))[:,1]
    return _flat_cache['p']
def ece10(pp,yy):
    e=0
    for lo in np.linspace(0,.9,10):
        k=(pp>=lo)&(pp<lo+.1+1e-9)
        if k.sum(): e+=k.sum()/len(pp)*abs(pp[k].mean()-yy[k].mean())
    return e
def per_race_auc(pp,mask):
    out={}
    for r in np.unique(rnd[mask]):
        k=mask&(rnd==r)
        if 0<y[k].mean()<1: out[r]=AU(y[k],pp[k])
    return out
def boot_ci(vals,n=4000,seed=0):
    vals=np.asarray(vals,float); rg=np.random.RandomState(seed); b=[vals[rg.randint(0,len(vals),len(vals))].mean() for _ in range(n)]; return float(np.percentile(b,2.5)),float(np.percentile(b,97.5))
def episodes(alert,laps):   # alert bool array over consecutive laps of one driver; merge gaps<=1
    idx=np.where(alert)[0]
    if len(idx)==0: return []
    ep=[idx[0]]
    for a,b in zip(idx[:-1],idx[1:]):
        if laps[b]-laps[a]>2: ep.append(b)      # gap_allowed=1 lap
    return ep
# ------------------------------------------------------------------ cliff proxy (observable lap-time cliff) per driver-stint
def stint_events(thr=1.5):
    ev=[]
    d=df.copy(); d['green']=((d.is_sc+d.is_vsc+d.is_yellow+d.is_red)==0)
    for (Y,Rd,D,S_),g in d.groupby(['Year','RoundNumber','Driver','Stint']):
        g=g.sort_values('LapNumber'); g=g[g.green]
        if len(g)<12: continue
        d2=g['DeltaToRep'].values; ln=g['LapNumber'].values; base=np.median(d2[:6]); ex=d2-base
        hit=np.where((ex[:-1]>thr)&(ex[1:]>thr))[0]; hit=hit[hit>=6]
        if len(hit)==0: continue
        c=hit[0]; pre=np.median(d2[max(0,c-5):c]); excess=np.clip(d2-pre,0,None); sev5=float(np.mean(excess[c:c+5]))
        ev.append(dict(year=Y,rnd=Y*100+Rd,drv=f"{Y}-{Rd}-{D}",stint=S_,c_lap=int(ln[c]),end_lap=int(ln[-1]),sev=float(sev5),lap=ln,excess=excess))
    return ev

def race_boot(fn,races,n=400,seed=0):
    rg=np.random.RandomState(seed); out=[]
    for _ in range(n): out.append(fn(rg.choice(races,size=len(races),replace=True)))
    out=np.array(out,float); return float(np.nanmean(out)),float(np.nanpercentile(out,2.5)),float(np.nanpercentile(out,97.5))

from scipy.stats import spearmanr
_p85med=float(np.nanmedian(list(p85.values())))
AGE=np.array([t/p85.get(c,_p85med) for t,c in zip(MA['tl'],MA['comp'])],np.float32)
NTB=min(NT,300); NSEED=1 if QUICK else 3; HZ=5
# ---- per-stint lap tables
ST={}
for (Y,Rd,D,S_),g in df.groupby(['Year','RoundNumber','Driver','Stint']):
    g=g.sort_values('LapNumber'); gr=((g.is_sc+g.is_vsc+g.is_yellow+g.is_red)==0).values
    ST[(f"{Y}-{Rd}-{D}",S_)]=(g.LapNumber.values,g.DeltaToRep.values.astype(float),gr)
def one(i):
    key=(MA['drv'][i],MA['stint'][i]); laps,d,gr=ST[key]; lp=MA['lap'][i]; j=int(np.searchsorted(laps,lp))
    if j>=len(laps) or laps[j]!=lp: return None
    dg=d[gr]
    if len(dg)<8: return None
    base_t=np.median(dg[:6])
    # target: mean excess pace over laps lp..lp+HZ-1, all consecutive and green
    tgt=np.nan
    if j+HZ<=len(laps) and (laps[j:j+HZ]==np.arange(lp,lp+HZ)).all() and gr[j:j+HZ].all(): tgt=float(d[j:j+HZ].mean()-base_t)
    # engineered stint-relative features from PAST laps only
    pg=d[:j][gr[:j]]; f=[np.nan]*6
    if len(pg)>=8:
        b=np.median(pg[:6]); f=[pg[-1]-b,pg[-3:].mean()-b,pg[-5:].mean()-b,np.polyfit(np.arange(5),pg[-5:],1)[0],(np.polyfit(np.arange(10),pg[-10:],1)[0] if len(pg)>=10 else np.nan),pg[-5:].std()]
    return tgt,f
TG=np.full(len(y),np.nan); SF=np.full((len(y),6),np.nan,np.float32)
for i in range(len(y)):
    r=one(i)
    if r is not None: TG[i]=r[0]; SF[i]=r[1]
val=~np.isnan(TG); print("valid targets",val.sum(),"| train",(val&trm).sum(),"test",(val&hom).sum(),"| target mean %.3f sd %.3f"%(np.nanmean(TG),np.nanstd(TG)))
COMP=SA[:,0,-1]; Xage=np.c_[AGE,MA['tl'].astype(np.float32),COMP]
def reg_fit(X,yy,n=NTB): return lgb.LGBMRegressor(n_estimators=n,learning_rate=0.05,colsample_bytree=0.3,random_state=0,verbose=-1).fit(X,yy)
def train_reg(seed):
    X=SAs; ia=np.where(trm&val&~vmask)[0]; iv=np.where(trm&val&vmask)[0]
    torch.manual_seed(seed); np.random.seed(seed); m=TCN(22).to(DEV); opt=optim.AdamW(m.parameters(),lr=3e-4,weight_decay=1e-4); sch=optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
    mu_t=float(TG[ia].mean()); sd_t=float(TG[ia].std()); best=-9;bs=None;ni=0
    def pred(ix):
        m.eval(); o=[]
        with torch.no_grad():
            for k in range(0,len(ix),4096): o.append(m(torch.tensor(X[ix[k:k+4096]]).to(DEV)).cpu().numpy())
        return np.concatenate(o)*sd_t+mu_t
    for ep in range(EPOCHS):
        m.train(); perm=np.random.permutation(ia)
        for k in range(0,len(perm),256):
            ix=perm[k:k+256]; opt.zero_grad(); loss=nn.functional.smooth_l1_loss(m(torch.tensor(X[ix]).to(DEV)),torch.tensor(((TG[ix]-mu_t)/sd_t).astype(np.float32)).to(DEV)); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
        sch.step(); r=spearmanr(TG[iv],pred(iv))[0]
        if r>best: best=r; bs={kk:v.clone() for kk,v in m.state_dict().items()}; ni=0
        else: ni+=1
        if ni>=8: break
    m.load_state_dict(bs); return pred(np.arange(len(y)))
@guard('C')
def C():
    from sklearn.metrics import roc_curve, average_precision_score
    tri=trm&val; tei=hom&val; res={}
    SFf=np.nan_to_num(SF,nan=0.0); has=~np.isnan(SF[:,0])
    onset=has&(SF[:,0]<0.5)&(SF[:,1]<0.5)          # laps where the tyre has NOT yet visibly degraded (last-1 and last-3 excess < 0.5 s)
    print("test laps",int(tei.sum()),"| onset-subset laps",int((tei&onset).sum()))
    XB=np.c_[Xage,SF]; XR=np.c_[flat(SR,L),XB]; XP=np.c_[flat(SA,L),XB]; XN=np.c_[flat(SA[:,:20,:],L),XB]
    FE={'tyre-age only':Xage,'stint-relative + tyre age (BASELINE)':XB,'+ raw-sensor window':XR,'+ physics window':XP,'+ physics window, no ODE':XN}
    for thr in [0.75,1.0,1.5]:
        yb=(TG>thr).astype(np.float32); out={}
        if yb[tri].mean()<0.005 or yb[tei].mean()<0.005: print("thr",thr,"too rare, skipped"); continue
        S={'persistence: last-3-lap excess':SFf[:,1]}
        for nm,X in FE.items(): S[nm]=lgb_fit(X[tri],yb[tri],NTB).predict_proba(X)[:,1]
        for subset_name,msk in [('ALL laps',tei),('ONSET laps (not yet degraded)',tei&onset)]:
            yt=yb[msk]; rr=rnd[msk]; races=np.unique(rr); byr={r:np.where(rr==r)[0] for r in races}
            if yt.sum()<20: print(thr,subset_name,"too few positives",int(yt.sum())); continue
            def auc_on(sc,rs):
                ix=np.concatenate([byr[r] for r in rs]); return AU(yt[ix],sc[ix]) if 0<yt[ix].mean()<1 else np.nan
            def tpr_at(sc,rs,f=0.10):
                ix=np.concatenate([byr[r] for r in rs]); 
                if not 0<yt[ix].mean()<1: return np.nan
                fpr,tpr,_=roc_curve(yt[ix],sc[ix]); return float(np.interp(f,fpr,tpr))
            base=S['stint-relative + tyre age (BASELINE)'][msk]; per=S['persistence: last-3-lap excess'][msk]; rows={}
            for nm,sc in S.items():
                st=sc[msk]; a=AU(yt,st); c=race_boot(lambda rs:auc_on(st,rs),races,300); db=race_boot(lambda rs:auc_on(st,rs)-auc_on(base,rs),races,300); dp=race_boot(lambda rs:auc_on(st,rs)-auc_on(per,rs),races,300); tp=race_boot(lambda rs:tpr_at(st,rs),races,300)
                rows[nm]=dict(auroc=float(a),ci=[c[1],c[2]],d_vs_baseline=db[0],d_vs_baseline_ci=[db[1],db[2]],d_vs_persistence=dp[0],d_vs_persistence_ci=[dp[1],dp[2]],ap=float(average_precision_score(yt,st)),tpr_at_fpr10=tp[0],tpr_ci=[tp[1],tp[2]])
                print(f"  thr>{thr}s {subset_name:30s} {nm:38s} AUROC {a:.3f} [{c[1]:.3f},{c[2]:.3f}] | vs BASE {db[0]:+.3f} [{db[1]:+.3f},{db[2]:+.3f}] | vs persistence {dp[0]:+.3f} [{dp[1]:+.3f},{dp[2]:+.3f}] | TPR@FPR10% {tp[0]:.3f}")
            out[subset_name]=dict(n=int(msk.sum()),pos_rate=float(yt.mean()),models=rows)
        res[f"excess>{thr}s"]=out
    RES['C']=res
C()
print("\n=== PASTE_BACK (send me this block) ==="); print(json.dumps(RES,indent=1,default=lambda o:float(o) if isinstance(o,(np.floating,np.integer)) else str(o)))
