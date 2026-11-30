# STRIDE Stage 4 — two blocks (A: honest lead-time/recall, B: label-independent proxy-cliff evaluation). Same setup as Stage 3. Colab: T4 GPU, put parquet + m12v3_pathB_v2.pt in /content/. Run as ONE cell.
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
PQ="/content/stride_features_v3_pathB.parquet"; CK="/content/m12v3_pathB_v2.pt"; OUT="/content/stage4_results.json"
QUICK=False                 # True = 5-minute smoke test
N_SEEDS=5                   # seeds for P4 (TCN & LSTM)
EPOCHS=2 if QUICK else 60
NT=40 if QUICK else 500     # trees for flat-window models
NT_LYO=30 if QUICK else 200
RUN={'A':True,'B':True}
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

# ====================================================================== shared helpers for A and B
EV_ALL=stint_events(1.5)
EVMAP={(e['drv'],e['stint']):e['c_lap'] for e in EV_ALL}
_g=df.assign(_gr=((df.is_sc+df.is_vsc+df.is_yellow+df.is_red)==0)); _n=_g[_g._gr].groupby(['Year','RoundNumber','Driver','Stint']).size()
ELIG={(f"{Y}-{Rd}-{D}",S_) for (Y,Rd,D,S_),n in _n.items() if n>=12}          # stints long enough for the proxy cliff to be detectable
_p85med=float(np.nanmedian(list(p85.values())))
AGE=np.array([t/p85.get(c,_p85med) for t,c in zip(MA['tl'],MA['comp'])],np.float32)     # TyreLife / p85(compound): the label's own ingredient
IDX={}
for i in range(len(y)): IDX.setdefault((MA['drv'][i],MA['stint'][i]),[]).append(i)
IDX={k:np.array(sorted(v,key=lambda j:MA['lap'][j])) for k,v in IDX.items()}
def race_boot(fn,races,n=400,seed=0):
    rg=np.random.RandomState(seed); out=[]
    for _ in range(n):
        out.append(fn(rg.choice(races,size=len(races),replace=True)))
    out=np.array(out,float); return float(np.nanmean(out)),float(np.nanpercentile(out,2.5)),float(np.nanpercentile(out,97.5))
# ====================================================================== A: lead-time & recall, operating point fixed on 2023, evaluated 2024-26, ALL events accounted for
@guard('A')
def A():
    cal=yr==2023; evl=yr>=2024
    hos=[e for e in EV_ALL if e['year']>=2024]; nodes=[k for k in IDX if int(k[0].split('-')[0])>=2024 and k not in EVMAP and k in ELIG]
    scores={'TCN (checkpoint)':p_tcn,'FlatLGB (tyre-label)':flat_lgb_probs(),'TyreLife/p85 only':AGE}
    out={'n_events_2024_26':len(hos),'n_cliff_free_stints':len(nodes),'note':'operating threshold = percentile of 2023 scores, applied unchanged to 2024-26; recall counted over ALL cliffs; "scorable" = a full 40-lap window exists before the cliff'}
    n_scor=sum(1 for e in hos if len(IDX.get((e['drv'],e['stint']),[]))>0 and (MA['lap'][IDX[(e['drv'],e['stint'])]]<e['c_lap']).any()); out['n_scorable']=n_scor
    print(f"A: {len(hos)} proxy cliffs in 2024-26, {n_scor} have >=1 scored lap before the cliff (a 40-lap window must exist); {len(nodes)} cliff-free stints for false alarms")
    for nm,pm in scores.items():
        rows=[]
        for q in [50,60,70,80,90,95]:
            th=np.percentile(pm[cal],q); hit=[];lead=[];race=[]
            for e in hos:
                k=IDX.get((e['drv'],e['stint']),np.array([],int))
                k=k[MA['lap'][k]<e['c_lap']] if len(k) else k
                sc=len(k)>0; h=0;ld=np.nan
                if sc:
                    a=k[pm[k]>=th]
                    if len(a): h=1; ld=e['c_lap']-MA['lap'][a[0]]
                hit.append((sc,h,ld)); race.append(e['rnd'])
            hit=np.array(hit,float); race=np.array(race); sc=hit[:,0]==1; h=hit[:,1]==1; ld=hit[:,2]
            fa=np.mean([ (pm[IDX[k]]>=th).any() for k in nodes if len(IDX.get(k,[]))>0]) if nodes else np.nan
            def rec(rs,thr_lead=None):
                m=np.isin(race,rs); s=sc&m
                if s.sum()==0: return np.nan
                return float(((h&s)&((ld>=thr_lead) if thr_lead else True)).sum()/s.sum())
            races=np.unique(race); r0=rec(races); r3=rec(races,3)
            c0=race_boot(rec,races); c3=race_boot(lambda r:rec(r,3),races)
            rows.append(dict(pct=q,thr=float(th),recall_scorable=r0,recall_ci=[c0[1],c0[2]],recall_lead_ge3=r3,recall_ge3_ci=[c3[1],c3[2]],recall_all_events=float((h).sum()/len(hos)),median_lead=float(np.nanmedian(ld[h])) if h.any() else None,false_alarm_stint_rate=float(fa)))
            print(f"  {nm:22s} p{q}: recall(scorable) {r0:.3f} [{c0[1]:.3f},{c0[2]:.3f}]  recall lead>=3 {r3:.3f}  median lead {rows[-1]['median_lead']}  false-alarm stints {fa:.3f}")
        out[nm]=rows
    RES['A']=out
# ====================================================================== B: evaluation against a label that is NOT a function of tyre age
@guard('B')
def B():
    cal=yr<=2022; te=yr>=2023; NTB=min(NT,300); res={}
    for Hh in [3,5,8]:
        lab=np.zeros(len(y),np.float32); val=np.zeros(len(y),bool)
        for i in range(len(y)):
            key=(MA['drv'][i],MA['stint'][i])
            if key not in ELIG: continue
            c=EVMAP.get(key)
            if c is None: val[i]=True; continue
            lp=MA['lap'][i]
            if lp>=c: continue
            val[i]=True; lab[i]=1.0 if (c-lp)<=Hh else 0.0
        tr_i=cal&val; te_i=te&val
        print(f"B H={Hh}: train n={tr_i.sum()} pos={lab[tr_i].mean():.4f} | test n={te_i.sum()} pos={lab[te_i].mean():.4f}")
        Xage=np.c_[AGE,MA['tl'].astype(np.float32),SA[:,0,-1]]
        m_phys=lgb_fit(flat(SA[tr_i],L),lab[tr_i],NTB); m_raw=lgb_fit(flat(SR[tr_i],L),lab[tr_i],NTB); m_age=lgb_fit(Xage[tr_i],lab[tr_i],NTB)
        S_={'TyreLife/p85 (no training)':AGE[te_i],'TCN (tyre-label checkpoint)':p_tcn[te_i],'FlatLGB (tyre-label)':flat_lgb_probs()[te_i],
            'LGB tyre-age only (proxy-trained)':m_age.predict_proba(Xage[te_i])[:,1],'FlatLGB physics (proxy-trained)':m_phys.predict_proba(flat(SA[te_i],L))[:,1],'FlatLGB raw (proxy-trained)':m_raw.predict_proba(flat(SR[te_i],L))[:,1]}
        yt=lab[te_i]; rr=rnd[te_i]; races=np.unique(rr); byr={r:np.where(rr==r)[0] for r in races}
        def auc_on(s,rs):
            ix=np.concatenate([byr[r] for r in rs]); 
            return AU(yt[ix],s[ix]) if 0<yt[ix].mean()<1 else np.nan
        base='LGB tyre-age only (proxy-trained)'; rows={}
        for nm,s in S_.items():
            a=AU(yt,s); ci=race_boot(lambda rs:auc_on(s,rs),races); d=race_boot(lambda rs:auc_on(s,rs)-auc_on(S_[base],rs),races)
            rows[nm]=dict(auroc=float(a),ci=[ci[1],ci[2]],delta_vs_age_only=d[0],delta_ci=[d[1],d[2]])
            print(f"  {nm:36s} AUROC {a:.4f} [{ci[1]:.4f},{ci[2]:.4f}]  d vs tyre-age-only {d[0]:+.4f} [{d[1]:+.4f},{d[2]:+.4f}]")
        res[f"H{Hh}"]=dict(n_test=int(te_i.sum()),pos_rate=float(yt.mean()),models=rows)
    RES['B']=res
A(); B()
print("\n=== PASTE_BACK (send me this block) ==="); print(json.dumps(RES,indent=1,default=lambda o:float(o) if isinstance(o,(np.floating,np.integer)) else str(o)))
