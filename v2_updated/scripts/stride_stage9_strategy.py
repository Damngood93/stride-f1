# STRIDE Stage 9 — STRATEGY VALUE with false-alarm costs: does the pace-loss model beat random / tyre-age / persistence / reactive in a per-stint pit ledger?
# Label-independent events (observable lap-time cliff), train 2019-22, test 2023-26, matched alert rates, race-cluster bootstrap. CPU only. Colab: put stride_features_v3_pathB.parquet in /content/. ~10 min.
import sympy, sympy.logic.boolalg, os, time, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
PQ="/content/stride_features_v3_pathB.parquet" if os.path.exists("/content/stride_features_v3_pathB.parquet") else os.environ.get("PQ","stride_features_v3_pathB.parquet"); OUT=os.environ.get("OUT","/content/stage9_results.json")
QUICK=bool(int(os.environ.get("QUICK","0"))); NT=40 if QUICK else 500; RES={}
PIT=22.0; PEN=0.5; THR_EV=float(os.environ.get("THR_EV","1.5")); THR_Y=1.0
BASE=['compound_enc','LapTime','DeltaToRep','weather_risk_score','temp_volatility_5','driver_deg_rank_norm','TrackTemp','AirTemp','Rainfall','is_sc','is_vsc','is_yellow','is_red','laps_since_sc_end','wind_speed','humidity','gap_to_leader_s','tyre_set_prior_laps','circuit_abrasiveness','sc_deg_interaction']
F=BASE+['thermal_ode_dT','thermal_ode_dW']; L=40; RES={}
RAWF=['compound_enc','LapTime','TrackTemp','AirTemp','Rainfall','wind_speed','humidity','Position','SpeedI1','SpeedI2','SpeedFL','SpeedST','is_sc','is_vsc','is_yellow','is_red','gap_to_leader_s']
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

trm=yr<=2022; hom=yr>=2023
AU=lambda yy,pp: roc_auc_score(yy,pp)
def flat(S,k): return S[:,:,-k:].reshape(len(S),-1)
def lgb_fit(Xtr,ytr,n=NT,**kw):
    pw=(1-ytr.mean())/ytr.mean(); return lgb.LGBMClassifier(n_estimators=n,scale_pos_weight=pw,random_state=0,verbose=-1,colsample_bytree=0.3,**kw).fit(Xtr,ytr)
# flat-window LGB (physics 22) trained 2019-22, used by P1/P2
_flat_cache={}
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

# ======================================================================= STRATEGY LEDGER (per stint, false alarms charged)
# Policy: pit at the FIRST alert lap of a stint. Event = observable lap-time cliff (>THR_EV s above stint baseline, 2 consecutive green laps), first one per stint.
# gain vs NEVER_PIT (seconds, per stint): alert a, onset c, race end R, degradation penalty PEN s per lap from onset, pit loss PIT.
#   no onset in stint            : false alarm  -> -PIT
#   a < c-5                      : premature    -> -PIT   (tyres not yet failing; counted as a false alarm)
#   c-5 <= a < c                 : early, hit   -> PEN*(R-c) - PIT
#   a >= c                       : late         -> PEN*(R-a) - PIT
# REACTIVE-2 (team pits 2 laps after onset):  PEN*(R-c-2) - PIT ;  NEVER_PIT: 0.   Averages are over ALL test stints (so false alarms hurt), and over onset stints.
EV=[e for e in stint_events(THR_EV) if e['year']>=2023]; evk={(e['drv'],e['stint']):e for e in EV}
Rend=df.groupby(['Year','RoundNumber','Driver']).LapNumber.max(); 
def Rof(drv):
    Y,Rd,D=drv.split('-',2); return int(Rend[(int(Y),int(Rd),D)])
tei=hom&val; has=~np.isnan(SF[:,0]); XB=np.c_[Xage,SF]; XP=np.c_[flat(SA,L),XB]; XN=np.c_[flat(SA[:,:20,:],L),XB]
yb=(TG>THR_Y).astype(np.float32); tri=trm&val
print("test stints with onset:",len(EV),"| races",len(np.unique([e['rnd'] for e in EV])))
S={}
S['pace-loss model (physics window + stint-rel + age)']=lgb_fit(XP[tri],yb[tri],min(NT,300)).predict_proba(XP)[:,1]
S['pace-loss model, no ODE']=lgb_fit(XN[tri],yb[tri],min(NT,300)).predict_proba(XN)[:,1]
S['stint-relative + tyre age (no physics)']=lgb_fit(XB[tri],yb[tri],min(NT,300)).predict_proba(XB)[:,1]
S['tyre-age rule']=Xage[:,0].astype(float)
S['persistence: last-3-lap excess']=np.nan_to_num(SF[:,1],nan=-9)
S['random']=None
ONSET_FREE=has&(SF[:,0]<0.5)&(SF[:,1]<0.5)   # alert only from laps that have not yet visibly degraded (a genuine early warning)
cand=tei&has&(MA['tl']>=6)
stint_keys=sorted({(MA['drv'][i],MA['stint'][i]) for i in np.where(tei)[0]}); 
idx_by={}
for i in np.where(cand&ONSET_FREE)[0]: idx_by.setdefault((MA['drv'][i],MA['stint'][i]),[]).append(i)
for k in idx_by: idx_by[k].sort(key=lambda i:MA['lap'][i])
def ledger(score,rate,seed=0):
    sc=np.random.RandomState(seed).rand(len(y)) if score is None else score
    thr=np.quantile(sc[cand&ONSET_FREE],1-rate); rows=[]
    for k in stint_keys:
        rnd_k=int(k[0].split('-')[0])*100+int(k[0].split('-')[1]); R=Rof(k[0]); a=None
        for i in idx_by.get(k,[]):
            if sc[i]>=thr: a=int(MA['lap'][i]); break
        e=evk.get(k); c=e['c_lap'] if e else None
        if e: never=0.0; react=PEN*(R-c-2)-PIT
        else: react=np.nan
        if a is None: g=0.0
        elif c is None or a<c-5: g=-PIT
        elif a<c: g=PEN*(R-c)-PIT
        else: g=PEN*(R-a)-PIT
        rows.append((rnd_k,k[0],e is not None,a is not None,g,react))
    return pd.DataFrame(rows,columns=['rnd','drv','onset','alerted','gain','react'])
def boot(vals,races,n=1500,seed=0):
    rg=np.random.RandomState(seed); R=np.unique(races); m={r:vals[races==r] for r in R}; out=[]
    for _ in range(n):
        s=np.concatenate([m[r] for r in rg.choice(R,len(R))]); out.append(np.nanmean(s))
    return np.percentile(out,[2.5,97.5])
RATES=[0.02,0.05,0.10]; LED={}
for rate in RATES:
    print(f"\n=== alert rate {rate:.0%} of eligible laps (laps not yet degraded) ===")
    rr={nm:ledger(sc,rate) for nm,sc in S.items() if sc is not None}
    rr['random (mean of 10 seeds)']=pd.concat([ledger(None,rate,s).assign(seed=s) for s in range(10)])
    base=rr['random (mean of 10 seeds)']; 
    for nm,r in rr.items():
        ga=r.gain.values; rc=r.rnd.values; ci=boot(ga,rc); ev=r[r.onset]; hit=float(((ev.gain>0)&ev.alerted).mean()) if len(ev) else np.nan
        fa=float((r[~r.onset].alerted).mean()) if (~r.onset).any() else np.nan
        # paired difference vs random (same stints): model gain - mean random gain per stint
        rmean=base.groupby('drv').gain.mean(); d=(r.set_index('drv').gain-rmean.reindex(r.drv.values).values).values if 'seed' not in r else np.zeros(len(r))
        dci=boot(d,rc) if 'seed' not in r else (0,0)
        LED[f"{rate}|{nm}"]=dict(mean_gain_per_stint=float(ga.mean()),ci=ci.tolist(),hit_rate_onset_stints=hit,false_alarm_rate_nononset_stints=fa,d_vs_random=float(np.mean(d)),d_vs_random_ci=list(map(float,dci)),n_stints=int(r.drv.nunique()))
        print(f"  {nm:52s} gain/stint {ga.mean():+6.2f}s [{ci[0]:+.2f},{ci[1]:+.2f}] | hits {hit:.2f} | false-alarm stints {fa:.2f} | vs random {np.mean(d):+.2f} [{dci[0]:+.2f},{dci[1]:+.2f}]")
    r=rr['pace-loss model (physics window + stint-rel + age)']; ev=r[r.onset]; ra=float(np.nanmean(ev.react)); print(f"  REACTIVE-2 on onset stints only: {ra:+.2f}s | model on onset stints only: {ev.gain.mean():+.2f}s | n onset stints {len(ev)}")
    LED[f"{rate}|reactive2_onset_only"]=ra
RES['ledger']=LED; json.dump(RES,open(OUT,"w"),indent=1,default=float)
print("\n=== PASTE_BACK ==="); print(json.dumps(RES,indent=1,default=float))
