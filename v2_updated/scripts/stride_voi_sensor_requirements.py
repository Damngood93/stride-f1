# STRIDE Stage 10 — OVERNIGHT BATTERY. Blocks: A (B4 leave-race-out boosters), B (pace-loss model boosters), C (strategy value on OBSERVED pace loss, tuned thresholds).
# Label-independent events (observable lap-time cliff), train 2019-22, test 2023-26, matched alert rates, race-cluster bootstrap. CPU only. Colab: put stride_features_v3_pathB.parquet in /content/. ~10 min.
import sympy, sympy.logic.boolalg, os, time, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
PQ="/content/stride_features_v3_pathB.parquet" if os.path.exists("/content/stride_features_v3_pathB.parquet") else os.environ.get("PQ","stride_features_v3_pathB.parquet"); OUT=os.environ.get("OUT","/content/stage11_results.json")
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
        g=g.sort_values('LapNumber').iloc[1:-1]; g=g[g.green]   # CLEAN: drop out-lap and in-lap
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
    g=g.sort_values('LapNumber'); gr=((g.is_sc+g.is_vsc+g.is_yellow+g.is_red)==0).values.copy()
    gr[0]=False; gr[-1]=False   # CLEAN: drop out-lap (first) and in-lap (last) of every stint -> they carry pit-lane time, not tyre wear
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


def jsave(): json.dump(RES,open(OUT,"w"),indent=1,default=lambda o:float(o) if isinstance(o,(np.floating,np.integer)) else str(o))
def boot_races(vals,races,n=1500,seed=0):
    rg=np.random.RandomState(seed); R=np.unique(races); m={r:vals[races==r] for r in R}; out=[]
    for _ in range(n): out.append(np.nanmean(np.concatenate([m[r] for r in rg.choice(R,len(R))])))
    return [float(np.percentile(out,2.5)),float(np.percentile(out,97.5))]
# ---------------- shared tables for the decision-focused model: V(a)=observed excess pace from lap a to stint end minus pit cost
Rend_=df.groupby(['Year','RoundNumber','Driver']).LapNumber.max()
def Rof2(drv):
    Y,Rd,D=drv.split('-',2); return int(Rend_[(int(Y),int(Rd),D)])
STI={}
for (drv,s_),(laps,d,gr) in ST.items():
    g=d[gr]
    if len(g)<8: continue
    base=np.median(g[:6]); ex_=np.clip(d-base,0,None); ex_[~gr]=0.0; STI[(drv,s_)]=(laps,ex_)   # non-green / in / out laps contribute 0
def prep_E():
    n=len(y); REM=np.full(n,np.nan,np.float32); CUM=np.full(n,np.nan,np.float32); keyi=[None]*n
    for i in range(n):
        k=(MA['drv'][i],MA['stint'][i])
        if k not in STI or not has[i]: continue
        laps,ex=STI[k]; m=laps>=MA['lap'][i]; CUM[i]=ex[m].sum(); REM[i]=Rof2(MA['drv'][i])-MA['lap'][i]; keyi[i]=k
    okE=~np.isnan(CUM)&(MA['tl']>=6); RF=np.array([Rof2(d_) for d_ in MA['drv']],float)
    return CUM,keyi,okE,np.c_[REM,REM/np.maximum(RF,1),MA['tl']]
# ============================================================ BLOCK F — robustness of the decision-focused strategy result
# Seeds x two protocols x pit cost x feature set.  S1: train<=2022 (tau tuned out-of-fold on 2019-22) -> test 2023-26.   S2: train<=2023 (tau tuned out-of-fold on 2019-23) -> test 2024-26.
def block_F():
    from sklearn.model_selection import GroupKFold
    CUM,keyi,okE,XR_=prep_E(); FE={'baseline (stint-rel+age+laps-remaining)':np.c_[XB,XR_],'physics window + laps-remaining':np.c_[XP,XR_]}
    SEEDS=[0] if QUICK else [0,1,2]; res={}
    for sname,(trn_max,test_lo) in {'S1 train<=2022, test 2023-26':(2022,2023),'S2 train<=2023, test 2024-26':(2023,2024)}.items():
        trm_=(yr<=trn_max); tem_=(yr>=test_lo)
        for PIT_ in (18.0,22.0):
            V=CUM-PIT_
            for fn,X in FE.items():
                per_seed=[]; per_year={}
                for sd_ in SEEDS:
                    mk=lambda:lgb.LGBMRegressor(n_estimators=min(NT,200),learning_rate=0.05,colsample_bytree=0.3,subsample=0.8,subsample_freq=1,min_child_samples=100,random_state=sd_,verbose=-1)
                    sc=np.full(len(y),np.nan); tri_=np.where(trm_&okE)[0]
                    for a,b_ in GroupKFold(4).split(tri_,groups=rnd[tri_]): sc[tri_[b_]]=mk().fit(X[tri_[a]],V[tri_[a]]).predict(X[tri_[b_]])
                    te_=np.where(tem_&okE)[0]; sc[te_]=mk().fit(X[tri_],V[tri_]).predict(X[te_])
                    def policy(mask,tau):
                        rows={}
                        for i in np.where(mask&okE)[0]: rows.setdefault(keyi[i],[]).append(i)
                        out=[]
                        for k,ix in rows.items():
                            ix.sort(key=lambda j:MA['lap'][j]); g=0.0
                            for j in ix:
                                if sc[j]>tau: g=float(V[j]); break
                            out.append((int(k[0].split('-')[0]),int(k[0].split('-')[0])*100+int(k[0].split('-')[1]),g,g!=0.0))
                        return pd.DataFrame(out,columns=['year','rnd','gain','alerted'])
                    best=None
                    for tau in (0,2,4,6,8,10,14,18,24):
                        g=policy(trm_,tau).gain.mean()
                        if best is None or g>best[0]: best=(g,tau)
                    r=policy(tem_,best[1]); per_seed.append((float(r.gain.mean()),best[1],float(r.alerted.mean()),boot_races(r.gain.values,r.rnd.values)))
                    if sd_==SEEDS[0]:
                        for y_,gg in r.groupby('year'): per_year[int(y_)]=float(gg.gain.mean())
                gm=np.array([p[0] for p in per_seed]); res[f"{sname}|PIT{PIT_:.0f}|{fn}"]=dict(seed_gains=gm.tolist(),mean=float(gm.mean()),sd=float(gm.std()),taus=[p[1] for p in per_seed],ci_seed0=per_seed[0][3],extra_stops_per_stint=float(np.mean([p[2] for p in per_seed])),per_year_seed0=per_year)
                print(f"{sname} | PIT {PIT_:.0f}s | {fn:42s} gain/stint mean {gm.mean():+.2f}s (sd {gm.std():.2f} over {len(SEEDS)} seeds, seed0 CI [{per_seed[0][3][0]:+.2f},{per_seed[0][3][1]:+.2f}]) | tau {[p[1] for p in per_seed]} | per-year {({k:round(v,2) for k,v in per_year.items()})}")
    RES['F']=res; jsave()

# ============================================================ BLOCK D — exposure (observed, no model), CLEAN: out-lap / in-lap / non-green laps excluded
def block_D():
    rows=[]
    for e in stint_events(THR_EV):
        k=(e['drv'],e['stint']); laps,ex=STI[k]; m=laps>=e['c_lap']
        rows.append((e['year'],float(ex[m].sum()),int(m.sum()),e['drv'].split('-')[2]))
    t=pd.DataFrame(rows,columns=['year','exposure_s','laps_after_onset','drv']); res={}
    for y_,g in t.groupby('year'): res[int(y_)]=dict(n=int(len(g)),mean_exposure_s=float(g.exposure_s.mean()),median=float(g.exposure_s.median()),share_over_22s=float((g.exposure_s>22).mean()))
    res['all']=dict(n=int(len(t)),mean_exposure_s=float(t.exposure_s.mean()),median=float(t.exposure_s.median()),share_over_22s=float((t.exposure_s>22).mean()),mean_laps=float(t.laps_after_onset.mean()))
    for k_,v in res.items(): print("exposure",k_,v)
    RES['D']=res; jsave()
# ============================================================ BLOCK G — case-study figure: real stints, model score, observed excess pace, the team's stop, seconds at stake
def block_G():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(FIGDIR,exist_ok=True); tri=trm&val; yb=(TG>1.0).astype(np.float32)
    sc=lgb_fit(XP[tri],yb[tri],min(NT,300)).predict_proba(XP)[:,1]; te=hom&has
    thr=np.quantile(sc[te],0.95)                       # operating point: alert on the top 5% of 2023-26 scores
    cand=[]
    for e in stint_events(THR_EV):
        if e['year']<2023: continue
        k=(e['drv'],e['stint']); laps,d,gr=ST[k]; g=d[gr]; base=np.median(g[:6]); ex=np.clip(d-base,0,None); m=laps>=e['c_lap']
        idx=[i for i in np.where(has&(MA['drv']==e['drv'])&(MA['stint']==e['stint']))[0]]
        if len(idx)<8: continue
        cand.append(dict(k=k,e=e,exp=float(ex[m].sum()),laps=laps,d=d,gr=gr,base=base,idx=sorted(idx,key=lambda i:MA['lap'][i])))
    cand.sort(key=lambda c:-c['exp']); pick=[]; seen=set()
    for c in cand:
        rk=(c['e']['rnd'])
        if rk in seen: continue
        if 8<=c['e']['end_lap']-c['e']['c_lap']<=20: pick.append(c); seen.add(rk)
        if len(pick)==3: break
    fig,axs=plt.subplots(2,len(pick),figsize=(5.2*len(pick),6.2),sharex='col',gridspec_kw=dict(height_ratios=[1.5,1]),dpi=200)
    for j,c in enumerate(pick):
        e=c['e']; laps,d,gr,base=c['laps'],c['d'],c['gr'],c['base']; ex=d-base; a=axs[0,j]; b=axs[1,j]
        a.plot(laps[gr],ex[gr],'-o',ms=3,color='#4b3b9a',lw=1.4,label='observed excess pace'); a.axhline(0,color='#888',lw=.6)
        a.axvline(e['c_lap'],color='#d9480f',ls='--',lw=1.2); a.axvline(e['end_lap'],color='#111',ls='-',lw=1.4)
        m=(laps>=e['c_lap'])&gr; a.fill_between(laps[m],0,np.clip(ex[m],0,None),color='#d9480f',alpha=.25)
        yy,rd,dr=e['drv'].split('-',2); a.set_title(f"{dr}, {yy} round {rd} (stint {int(e['stint'])})\n{c['exp']:.0f} s lost after onset, {e['end_lap']-e['c_lap']} laps before the stop",fontsize=9)
        a.text(e['c_lap'],a.get_ylim()[1]*0.96,' onset',color='#d9480f',fontsize=8,va='top'); a.text(e['end_lap'],a.get_ylim()[1]*0.96,'team stop ',color='#111',fontsize=8,va='top',ha='right')
        L_=[MA['lap'][i] for i in c['idx']]; S_=[sc[i] for i in c['idx']]; b.plot(L_,S_,'-',color='#1c7ed6',lw=1.6); b.axhline(thr,color='#555',ls=':',lw=1); b.axvline(e['c_lap'],color='#d9480f',ls='--',lw=1.2); b.axvline(e['end_lap'],color='#111',lw=1.4)
        b.set_ylim(0,1.15); b.set_xlabel('lap'); 
        if j==0: a.set_ylabel('excess pace (s)'); b.set_ylabel('P(excess>1 s)')
        al=[l for l,s in zip(L_,S_) if s>=thr]
        if al: b.scatter([al[0]],[S_[L_.index(al[0])]],color='#c92a2a',zorder=5,s=28); b.text(al[0],S_[L_.index(al[0])]+.04,f" first alert (lap {int(al[0])})",fontsize=8,color='#c92a2a',va='bottom',ha='left',clip_on=True)
    fig.suptitle('Real 2023–2026 stints: pace lost between cliff onset and the team\'s stop, and the physics-window model score\n(dotted = operating threshold, top 5% of scores; model trained on 2019–2022 only)',fontsize=10)
    fig.tight_layout(rect=[0,0,1,0.93]); fig.savefig(f"{FIGDIR}/Figure6_CaseStudy_PaceLoss.png",bbox_inches='tight'); print("saved",f"{FIGDIR}/Figure6_CaseStudy_PaceLoss.png")
    RES['G']=[dict(stint=c['k'],exposure_s=c['exp'],onset=c['e']['c_lap'],stop=c['e']['end_lap']) for c in pick]; jsave()


# ============================================================ VALUE-OF-INFORMATION: how accurately must pace-loss SEVERITY be known for early stops to pay?
# H: oracle ceiling.  I: model/feature/policy variants for the decision-focused stop rule (train<=2022 -> test 2023-26, tau tuned out-of-fold on training years).
from sklearn.model_selection import GroupKFold
def _ix(nm): return RAWF.index(nm)
def _slopes(S,ch,k):
    x=np.arange(k)-(k-1)/2; return (S[:,ch,-k:]*x[None,:]).sum(1)/(x**2).sum()
def make_XE():
    XE=np.c_[tuple(_slopes(SR,_ix(c),k) for c in ('LapTime','TrackTemp','SpeedI1','SpeedFL','SpeedST','Position') for k in (5,10))]
    return np.c_[XE,SR[:,_ix('LapTime'),-5:].std(1),SR[:,_ix('LapTime'),-10:].std(1),SR[:,_ix('SpeedST'),-5:].mean(1)-SR[:,_ix('SpeedST'),-20:-5].mean(1)]
def stint_table(mask,okE,keyi):
    rows={}
    for i in np.where(mask&okE)[0]: rows.setdefault(keyi[i],[]).append(i)
    for k in rows: rows[k].sort(key=lambda j:MA['lap'][j])
    return rows

# =====================================================================================================
# VALUE-OF-INFORMATION / SENSOR-REQUIREMENTS ANALYSIS  (simulation-based requirements analysis; REAL stints are the input; NO sensor readings are fabricated)
#  1. TODAY: how well does our lap-time-only model predict the pace that will still be lost until the team's own stop (S = remaining excess, seconds)?  RMSE, log-error, R2 on real 2023-26 stints.
#  2. CURVE: replace the model's severity estimate by "truth + noise of size e" on the same real stints, re-tune the stop threshold on 2019-22, measure realised gain on 2023-26 -> gain-vs-error curve.
#  3. LADDER: add information sources one by one (tyre age -> pace history -> physics window -> trends) and place each on the curve (validity check: does the synthetic-noise curve track the real model?).
#  4. REQUIREMENT: error needed to capture 50/70/90% of the oracle gain, at 18 s and 22 s pit loss.
# =====================================================================================================
from sklearn.model_selection import GroupKFold
class Pol:
    """vectorised 'stop at first lap whose score exceeds tau' over per-stint row groups"""
    def __init__(s_,rows,keyi):
        ks=[keyi[i] for i in rows]; sid={k:n for n,k in enumerate(dict.fromkeys(ks))}
        a=np.array([sid[k] for k in ks]); lap=MA['lap'][rows]; o=np.lexsort((lap,a)); s_.rows=np.asarray(rows)[o]; a=a[o]
        s_.starts=np.r_[0,np.where(np.diff(a)>0)[0]+1]; s_.n=len(s_.starts); s_.pos=np.arange(len(a))
        s_.rnd=np.array([rnd[r] for r in s_.rows[s_.starts]])
    def gain(s_,score,V,tau):
        sc=score[s_.rows]; BIG=len(sc)+1; cand=np.where(sc>tau,s_.pos,BIG); first=np.minimum.reduceat(cand,s_.starts)
        g=np.zeros(s_.n); ok=first<BIG; g[ok]=V[s_.rows][first[ok]]; return g
TAUS=np.arange(-6,32,2.0)
def tune_eval(Ptr,Pte,sc_tr,sc_te,V):
    best=max(((Ptr.gain(sc_tr,V,t).mean(),t) for t in TAUS)); return Pte.gain(sc_te,V,best[1]),best[1]
def boot_idx(rnd_arr,B,seed=0):
    rg=np.random.RandomState(seed); R=np.unique(rnd_arr); where={r:np.where(rnd_arr==r)[0] for r in R}
    return [np.concatenate([where[r] for r in rg.choice(R,len(R))]) for _ in range(B)]
def block_V():
    CUM,keyi,okE,XR_=prep_E(); XE=make_XE()
    tri=np.where(trm&okE)[0]; te=np.where(hom&okE)[0]; S_true=CUM
    Ptr=Pol(tri,keyi); Pte=Pol(te,keyi); BI=boot_idx(Pte.rnd,600 if QUICK else 1500)
    sidmap={}; SID=np.full(len(y),-1)
    for i_ in np.where(okE)[0]: SID[i_]=sidmap.setdefault(keyi[i_],len(sidmap))
    NS=len(sidmap)
    LAD={'L0 tyre age + laps remaining':np.c_[Xage,XR_],'L1 + stint-relative pace history':np.c_[XB,XR_],'L2 + physics window (22 ch x 40 laps)':np.c_[XP,XR_],'L3 + raw trends (speed, position, temp)':np.c_[XP,XE,XR_]}
    seeds=[0] if QUICK else [0,1,2]; res={'ladder':{},'curve':{}}; PRED={}
    for nm,X in LAD.items():
        ps=[]
        for sd in seeds:
            mk=lambda:lgb.LGBMRegressor(n_estimators=min(NT,300),learning_rate=0.04,colsample_bytree=0.3,subsample=0.8,subsample_freq=1,min_child_samples=100,reg_lambda=5.0,random_state=sd,verbose=-1)
            p=np.full(len(y),np.nan)
            for a,b_ in GroupKFold(4).split(tri,groups=rnd[tri]): p[tri[b_]]=mk().fit(X[tri[a]],S_true[tri[a]]).predict(X[tri[b_]])
            p[te]=mk().fit(X[tri],S_true[tri]).predict(X[te]); ps.append(p)
        PRED[nm]=np.mean(ps,0)
    # ---- how persistent are the real model's errors within a stint?  (lag-1 autocorrelation of residuals on test rows) -> PI
    def lag1(P):
        r=(P-S_true); a=[];b=[]
        for k,ix in Pte_groups.items():
            rr=r[ix]; 
            if len(rr)>2: a.append(rr[:-1]); b.append(rr[1:])
        a=np.concatenate(a); b=np.concatenate(b); return float(np.corrcoef(a,b)[0,1])
    Pte_groups={}
    for pos_,st_ in enumerate(Pte.starts):
        en=Pte.starts[pos_+1] if pos_+1<len(Pte.starts) else len(Pte.rows); Pte_groups[pos_]=Pte.rows[st_:en]
    PI={nm:max(0.0,min(0.98,lag1(PRED[nm]))) for nm in LAD}; PI_main=PI['L3 + raw trends (speed, position, temp)']; res['error_persistence_lag1']=PI
    print("lag-1 autocorrelation of the real model's residuals within a stint (error persistence):",{k.split(' ')[0]:round(v,2) for k,v in PI.items()})
    PITS=(18.0,22.0); R2S=np.array([0,.05,.1,.15,.2,.3,.4,.5,.6,.7,.8,.9,.95,1.0]); ND=6 if QUICK else 20; rg=np.random.RandomState(7)
    mu=float(S_true[tri].mean()); sd_=float(S_true[tri].std()); print(f"remaining pace loss S on training rows: mean {mu:.2f}s sd {sd_:.2f}s")
    def synth(r2,pi,pit):
        """calibrated noisy predictor of S with explained variance r2 and error persistence pi:  S_hat = mu + rho*sd*(rho*u + sqrt(1-rho^2)*z)"""
        rho=np.sqrt(r2); u=(S_true-mu)/sd_; z=np.sqrt(pi)*rg.normal(size=NS+1)[SID]+np.sqrt(1-pi)*rg.normal(size=len(y))
        return mu+rho*sd_*(rho*u+np.sqrt(max(1-r2,0))*z)-pit
    curves={}
    for pit in PITS:
        V=CUM-pit; oracle,_=tune_eval(Ptr,Pte,V,V,V); res['curve'][f'PIT{pit:.0f}|oracle']=float(oracle.mean()); print(f"PIT {pit:.0f}s | oracle (exact severity): {oracle.mean():+.3f} s/stint over {len(oracle)} test stints")
        for tag,pi in (('main',PI_main),('iid errors',0.0),('fully persistent errors',0.95)):
            G=[]; AUC_=[]
            for r2 in R2S:
                gs=[];au=[]
                for _ in range(ND):
                    s_tr=synth(r2,pi,pit); s_te=synth(r2,pi,pit); gs.append(tune_eval(Ptr,Pte,s_tr,s_te,V)[0]); au.append(roc_auc_score(S_true[te]>pit,s_te[te]))
                G.append(np.mean(gs,0)); AUC_.append(float(np.mean(au)))
            G=np.array(G); frac=np.array([[G[l][bi].mean()/oracle[bi].mean() for l in range(len(R2S))] for bi in BI])
            curves[(pit,tag)]=dict(G=G,frac=frac,oracle=oracle,auc=np.array(AUC_)); lo,hi=np.percentile(frac,[2.5,97.5],axis=0)
            res['curve'][f'PIT{pit:.0f}|{tag}']=dict(auc_synth=AUC_,r2=R2S.tolist(),gain=G.mean(1).tolist(),frac_mean=frac.mean(0).tolist(),frac_lo=lo.tolist(),frac_hi=hi.tolist())
    # ---- today + ladder
    for nm in LAD:
        P=PRED[nm]; S=S_true[te]; Sh=np.clip(P[te],0,None); big=S>=8
        rmse=float(np.sqrt(np.mean((Sh-S)**2))); r2=float(1-np.sum((P[te]-S)**2)/np.sum((S-S.mean())**2)); slog=float(np.std(np.log((Sh+1)/(S+1))))
        rr=rnd[te]; Rr=np.unique(rr); wh={r:np.where(rr==r)[0] for r in Rr}; rg2=np.random.RandomState(3); rb=[];r2b=[]
        for _ in range(300):
            ix=np.concatenate([wh[r] for r in rg2.choice(Rr,len(Rr))]); rb.append(np.sqrt(np.mean((Sh[ix]-S[ix])**2))); r2b.append(1-np.sum((P[te][ix]-S[ix])**2)/np.sum((S[ix]-S[ix].mean())**2))
        d=dict(r2=r2,r2_ci=[float(np.percentile(r2b,2.5)),float(np.percentile(r2b,97.5))],rmse_s=rmse,rmse_ci=[float(np.percentile(rb,2.5)),float(np.percentile(rb,97.5))],rmse_on_rows_with_S_ge_8s=float(np.sqrt(np.mean((Sh[big]-S[big])**2))),sigma_log=slog,persistence=PI[nm])
        for pit in PITS:
            V=CUM-pit; g,tau=tune_eval(Ptr,Pte,P-pit,P-pit,V); ora=curves[(pit,'main')]['oracle'].mean()
            d[f'gain_PIT{pit:.0f}']=float(g.mean()); d[f'gain_PIT{pit:.0f}_ci']=boot_races(g,Pte.rnd); d[f'captured_PIT{pit:.0f}']=float(g.mean()/ora)
            d[f'synthetic_curve_gain_at_same_R2_PIT{pit:.0f}']=float(np.interp(max(r2,0),R2S,curves[(pit,'main')]['G'].mean(1)))
            au_real=float(roc_auc_score(S_true[te]>pit,P[te])); d[f'auc_S_exceeds_pit_PIT{pit:.0f}']=au_real; ca=curves[(pit,'main')]; o=np.argsort(ca['auc']); d[f'synthetic_curve_gain_at_same_AUC_PIT{pit:.0f}']=float(np.interp(au_real,ca['auc'][o],ca['G'].mean(1)[o]))
        res['ladder'][nm]=d
        print(f"{nm:44s} R2 {r2:+.3f} [{d['r2_ci'][0]:+.2f},{d['r2_ci'][1]:+.2f}] | RMSE {rmse:5.2f}s | gain@18 {d['gain_PIT18']:+.2f} ({d['captured_PIT18']*100:.0f}% of oracle) | gain@22 {d['gain_PIT22']:+.2f} ({d['captured_PIT22']*100:.0f}%) | AUC(S>pit) {d['auc_S_exceeds_pit_PIT18']:.3f}/{d['auc_S_exceeds_pit_PIT22']:.3f} | synthetic curve gain at same R2: {d['synthetic_curve_gain_at_same_R2_PIT18']:+.2f}/{d['synthetic_curve_gain_at_same_R2_PIT22']:+.2f} | at same AUC: {d['synthetic_curve_gain_at_same_AUC_PIT18']:+.2f}/{d['synthetic_curve_gain_at_same_AUC_PIT22']:+.2f}  <- validity checks (real gain is the line above)")
    # ---- requirement
    print("\n=== REQUIREMENT: explained variance (R2) of remaining pace loss needed to capture X% of the oracle gain (95% race-cluster CI; errors as persistent as the real model's) ===")
    req={}
    def cross(fr,f):
        if fr[-1]<f: return np.nan
        for i in range(len(R2S)-1):
            if fr[i]<f<=fr[i+1]: return float(R2S[i]+(R2S[i+1]-R2S[i])*(f-fr[i])/(fr[i+1]-fr[i]))
        return 0.0 if fr[0]>=f else np.nan
    for pit in PITS:
        c=curves[(pit,'main')]
        for f in (0.25,0.5,0.7,0.9):
            pt=cross(c['frac'].mean(0),f); bs=[cross(c['frac'][b],f) for b in range(len(BI))]; lo,hi=(np.nanpercentile(bs,[2.5,97.5]) if np.isfinite(bs).any() else (np.nan,np.nan))
            req[f'PIT{pit:.0f}|{int(f*100)}%']=dict(R2=pt,ci=[float(lo),float(hi)]); print(f" pit {pit:.0f}s | capture {int(f*100)}% of oracle | needs R2 >= {pt:.2f}  [{lo:.2f},{hi:.2f}]")
    res['requirement']=req; RES['V']=res; jsave()
    cols=['#c92a2a','#e8590c','#2b8a3e','#5f3dc4']
    fig,axs=plt.subplots(1,2,figsize=(12.5,4.7),sharey=True)
    for a,pit in zip(axs,PITS):
        for tag,ls,al in (('iid errors',':',.0),('fully persistent errors','--',.0),('main','-',.18)):
            c=curves[(pit,tag)]; m=c['frac'].mean(0)*100; lab={'main':f'synthetic information (error persistence {PI_main:.2f}, as in real model)','iid errors':'errors independent lap to lap','fully persistent errors':'errors fully persistent in a stint'}[tag]
            if tag=='main': lo,hi=np.percentile(c['frac'],[2.5,97.5],axis=0)*100; a.fill_between(R2S,lo,hi,color='#1971c2',alpha=.18)
            a.plot(R2S,m,ls,color='#1971c2' if tag=='main' else '#868e96',marker='o' if tag=='main' else None,ms=3,label=lab)
        for f_ in (50,70,90): a.axhline(f_,color='#bbb',lw=.7,ls='-.'); a.text(.01,f_+1.5,f'{f_}% of oracle',fontsize=7,color='#666')
        for (nm,d),col in zip(res['ladder'].items(),cols): a.errorbar([max(d['r2'],0)],[d[f'captured_PIT{pit:.0f}']*100],xerr=[[max(d['r2'],0)-max(d['r2_ci'][0],0)],[max(d['r2_ci'][1],0)-max(d['r2'],0)]],fmt='o',color=col,mec='k',ms=7,zorder=5,label='real: '+nm.split(' (')[0])
        a.set_title(f'pit-lane loss {pit:.0f} s',fontsize=10); a.set_xlabel('explained variance R² of remaining pace loss (real 2023–26 stints)',fontsize=9); a.set_ylim(-12,105); a.set_xlim(-.02,1.02)
    axs[0].set_ylabel('share of oracle gain captured (%)'); axs[1].legend(fontsize=6.5,loc='lower right')
    fig.suptitle('Value of information — simulation-based requirements analysis on real 2019–2026 stints (curves = synthetic information, dots = real models)',fontsize=10)
    fig.savefig(f"{FIGDIR}/FigureVOI1_ValueOfInformation.png",dpi=170,bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.4,4.3)); x=np.arange(len(LAD)); w=.38; nm_=[n.split(' (')[0] for n in LAD]
    for k,(pit,col) in enumerate(((18.0,'#1971c2'),(22.0,'#e8590c'))):
        ax.bar(x+(k-.5)*w,[res['ladder'][n][f'gain_PIT{pit:.0f}'] for n in LAD],w,color=col,label=f'pit {pit:.0f} s'); ax.hlines(curves[(pit,'main')]['oracle'].mean(),-.5,len(LAD)-.5,color=col,ls='--',lw=1)
    ax.set_xticks(x); ax.set_xticklabels([n.replace(' + ','\n+ ') for n in nm_],fontsize=7); ax.set_ylabel('realised gain per stint (s); dashed = oracle'); ax.legend(fontsize=8); ax.set_title('Information ladder on real stints',fontsize=9)
    fig.savefig(f"{FIGDIR}/FigureVOI2_InformationLadder.png",dpi=170,bbox_inches='tight'); plt.close(fig)
    print("\n=== CANDIDATE SENSOR CHANNELS (hypotheses to validate with a team; NOT in public data) ===")
    for t in ("tyre surface/carcass temperature -> grip window and thermal degradation state","tyre pressure (hot, per corner) -> contact patch and wear rate","tyre wear / tread-depth estimate -> direct remaining-life signal","brake-temperature and tyre-slip proxies -> load history","(public already, used): lap time, sector speeds, track temp, tyre age"): print(" -",t)
    print("\nRead-out: the distance between the real models (dots) and the 50/70/90% lines IS the sensor requirement, in units of explained variance of remaining pace loss.")

XB=np.c_[Xage,SF]; XP=np.c_[flat(SA,L),XB]; has=~np.isnan(SF[:,0]); FIGDIR=os.environ.get("FIGDIR","/content/figs"); os.makedirs(FIGDIR,exist_ok=True)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
for nm,fn in (('V',block_V),):
    print(f"\n{'='*24} BLOCK {nm} {'='*24}"); t0=time.time()
    try: fn()
    except Exception as e:
        import traceback; traceback.print_exc(); RES[nm+'_ERROR']=str(e)
    jsave(); print(f"[block {nm} done in {time.time()-t0:.0f}s]")
print("\n=== PASTE_BACK (send me everything printed above this line, plus this JSON) ==="); print(json.dumps(RES,indent=1,default=lambda o:float(o) if isinstance(o,(np.floating,np.integer)) else str(o)))
