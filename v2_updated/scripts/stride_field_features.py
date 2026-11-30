# =====================================================================================================
# STRIDE — FIELD-AWARE FEATURES + PRE-DECLARED SELECTION PROTOCOL.  Does information from the OTHER cars of the same race (same compound, same tyre age, earlier laps only) and from the teammate
# improve severity prediction and the stop-timing gain?   All features use laps strictly BEFORE the current lap (available to a team in real time).
# Protocol (declared before running):  model selection uses ONLY seasons <= 2023 via rolling-origin validation (train<=2020 -> 2021, <=2021 -> 2022, <=2022 -> 2023).
# Confirmatory test, evaluated once for every candidate:  train<=2023 -> test 2024-26.   Also reported for continuity: train<=2022 -> test 2023-26 (2023 was used in selection).
# Candidates: C0 baseline = the PRE-SPECIFIED physics-window model;  C1 = C0 + field features;  C2 = C1 with a Tweedie objective on the (non-negative, skewed) remaining pace loss.
# Everything is reported, whether or not it helps.   CPU only, ~15-25 min.   Run: !python /content/stride_field_features.py   (QUICK=1 smoke test)   Paste back everything after '=== PASTE_BACK'.
# =====================================================================================================
# STRIDE Stage 10 — OVERNIGHT BATTERY. Blocks: A (B4 leave-race-out boosters), B (pace-loss model boosters), C (strategy value on OBSERVED pace loss, tuned thresholds).
# Label-independent events (observable lap-time cliff), train 2019-22, test 2023-26, matched alert rates, race-cluster bootstrap. CPU only. Colab: put stride_features_v3_pathB.parquet in /content/. ~10 min.
import sympy, sympy.logic.boolalg, os, time, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
PQ="/content/stride_features_v3_pathB.parquet" if os.path.exists("/content/stride_features_v3_pathB.parquet") else os.environ.get("PQ","stride_features_v3_pathB.parquet"); OUT=os.environ.get("OUT","/content/field_results.json")
AUG=0; QUICK=bool(int(os.environ.get("QUICK","0"))); NT=40 if QUICK else 500; RES={}
PIT=22.0; PEN=0.5; THR_EV=float(os.environ.get("THR_EV","1.5")); THR_Y=1.0
BASE=['compound_enc','LapTime','DeltaToRep','weather_risk_score','temp_volatility_5','driver_deg_rank_norm','TrackTemp','AirTemp','Rainfall','is_sc','is_vsc','is_yellow','is_red','laps_since_sc_end','wind_speed','humidity','gap_to_leader_s','tyre_set_prior_laps','circuit_abrasiveness','sc_deg_interaction']
F=BASE+['thermal_ode_dT','thermal_ode_dW']; L=40; RES={}
RAWF=['compound_enc','LapTime','TrackTemp','AirTemp','Rainfall','wind_speed','humidity','Position','SpeedI1','SpeedI2','SpeedFL','SpeedST','is_sc','is_vsc','is_yellow','is_red','gap_to_leader_s']
# ------------------------------------------------------------------ data
df=pd.read_parquet(PQ)
def maybe_augment(d0):
    """TRAIN-ONLY augmentation (years <=2022). Each synthetic copy of a driver-race rescales every stint's pace loss by a random factor exp(N(0,0.25)) and adds lap noise N(0,0.12 s)
    to DeltaToRep and LapTime. Test years (2023+) are never touched. Copies share the race id with their original, so race-grouped CV cannot leak."""
    if AUG<=0: return d0
    rg=np.random.RandomState(123); tr=d0[d0.Year<=2022]; outs=[d0]
    for a in range(1,AUG+1):
        c=tr.sort_values(['Year','RoundNumber','Driver','Stint','LapNumber']).copy(); c['Driver']=c['Driver'].astype(str)+f"#a{a}"
        key=c.groupby(['Year','RoundNumber','Driver','Stint']).ngroup().values
        base=c.groupby(key)['DeltaToRep'].transform(lambda x:np.median(x.values[1:7]) if len(x)>7 else np.median(x.values)).values
        sc=np.exp(rg.normal(0,0.25,key.max()+1))[key]
        delta=(sc-1)*(c['DeltaToRep'].values-base)+rg.normal(0,0.12,len(c))
        c['DeltaToRep']=c['DeltaToRep'].values+delta; c['LapTime']=c['LapTime'].values+delta; outs.append(c)
    out=pd.concat(outs,ignore_index=True); print(f"AUGMENT x{AUG}: {len(d0)} -> {len(out)} rows (train years only)"); return out
df=maybe_augment(df)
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


# ============================================================ STAGE 12 — how big can the strategy claim honestly get?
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
def block_I():
    CUM,keyi,okE,XR_=prep_E(); XE=make_XE()
    FS={'A baseline':np.c_[XB,XR_],'B physics':np.c_[XP,XR_],'D physics+trends':np.c_[XP,XE,XR_]}
    real_te=hom&okE; per={}; res={}
    for PIT_ in (18.0,22.0):
        V=CUM-PIT_; tri_=np.where(trm&okE)[0]; te_=np.where(real_te)[0]
        for fn,X in FS.items():
            sc=np.full(len(y),np.nan); sd_=[0,1,2] if not QUICK else [0]; scs=[]
            for sd in sd_:
                mk=lambda:lgb.LGBMRegressor(n_estimators=min(NT,300),learning_rate=0.04,colsample_bytree=0.3,subsample=0.8,subsample_freq=1,min_child_samples=100,reg_lambda=5.0,random_state=sd,verbose=-1)
                s_=np.full(len(y),np.nan)
                for a,b_ in GroupKFold(4).split(tri_,groups=rnd[tri_]): s_[tri_[b_]]=mk().fit(X[tri_[a]],V[tri_[a]]).predict(X[tri_[b_]])
                s_[te_]=mk().fit(X[tri_],V[tri_]).predict(X[te_]); scs.append(s_)
            sc=np.mean(scs,0)
            def policy(mask,tau):
                out=[]
                for k,ix in stint_table(mask,okE,keyi).items():
                    g=0.0
                    for j in ix:
                        if sc[j]>tau: g=float(V[j]); break
                    out.append((k,int(k[0].split('-')[0])*100+int(k[0].split('-')[1]),g))
                return pd.DataFrame(out,columns=['k','rnd','gain'])
            best=None
            for tau in (-4,-2,0,2,4,6,8,10,14,18,24):
                gg=policy(trm,tau).gain.mean()
                if best is None or gg>best[0]: best=(gg,tau)
            r=policy(hom,best[1]); per[f"PIT{PIT_:.0f}|{fn}"]=r; ci=boot_races(r.gain.values,r.rnd.values)
            res[f"PIT{PIT_:.0f}|{fn}"]=dict(gain=float(r.gain.mean()),ci=ci,tau=best[1],n=int(len(r)))
            print(f"AUG={AUG} | PIT {PIT_:.0f} | {fn:18s} | gain {r.gain.mean():+.3f} [{ci[0]:+.2f},{ci[1]:+.2f}] | tau {best[1]} | n {len(r)}")
    RES['I']=res; jsave(); pd.to_pickle(per,f"{os.path.dirname(OUT) or '.'}/aug{AUG}_pergain.pkl")



# ============================================================ causal field features
FEATN=['fld_recent_same_mean','fld_recent_same_n','fld_older_age_mean','fld_older_age_n','fld_all_old_mean','fld_team_last3','fld_onset_n','fld_onset_med_age','fld_onset_min_age','fld_age_minus_onset','fld_onset_recent']
class RO: pass
def build_field_tables():
    d=df.sort_values(['Year','RoundNumber','Driver','Stint','LapNumber']).copy(); d['green']=((d.is_sc+d.is_vsc+d.is_yellow+d.is_red)==0)
    acc={}; stints={}
    for (Y,Rd,D,S_),g in d.groupby(['Year','RoundNumber','Driver','Stint']):
        g=g.iloc[1:-1]; gg=g[g.green]
        if len(gg)<12: continue
        dd=gg.DeltaToRep.values.astype(float); ln=gg.LapNumber.values.astype(float); age=gg.TyreLife.values.astype(float); ex=dd-np.median(dd[:6]); pos=np.arange(len(gg)); rk=Y*100+Rd
        m=pos>=7                                   # base (first 6 interior laps) is fully determined for these observations -> causal
        a=acc.setdefault(rk,dict(drv=[],team=[],comp=[],lap=[],age=[],ex=[]))
        n=int(m.sum()); a['drv']+= [D]*n; a['team']+=[gg.Team.iloc[0]]*n; a['comp']+=[str(gg.Compound.iloc[0])]*n; a['lap']+=ln[m].tolist(); a['age']+=age[m].tolist(); a['ex']+=ex[m].tolist()
        hit=np.where((ex[:-1]>1.5)&(ex[1:]>1.5))[0]; hit=hit[hit>=6]
        if len(hit): c=hit[0]; stints.setdefault(rk,[]).append((D,str(gg.Compound.iloc[0]),float(ln[c+1]),float(age[c])))   # onset is KNOWN from lap ln[c+1] onward
    R={}
    for rk,a in acc.items():
        o=RO(); o.drv=np.array(a['drv']); o.team=np.array(a['team']); o.comp=np.array(a['comp']); o.lap=np.array(a['lap']); o.age=np.array(a['age']); o.ex=np.array(a['ex']); R[rk]=o
    return R,{k:v for k,v in stints.items()}
def field_matrix(rows,R,ST_):
    out=np.full((len(y),len(FEATN)),np.nan,np.float32)
    for i in rows:
        rk=int(rnd[i]); o=R.get(rk)
        if o is None: continue
        drv=MA['drv'][i].split('-',2)[2]; lp=float(MA['lap'][i]); comp=str(MA['comp'][i]); tl=float(MA['tl'][i]); team=MA['team'][i]
        base=(o.lap<lp)&(o.drv!=drv)
        m=base&(o.comp==comp)&(o.lap>=lp-10)&(np.abs(o.age-tl)<=3)
        if m.sum()>=2: out[i,0]=o.ex[m].mean(); out[i,1]=m.sum()
        m=base&(o.comp==comp)&(o.lap>=lp-15)&(o.age>=tl)&(o.age<=tl+8)
        if m.sum()>=2: out[i,2]=o.ex[m].mean(); out[i,3]=m.sum()
        m=base&(o.lap>=lp-10)&(o.age>=15)
        if m.sum()>=3: out[i,4]=o.ex[m].mean()
        m=base&(o.team==team)&(o.lap>=lp-3)
        if m.sum()>=1: out[i,5]=o.ex[m].mean()
        S_=[s for s in ST_.get(rk,[]) if s[0]!=drv and s[1]==comp and s[2]<lp]
        if S_:
            ages=np.array([s[3] for s in S_]); out[i,6]=len(S_); out[i,7]=np.median(ages); out[i,8]=ages.min(); out[i,9]=tl-np.median(ages); out[i,10]=sum(1 for s in S_ if s[2]>=lp-10)
        else: out[i,6]=0
    return out
def r2_boot(se0,se1,S,races,n=1500,seed=0):
    rg=np.random.RandomState(seed); R=np.unique(races); idx={r:np.where(races==r)[0] for r in R}; mu=S.mean(); out=[]
    for _ in range(n):
        ii=np.concatenate([idx[r] for r in rg.choice(R,len(R))]); den=((S[ii]-mu)**2).sum(); out.append((1-se1[ii].sum()/den)-(1-se0[ii].sum()/den))
    return [float(np.percentile(out,2.5)),float(np.percentile(out,97.5))]
def block_FF():
    CUM,keyi,okE,XR_=prep_E(); XE=make_XE(); t0=time.time()
    R,ST_=build_field_tables(); okrows=np.where(okE)[0]; FM=field_matrix(okrows,R,ST_); print(f"field features built for {len(okrows)} decision rows in {time.time()-t0:.0f}s | coverage per feature:",{n:round(float(np.isfinite(FM[okrows,j]).mean()),2) for j,n in enumerate(FEATN)})
    X0=np.c_[XP,XR_]; X1=np.c_[XP,XR_,FM]
    X2=np.c_[XB,XR_,FM]     # small feature set: stint-relative + age + laps-remaining + field (no 880-dim physics window)
    CANDS={'C0 baseline (pre-specified physics window)':(X0,'l2'),'C1 + field features':(X1,'l2'),'C2 + field features, Tweedie objective':(X1,'tweedie'),
           'C3 baseline, Tweedie objective':(X0,'tweedie'),'C4 small feature set + field features':(X2,'l2'),'C5 + field features, stronger regularisation':(X1,'reg')}
    BLEND='C6 blend of C0 and C1 scores'; ALLC=list(CANDS)+[BLEND]
    SEEDS=[0] if QUICK else [0,1,2]
    def fit_pred(X,obj,tri,tei,sd):
        kw=dict(n_estimators=min(NT,300),learning_rate=0.04,colsample_bytree=0.3,subsample=0.8,subsample_freq=1,min_child_samples=100,reg_lambda=5.0,random_state=sd,verbose=-1)
        if obj=='tweedie': kw.update(objective='tweedie',tweedie_variance_power=1.5)
        if obj=='reg': kw.update(n_estimators=min(2*NT,600),learning_rate=0.02,min_child_samples=200,reg_lambda=20.0,colsample_bytree=0.2)
        yt=np.clip(CUM,0,None)
        return lgb.LGBMRegressor(**kw).fit(X[tri],yt[tri]).predict(X[tei])
    def run_fold(trn_max,test_mask):
        tri=np.where((yr<=trn_max)&okE)[0]; te=np.where(test_mask&okE)[0]; out={}
        for cn,(X,obj) in CANDS.items():
            sc=np.full(len(y),np.nan); sc_s=[]
            for sd in SEEDS:
                s_=np.full(len(y),np.nan)
                for a,b_ in GroupKFold(4).split(tri,groups=rnd[tri]): s_[tri[b_]]=fit_pred(X,obj,tri[a],tri[b_],sd)
                s_[te]=fit_pred(X,obj,tri,te,sd); sc_s.append(s_)
            sc=np.mean(sc_s,0); out[cn]=dict(sc=sc)
        out[BLEND]=dict(sc=(out[list(CANDS)[0]]['sc']+out[list(CANDS)[1]]['sc'])/2)
        res={}
        for PIT_ in (18.0,22.0):
            for cn in ALLC:
                sc=out[cn]['sc']; V=CUM-PIT_; s_=sc-PIT_
                def policy(mask,tau):
                    rows=[]
                    for k,ix in stint_table(mask,okE,keyi).items():
                        g=0.0
                        for j in ix:
                            if s_[j]>tau: g=float(V[j]); break
                        rows.append((k,int(k[0].split('-')[0])*100+int(k[0].split('-')[1]),g))
                    return pd.DataFrame(rows,columns=['k','rnd','gain'])
                best=None
                for tau in (-4,-2,0,2,4,6,8,10,14,18,24):
                    gg=policy((yr<=trn_max),tau).gain.mean()
                    if best is None or gg>best[0]: best=(gg,tau)
                r=policy(test_mask,best[1]); res[(PIT_,cn)]=r.assign(tau=best[1])
        r2={cn:dict(se=(np.clip(CUM[te],0,None)-out[cn]['sc'][te])**2) for cn in ALLC}
        return res,r2,te
    def summarise(folds,label):
        base=list(CANDS)[0]; print(f"\n---------- {label} ----------")
        te_all=np.concatenate([f[2] for f in folds]); S=np.clip(CUM[te_all],0,None); rr=rnd[te_all]; summ={}
        for cn in ALLC:
            se=np.concatenate([f[1][cn]['se'] for f in folds]); r2=1-se.sum()/((S-S.mean())**2).sum()
            ci=r2_boot(np.concatenate([f[1][base]['se'] for f in folds]),se,S,rr) if cn!=base else [np.nan,np.nan]
            line=f"{cn:45s} R2(S) {r2:+.3f}"+(f" | dR2 vs C0 {r2-(1-np.concatenate([f[1][base]['se'] for f in folds]).sum()/((S-S.mean())**2).sum()):+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]" if cn!=base else "")
            summ[cn]=dict(r2=float(r2),dr2_ci=ci)
            for PIT_ in (18.0,22.0):
                G=pd.concat([f[0][(PIT_,cn)] for f in folds]); G0=pd.concat([f[0][(PIT_,base)] for f in folds]); gm=float(G.gain.mean()); gci=boot_races(G.gain.values,G.rnd.values)
                line+=f" | gain@{PIT_:.0f} {gm:+.2f} [{gci[0]:+.2f},{gci[1]:+.2f}]"
                if cn!=base:
                    j=G.set_index('k').join(G0.set_index('k'),lsuffix='_c',rsuffix='_0',how='inner'); d_=(j.gain_c-j.gain_0).values; dci=boot_races(d_,j.rnd_c.values)
                    line+=f" (paired {d_.mean():+.2f} [{dci[0]:+.2f},{dci[1]:+.2f}])"; summ[cn][f'paired_{PIT_:.0f}']=[float(d_.mean()),dci]
                summ[cn][f'gain_{PIT_:.0f}']=[gm,gci]
            print(line)
        return summ
    RES['FF']={}
    # ---- selection phase: rolling-origin validation (seasons <= 2023 only)
    vf=[]; 
    for trn,te_year in ((2020,2021),(2021,2022),(2022,2023)):
        f=run_fold(trn,yr==te_year); vf.append(f)
        base=list(CANDS)[0]; print(f"fold train<={trn} -> {te_year}:", {cn[:2]:(round(float(f[0][(18.0,cn)].gain.mean()),2),round(float(f[0][(22.0,cn)].gain.mean()),2)) for cn in ALLC},"(gain@18, gain@22 per candidate)")
    SV=summarise(vf,'SELECTION PHASE: rolling-origin validation 2021-2023 (pooled)'); RES['FF']['validation_2021_23']=SV
    b0=list(CANDS)[0]; cand=[c for c in ALLC if c!=b0]
    win=max(cand,key=lambda c:SV[c]['r2'])                      # PRE-DECLARED RULE 1: the single winner is the variant with the highest pooled validation R2 of remaining pace loss
    ok_sel=(SV[win]['r2']>SV[b0]['r2']) and (SV[win]['paired_18'][0]>=0) and (SV[win]['paired_22'][0]>=0)   # PRE-DECLARED RULE 2: and it must not lose paired gain at 18 s or 22 s in validation
    print(f"\n>>> SELECTED BY VALIDATION: {win} | dR2 vs C0 {SV[win]['r2']-SV[b0]['r2']:+.3f} | paired gain @18 {SV[win]['paired_18'][0]:+.2f}, @22 {SV[win]['paired_22'][0]:+.2f} | passes selection rule: {ok_sel}")
    RES['FF']['confirmatory_2024_26']=SC=summarise([run_fold(2023,yr>=2024)],'CONFIRMATORY TEST: train<=2023 -> test 2024-26 (only the SELECTED variant is eligible for adoption; the others are shown for completeness)')
    RES['FF']['continuity_2023_26']=summarise([run_fold(2022,yr>=2023)],'CONTINUITY: train<=2022 -> test 2023-26 (2023 was part of selection; for comparison with the earlier results)')
    adopt=ok_sel and (SC[win]['r2']>SC[b0]['r2']) and (SC[win]['paired_18'][0]>0) and (SC[win]['paired_22'][0]>=0)   # PRE-DECLARED RULE 3: confirmatory dR2>0, paired gain@18>0, paired gain@22>=0
    print(f"\n>>> VERDICT: {'ADOPT '+win+' as the improved model (report the baseline alongside it)' if adopt else 'KEEP C0 as the headline; report all variants as exploratory / negative results'}")
    RES['FF']['selected']=win; RES['FF']['adopt']=bool(adopt)
    jsave()

XB=np.c_[Xage,SF]; XP=np.c_[flat(SA,L),XB]; has=~np.isnan(SF[:,0]); FIGDIR=os.environ.get("FIGDIR","/content/figs")
for nm,fn in (('FF',block_FF),):
    print(f"\n{'='*24} BLOCK {nm} {'='*24}"); t0=time.time()
    try: fn()
    except Exception as e:
        import traceback; traceback.print_exc(); RES[nm+'_ERROR']=str(e)
    jsave(); print(f"[block {nm} done in {time.time()-t0:.0f}s]")
print("\n=== PASTE_BACK ==="); print(json.dumps(RES,indent=1,default=lambda o:float(o) if isinstance(o,(np.floating,np.integer)) else str(o)))
