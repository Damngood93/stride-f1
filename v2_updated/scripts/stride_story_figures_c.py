# =====================================================================================================
# STRIDE — STORY FIGURES (CPU only, ~10-15 min). Run: !python /content/stride_story_figures.py   (QUICK=1 smoke test). Figures -> /content/figs
#  Figure A  The label audit: how much of the "cliff" label is tyre age (AUROC / accuracy of a closed-form age rule) + the honest severity ladder.
#  Figure B  How good must the forecast be? Policy gain captured vs forecast R^2: synthetic curve (real stints, controlled-R2 forecasts) with the real models as dots.
#  Figure C  Case studies from the corrected-objective policy: a hit, a median alert and a miss (deterministic choice: best / median / worst corrected gain), plus a table of ALL alerts.
# Paste back everything after '=== PASTE_BACK'.
# =====================================================================================================
# STRIDE Stage 10 — OVERNIGHT BATTERY. Blocks: A (B4 leave-race-out boosters), B (pace-loss model boosters), C (strategy value on OBSERVED pace loss, tuned thresholds).
# Label-independent events (observable lap-time cliff), train 2019-22, test 2023-26, matched alert rates, race-cluster bootstrap. CPU only. Colab: put stride_features_v3_pathB.parquet in /content/. ~10 min.
import sympy, sympy.logic.boolalg, os, time, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
PQ="/content/stride_features_v3_pathB.parquet" if os.path.exists("/content/stride_features_v3_pathB.parquet") else os.environ.get("PQ","stride_features_v3_pathB.parquet"); OUT=os.environ.get("OUT","/content/story_results.json")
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

# ============================================================ per-race pit loss, estimated from the data
def pit_loss_table():
    rows=[]
    d=df[['Year','RoundNumber','Driver','LapNumber','Stint','LapTime','is_sc','is_vsc','is_yellow','is_red']].copy()
    d['green']=((d.is_sc+d.is_vsc+d.is_yellow+d.is_red)==0)
    for (Y,Rd,D),g in d.groupby(['Year','RoundNumber','Driver']):
        g=g.sort_values('LapNumber'); ln=g.LapNumber.values; st=g.Stint.values; lt=g.LapTime.values.astype(float); gr=g.green.values
        idx={int(l):i for i,l in enumerate(ln)}
        for i in range(len(g)-1):
            if st[i+1]==st[i] or int(ln[i+1])!=int(ln[i])+1: continue
            nb=[]
            for off in (-3,-2,-1,2,3,4):
                j=idx.get(int(ln[i])+off)
                if j is not None and gr[j] and not np.isnan(lt[j]) and st[j]==(st[i] if off<0 else st[i+1]): nb.append(lt[j])
            if len(nb)<4 or not (gr[i] and gr[i+1]) or np.isnan(lt[i]) or np.isnan(lt[i+1]): continue
            loss=lt[i]+lt[i+1]-2*float(np.median(nb))
            if 8<loss<40: rows.append((Y*100+Rd,loss))
    t=pd.DataFrame(rows,columns=['rnd','loss'])
    if len(t)==0: print('WARNING: no valid pit stops found; falling back to 20 s everywhere (smoke test only)'); t=pd.DataFrame({'rnd':sorted(set((d.Year*100+d.RoundNumber).tolist())),'loss':20.0})
    gm=float(t.loss.median()); per=t.groupby('rnd').loss.agg(['median','count'])
    K=5.0; per['pit']=(per['count']*per['median']+K*gm)/(per['count']+K)
    return t,per,gm
PT,PER,GM=pit_loss_table()
print(f"pit-loss stops used: {len(PT)} in {len(PER)} races | global median {GM:.1f} s | per-race (shrunk) 10th/50th/90th pct: {PER.pit.quantile(.1):.1f} / {PER.pit.median():.1f} / {PER.pit.quantile(.9):.1f} s | min {PER.pit.min():.1f} max {PER.pit.max():.1f}")
byyear=PER.assign(year=PER.index//100).groupby('year').pit.mean().round(2).to_dict(); print("mean estimated pit loss by year:",byyear)
PITR=np.array([PER.pit.get(r,GM) for r in rnd],float)   # per-row race pit loss (aligned with y / rnd)
RES['pit_table']=dict(n_stops=int(len(PT)),n_races=int(len(PER)),global_median=GM,q10=float(PER.pit.quantile(.1)),q50=float(PER.pit.median()),q90=float(PER.pit.quantile(.9)),by_year={int(k):float(v) for k,v in byyear.items()})





# ============================================================ sensitivity + rule
def fresh_curves2(clip=True):
    acc={}
    for (Y,Rd,D,S_),g in df.groupby(['Year','RoundNumber','Driver','Stint']):
        if Y>2022 or len(g)<10: continue
        g=g.sort_values('LapNumber')
        if g.TyreLife.iloc[0]>2: continue
        gr=((g.is_sc+g.is_vsc+g.is_yellow+g.is_red)==0).values.copy(); gr[0]=False; gr[-1]=False
        if gr.sum()<8: continue
        d=g.DeltaToRep.values.astype(float); base=np.median(d[gr][:6]); ex=(np.clip(d-base,0,None) if clip else d-base); c=str(g.Compound.iloc[0]); ag=g.TyreLife.values.astype(int)
        for a_,e_ in zip(ag[gr],ex[gr]):
            if a_<80: s=acc.setdefault(c,[np.zeros(80),np.zeros(80)]); s[0][a_]+=e_; s[1][a_]+=1
    tot=[np.zeros(80),np.zeros(80)]
    for s in acc.values(): tot[0]+=s[0]; tot[1]+=s[1]
    def curve(sum_,cnt):
        m=np.zeros(80); last=0.0
        for a_ in range(80):
            if cnt[a_]>=30: last=max(sum_[a_]/cnt[a_],0.0)
            m[a_]=last if a_>=2 else 0.0
        return m
    return {c:curve(*s) for c,s in acc.items()},curve(*tot)
CS={'clipped':fresh_curves2(True),'unclipped':fresh_curves2(False)}
NEXTC={}
for (Y,Rd,D),g in df.groupby(['Year','RoundNumber','Driver']):
    cs_=g.groupby('Stint').Compound.first()
    for s_,c in cs_.items():
        if (s_+1) in cs_.index: NEXTC[(f"{Y}-{Rd}-{D}",s_)]=str(cs_.loc[s_+1])
VARS=[('no correction (x0)','clipped',0.0),('x0.25 clipped','clipped',0.25),('x0.5 clipped','clipped',0.5),('x0.75 clipped','clipped',0.75),('x1 clipped (earlier result)','clipped',1.0),('x1 UNCLIPPED','unclipped',1.0)]
def wear_arr(cs,lam,comp,nl):
    m=CS[cs][0].get(str(comp),CS[cs][1]); cum=np.concatenate([[0.0],np.cumsum(m[1:])])   # cum[n]=sum m[1..n]
    return lam*cum[np.clip(nl.astype(int),0,79)]


FIGDIR=os.environ.get("FIGDIR","/content/figs"); os.makedirs(FIGDIR,exist_ok=True)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})
TAUS=(-4,-2,0,2,4,6,8,10,14,18,24,30,40,60,np.inf)
def fit_scores(X,seeds):
    CUM,keyi,okE,XR_=PREP; yt=np.clip(CUM,0,None); tri=np.where(trm&okE)[0]; te=np.where(hom&okE)[0]; ss=[]
    for sd in seeds:
        s_=np.full(len(y),np.nan)
        def fp(a_,b_): return lgb.LGBMRegressor(n_estimators=min(NT,300),learning_rate=0.04,colsample_bytree=0.3,subsample=0.8,subsample_freq=1,min_child_samples=100,reg_lambda=5.0,random_state=sd,verbose=-1).fit(X[a_],yt[a_]).predict(X[b_])
        for a,b_ in GroupKFold(4).split(tri,groups=rnd[tri]): s_[tri[b_]]=fp(tri[a],tri[b_])
        s_[te]=fp(tri,te); ss.append(s_)
    return np.mean(ss,0)
def prep_stints(mask,PV):
    CUM,keyi,okE,XR_=PREP; out=[]
    for k,ix in stint_table(mask,okE,keyi).items():
        ix=np.array(ix); tend=int(STI[k][0][-1]); cn=NEXTC.get(k) or str(MA['comp'][ix[0]]); nl=tend-MA['lap'][ix].astype(int); V=CUM[ix]-PV[ix]; W=wear_arr('clipped',1.0,cn,nl)
        out.append(dict(k=k,rnd=int(k[0].split('-')[0])*100+int(k[0].split('-')[1]),ix=ix,pv=PV[ix],V=V,W=W,R=XR_[ix,0],nl=nl,lap=MA['lap'][ix].astype(int),orc_u=max(0.0,float(V.max())),orc_c=max(0.0,float((V-W).max()))))
    return out
def run_pol(S,sc,tau,corr):
    g=np.zeros(len(S)); al=np.zeros(len(S),bool); jj=np.full(len(S),-1)
    for i,d in enumerate(S):
        mk=(sc[d['ix']]-d['pv'])>tau
        if mk.any(): j=int(np.argmax(mk)); g[i]=d['V'][j]-(d['W'][j] if corr else 0.0); al[i]=True; jj[i]=j
    return g,al,jj
def tune(S,sc,corr):
    best=None
    for t in TAUS:
        g=run_pol(S,sc,t,corr)[0].mean()
        if best is None or g>best[0]: best=(g,t)
    return best[1]
# ------------------------------------------------------------------------------ Figure A
def block_AU():
    tr_=df[df.Year<=2022]; te_=df[df.Year>=2023]; res={}
    thr={c:p85.get(c,np.nan)-5 for c in p85}
    def rule(d): return (d.TyreLife.values>=np.array([thr.get(c,np.nan) for c in d.Compound.values])).astype(int)
    lab=df.cliff_label.values.astype(int); acc=float((rule(df)==lab).mean()); res['closed_form_rule_accuracy_all_rows']=acc
    sc_te=(te_.TyreLife.values/np.array([p85.get(c,np.nan) for c in te_.Compound.values])); ok=~np.isnan(sc_te)
    res['auroc_age_over_p85_test']=float(roc_auc_score(te_.cliff_label.values[ok],sc_te[ok]))
    X=np.c_[tr_.TyreLife.values,tr_.compound_enc.values]; Xt=np.c_[te_.TyreLife.values,te_.compound_enc.values]
    m=lgb.LGBMClassifier(n_estimators=100 if QUICK else 300,learning_rate=0.05,verbose=-1).fit(X,tr_.cliff_label.values); res['auroc_gbm_age_compound_test']=float(roc_auc_score(te_.cliff_label.values,m.predict_proba(Xt)[:,1]))
    print("AUDIT:",res)
    fig,ax=plt.subplots(1,2,figsize=(9.6,3.6),dpi=220,gridspec_kw=dict(width_ratios=[1,1.15]))
    a=ax[0]; names=['closed-form age rule\n(accuracy, all rows)','age/p85 score\n(AUROC, 2023-26)','GBM on age + compound\n(AUROC, 2023-26)']; vals=[acc,res['auroc_age_over_p85_test'],res['auroc_gbm_age_compound_test']]
    a.bar(range(3),vals,color=['#c92a2a','#d9480f','#d9480f'],width=.6); a.set_ylim(0.5,1.02); a.set_xticks(range(3)); a.set_xticklabels(names,fontsize=7.5)
    for i,v in enumerate(vals): a.text(i,v+.008,f"{v:.4f}",ha='center',fontsize=8)
    a.axhline(0.99,color='#555',ls=':',lw=1); a.text(2.4,0.993,'any AUC ≥ 0.99\nreconstructs the label',fontsize=7,ha='right',va='bottom',color='#555'); a.set_title('(a) The "cliff" label is tyre age',fontsize=9.5,loc='left')
    b=ax[1]; nm=['tyre age +\nlaps remaining','+ stint-relative\npace history','+ physics\nwindow']; r2=[0.216,0.416,0.410]; mae=[5.05,4.19,4.16]
    b.bar(range(3),r2,color=['#868e96','#1c7ed6','#1c7ed6'],width=.6); b.set_xticks(range(3)); b.set_xticklabels(nm,fontsize=7.5); b.set_ylabel('R² on remaining pace loss S (2023-26)'); b.set_ylim(0,0.55)
    for i,(v,e) in enumerate(zip(r2,mae)): b.text(i,v+.012,f"R² {v:.2f}\nMAE {e:.2f} s",ha='center',fontsize=8)
    b.set_title('(b) Severity is predictable; physics adds nothing over pace history',fontsize=9.5,loc='left')
    fig.tight_layout(); fig.savefig(f"{FIGDIR}/FigureA_LabelAudit_and_Severity.png",bbox_inches='tight'); plt.close(fig); RES['AU']=res; jsave()
# ------------------------------------------------------------------------------ Figure B
def block_VO():
    CUM,keyi,okE,XR_=PREP; yt=np.clip(CUM,0,None); tri=np.where(trm&okE)[0]; te=np.where(hom&okE)[0]; PV=PITR; Str=prep_stints(trm,PV); Ste=prep_stints(hom,PV); rt=np.array([d['rnd'] for d in Ste])
    SEEDS=[0] if QUICK else [0,1,2]; S_te=yt[te]; mu=float(yt[tri].mean()); sg=float(yt[tri].std()); res={'real':{},'synthetic':{}}
    def cap(sc):
        out={}
        for corr,nm in ((False,'uncorrected'),(True,'corrected')):
            t=tune(Str,sc,corr); g,al,_=run_pol(Ste,sc,t,corr); orc=np.array([d['orc_c' if corr else 'orc_u'] for d in Ste]); out[nm]=dict(gain=float(g.mean()),oracle=float(orc.mean()),capture=float(g.mean()/orc.mean()),tau=t,alerts=int(al.sum()))
        return out
    print("\n=== (B) real models ===")
    for nm,X in (('L0 age',np.c_[Xage,XR_]),('L1 pace history',np.c_[XB,XR_]),('L2 physics window',np.c_[XP,XR_])):
        sc=fit_scores(X,SEEDS); r2=float(1-((S_te-sc[te])**2).sum()/((S_te-S_te.mean())**2).sum()); c=cap(sc); res['real'][nm]=dict(r2=r2,**c)
        print(f"   {nm:20s} R2 {r2:+.3f} | uncorrected gain {c['uncorrected']['gain']:+.3f}/oracle {c['uncorrected']['oracle']:.3f} = {c['uncorrected']['capture']*100:.0f}% | corrected {c['corrected']['gain']:+.3f}/{c['corrected']['oracle']:.3f}")
    print("\n=== (B) synthetic forecasts of controlled R2 (S_hat = mu + r(S-mu) + sqrt(r(1-r)) sigma eps) ===")
    grid=[0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]
    for r in grid:
        caps={'uncorrected':[],'corrected':[]}; gains={'uncorrected':[],'corrected':[]}
        for sd in (range(2) if QUICK else range(5)):
            rg=np.random.RandomState(100+sd); sc=np.full(len(y),np.nan); ok_=np.where(okE)[0]; sc[ok_]=mu+r*(yt[ok_]-mu)+np.sqrt(max(r*(1-r),0))*sg*rg.randn(len(ok_))
            c=cap(sc)
            for k_ in caps: caps[k_].append(c[k_]['capture']); gains[k_].append(c[k_]['gain'])
        res['synthetic'][f"{r:.1f}"]={k_:dict(capture_mean=float(np.mean(v)),capture_sd=float(np.std(v)),gain_mean=float(np.mean(gains[k_]))) for k_,v in caps.items()}
        print(f"   R2 {r:.1f} | captured: uncorrected {np.mean(caps['uncorrected'])*100:5.1f}% (gain {np.mean(gains['uncorrected']):+.2f}) | corrected {np.mean(caps['corrected'])*100:5.1f}% (gain {np.mean(gains['corrected']):+.2f})")
    # ---- same synthetic forecasts but with PERSISTENT errors: noise = sqrt(lam)*stint-level + sqrt(1-lam)*iid (within-stint correlation lam), matching the 0.95-0.98 measured autocorrelation
    LAM=0.95; res['synthetic_persist']={}; print(f"\n=== (B') synthetic forecasts with persistent errors (within-stint correlation {LAM}) ===")
    ok_=np.where(okE)[0]; kk=np.array([hash(keyi[i]) for i in ok_]); _,inv=np.unique(kk,return_inverse=True)
    for r in grid:
        caps={'uncorrected':[],'corrected':[]}
        for sd in (range(2) if QUICK else range(3)):
            rg=np.random.RandomState(200+sd); lvl=rg.randn(inv.max()+1)[inv]; nz=np.sqrt(LAM)*lvl+np.sqrt(1-LAM)*rg.randn(len(ok_)); sc=np.full(len(y),np.nan)
            sc[ok_]=mu+r*(yt[ok_]-mu)+np.sqrt(max(r*(1-r),0))*sg*nz; c=cap(sc)
            for k_ in caps: caps[k_].append(c[k_]['capture'])
        res['synthetic_persist'][f"{r:.1f}"]={k_:float(np.mean(v)) for k_,v in caps.items()}
        print(f"   R2 {r:.1f} | captured with persistent errors: uncorrected {np.mean(caps['uncorrected'])*100:5.1f}% | corrected {np.mean(caps['corrected'])*100:5.1f}%")
    fig,ax=plt.subplots(1,2,figsize=(9.8,3.8),dpi=220)
    xs=grid
    for a,k_,ttl in ((ax[0],'uncorrected','(a) Pit loss only'),(ax[1],'corrected','(b) Pit loss + replacement-tyre wear')):
        m=[res['synthetic'][f"{r:.1f}"][k_]['capture_mean']*100 for r in xs]; sd_=[res['synthetic'][f"{r:.1f}"][k_]['capture_sd']*100 for r in xs]
        a.plot(xs,m,'-',color='#4b3b9a',lw=1.8,label='synthetic forecasts (real stints)'); a.fill_between(xs,np.array(m)-np.array(sd_),np.array(m)+np.array(sd_),color='#4b3b9a',alpha=.15)
        for nm,col,mk in (('L0 age','#868e96','s'),('L1 pace history','#1c7ed6','o'),('L2 physics window','#c92a2a','D')):
            v=res['real'][nm]; a.scatter([v['r2']],[v[k_]['capture']*100],color=col,marker=mk,s=46,zorder=5,label=nm)
        a.axhline(0,color='#888',lw=.6); a.set_xlabel('forecast R² on remaining pace loss'); a.set_ylabel('% of hindsight-oracle gain captured'); a.set_title(ttl,fontsize=9.5,loc='left')
    ax[0].legend(fontsize=7,frameon=False,loc='upper left'); fig.suptitle('How accurate must the severity forecast be before a stop pays? (2023-26, measured pit loss)',fontsize=10,y=1.02)
    fig.tight_layout(); fig.savefig(f"{FIGDIR}/FigureB_ValueOfForecastAccuracy.png",bbox_inches='tight'); plt.close(fig); RES['VO']=res; jsave()
# ------------------------------------------------------------------------------ Figure C
def block_CS():
    CUM,keyi,okE,XR_=PREP; PV=PITR; Str=prep_stints(trm,PV); Ste=prep_stints(hom,PV); sc=fit_scores(np.c_[XP,XR_],[0] if QUICK else [0,1,2]); tau=tune(Str,sc,True)
    if os.environ.get('TAU'): tau=float(os.environ['TAU'])
    g,al,jj=run_pol(Ste,sc,tau,True); idx=np.where(al)[0]; print(f"\n=== (C) corrected-objective policy: tau {tau}, {len(idx)} alerts in {len(Ste)} test stints ===")
    rows=[]
    for i in idx:
        d=Ste[i]; j=jj[i]; rows.append(dict(stint=d['k'],alert_lap=int(d['lap'][j]),team_stop_lap=int(d['lap'][j]+d['nl'][j]),laps_early=int(d['nl'][j]),gain_uncorrected_s=float(d['V'][j]),wear_charged_s=float(d['W'][j]),gain_corrected_s=float(g[i]),pred_S=float(sc[d['ix'][j]]),oracle_corrected_s=d['orc_c'])); print("   ",rows[-1])
    RES['CS']=dict(tau=tau,alerts=rows,n_stints=len(Ste)); jsave()
    if len(idx)==0: print("no alerts: nothing to plot (this is itself the result)"); return
    order=idx[np.argsort(-g[idx])]; pick=list(order); lab=[f'alert {n+1} of {len(order)} (ranked by corrected gain)' for n in range(len(order))]
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    def panel(a,b,i,title,first=True):
        d=Ste[i]; j=jj[i]; k=d['k']; laps,ex=STI[k]; al_lap=int(d['lap'][j]); stop=int(d['lap'][j]+d['nl'][j]); laps=np.asarray(laps); ex=np.asarray(ex)
        a.bar(laps,ex,color='#ced4da',width=.8,label='before alert'); m=laps>=al_lap; a.bar(laps[m],ex[m],color='#e8590c',width=.8,label='after alert')
        a.axvline(al_lap,color='#c92a2a',ls='--',lw=2); a.axvline(stop,color='#111',lw=2.2)
        yy,rd,dr=k[0].split('-',2)
        a.set_title(f"{title}: {dr}, {yy} round {rd}\ncorrected gain {g[i]:+.1f} s ({d['V'][j]:+.1f} s before wear charge)",fontsize=11.5,fontweight='bold')
        top=a.get_ylim()[1]; a.text(al_lap-.4,top*.98,'alert',color='#c92a2a',fontsize=11,va='top',ha='right',fontweight='bold'); (a.text(stop+.3,top*.98,'team stop',color='#111',fontsize=11,va='top',ha='left',fontweight='bold') if stop-al_lap<8 else a.text(stop-.4,top*.98,'team stop',color='#111',fontsize=11,va='top',ha='right',fontweight='bold'))
        a.set_ylabel('excess pace per lap (s)'); a.tick_params(labelbottom=False)
        b.plot(d['lap'],sc[d['ix']]-d['pv'],'-',color='#1c7ed6',lw=2.6); b.axhline(tau,color='#c92a2a',ls=':',lw=2,label=f'alert threshold (τ = {tau:g} s)'); b.axhline(0,color='#555',lw=1)
        b.axvline(al_lap,color='#c92a2a',ls='--',lw=2); b.axvline(stop,color='#111',lw=2.2); b.set_xlabel('lap'); b.set_ylabel('predicted remaining loss\n− pit loss (s)')
        b.legend(loc='lower left',fontsize=9.5,frameon=False); (a.set_xlim(a.get_xlim()[0],stop+7) if stop-al_lap<8 else None); b.set_xlim(a.get_xlim())
    names=[f'rank{n+1}' for n in range(len(pick))]
    for c_,i in enumerate(pick):
        f1,(a1,b1)=plt.subplots(2,1,figsize=(8,6.4),dpi=220,sharex=True,gridspec_kw=dict(height_ratios=[1.25,1],hspace=.08)); panel(a1,b1,i,lab[c_])
        f1.savefig(f"{FIGDIR}/FigureC{c_+1}_{names[c_]}.png",bbox_inches='tight',facecolor='white'); plt.close(f1)
    nP=len(pick); nc=2; nr=(nP+1)//2
    fig=plt.figure(figsize=(13,6.2*nr),dpi=200); outer=fig.add_gridspec(nr,nc,hspace=.35,wspace=.28)
    for n,i in enumerate(pick):
        inner=outer[n//nc,n%nc].subgridspec(2,1,height_ratios=[1.25,1],hspace=.08); a_=fig.add_subplot(inner[0]); b_=fig.add_subplot(inner[1],sharex=a_); panel(a_,b_,i,lab[n])
    fig.savefig(f"{FIGDIR}/FigureC_CaseStudies_Corrected.png",bbox_inches='tight',facecolor='white'); plt.close(fig)

XB=np.c_[Xage,SF]; XP=np.c_[flat(SA,L),XB]; has=~np.isnan(SF[:,0]); PREP=prep_E()
for nm,fn in ((('CS',block_CS),) if os.environ.get('ONLY')=='CS' else (('AU',block_AU),('VO',block_VO),('CS',block_CS))):
    print(f"\n{'='*24} BLOCK {nm} {'='*24}"); t0=time.time()
    try: fn()
    except Exception as e:
        import traceback; traceback.print_exc(); RES[nm+'_ERROR']=str(e)
    jsave(); print(f"[block {nm} done in {time.time()-t0:.0f}s]")
print("\n=== PASTE_BACK ==="); print(json.dumps(RES,indent=1,default=lambda o:float(o) if isinstance(o,(np.floating,np.integer)) else str(o)))
