# STRIDE Stage 10 — OVERNIGHT BATTERY. Blocks: A (B4 leave-race-out boosters), B (pace-loss model boosters), C (strategy value on OBSERVED pace loss, tuned thresholds).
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


def jsave(): json.dump(RES,open(OUT,"w"),indent=1,default=lambda o:float(o) if isinstance(o,(np.floating,np.integer)) else str(o))
def boot_races(vals,races,n=1500,seed=0):
    rg=np.random.RandomState(seed); R=np.unique(races); m={r:vals[races==r] for r in R}; out=[]
    for _ in range(n): out.append(np.nanmean(np.concatenate([m[r] for r in rg.choice(R,len(R))])))
    return [float(np.percentile(out,2.5)),float(np.percentile(out,97.5))]
# ============================================================ BLOCK C — strategy value on OBSERVED pace loss (no assumed 0.5 s/lap)
# For each test stint: excess(l)=max(0,DeltaToRep(l)-median(first 6 green laps)). Pitting at lap a avoids the excess of laps a..end-of-stint (fresh tyres ~0 excess)
# and costs one extra stop (PIT s). gain(a)=sum_{l>=a} excess(l) - PIT.  NEVER=0.  ORACLE=max(0,best a).  REACTIVE=pit at first lap whose last-2-lap mean excess >1.0.
# Alert rate (quantile of scores on not-yet-degraded laps) is TUNED on 2019-22 using out-of-fold scores, then applied unchanged to 2023-26.
def block_C():
    from sklearn.model_selection import GroupKFold
    sti={}
    for (drv,s_),(laps,d,gr) in ST.items():
        g=d[gr]
        if len(g)<8: continue
        base=np.median(g[:6]); ex=np.clip(d-base,0,None); sti[(drv,s_)]=(laps,ex,gr)
    ok=has&(MA['tl']>=6)&ONSET_FREE_ALL; idx_by={}
    for i in np.where(ok)[0]:
        k=(MA['drv'][i],MA['stint'][i])
        if k in sti: idx_by.setdefault(k,[]).append(i)
    for k in idx_by: idx_by[k].sort(key=lambda i:MA['lap'][i])
    def scores_oof(X,yy):
        sc=np.zeros(len(y)); tri_=np.where(trm&val)[0]
        for a,b in GroupKFold(4).split(tri_,groups=rnd[tri_]): sc[tri_[b]]=lgb_fit(X[tri_[a]],yy[tri_[a]],min(NT,200)).predict_proba(X[tri_[b]])[:,1]
        te_=np.where(hom)[0]; sc[te_]=lgb_fit(X[tri_],yy[tri_],min(NT,300)).predict_proba(X[te_])[:,1]; return sc
    yb=(TG>1.0).astype(np.float32); SC={}
    SC['pace-loss model (physics window)']=scores_oof(XP,yb); SC['stint-rel + tyre age (no physics)']=scores_oof(XB,yb)
    SC['tyre-age rule']=Xage[:,0].astype(float); SC['persistence (last-3 excess)']=np.nan_to_num(SF[:,1],nan=-9); SC['random']=np.random.RandomState(0).rand(len(y))
    def realised(k,a_lap,PIT_):
        laps,ex,gr=sti[k]; m=laps>=a_lap; return float(ex[m].sum()-PIT_)
    def run_policy(sc,mask_years,rate,PIT_):
        elig=ok&mask_years; thr=np.quantile(sc[elig],1-rate); rows=[]
        for k,ix in idx_by.items():
            Y=int(k[0].split('-')[0])
            if not mask_years[ix[0]]: continue
            a=None
            for i in ix:
                if sc[i]>=thr: a=int(MA['lap'][i]); break
            rows.append((int(k[0].split('-')[0])*100+int(k[0].split('-')[1]),k[0],0.0 if a is None else realised(k,a,PIT_),a is not None))
        return pd.DataFrame(rows,columns=['rnd','drv','gain','alerted'])
    def reactive(mask_years,PIT_):
        rows=[]
        for k,ix in idx_by.items():
            if not mask_years[ix[0]]: continue
            laps,ex,gr=sti[k]; a=None
            for j in range(2,len(laps)):
                if ex[j-2:j].mean()>1.0 and laps[j]>=MA['lap'][ix[0]]: a=int(laps[j]); break
            rows.append((int(k[0].split('-')[0])*100+int(k[0].split('-')[1]),k[0],0.0 if a is None else realised(k,a,PIT_),a is not None))
        return pd.DataFrame(rows,columns=['rnd','drv','gain','alerted'])
    def oracle(mask_years,PIT_):
        rows=[]
        for k,ix in idx_by.items():
            if not mask_years[ix[0]]: continue
            laps,ex,gr=sti[k]; cs=np.cumsum(ex[::-1])[::-1]-PIT_; rows.append((int(k[0].split('-')[0])*100+int(k[0].split('-')[1]),k[0],float(max(0,cs.max())),True))
        return pd.DataFrame(rows,columns=['rnd','drv','gain','alerted'])
    res={}
    for PIT_ in (18.0,22.0,26.0):
        for nm,sc in SC.items():
            best=None
            for rate in (0.005,0.01,0.02,0.03,0.05,0.08):
                g=run_policy(sc,yr<=2022,rate,PIT_).gain.mean()
                if best is None or g>best[0]: best=(g,rate)
            r=run_policy(sc,yr>=2023,best[1],PIT_); ci=boot_races(r.gain.values,r.rnd.values)
            res[f"PIT{PIT_}|{nm}"]=dict(tuned_rate=best[1],train_gain=float(best[0]),test_gain_per_stint=float(r.gain.mean()),ci=ci,alert_stint_share=float(r.alerted.mean()),n=int(len(r)))
            print(f"PIT {PIT_:.0f}s | {nm:36s} tuned rate {best[1]:.3f} (train {best[0]:+.2f}) | TEST gain/stint {r.gain.mean():+.2f}s [{ci[0]:+.2f},{ci[1]:+.2f}] | alerted {r.alerted.mean():.2f}")
        rr=reactive(yr>=2023,PIT_); oo=oracle(yr>=2023,PIT_)
        res[f"PIT{PIT_}|REACTIVE"]=dict(test_gain_per_stint=float(rr.gain.mean()),ci=boot_races(rr.gain.values,rr.rnd.values)); res[f"PIT{PIT_}|ORACLE(hindsight)"]=dict(test_gain_per_stint=float(oo.gain.mean()),ci=boot_races(oo.gain.values,oo.rnd.values))
        print(f"PIT {PIT_:.0f}s | REACTIVE {rr.gain.mean():+.2f}s | ORACLE upper bound {oo.gain.mean():+.2f}s per stint (n={len(oo)})")
    RES['C']=res; jsave()

# ============================================================ BLOCK D — what is actually AT STAKE (observed, no model): pace-loss exposure per stint after the cliff onset until the team's own stop
def block_D():
    rows=[]
    for e in stint_events(THR_EV):
        k=(e['drv'],e['stint']); laps,d,gr=ST[k]; g=d[gr]; base=np.median(g[:6]); ex=np.clip(d-base,0,None); m=laps>=e['c_lap']
        rows.append((e['year'],float(ex[m].sum()),int(m.sum())))
    t=pd.DataFrame(rows,columns=['year','exposure_s','laps_after_onset']); res={}
    for y_,g in t.groupby('year'): res[int(y_)]=dict(n=int(len(g)),mean_exposure_s=float(g.exposure_s.mean()),median=float(g.exposure_s.median()),share_over_22s=float((g.exposure_s>22).mean()))
    res['all']=dict(n=int(len(t)),mean_exposure_s=float(t.exposure_s.mean()),median=float(t.exposure_s.median()),share_over_22s=float((t.exposure_s>22).mean()))
    for k_,v in res.items(): print("exposure",k_,v)
    RES['D']=res; jsave()

# ============================================================ BLOCK E — DECISION-FOCUSED model. Target = realised seconds saved if the team stops NOW: V(a)=sum_{laps>=a in stint} observed excess - PIT.
# Features add laps-remaining-in-race (known at race start) and stint age. Policy: stop at the first lap where predicted V (or a conservative lower quantile) exceeds tau; tau tuned on 2019-22 out-of-fold, applied unchanged to 2023-26.
def block_E():
    from sklearn.model_selection import GroupKFold
    Rend_=df.groupby(['Year','RoundNumber','Driver']).LapNumber.max()
    def Rof2(drv):
        Y,Rd,D=drv.split('-',2); return int(Rend_[(int(Y),int(Rd),D)])
    sti={}
    for (drv,s_),(laps,d,gr) in ST.items():
        g=d[gr]
        if len(g)<8: continue
        base=np.median(g[:6]); sti[(drv,s_)]=(laps,np.clip(d-base,0,None))
    n=len(y); REM=np.full(n,np.nan,np.float32); CUM=np.full(n,np.nan,np.float32); keyi=[None]*n
    for i in range(n):
        k=(MA['drv'][i],MA['stint'][i])
        if k not in sti or not has[i]: continue
        laps,ex=sti[k]; m=laps>=MA['lap'][i]; CUM[i]=ex[m].sum(); REM[i]=Rof2(MA['drv'][i])-MA['lap'][i]; keyi[i]=k
    okE=~np.isnan(CUM)&(MA['tl']>=6)
    XR=np.c_[REM,REM/np.maximum(Rof2_arr:=np.array([Rof2(d_) for d_ in MA['drv']],float),1),MA['tl']]
    FEATS={'baseline stint-rel + age + laps-remaining':np.c_[XB,XR],'physics window + laps-remaining':np.c_[XP,XR]}
    res={}
    for PIT_ in (18.0,22.0,26.0):
        V=CUM-PIT_
        for fn,X in FEATS.items():
            for mode,mk in (('mean',lambda:lgb.LGBMRegressor(n_estimators=min(NT,300),learning_rate=0.05,colsample_bytree=0.3,min_child_samples=100,random_state=0,verbose=-1)),('q25 (conservative)',lambda:lgb.LGBMRegressor(objective='quantile',alpha=0.25,n_estimators=min(NT,300),learning_rate=0.05,colsample_bytree=0.3,min_child_samples=100,random_state=0,verbose=-1))):
                sc=np.full(n,np.nan); tri_=np.where(trm&okE)[0]
                for a,b_ in GroupKFold(4).split(tri_,groups=rnd[tri_]): sc[tri_[b_]]=mk().fit(X[tri_[a]],V[tri_[a]]).predict(X[tri_[b_]])
                te_=np.where(hom&okE)[0]; sc[te_]=mk().fit(X[tri_],V[tri_]).predict(X[te_])
                def policy(mask,tau):
                    rows={}
                    for i in np.where(mask&okE)[0]:
                        k=keyi[i]; rows.setdefault(k,[]).append(i)
                    out=[]
                    for k,ix in rows.items():
                        ix.sort(key=lambda j:MA['lap'][j]); g=0.0
                        for j in ix:
                            if sc[j]>tau: g=float(V[j]); break
                        out.append((int(k[0].split('-')[0])*100+int(k[0].split('-')[1]),g,g!=0.0))
                    return pd.DataFrame(out,columns=['rnd','gain','alerted'])
                best=None
                for tau in (0,2,4,6,8,10,14,18,24):
                    g=policy(yr<=2022,tau).gain.mean()
                    if best is None or g>best[0]: best=(g,tau)
                r=policy(yr>=2023,best[1]); ci=boot_races(r.gain.values,r.rnd.values)
                res[f"{fn}|{mode}"]=dict(tau=best[1],train_gain=float(best[0]),test_gain_per_stint=float(r.gain.mean()),ci=ci,stops_per_stint=float(r.alerted.mean()),n=int(len(r)))
                print(f"PIT {PIT_:.0f}s | {fn:44s} {mode:19s} tau {best[1]:>2}s (train {best[0]:+.2f}) | TEST gain/stint {r.gain.mean():+.2f}s [{ci[0]:+.2f},{ci[1]:+.2f}] | extra stops/stint {r.alerted.mean():.2f}")
    RES['E']=res; jsave()

# ============================================================ BLOCK A — B4 boosters under LEAVE-RACE-OUT (5-fold) and TEMPORAL 2023. Needs main_df_b4.parquet on Drive. All features use only current/past information.
def block_A():
    from pathlib import Path
    from sklearn.model_selection import GroupKFold
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    p=None
    for c in ['/content/main_df_b4.parquet','/content/drive/MyDrive/stride_phys_v2_output/main_df_b4.parquet',os.environ.get('B4PQ','main_df_b4.parquet')]:
        if os.path.exists(c): p=c; break
    if p is None:
        try:
            from google.colab import drive; drive.mount('/content/drive'); p='/content/drive/MyDrive/stride_phys_v2_output/main_df_b4.parquet'
        except Exception: pass
    if p is None or not os.path.exists(p): print("BLOCK A skipped: main_df_b4.parquet not found"); return
    b=pd.read_parquet(p); LBL='will_cliff_in_5'
    for a,c in {'Season':'year','Driver':'driver','LapNumber':'lap','roll10_mu_mean':'mu_deg_roll10_mean','roll10_mu_std':'mu_deg_roll10_std'}.items():
        if a in b.columns and c not in b.columns: b[c]=b[a]
    b['race']=b.year.astype(int).astype(str)+'_'+b.EventName.astype(str); b=b.dropna(subset=['mu_deg',LBL]).sort_values(['race','driver','Stint','lap']).reset_index(drop=True)
    B4=['mu_deg','mu_deg_lag1','mu_deg_lag2','mu_deg_lag3','mu_deg_roll10_mean','mu_deg_roll10_std','lap_time_fc','lap_time_fc_lag1','lap_time_fc_lag2','lap_time_fc_lag3','lap_time_vs_field','deg_rate_3','deg_rate_5','cum_deg','compound_enc','tyre_age']
    k=['race','driver','Stint']; g=b.groupby(k,sort=False); b['laps_in_stint']=g.cumcount()
    b5=g['lap_time_fc'].transform(lambda s:s.iloc[:5].median() if len(s)>=5 else np.nan); b['ltfc_rel']=np.where(b.laps_in_stint>=5,b.lap_time_fc-b5,0.0)
    b['d1']=b.lap_time_fc-b.lap_time_fc_lag1; b['acc']=b.lap_time_fc-2*b.lap_time_fc_lag1+b.lap_time_fc_lag2
    # cross-sectional (same race, same lap) de-meaning: removes race-level scale shifts without using any future lap
    for c in ['mu_deg','deg_rate_3','deg_rate_5','lap_time_fc','lap_time_vs_field','mu_deg_roll10_mean']:
        m=b.groupby(['race','lap'])[c].transform('median'); b[c+'_xs']=b[c]-m
    # race-level expanding context (past laps only)
    fm=b.groupby(['race','lap']).lap_time_fc.median().rename('fm').reset_index().sort_values(['race','lap']); fm['fm_prev5']=fm.groupby('race').fm.transform(lambda s:s.shift(1).rolling(5,min_periods=2).median()); fm['field_slow']=fm.fm/fm.fm_prev5-1
    fm['mu_all']=b.groupby(['race','lap']).mu_deg.median().reindex(pd.MultiIndex.from_frame(fm[['race','lap']])).values; fm['mu_exp']=fm.groupby('race').mu_all.transform(lambda s:s.shift(1).expanding(min_periods=3).mean())
    b=b.merge(fm[['race','lap','field_slow','mu_exp']],on=['race','lap'],how='left')
    XS=[c+'_xs' for c in ['mu_deg','deg_rate_3','deg_rate_5','lap_time_fc','lap_time_vs_field','mu_deg_roll10_mean']]; STINT=['laps_in_stint','ltfc_rel','d1','acc']; CTX=['field_slow','mu_exp']
    FS={'F0 paper-16':B4,'F1 +stint':B4+STINT,'F2 +cross-section de-meaned':B4+XS,'F3 +stint+xs':B4+STINT+XS,'F4 +stint+xs+race-context':B4+STINT+XS+CTX,'F5 xs-only (no raw scale features)':XS+['compound_enc','laps_in_stint','ltfc_rel','d1','acc','tyre_age']}
    yv=b[LBL].values.astype(float); race=b.race.values; yrv=b.year.values; folds=list(GroupKFold(5).split(b,yv,groups=race)); pw=(1-yv.mean())/yv.mean(); te23=yrv==2023; tr23=yrv<2023
    CFG=[dict(num_leaves=15,max_depth=4,min_child_samples=200,reg_lambda=10,learning_rate=0.05,n_estimators=300),dict(num_leaves=7,max_depth=3,min_child_samples=500,reg_lambda=30,learning_rate=0.05,n_estimators=400),
         dict(num_leaves=31,max_depth=5,min_child_samples=300,reg_lambda=20,learning_rate=0.03,n_estimators=500),dict(num_leaves=63,max_depth=6,min_child_samples=100,reg_lambda=1,learning_rate=0.05,n_estimators=800)]
    def mk(kind,cfg):
        if kind=='lgb': return lgb.LGBMClassifier(scale_pos_weight=pw,subsample=0.7,subsample_freq=1,colsample_bytree=0.7,random_state=42,verbose=-1,**cfg)
        if kind=='et': return ExtraTreesClassifier(n_estimators=300,min_samples_leaf=50,max_features=0.5,class_weight='balanced',n_jobs=-1,random_state=0)
        if kind=='hgb': return HistGradientBoostingClassifier(max_depth=4,learning_rate=0.05,max_iter=300,l2_regularization=10,class_weight='balanced',random_state=0)
        if kind=='lr': return make_pipeline(StandardScaler(),LogisticRegression(C=0.3,class_weight='balanced',max_iter=500))
    def cv_scores(kind,cols,cfg=None):
        X=b[cols].fillna(0).values.astype(np.float32); oof=np.zeros(len(b))
        for a,t in folds: oof[t]=mk(kind,cfg).fit(X[a],yv[a]).predict_proba(X[t])[:,1]
        p23=np.zeros(len(b)); p23[te23]=mk(kind,cfg).fit(X[tr23],yv[tr23]).predict_proba(X[te23])[:,1]; return oof,p23
    def pr_auc(p,mask):
        o={}
        for r in np.unique(race[mask]):
            kk=mask&(race==r)
            if 0<yv[kk].mean()<1: o[r]=roc_auc_score(yv[kk],p[kk])
        return o
    def xs_rank(p):  # percentile of the score among all cars on the same lap of the same race (uses only same-lap information)
        return pd.Series(p).groupby([b.race.values,b.lap.values]).rank(pct=True).values
    def report(nm,oof,p23):
        r={}
        for tag,pp1,pp2 in (('raw',oof,p23),('xs-rank',xs_rank(oof),xs_rank(p23))):
            a=pr_auc(pp1,np.ones(len(b),bool)); t=pr_auc(pp2,te23)
            r[tag]=dict(lro_pooled=float(roc_auc_score(yv,pp1)),lro_per_race=float(np.mean(list(a.values()))),t23_pooled=float(roc_auc_score(yv[te23],pp2[te23])),t23_per_race=float(np.mean(list(t.values()))),t23_ci=boot_races(np.array(list(t.values())),np.arange(len(t))))
            print(f"  {nm:52s} [{tag:7s}] leave-race-out pooled {r[tag]['lro_pooled']:.4f} per-race {r[tag]['lro_per_race']:.4f} | 2023 pooled {r[tag]['t23_pooled']:.4f} per-race {r[tag]['t23_per_race']:.4f}")
        RES['A'][nm]=r; jsave()
    RES['A']={}; best=(0,None)
    for fn,cols in FS.items():
        for ci,cfg in enumerate(CFG[:2] if fn!='F0 paper-16' else CFG):
            oof,p23=cv_scores('lgb',cols,cfg); nm=f"{fn} | lgb cfg{ci}"; report(nm,oof,p23)
            sc=RES['A'][nm]['xs-rank']['lro_pooled']
            if sc>best[0]: best=(sc,(fn,cols,ci,oof,p23))
    fn,cols,ci,oofL,p23L=best[1]; print("\nbest LGB so far:",fn,"cfg",ci,round(best[0],4))
    ens_o=[oofL]; ens_p=[p23L]
    for kind in ('et','hgb','lr'):
        try:
            oof,p23=cv_scores(kind,cols); report(f"{fn} | {kind}",oof,p23); ens_o.append(oof); ens_p.append(p23)
        except Exception as e: print(kind,"failed",e)
    rk=lambda arrs:np.mean([pd.Series(a).rank(pct=True).values for a in arrs],0)
    report(f"{fn} | ENSEMBLE(lgb+et+hgb+lr)",rk(ens_o),rk(ens_p))

# ============================================================ BLOCK B — pace-loss model boosters (onset-lap AUROC, race-cluster CIs). Extra past-only features, per-compound models, ensemble.
def block_B():
    from sklearn.ensemble import ExtraTreesClassifier
    from scipy.stats import rankdata
    ix=lambda nm:RAWF.index(nm)
    def slopes(S,ch,k):  # least-squares slope of channel over last k laps
        x=np.arange(k)-(k-1)/2; return (S[:,ch,-k:]*x[None,:]).sum(1)/(x**2).sum()
    XE=np.c_[tuple(slopes(SR,ix(c),k) for c in ('LapTime','TrackTemp','SpeedI1','SpeedFL','SpeedST','Position') for k in (5,10))]
    XE=np.c_[XE,SR[:,ix('LapTime'),-5:].std(1),SR[:,ix('LapTime'),-10:].std(1),SR[:,ix('SpeedST'),-5:].mean(1)-SR[:,ix('SpeedST'),-20:-5].mean(1)]
    has_=~np.isnan(SF[:,0]); onset=has_&(SF[:,0]<0.5)&(SF[:,1]<0.5); tri=trm&val; tei=hom&val; XB_=np.c_[Xage,SF]; XP_=np.c_[flat(SA,L),XB_]; XPE=np.c_[XP_,XE]; XBE=np.c_[XB_,XE]
    comp=MA['comp']; RES['B']={}
    for thr in (0.75,1.0):
        yb=(TG>thr).astype(np.float32); S={}
        S['baseline: stint-rel + age']=lgb_fit(XB_[tri],yb[tri],300).predict_proba(XB_)[:,1]
        S['+ physics window']=lgb_fit(XP_[tri],yb[tri],300).predict_proba(XP_)[:,1]
        S['baseline + extra raw trends (XE)']=lgb_fit(XBE[tri],yb[tri],300).predict_proba(XBE)[:,1]
        S['+ physics window + XE']=lgb_fit(XPE[tri],yb[tri],300).predict_proba(XPE)[:,1]
        pc=np.zeros(len(y))
        for cmp_ in np.unique(comp):
            a=tri&(comp==cmp_); t=comp==cmp_
            if a.sum()>500 and 0<yb[a].mean()<1: pc[t]=lgb_fit(XPE[a],yb[a],200).predict_proba(XPE[t])[:,1]
            else: pc[t]=S['+ physics window + XE'][t]
        S['per-compound physics + XE']=pc
        et=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=20,max_features=0.2,class_weight='balanced',n_jobs=-1,random_state=0).fit(np.nan_to_num(XPE[tri]),yb[tri]); S['ExtraTrees physics + XE']=et.predict_proba(np.nan_to_num(XPE))[:,1]
        S['ENSEMBLE(phys+XE, per-compound, ET)']=np.mean([rankdata(S[k]) for k in ('+ physics window + XE','per-compound physics + XE','ExtraTrees physics + XE')],0)
        for sn,msk in (('ALL laps',tei),('ONSET laps',tei&onset)):
            yt=yb[msk]; rr=rnd[msk]; races=np.unique(rr); byr={r:np.where(rr==r)[0] for r in races}
            if yt.sum()<20: continue
            def auc_on(sc,rs):
                i_=np.concatenate([byr[r] for r in rs]); return AU(yt[i_],sc[i_]) if 0<yt[i_].mean()<1 else np.nan
            base=S['baseline: stint-rel + age'][msk]
            for nm,sc in S.items():
                st=sc[msk]; a=AU(yt,st); c=race_boot(lambda rs:auc_on(st,rs),races,250); d=race_boot(lambda rs:auc_on(st,rs)-auc_on(base,rs),races,250)
                RES['B'][f"{thr}|{sn}|{nm}"]=dict(auroc=float(a),ci=[c[1],c[2]],d_vs_baseline=d[0],d_ci=[d[1],d[2]])
                print(f"  thr>{thr}s {sn:10s} {nm:40s} AUROC {a:.3f} [{c[1]:.3f},{c[2]:.3f}] | vs baseline {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]")
        jsave()

# ============================================================ RUN (every block guarded; JSON saved after each so you can sleep)
XB=np.c_[Xage,SF]; XP=np.c_[flat(SA,L),XB]; has=~np.isnan(SF[:,0]); ONSET_FREE_ALL=has&(SF[:,0]<0.5)&(SF[:,1]<0.5)
RUN=dict(E=True,C=True,D=True,B=True,A=True)
for nm,fn in (('E',block_E),('C',block_C),('D',block_D),('B',block_B),('A',block_A)):
    if not RUN[nm]: continue
    print(f"\n{'='*24} BLOCK {nm} {'='*24}"); t0=time.time()
    try: fn()
    except Exception as e:
        import traceback; traceback.print_exc(); RES[nm+'_ERROR']=str(e)
    jsave(); print(f"[block {nm} done in {time.time()-t0:.0f}s]")
print("\n=== PASTE_BACK (send me this block) ==="); print(json.dumps(RES,indent=1,default=lambda o:float(o) if isinstance(o,(np.floating,np.integer)) else str(o)))
