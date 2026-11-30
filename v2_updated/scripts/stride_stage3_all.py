# STRIDE Stage 3 — ONE script, four research blocks. Colab: T4 GPU, put parquet + m12v3_pathB_v2.pt in /content/. Run as ONE cell.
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
PQ="/content/stride_features_v3_pathB.parquet"; CK="/content/m12v3_pathB_v2.pt"; OUT="/content/stage3_results.json"
QUICK=False                 # True = 5-minute smoke test
N_SEEDS=5                   # seeds for P4 (TCN & LSTM)
EPOCHS=2 if QUICK else 60
NT=40 if QUICK else 500     # trees for flat-window models
NT_LYO=30 if QUICK else 200
RUN={'P1':True,'P2':True,'P3':True,'P4':True}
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
# ====================================================================== P1
@guard('P1')
def P1():
    out={}
    # --- P1a prospective 2024-25: physics-engineered vs raw (flat window, LightGBM, train 2019-2023)
    t=yr<=2023; ev=(yr>=2024)&(yr<=2025)
    mp=lgb_fit(flat(SA[t],L),y[t],NT_LYO); mr=lgb_fit(flat(SR[t],L),y[t],NT_LYO)
    pp=mp.predict_proba(flat(SA[ev],L))[:,1]; pq=mr.predict_proba(flat(SR[ev],L))[:,1]
    full_p=np.zeros(len(y)); full_q=np.zeros(len(y)); full_p[ev]=pp; full_q[ev]=pq
    a=per_race_auc(full_p,ev); b=per_race_auc(full_q,ev); ks=sorted(set(a)&set(b)); d=np.array([a[k]-b[k] for k in ks])
    out['prospective']=dict(n_races=len(ks),physics_mean=float(np.mean([a[k] for k in ks])),raw_mean=float(np.mean([b[k] for k in ks])),mean_delta=float(d.mean()),delta_ci=boot_ci(d),wins=int((d>0).sum()),per_race={str(k):[float(a[k]),float(b[k])] for k in ks})
    print("P1a prospective 2024-25 physics vs RAW:",out['prospective'])
    # --- P1b leave-year-out 2019..2026
    ly={}
    for Yh in sorted(np.unique(yr)):
        te=yr==Yh; trn=~te
        mp=lgb_fit(flat(SA[trn],L),y[trn],NT_LYO); mr=lgb_fit(flat(SR[trn],L),y[trn],NT_LYO)
        ap=AU(y[te],mp.predict_proba(flat(SA[te],L))[:,1]); ar=AU(y[te],mr.predict_proba(flat(SR[te],L))[:,1]); ly[int(Yh)]=(ap,ar); print(f"  LYO {Yh}: physics {ap:.4f} raw {ar:.4f} d {ap-ar:+.4f}")
    dd=[v[0]-v[1] for v in ly.values()]; out['LYO']=dict(per_year={k:[float(x) for x in v] for k,v in ly.items()},mean_delta=float(np.mean(dd)),delta_ci=boot_ci(dd),positive_years=int(sum(x>0 for x in dd)),n_years=len(dd))
    print("P1b LYO",{k:v for k,v in out['LYO'].items() if k!='per_year'})
    # --- P1c episode aggregation (TCN checkpoint, holdout, P90 of holdout scores)
    ph=p_tcn; thr90=np.percentile(ph[hom],90); thr95=np.percentile(ph[hom],95); ep_res={}
    for nm,th in [('P90',thr90),('P95',thr95)]:
        raw_per_race=[];ep_per_race=[];eps=0;tp=0
        for r in np.unique(rnd[hom]):
            ra=0;re=0
            for dv in np.unique(MA['drv'][hom&(rnd==r)]):
                k=np.where(hom&(MA['drv']==dv))[0]; o=np.argsort(MA['lap'][k]); k=k[o]; al=ph[k]>=th; ra+=al.sum(); e=episodes(al,MA['lap'][k]); re+=len(e); eps+=len(e)
                for j in e: tp+=int(y[k][j]==1)
            raw_per_race.append(ra); ep_per_race.append(re)
        ep_res[nm]=dict(threshold=float(th),raw_alerts_per_race=float(np.mean(raw_per_race)),episodes_per_race=float(np.mean(ep_per_race)),compression=float(np.mean(raw_per_race)/max(1e-9,np.mean(ep_per_race))),episode_precision=float(tp/max(1,eps)))
    out['episodes']=ep_res; print("P1c episodes",ep_res)
    # --- P1d lead time, severity, dNET on proxy lap-time cliff (NEW definition; see note)
    evs=stint_events(1.5); hos=[e for e in evs if e['year']>=2023]
    out['n_proxy_cliffs_holdout']=len(hos); sev=[e['sev'] for e in hos]; out['severity_s_per_lap_median']=float(np.median(sev)); out['severity_iqr']=[float(np.percentile(sev,25)),float(np.percentile(sev,75))]
    print("P1d proxy cliffs",len(hos),"median severity s/lap",round(np.median(sev),3))
    for nm,pm in [('TCN',p_tcn),('FlatLGB',flat_lgb_probs())]:
        th=np.percentile(pm[hom],90); leads=[];alerted=0;dnet={}
        idx_by_drv={}
        for i in np.where(hom)[0]: idx_by_drv.setdefault(MA['drv'][i],[]).append(i)
        for e in hos:
            k=np.array(idx_by_drv.get(e['drv'],[]),int)
            if len(k)==0: continue
            k=k[np.argsort(MA['lap'][k])]; k=k[MA['stint'][k]==e['stint']]
            if len(k)==0: continue
            al=k[(pm[k]>=th)&(MA['lap'][k]<=e['c_lap'])]
            if len(al): leads.append(e['c_lap']-MA['lap'][al[0]]); alerted+=1
        out[f'lead_{nm}']=dict(leads=[int(x) for x in leads],n_events=len(hos),alerted_before_cliff=alerted,median_lead_laps=float(np.median(leads)) if leads else None,iqr=[float(np.percentile(leads,25)),float(np.percentile(leads,75))] if leads else None,frac_ge_3laps=float(np.mean(np.array(leads)>=3)) if leads else None)
        # dNET grid (stylised): saved = excess lap time avoided from max(alert,cliff) to stint end; minus early-pit waste; minus extra stop cost
        for stop_cost in [0,10,22]:
            for waste in [0.0,0.3]:
                vals=[];byrace={}
                for e in hos:
                    k=np.array(idx_by_drv.get(e['drv'],[]),int)
                    if len(k)==0: continue
                    k=k[np.argsort(MA['lap'][k])]; k=k[MA['stint'][k]==e['stint']]
                    if len(k)==0: continue
                    al=k[pm[k]>=th]
                    if len(al)==0: gain=0.0
                    else:
                        a=MA['lap'][al[0]]; m=(e['lap']>=max(a,e['c_lap'])); gain=float(e['excess'][m].sum())-waste*max(0,e['c_lap']-a)-stop_cost
                    byrace.setdefault(e['rnd'],[]).append(gain)
                rv=[np.mean(v) for v in byrace.values()]; dnet[f"stop{stop_cost}_waste{waste}"]=dict(mean_s_per_event=float(np.mean(rv)),ci=boot_ci(rv))
        out[f'dNET_{nm}']=dnet
    print(json.dumps({k:v for k,v in out.items() if k.startswith('lead_') or k.startswith('dNET_')},indent=1,default=float)[:2500])
    out['NOTE']="Lead time, severity, dNET use a NEW observable proxy cliff (>1.5 s above stint baseline for 2 consecutive green laps) because mu_deg is not in the parquet. They are re-derivations, not reproductions of the 52-page numbers."
    RES['P1']=out
# ====================================================================== P2
@guard('P2')
def P2():
    out={}; pm_flat=flat_lgb_probs(); mean,sig=mc(tcn,SAs[hom],20); yh_=y[hom]; ph=p_tcn[hom]
    err=((ph>0.5)!=(yh_>0.5)).astype(int); conf=ph*(1-ph)
    out['uncertainty']=dict(sigma_auc_for_error=float(AU(err,sig)),p_entropy_auc_for_error=float(AU(err,conf)),
        sigma_corr_with_p1mp=float(np.corrcoef(sig,conf)[0,1]))
    # does sigma add information beyond p(1-p)?
    Z=np.c_[conf,sig]; Z=(Z-Z.mean(0))/Z.std(0); half=np.arange(len(err))%2==0
    lr1=LogisticRegression().fit(Z[half][:,:1],err[half]); lr2=LogisticRegression().fit(Z[half],err[half])
    out['uncertainty']['err_auc_conf_only_heldout_half']=float(AU(err[~half],lr1.predict_proba(Z[~half][:,:1])[:,1])); out['uncertainty']['err_auc_conf_plus_sigma_heldout_half']=float(AU(err[~half],lr2.predict_proba(Z[~half])[:,1]))
    # selective prediction: AUROC when dropping the most uncertain x%
    sel={}
    for drop in [0,10,20,30]:
        keep=sig<=np.percentile(sig,100-drop); sel[drop]=dict(sigma_based=float(AU(yh_[keep],ph[keep])))
        kc=conf<=np.percentile(conf,100-drop); sel[drop]['p1mp_based']=float(AU(yh_[kc],ph[kc]))
    out['uncertainty']['selective_auroc']=sel; print("P2 uncertainty",out['uncertainty'])
    # calibration under shift: isotonic fit on 2023, evaluate 2024/25/26; raw per-year too
    mods={'TCN':p_tcn,'FlatLGB':pm_flat}; cal={}
    for nm,pm in mods.items():
        cal[nm]={}; f23=(yr==2023); iso=IsotonicRegression(out_of_bounds='clip').fit(pm[f23],y[f23])
        for Y in [2023,2024,2025,2026]:
            k=yr==Y; row=dict(auroc=float(AU(y[k],pm[k])),ece_raw=float(ece10(pm[k],y[k])),brier_raw=float(brier_score_loss(y[k],pm[k])))
            if Y>2023: pi=iso.predict(pm[k]); row.update(ece_iso23=float(ece10(pi,y[k])),brier_iso23=float(brier_score_loss(y[k],pi)))
            cal[nm][Y]=row
    out['calibration_shift']=cal; print("P2 calibration under shift:",json.dumps(cal,indent=0,default=float)[:1800])
    rs_=np.unique(rnd[hom]); cal_r=set(rs_[:len(rs_)//2]); cmk=np.array([r in cal_r for r in rnd[hom]]); ph_=p_tcn[hom]
    iso=IsotonicRegression(out_of_bounds='clip').fit(ph_[cmk],yh_[cmk]); pe,ye=ph_[~cmk],yh_[~cmk]; pi=iso.predict(pe); rel=[]
    for lo in np.linspace(0,.9,10):
        kk=(pe>=lo)&(pe<lo+.1+1e-9); kj=(pi>=lo)&(pi<lo+.1+1e-9)
        rel.append(dict(bin=float(lo),n_raw=int(kk.sum()),mean_pred_raw=float(pe[kk].mean()) if kk.sum() else None,obs_raw=float(ye[kk].mean()) if kk.sum() else None,n_iso=int(kj.sum()),mean_pred_iso=float(pi[kj].mean()) if kj.sum() else None,obs_iso=float(ye[kj].mean()) if kj.sum() else None))
    out['reliability_fig7']=rel
    RES['P2']=out
# ====================================================================== P3
@guard('P3')
def P3():
    out={}
    # TyreLife-only diagnostic (label is defined from TyreLife>=p85-HORIZON; how much does tyre age alone give?)
    ratio=np.array([t/p85.get(c,25.0) for t,c in zip(MA['tl'],MA['comp'])]); out['tyrelife_ratio_only_holdout_auroc']=float(AU(y[hom],ratio[hom])); print("P3 TyreLife/p85 alone AUROC:",round(out['tyrelife_ratio_only_holdout_auroc'],4))
    # window-length sweep, flat LightGBM
    sw={}
    for k in [1,3,5,10,20,40]:
        m=lgb_fit(flat(SA[trm],k),y[trm],NT_LYO if k>10 else NT); sw[k]=float(AU(y[hom],m.predict_proba(flat(SA[hom],k))[:,1])); print(f"  flatLGB window {k:2d}: {sw[k]:.4f}")
    out['flatLGB_window_sweep']=sw
    # feature-group ablation at window 40 (drop group, retrain flat LGB)
    G={'ODE':['thermal_ode_dT','thermal_ode_dW'],'tyre_age_proxies':['tyre_set_prior_laps','compound_enc'],'lap_timing':['LapTime','DeltaToRep'],'driver_rank':['driver_deg_rank_norm'],'weather_env':['TrackTemp','AirTemp','Rainfall','wind_speed','humidity','weather_risk_score','temp_volatility_5'],'SC_flags':['is_sc','is_vsc','is_yellow','is_red','laps_since_sc_end','sc_deg_interaction']}
    ab={}
    for g,cols in G.items():
        keep=[i for i,c in enumerate(F) if c not in cols]; m=lgb_fit(SA[trm][:,keep,:].reshape(trm.sum(),-1),y[trm],NT_LYO); ab[g]=float(AU(y[hom],m.predict_proba(SA[hom][:,keep,:].reshape(hom.sum(),-1))[:,1])); print(f"  drop {g:18s}: {ab[g]:.4f}")
    out['flatLGB_group_drop']=ab
    # lag importance: LightGBM gain by lag (flat window) 
    m=lgb_fit(flat(SA[trm],L),y[trm],NT_LYO); imp=m.booster_.feature_importance('gain').reshape(22,L); out['gain_by_lag_pct']=(imp.sum(0)/imp.sum()*100).round(2).tolist(); out['gain_by_feature_pct']={F[i]:float(imp[i].sum()/imp.sum()*100) for i in range(22)}
    print("  gain share of last 5 laps:",round(sum(out['gain_by_lag_pct'][-5:]),1),"%")
    # TCN window length (2 seeds)
    tw={}
    for k in [10,20,40]:
        a=[]
        for s in range(2):
            m=train_nn('tcn',s,k); a.append(float(AU(y[hom],pr(m,SAs[hom][:,:,-k:])))); print(f"  TCN window {k} seed {s}: {a[-1]:.4f}")
        tw[k]=a
    out['TCN_window_sweep']=tw; RES['P3']=out
# ====================================================================== P4
@guard('P4')
def P4():
    out={'TCN':[],'LSTM':[]}
    for s in range(N_SEEDS):
        for kind in ['tcn','lstm']:
            m=train_nn(kind,100+s); a=float(AU(y[hom],pr(m,SAs[hom]))); out[kind.upper()].append(a); print(f"  {kind} seed {100+s}: {a:.4f}")
            if kind=='tcn' and s==0: RES['_tcn_seed0']=True
    from scipy import stats
    def ci(v): v=np.array(v); h=stats.t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)); return float(v.mean()),float(v.std(ddof=1)),[float(v.mean()-h),float(v.mean()+h)]
    out['TCN_summary']=ci(out['TCN']); out['LSTM_summary']=ci(out['LSTM']); d=np.array(out['TCN'])-np.array(out['LSTM']); out['paired_delta_TCN_minus_LSTM']=ci(d)
    out['flatLGB']=float(AU(y[hom],flat_lgb_probs()[hom])); out['checkpoint_TCN']=float(AU(y[hom],p_tcn[hom]))
    print("P4",{k:v for k,v in out.items() if 'summary' in k or 'paired' in k}); RES['P4']=out
for f in [P1,P2,P3,P4]: f()
print("\n"+"="*70+"\nPASTE_BACK (send me this block):"); print(json.dumps(RES,indent=1,default=lambda o:float(o) if isinstance(o,(np.floating,np.integer)) else str(o)))
