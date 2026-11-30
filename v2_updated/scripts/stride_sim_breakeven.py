# =====================================================================================================
# STRIDE — SIMULATION STUDY (clearly a WHAT-IF, not evidence of model performance)
# Question: given how much pace real stints lose after a tyre cliff, when does an early-warning system pay for the extra stop?
# Cliff shape, prevalence and duration are RESAMPLED from the real, cleaned 2019-2026 stints (out-lap / in-lap / non-green laps excluded).
# We then vary: pit-lane loss, detection delay (laps after onset; negative = true advance warning), recall, false-alarm rate, how long teams stay out.
# Convention (same as the paper's ledger): acting at lap a costs one EXTRA stop (PIT) and saves the observed excess pace from a to the team's own stop.
# Operator model: an alert only pays if the remaining exposure S beats the pit loss. The operator sees S with log-normal error sigma (sigma=0: knows S exactly = upper bound; sigma=inf: follows every alert).
# Expected gain is computed ANALYTICALLY from the resampled real traces (no Monte-Carlo noise).
# Needs only the Path B parquet.  CPU, ~1-2 min.     Env: PQ (parquet path), FIGDIR, OUT
# =====================================================================================================
import os, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
PQ="/content/stride_features_v3_pathB.parquet" if os.path.exists("/content/stride_features_v3_pathB.parquet") else os.environ.get("PQ","stride_features_v3_pathB.parquet")
FIGDIR=os.environ.get("FIGDIR","/content/figs"); OUT=os.environ.get("OUT","/content/sim_results.json"); os.makedirs(FIGDIR,exist_ok=True)
THR=1.5; rng=np.random.RandomState(0)
df=pd.read_parquet(PQ,columns=['Year','RoundNumber','Driver','Stint','LapNumber','DeltaToRep','is_sc','is_vsc','is_yellow','is_red'])
df['green']=((df.is_sc+df.is_vsc+df.is_yellow+df.is_red)==0)
# ---- 1. extract real post-onset excess traces (excess vs the stint's own early-stint baseline, same definition as the exposure analysis)
from scipy.stats import norm
traces=[]; n_stints=0
for (Y,Rd,D,S),g in df.groupby(['Year','RoundNumber','Driver','Stint']):
    g=g.sort_values('LapNumber').iloc[1:-1]; g=g[g.green]          # drop out-lap and in-lap, non-green
    if len(g)<12: continue
    n_stints+=1; d=g.DeltaToRep.values.astype(float); base=np.median(d[:6]); ex=d-base
    hit=np.where((ex[:-1]>THR)&(ex[1:]>THR))[0]; hit=hit[hit>=6]
    if len(hit)==0: continue
    traces.append(np.clip(ex,0,None)[hit[0]:])
p_on=len(traces)/n_stints; m=np.array([len(t) for t in traces]); tot=np.array([t.sum() for t in traces])
print(f"real stints {n_stints} | with cliff onset {len(traces)} ({p_on:.3f}) | laps after onset: mean {m.mean():.1f} median {np.median(m):.0f} | exposure mean {tot.mean():.1f}s median {np.median(tot):.1f}s | >22s {np.mean(tot>22):.3f}")
def stretch(t,mult):
    L=max(1,int(round(len(t)*mult)))
    return t[:L] if L<=len(t) else np.r_[t,np.full(L-len(t),t[-5:].mean())]
SUF={}
def remaining(delay,mult):
    key=(delay,mult)
    if key not in SUF:
        k=max(delay,0); SUF[key]=np.array([stretch(t,mult)[k:].sum() if k<len(stretch(t,mult)) else 0.0 for t in traces])
    return SUF[key]
def gain(pit,delay,recall=1.0,far=0.0,mult=1.0,sigma=0.0):
    """expected gain per stint (s). sigma=np.inf -> follow every alert."""
    S=remaining(delay,mult)
    if np.isinf(sigma): pact=(S>0).astype(float)
    elif sigma==0: pact=(S>pit).astype(float)
    else: pact=np.where(S>0,norm.cdf((np.log(np.maximum(S,1e-9))-np.log(pit))/sigma),0.0)
    return float(p_on*recall*np.mean(pact*(S-pit))-(1-p_on)*far*pit*(1.0 if np.isinf(sigma) else 0.0+ (1.0 if sigma>0 else 0.0))*0.0)  # false alarms are ignored by an operator who checks severity; see below
def gain_fa(pit,delay,recall,far,mult,sigma):
    """adds false alarms: on a non-cliff stint a followed alert costs a stop for nothing. A severity-checking operator also sees ~0 remaining exposure there and declines (prob of acting = P(noise lifts ~0 above pit))."""
    g=gain(pit,delay,recall,0.0,mult,sigma)
    if np.isinf(sigma): pf=1.0
    elif sigma==0: pf=0.0
    else: pf=norm.cdf((np.log(0.5)-np.log(pit))/sigma)       # a non-cliff stint carries ~0.5 s of residual excess
    return g-(1-p_on)*far*pf*pit
PITS=np.arange(10,31,1.0); DELAYS=np.arange(-3,9,1)
res={'real':dict(n_stints=n_stints,n_onset=len(traces),p_onset=p_on,mean_laps_after_onset=float(m.mean()),mean_exposure=float(tot.mean()),median_exposure=float(np.median(tot)),share_over_22=float(np.mean(tot>22)))}
PAN={'operator knows severity exactly (upper bound)':0.0,'operator sees severity with moderate error (sigma 0.5)':0.5,'operator follows every alert (no severity check)':np.inf}
def G(sig,rc=1.0,fa=0.0,mu=1.0): return np.array([[gain_fa(p,d,rc,fa,mu,sig) for p in PITS] for d in DELAYS])
fig,axs=plt.subplots(1,3,figsize=(16,4.6),sharey=True); Z0={k:G(v) for k,v in PAN.items()}; vmax=max(np.abs(Z).max() for Z in Z0.values())
for a,(tag,Z) in zip(axs,Z0.items()):
    im=a.imshow(Z,origin='lower',aspect='auto',cmap='RdBu',vmin=-vmax,vmax=vmax,extent=[PITS[0]-.5,PITS[-1]+.5,DELAYS[0]-.5,DELAYS[-1]+.5])
    if Z.min()<0<Z.max(): a.contour(PITS,DELAYS,Z,levels=[0],colors='k',linewidths=1.5)
    a.set_title(tag,fontsize=9); a.set_xlabel('pit-lane loss (s)'); a.axvline(18,color='#666',ls=':',lw=.8); a.axvline(22,color='#666',ls=':',lw=.8)
    res['grid|'+tag]=Z.tolist()
axs[0].set_ylabel('detection delay after cliff onset (laps)\nnegative = advance warning'); fig.colorbar(im,ax=axs,label='expected gain per stint (s)',shrink=.9)
fig.suptitle('SIMULATION (what-if, not evidence of model performance): value of an early-warning stop. Cliff profiles resampled from real 2019–2026 stints; recall 100%, no false alarms.',fontsize=10)
fig.savefig(f"{FIGDIR}/FigureSim1_Value.png",dpi=170,bbox_inches='tight'); plt.close(fig)
# value vs operator severity-knowledge, at 18 s and 22 s, delay 0 and -3, realistic recall/false alarms
fig,ax=plt.subplots(figsize=(7.2,4.4)); sg=np.array([0,0.25,0.5,0.75,1.0,1.5,2.0,np.inf])
for pit,ls in ((18,'-'),(22,'--')):
    for d,col in ((-3,'#1971c2'),(0,'#e8590c'),(3,'#2b8a3e')):
        ys=[gain_fa(pit,d,0.8,0.02,1.0,s) for s in sg]; ax.plot(range(len(sg)),ys,ls,color=col,marker='o',ms=3,label=f'pit {pit}s, delay {d:+d}'); res[f'knowledge|pit{pit}|delay{d}']=ys
ax.axhline(0,color='#333',lw=.8); ax.set_xticks(range(len(sg))); ax.set_xticklabels(['exact','0.25','0.5','0.75','1','1.5','2','ignore\nseverity']); ax.set_xlabel('operator error on remaining exposure (log-normal sigma)'); ax.set_ylabel('expected gain per stint (s)'); ax.legend(fontsize=7,ncol=2); ax.set_title('Value depends on predicting severity, not just detecting the cliff\n(recall 80%, 2% false alarms)',fontsize=9)
fig.savefig(f"{FIGDIR}/FigureSim2_SeverityKnowledge.png",dpi=170,bbox_inches='tight'); plt.close(fig)
# break-even pit loss when the operator follows every alert
fig,ax=plt.subplots(figsize=(7,4.4)); fine=np.arange(4,60,.5)
for lab,(rc,fa,mu),ls in (('recall 100%, normal stint',(1,0,1.0),'-'),('recall 80%, 2% FA',(0.8,0.02,1.0),'--'),('recall 100%, teams stay out 1.5x',(1,0,1.5),':')):
    be=[]
    for d in DELAYS:
        ok=[p for p in fine if gain_fa(p,d,rc,fa,mu,np.inf)>0]; be.append(max(ok) if ok else np.nan)
    ax.plot(DELAYS,be,ls,marker='o',ms=3,label=lab); res[f'breakeven_follow_all|{lab}']=[None if np.isnan(b) else float(b) for b in be]
ax.axhspan(18,22,color='#c2255c',alpha=.12,label='typical pit loss 18–22 s'); ax.set_xlabel('detection delay after onset (laps)'); ax.set_ylabel('largest pit loss at which following every alert pays (s)'); ax.legend(fontsize=8); ax.set_title('Break-even pit loss, naive operator (simulation)',fontsize=10)
fig.savefig(f"{FIGDIR}/FigureSim3_BreakEven.png",dpi=170,bbox_inches='tight'); plt.close(fig)
print("\nHEADLINE (expected gain per stint, s; recall 100%, 0 false alarms):")
for pit in (18,22):
    for d in (-3,0,3):
        row={k:round(gain_fa(pit,d,1,0,1.0,v),2) for k,v in {'exact severity':0.0,'sigma0.5':0.5,'follow-all':np.inf}.items()}; res[f'headline|pit{pit}|delay{d}']=row; print(f" pit {pit} s, delay {d:+d} laps:",row)
json.dump(res,open(OUT,"w"),indent=1); print("saved",FIGDIR,"| json",OUT)
