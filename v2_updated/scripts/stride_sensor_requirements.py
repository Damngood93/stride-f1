# =====================================================================================================
# STRIDE — SENSOR REQUIREMENTS (SIMULATION, NOT AN EMPIRICAL RESULT).  What would a tyre-state sensor have to deliver before an early stop pays?
# Pure numpy, runs anywhere in seconds.  Every assumption is explicit; the only real-data inputs are numbers measured elsewhere in this project:
#   * R2 of the pace-history forecast = 0.41 (2023-26, measured);   * oracle gain +1.02 s/stint (pit loss only) and +0.49 s/stint (with replacement-tyre wear), measured;
#   * capture-vs-R2 curve for forecasts with independent noise on the real test stints (stride_story_figures.py, block VO; ledger 6p).
# MODEL (Gaussian, stated assumptions):  S = z + e, Var(z) = rho2 * Var(S): z is the tyre-state part a perfect sensor could see, e is irreducible (traffic, future events).
#   Pace history observes z with noise-to-signal variance ratio nu_h, calibrated so that R2_hist = rho2/(1+nu_h) = 0.41.
#   A sensor observes z with noise ratio nu_s (independent of the pace-history error).  Optimal combination adds precisions: 1/nu_c = 1/nu_h + 1/nu_s;  R2 = rho2/(1+nu_c).
# rho2 is NOT known.  We sweep it and report where a target is unattainable whatever the sensor.  Real errors persist within a stint (autocorrelation 0.95-0.98), so real capture sits far below the
# idealised curve (real L1 at R2 0.42 captures 20% where the curve gives 69%): the requirements below are LOWER BOUNDS on what a sensor must achieve.
# Output: /content/sensor_requirements.json and a printed table.  No data file needed.
# =====================================================================================================
import json, numpy as np
CAP_U={0:0,.1:6,.2:42,.3:57,.4:69,.5:77,.6:85,.7:89,.8:92,.9:96,1.0:100}      # % of oracle, pit loss only (ledger 6p)
CAP_C={0:0,.1:6,.2:44,.3:60,.4:70,.5:76,.6:81,.7:85,.8:88,.9:89,1.0:94}       # % of oracle, with replacement-tyre wear (ledger 6p)
ORC_U,ORC_C,R2H=1.02,0.49,0.41
import os
SRC='iid errors (ledger 6p)'
for pth in ('/content/story_results.json','story_results.json'):
    if os.path.exists(pth):
        try:
            vp=json.load(open(pth))['VO']['synthetic_persist']; CAP_U={float(k):100*v['uncorrected'] for k,v in vp.items()}; CAP_C={float(k):100*v['corrected'] for k,v in vp.items()}; SRC='PERSISTENT errors (story_results.json, within-stint corr 0.95)'; break
        except Exception as ex: print('could not read persistent curve:',ex)
print('capture curve used:',SRC)
cap=lambda tab,r: float(np.interp(r,list(tab),list(tab.values())))
def combine(rho2,nu_s):
    nu_h=rho2/R2H-1; nu_c=1/(1/nu_h+(0 if np.isinf(nu_s) else 1/nu_s)); return rho2/(1+nu_c)
# --- Monte-Carlo check of the algebra
rg=np.random.RandomState(0); n=400000; chk=[]
for rho2,sd_s in ((0.8,1.0),(0.8,0.5),(0.6,0.5)):
    z=rg.randn(n)*np.sqrt(rho2); e=rg.randn(n)*np.sqrt(1-rho2); S=z+e; nu_h=rho2/R2H-1
    yh=z+rg.randn(n)*np.sqrt(rho2*nu_h); ys=z+rg.randn(n)*np.sqrt(rho2)*sd_s; A=np.c_[yh,ys,np.ones(n)]; b=np.linalg.lstsq(A,S,rcond=None)[0]; r2=1-((S-A@b)**2).sum()/((S-S.mean())**2).sum()
    chk.append((rho2,sd_s,r2,combine(rho2,sd_s**2)))
print("Monte-Carlo check (rho2, sensor SD/signal SD, simulated R2, formula R2):",[(a,b,round(c,3),round(d,3)) for a,b,c,d in chk])
RES={'curve':SRC,'assumptions':dict(R2_hist=R2H,oracle_uncorrected=ORC_U,oracle_corrected=ORC_C),'mc_check':chk}
# --- Table A: sensor noise -> R2 -> capture -> upper-bound gain
print("\nTABLE A  sensor noise (SD as a fraction of the between-stint SD of the tyre-state signal) -> forecast R2 -> idealised capture and gain bound (s/stint)")
print("rho2 | sensor SD/signal SD | R2 | capture unc/corr | gain bound unc/corr")
RES['A']=[]
for rho2 in (0.6,0.8,1.0):
    for sd in (np.inf,2.0,1.0,0.5,0.25):
        r2=combine(rho2,sd**2); cu,cc=cap(CAP_U,r2),cap(CAP_C,r2); row=dict(rho2=rho2,sd=float(sd),R2=float(r2),cap_u=cu,cap_c=cc,gain_u=cu/100*ORC_U,gain_c=cc/100*ORC_C); RES['A'].append(row)
        print(f" {rho2:.1f} | {('none (pace history only)' if np.isinf(sd) else f'{sd:.2f}'):>24} | {r2:.2f} | {cu:3.0f}% / {cc:3.0f}% | {row['gain_u']:+.2f} / {row['gain_c']:+.2f}")
# --- Table B: required sensor noise for a target SHARE OF ORACLE (targets inverted on the active capture curve)
def r2_for(tab,pct):
    xs=np.array(sorted(tab)); ys=np.maximum.accumulate(np.array([tab[x] for x in xs]))
    return None if ys.max()<pct else float(np.interp(pct,ys,xs))
print("\nTABLE B  required sensor SD / signal SD to capture a target share of the oracle gain (pit loss only), on the active capture curve:",SRC)
RES['B']=[]
for pct in (50,70,90):
    tgt=r2_for(CAP_U,pct)
    for rho2 in (0.6,0.8,1.0):
        if tgt is None or rho2<=tgt: print(f" {pct}% of oracle needs R2 {('>1' if tgt is None else f'{tgt:.2f}')} | rho2 {rho2:.1f} | unattainable by any sensor under these assumptions"); RES['B'].append(dict(pct=pct,target_R2=tgt,rho2=rho2,sd=None)); continue
        nu_h=rho2/R2H-1; nu_c=rho2/tgt-1; inv=1/nu_c-1/nu_h; sd=float(np.sqrt(1/inv)) if inv>0 else None; RES['B'].append(dict(pct=pct,target_R2=tgt,rho2=rho2,sd=sd))
        print(f" {pct}% of oracle needs R2 {tgt:.2f} | rho2 {rho2:.1f} | " + (f"sensor SD must be <= {sd:.2f} x the between-stint SD of the tyre-state signal" if sd else "already met by pace history alone"))
print("\nSIMULATION ONLY: depends on rho2 (unknown) and Gaussian sensor noise independent of the pace-history error"+("; the capture curve ignores error persistence, so requirements are LOWER bounds." if SRC.startswith("iid") else ".")+" Not evidence that any sensor delivers this.")
json.dump(RES,open("/tmp/sensor_requirements.json" if not __import__('os').path.isdir('/content') else '/content/sensor_requirements.json','w'),indent=1,default=float)
