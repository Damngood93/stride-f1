# =====================================================================================================
# STRIDE — REPLICATION OF THE ABSTRACT'S OWN DEFINITIONS ON REAL DATA (no simulation).
# Abstract definition: degradation ONSET = two consecutive laps exceeding a stint-specific baseline by >1.5%.
# Declared before running (these choices are fixed, the numbers are whatever they are):
#  baseline = median LapTime of the stint's green laps 3-7 (fuel-uncorrected); onset needs 2 consecutive green laps >1.015*baseline, lap>=8.
#  reactive gap = team stop lap - onset lap (stints with onset before the stop only), green laps only.
#  R1 median reactive gap by year.  R2 Mann-Whitney: gap in top-3 vs bottom-3 teams by season-mean race position (stint level), plus team-season-median level.
#  R3 forecast 'onset within next 3 laps' (pre-onset laps only, causal features), LightGBM trained <=2022, AUROC per test year 2023-26,
#     arm P (pace history only) vs arm T (+TyreLife, compound).  Report both; arm T is expected high because onset correlates with tyre age.
# Run: !python /content/stride_abstract_replication.py     Paste back after '=== PASTE_BACK'.
# =====================================================================================================
import os, json, numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score
PQ="/content/stride_features_v3_pathB.parquet" if os.path.exists("/content/stride_features_v3_pathB.parquet") else os.environ.get("PQ","stride_features_v3_pathB.parquet")
OUT=os.environ.get("OUT","/content/abstract_replication.json"); RES={}
cols=['Year','RoundNumber','Driver','Team','LapNumber','Stint','TyreLife','Compound','LapTime','Position','is_sc','is_vsc','is_yellow','is_red']
d=pd.read_parquet(PQ)
d=d[[c for c in cols if c in d.columns]].sort_values(['Year','RoundNumber','Driver','LapNumber']).reset_index(drop=True)
def sec(x):
    return x.dt.total_seconds() if pd.api.types.is_timedelta64_dtype(x) else pd.to_numeric(x,errors='coerce')
d['lt']=sec(d.LapTime); d['rnd']=d.Year*100+d.RoundNumber
for c in ('is_sc','is_vsc','is_yellow','is_red'): d[c]=d[c].fillna(0)
d['green']=((d.is_sc+d.is_vsc+d.is_yellow+d.is_red)==0)&d['lt'].notna()
d['sk']=d.rnd.astype(str)+'_'+d.Driver+'_'+d.Stint.astype(str)
rows=[];samp=[]
for sk,g in d.groupby('sk',sort=False):
    g=g.reset_index(drop=True); n=len(g)
    if n<12: continue
    ln=g.LapNumber.values; lt=g['lt'].values; gr=g.green.values; tl=g.TyreLife.values.astype(float)
    base_m=gr&(np.arange(n)>=2)&(np.arange(n)<7)&np.isfinite(lt)
    if base_m.sum()<3: continue
    b=np.median(lt[base_m]); ex=(lt>1.015*b)&gr&np.isfinite(lt)
    on=-1
    for i in range(7,n-1):
        if ex[i] and ex[i+1]: on=i; break
    stop=ln[-1]
    team=g.Team.iloc[0] if 'Team' in g else 'NA'
    if on>=0: rows.append(dict(Year=g.Year.iloc[0],rnd=g.rnd.iloc[0],Team=team,gap=stop-ln[on],onset=ln[on],stint_len=n))
    # decision rows: pre-onset green laps >=8, target onset within next 3 laps
    for i in range(7,n-3):
        if on>=0 and i>=on: break
        if not gr[i]: continue
        h=lt[max(0,i-4):i+1]/b
        if not np.all(np.isfinite(h)) or len(h)<5: continue
        y=int(on>=0 and i<on<=i+3)
        samp.append(dict(Year=g.Year.iloc[0],rnd=g.rnd.iloc[0],y=y,r0=h[-1],r1=h[-2],r2=h[-3],r3=h[-4],r4=h[-5],mean5=h.mean(),slope=h[-1]-h[0],
                         age=tl[i],cmp={'SOFT':0,'MEDIUM':1,'HARD':2}.get(g.Compound.iloc[0],3)))
G=pd.DataFrame(rows); S=pd.DataFrame(samp)
RES['n_stints_with_onset']=int(len(G)); RES['n_stints_total_scanned']=int(d.sk.nunique())
print('stints with onset before stop:',len(G),'| decision rows',len(S))
by=G.groupby('Year').gap.agg(['median','mean','count']).round(2); print('R1 reactive gap by year\n',by); RES['R1_by_year']=by.reset_index().to_dict('records')
print('R1 overall median gap (all years / 2019-2022):',G.gap.median(),G[G.Year<=2022].gap.median()); RES['R1_median_all']=float(G.gap.median())
# R2 resource groups
if 'Team' in d.columns and 'Position' in d.columns:
    lastpos=d.groupby(['Year','rnd','Driver']).Position.last().reset_index().merge(d[['Year','rnd','Driver','Team']].drop_duplicates(['rnd','Driver']),on=['Year','rnd','Driver'])
    tm=lastpos.groupby(['Year','Team']).Position.mean().reset_index(); tm['rk']=tm.groupby('Year').Position.rank()
    nt=tm.groupby('Year').Team.transform('count'); tm['grp']=np.where(tm.rk<=3,'top3',np.where(tm.rk>nt-3,'bottom3','mid'))
    G2=G.merge(tm[['Year','Team','grp']],on=['Year','Team'],how='left'); a=G2[G2.grp=='top3'].gap; b2=G2[G2.grp=='bottom3'].gap
    u=mannwhitneyu(a,b2); print(f'R2 top3 n={len(a)} median {a.median()} | bottom3 n={len(b2)} median {b2.median()} | MWU p={u.pvalue:.3f}')
    RES['R2']=dict(n_top=int(len(a)),n_bot=int(len(b2)),med_top=float(a.median()),med_bot=float(b2.median()),p=float(u.pvalue))
    ts=G2[G2.grp.isin(['top3','bottom3'])].groupby(['Year','Team','grp']).gap.median().reset_index()
    u2=mannwhitneyu(ts[ts.grp=='top3'].gap,ts[ts.grp=='bottom3'].gap); print(f'   team-season medians: n={len(ts)} p={u2.pvalue:.3f}'); RES['R2']['p_team_season']=float(u2.pvalue)
# R3
F_P=['r0','r1','r2','r3','r4','mean5','slope']; F_T=F_P+['age','cmp']; RES['R3']={}
tr=S[S.Year<=2022]; print('R3 train rows',len(tr),'positive rate',round(tr.y.mean(),3))
for arm,F in (('P_pace_only',F_P),('T_with_TyreLife',F_T)):
    m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=31,subsample=0.8,colsample_bytree=0.8,verbose=-1).fit(tr[F],tr.y)
    for y in (2023,2024,2025,2026):
        te=S[S.Year==y]
        if te.y.nunique()<2: continue
        a=roc_auc_score(te.y,m.predict_proba(te[F])[:,1]); RES['R3'].setdefault(arm,{})[y]=float(a); print(f'   AUROC {arm} {y}: {a:.3f} (n={len(te)})')
print('\n=== PASTE_BACK ==='); json.dump(RES,open(OUT,'w'),indent=1,default=float); print(json.dumps(RES,indent=1,default=float))
