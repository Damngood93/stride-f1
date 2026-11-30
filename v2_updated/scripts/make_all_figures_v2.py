# STRIDE — all paper figures from VERIFIED numbers. Run in Colab AFTER stride_stage3_all.py (needs /content/stage3_results.json for Figs 4,5,7).
# Figs 1,2,3 use measured values embedded below (Stage 1 + permutation run). Fig 6 needs the parquet + checkpoint.
import json, os, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patches as mp
from matplotlib.patches import FancyBboxPatch
PQ="/content/stride_features_v3_pathB.parquet"; CK="/content/m12v3_pathB_v2.pt"; S3="/content/stage3_results.json"; S4="/content/stage4_results.json"; OUT="/content/figs"; os.makedirs(OUT,exist_ok=True)
NAVY="#10264d"; BLUE="#1f4fd8"; GREY="#8a8f98"
def banner(fig,title,sub):
    fig.add_artist(FancyBboxPatch((0.02,0.915),0.96,0.075,boxstyle="round,pad=0.004,rounding_size=0.01",transform=fig.transFigure,fc=NAVY,ec="none"))
    fig.text(0.5,0.965,title,ha="center",va="center",color="white",fontsize=14,fontweight="bold"); fig.text(0.5,0.932,sub,ha="center",va="center",color="white",fontsize=10)
def clean(ax):
    for s in ("top","right"): ax.spines[s].set_visible(False)
    ax.grid(alpha=.25); ax.set_axisbelow(True)
S=json.load(open(S3)) if os.path.exists(S3) else {}
S4D=json.load(open(S4)) if os.path.exists(S4) else {}
# ---------------- Fig 1: per-year AUROC (real) ----------------
yrs=["2023","2024","2025","2026"]; au=[0.9478,0.9725,0.9436,0.9033]
fig,ax=plt.subplots(figsize=(8,5.6)); fig.subplots_adjust(top=0.85)
b=ax.bar(yrs,au,color=BLUE,width=.55)
for r,v in zip(b,au): ax.text(r.get_x()+r.get_width()/2,v+.003,f"{v:.4f}",ha="center",fontsize=10)
ax.axhline(0.9462,color="#d9382f",ls="--",lw=1.2); ax.text(3.35,0.9462+.002,"pooled 0.9462",color="#d9382f",ha="right",fontsize=9)
ax.set_ylim(0.85,1.0); ax.set_ylabel("Holdout AUROC"); clean(ax); banner(fig,"M12v3 Path B — AUROC by Holdout Season","Frozen 2019–2022 checkpoint, 24,163 holdout sequences")
fig.savefig(f"{OUT}/Figure1_PerYear_AUROC.png",dpi=300,bbox_inches="tight"); plt.close(fig)
# ---------------- Fig 2: permutation importance (real) ----------------
DATA=[("DeltaToRep",0.231575,0.001189,"Lap timing"),("compound_enc",0.144034,0.002259,"Lap timing"),("driver_deg_rank_norm",0.035694,0.000610,"Driver & tyre"),("thermal_ode_dW",0.033453,0.000760,"Physics ODE"),("tyre_set_prior_laps",0.011675,0.000617,"Driver & tyre"),("is_sc",0.011338,0.000372,"Safety car/flag"),("TrackTemp",0.008108,0.000661,"Environmental"),("LapTime",0.007649,0.000326,"Lap timing"),("temp_volatility_5",0.006511,0.000545,"Environmental"),("sc_deg_interaction",0.004906,0.000140,"Safety car/flag"),("is_red",0.004468,0.000259,"Safety car/flag"),("laps_since_sc_end",0.004221,0.000363,"Safety car/flag"),("is_vsc",0.004055,0.000298,"Safety car/flag"),("thermal_ode_dT",0.002986,0.000170,"Physics ODE"),("Rainfall",0.001817,0.000175,"Environmental"),("circuit_abrasiveness",0.001766,0.000414,"Environmental"),("humidity",0.001200,0.000216,"Environmental"),("weather_risk_score",0.000702,0.000150,"Environmental"),("wind_speed",0.000472,0.000281,"Environmental"),("gap_to_leader_s",0.0,0.0,"Driver & tyre"),("is_yellow",-0.000226,0.000198,"Safety car/flag"),("AirTemp",-0.000827,0.000282,"Environmental")]
COL={"Physics ODE":"#1f4fd8","Environmental":"#3a9d4a","Lap timing":"#8fbf4a","Safety car/flag":"#d9382f","Driver & tyre":"#8c5a3c"}
fig,ax=plt.subplots(figsize=(10,8.2)); fig.subplots_adjust(top=0.86,left=0.2,right=0.97,bottom=0.08)
ax.barh(range(22),[r[1] for r in DATA],color=[COL[r[3]] for r in DATA],edgecolor="white",height=.72,xerr=[r[2] for r in DATA],error_kw=dict(ecolor="#333",lw=.8,capsize=2))
ax.set_yticks(range(22)); ax.set_yticklabels([r[0] for r in DATA],fontsize=9.5); ax.invert_yaxis()
for i,r in enumerate(DATA): ax.text(max(r[1],0)+.004,i,f"{r[1]:+.4f}",va="center",fontsize=8.5)
ax.axvline(0,color="#444",lw=.8); ax.set_xlim(-.01,.27); ax.set_xlabel("Mean ΔAUROC (baseline − permuted), 5 shuffles per feature"); clean(ax)
ax.legend(handles=[mp.Patch(color=c,label=k) for k,c in COL.items()],loc="lower right",fontsize=9)
banner(fig,"Permutation Feature Importance — M12v3 Path B","22 Physics-Observable Features, Holdout 2023–2026, 5 shuffles (baseline AUROC 0.9462)")
fig.savefig(f"{OUT}/Figure2_PermutationImportance.png",dpi=300,bbox_inches="tight"); plt.close(fig)
# ---------------- Fig 3: per-constructor AUROC (real, Stage 1) ----------------
C=[("Cadillac",0.8988,231),("Audi",0.9075,384),("Mercedes",0.9258,None),("Ferrari",0.9352,None),("Aston Martin",0.9386,None),("AlphaTauri",0.9395,None),("Kick Sauber",0.9440,None),("McLaren",0.9440,None),("Red Bull Racing",0.9481,None),("Racing Bulls",0.9489,None),("Williams",0.9528,None),("Alfa Romeo",0.9563,None),("Haas",0.9669,None),("Alpine",0.9682,None),("RB",0.9855,616)]
C.sort(key=lambda r:r[1]); fig,ax=plt.subplots(figsize=(9,7)); fig.subplots_adjust(top=0.86,left=0.22)
ax.barh([c[0] for c in C],[c[1] for c in C],color=[("#d9382f" if c[0] in("Cadillac","Audi") else BLUE) for c in C],height=.7)
for i,c in enumerate(C): ax.text(c[1]+.002,i,f"{c[1]:.4f}",va="center",fontsize=9)
ax.axvline(0.9440,color=GREY,ls="--",label="mean 0.9440 (σ = 0.0215)"); ax.legend(loc="lower right",fontsize=9,frameon=False); ax.set_xlim(0.85,1.0); ax.set_xlabel("Holdout AUROC"); clean(ax)
banner(fig,"Per-Constructor AUROC — Frozen Checkpoint","15 constructors, 2023–2026 (red = zero-shot 2026 entrants)")
fig.savefig(f"{OUT}/Figure3_PerConstructor.png",dpi=300,bbox_inches="tight"); plt.close(fig)
# ---------------- Fig 4: physics vs raw per race (Stage 3 P1) ----------------
try:
    pr=S["P1"]["prospective"]["per_race"]; a=np.array([v[0] for v in pr.values()]); r=np.array([v[1] for v in pr.values()]); s=S["P1"]["prospective"]
    fig,ax=plt.subplots(figsize=(6.6,6.4)); fig.subplots_adjust(top=0.85); ax.scatter(r,a,s=34,color=BLUE,edgecolor="white"); lo=min(a.min(),r.min())-.02; ax.plot([lo,1],[lo,1],color=GREY,ls="--")
    ax.set_xlabel("Raw-sensor features AUROC (per race)"); ax.set_ylabel("Physics-observable features AUROC (per race)"); clean(ax)
    ax.text(.04,.93,f"{s['wins']}/{s['n_races']} races above diagonal\nmean Δ = {s['mean_delta']:+.3f}, 95% CI [{s['delta_ci'][0]:+.3f}, {s['delta_ci'][1]:+.3f}]",transform=ax.transAxes,fontsize=9,va="top")
    banner(fig,"Physics vs Raw Features — Prospective 2024–2025","Flat 40-lap window, LightGBM, trained 2019–2023; tyre-age-defined label")
    fig.savefig(f"{OUT}/Figure4_Physics_vs_Raw.png",dpi=300,bbox_inches="tight"); plt.close(fig)
except Exception as e: print("Fig4 skipped:",e)

# ---------------- Fig 1b: per-year AUROC, TCN vs flat-window LightGBM (Stage 3 P2, measured) ----------------
try:
    cs=S["P2"]["calibration_shift"]; yy=["2023","2024","2025","2026"]; w=.38; x=np.arange(4)
    fig,ax=plt.subplots(figsize=(8.4,5.6)); fig.subplots_adjust(top=0.85)
    t=[cs["TCN"][k]["auroc"] for k in yy]; f=[cs["FlatLGB"][k]["auroc"] for k in yy]
    b1=ax.bar(x-w/2,t,w,color=BLUE,label="TCN (frozen checkpoint)"); b2=ax.bar(x+w/2,f,w,color="#3a9d4a",label="Flat-window LightGBM")
    for bs in (b1,b2):
        for r in bs: ax.text(r.get_x()+r.get_width()/2,r.get_height()+.002,f"{r.get_height():.3f}",ha="center",fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(yy); ax.set_ylim(0.85,1.0); ax.set_ylabel("Holdout AUROC"); ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.07),ncol=2,frameon=False); clean(ax)
    banner(fig,"AUROC by Holdout Season — TCN vs Flat-Window GBM","Same 22 physics-observable features, 40-lap window, trained 2019–2022")
    fig.savefig(f"{OUT}/Figure1b_PerYear_TCN_vs_GBM.png",dpi=300,bbox_inches="tight"); plt.close(fig)
except Exception as e: print("Fig1b skipped:",e)
# ---------------- Fig 5 (replaces old lead-time hist): recall at >=3 laps lead vs false-alarm rate (Stage 4 A) ----------------
try:
    A=S4D["A"]; fig,ax=plt.subplots(figsize=(7.4,5.8)); fig.subplots_adjust(top=0.85)
    for nm,c in [("TCN (checkpoint)",BLUE),("FlatLGB (tyre-label)","#3a9d4a"),("TyreLife/p85 only","#d9382f")]:
        rr=A[nm]; ax.plot([r["false_alarm_stint_rate"] for r in rr],[r["recall_lead_ge3"] for r in rr],"o-",color=c,label=nm)
    ax.set_xlabel("False-alarm rate (cliff-free stints with any alert)"); ax.set_ylabel("Recall of cliffs alerted ≥3 laps ahead (scorable events)"); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.legend(); clean(ax)
    banner(fig,"Warning Recall vs False Alarms — 2024–2026","Fixed 2023 thresholds; the TCN is not clearly better than tyre age alone at matched false alarms")
    fig.savefig(f"{OUT}/Figure5_Recall_vs_FalseAlarm.png",dpi=300,bbox_inches="tight"); plt.close(fig)
except Exception as e: print("Fig5 skipped (needs stage4_results.json):",e)
# ---------------- Fig 8: label-independent evaluation (Stage 4 B, horizon H=5) ----------------
try:
    Bm=S4D["B"]["H5"]["models"]; names=list(Bm); v=[Bm[n]["auroc"] for n in names]; lo=[Bm[n]["auroc"]-Bm[n]["ci"][0] for n in names]; hi=[Bm[n]["ci"][1]-Bm[n]["auroc"] for n in names]
    fig,ax=plt.subplots(figsize=(9.6,5.6)); fig.subplots_adjust(top=0.85,left=0.36)
    cols=["#d9382f" if "age" in n.lower() or "TyreLife" in n else BLUE for n in names]
    ax.barh(range(len(names)),v,xerr=[lo,hi],color=cols,height=.65,error_kw=dict(ecolor="#333",capsize=3)); ax.set_yticks(range(len(names))); ax.set_yticklabels(names,fontsize=9); ax.invert_yaxis()
    for i,n_ in enumerate(names): ax.text(Bm[n_]["ci"][1]+.008,i,f"{v[i]:.3f}",va="center",fontsize=9)
    ax.set_xlim(0.4,1.0); ax.set_xlabel("AUROC for lap-time cliff within next 5 laps (2023–2026; race-cluster 95% CI)"); clean(ax)
    banner(fig,"Label-Independent Evaluation","Target = observable lap-time cliff, not a function of tyre age (red = tyre-age-only references)")
    fig.savefig(f"{OUT}/Figure8_LabelIndependent.png",dpi=300,bbox_inches="tight"); plt.close(fig)
except Exception as e: print("Fig8 skipped (needs stage4_results.json):",e)
# ---------------- Fig 7: reliability diagram (Stage 3 P2) ----------------
try:
    rel=S["P2"]["reliability_fig7"]; fig,ax=plt.subplots(figsize=(6.4,6.4)); fig.subplots_adjust(top=0.85); ax.plot([0,1],[0,1],color=GREY,ls="--",label="perfect")
    for key,lab,c in [("raw","Raw TCN","#d9382f"),("iso","Isotonic (fit on first half of holdout races)",BLUE)]:
        x=[b[f"mean_pred_{key}"] for b in rel if b[f"mean_pred_{key}"] is not None]; y_=[b[f"obs_{key}"] for b in rel if b[f"obs_{key}"] is not None]; ax.plot(x,y_,"o-",color=c,label=lab)
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed cliff frequency"); ax.legend(fontsize=8.5,loc="upper left"); clean(ax)
    banner(fig,"Reliability Diagram — Temporal Split","Later half of holdout races: ECE 0.088 raw → 0.041 isotonic")
    fig.savefig(f"{OUT}/Figure7_Reliability.png",dpi=300,bbox_inches="tight"); plt.close(fig)
except Exception as e: print("Fig7 skipped:",e)
# ---------------- Fig 6: case study (needs parquet + checkpoint) ----------------
try:
    import pandas as pd, torch, torch.nn as nn
    CASE_YEAR=2023; CASE_DRIVER="HUL"; CASE_COMPOUND="MEDIUM"      # change here; script picks the longest matching stint
    BASE=['compound_enc','LapTime','DeltaToRep','weather_risk_score','temp_volatility_5','driver_deg_rank_norm','TrackTemp','AirTemp','Rainfall','is_sc','is_vsc','is_yellow','is_red','laps_since_sc_end','wind_speed','humidity','gap_to_leader_s','tyre_set_prior_laps','circuit_abrasiveness','sc_deg_interaction']; F=BASE+['thermal_ode_dT','thermal_ode_dW']
    df=pd.read_parquet(PQ); df[F]=df[F].fillna(0); tr=df[df.Year<=2022]; mu=tr[F].mean().values.astype("float32"); sd=tr[F].std(ddof=0).values.astype("float32"); sd[sd==0]=1
    p85=tr.groupby("Compound").TyreLife.quantile(.85).to_dict()
    class CDB(nn.Module):
        def __init__(s,ch,d): super().__init__(); s.dw=nn.Conv1d(ch,ch,3,padding=d,dilation=d,groups=ch); s.pw=nn.Conv1d(ch,ch,1); s.norm=nn.GroupNorm(1,ch); s.act=nn.GELU(); s.drop=nn.Dropout(.1)
        def forward(s,x): return x+s.drop(s.act(s.norm(s.pw(s.dw(x)))))
    class M(nn.Module):
        def __init__(s,n): super().__init__(); s.proj=nn.Conv1d(n,128,1); s.blocks=nn.Sequential(*[CDB(128,2**i) for i in range(4)]); s.head=nn.Linear(128,1)
        def forward(s,x): return s.head(s.blocks(s.proj(x))[:,:,-1]).squeeze(-1)
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu"); m=M(22).to(dev); st=torch.load(CK,map_location=dev); m.load_state_dict(st.get("model_state_dict",st) if isinstance(st,dict) else st)
    best=None
    for (rd,drv,stn),g in df[(df.Year==CASE_YEAR)&(df.Driver==CASE_DRIVER)&(df.Compound==CASE_COMPOUND)].groupby(["RoundNumber","Driver","Stint"]):
        full=df[(df.Year==CASE_YEAR)&(df.RoundNumber==rd)&(df.Driver==drv)].sort_values("LapNumber").reset_index(drop=True); lap0=g.LapNumber.min(); lap1=g.LapNumber.max(); n=lap1-lap0+1
        if len(full)>40 and n>=18 and (best is None or n>best[0]): best=(n,rd,full,lap0,lap1)
    n,rd,full,lap0,lap1=best; v=((full[F].values.astype("float32")-mu)/sd); rows=[]
    m.train()
    for i in range(40,len(full)):
        if lap0<=full.LapNumber[i]<=lap1:
            x=torch.tensor(v[i-40:i].T[None]).to(dev)
            with torch.no_grad(): P=np.array([torch.sigmoid(m(x)).item() for _ in range(20)])
            rows.append((full.LapNumber[i],P.mean(),P.std(),full.TyreLife[i],full.cliff_label[i]))
    rows=np.array(rows); thr=p85["MEDIUM"]-5
    fig,ax=plt.subplots(figsize=(9,5.6)); fig.subplots_adjust(top=0.85)
    ax.plot(rows[:,0],rows[:,1],color=BLUE,lw=2); ax.fill_between(rows[:,0],np.clip(rows[:,1]-2*rows[:,2],0,1),np.clip(rows[:,1]+2*rows[:,2],0,1),color=BLUE,alpha=.2,label="±2σ (20 MC passes)")
    ax.axhline(0.5,color=GREY,ls=":"); on=full.LapNumber[(full.TyreLife>=thr)&(full.LapNumber>=lap0)&(full.LapNumber<=lap1)]
    if len(on): ax.axvline(on.min(),color="#d9382f",ls="--",label=f"tyre-age label onset (TyreLife ≥ {thr:.0f})")
    ax.set_xlabel("Lap"); ax.set_ylabel("Predicted cliff probability"); ax.set_ylim(0,1); ax.legend(); clean(ax)
    banner(fig,f"Case Study — {CASE_DRIVER} {CASE_YEAR} Round {rd}, {CASE_COMPOUND} stint",f"Laps {int(lap0)}–{int(lap1)}; probabilities only where a full 40-lap window exists")
    fig.savefig(f"{OUT}/Figure6_CaseStudy.png",dpi=300,bbox_inches="tight"); plt.close(fig)
except Exception as e:
    import traceback; traceback.print_exc(); print("Fig6 skipped:",e)
print("saved to",OUT,os.listdir(OUT))
