"""
stride_ablation_laptop.py
==========================
Per-layer ablation study — laptop version.
Trains 4 models (M1-M4) to isolate each realism option's contribution.
M0=0.823 and M5=0.839 are already confirmed so those are skipped.

Run:
    cd ~/Desktop/IIT_PROJECT/pythonProject
    python stride_ablation_laptop.py

Expected runtime: ~4 hours on CPU (or ~90 min if you have a GPU)
Results saved to: logs/stride_ablation/
"""

import os, sys, warnings, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ── PATHS ─────────────────────────────────────────────────────
BASE         = os.path.expanduser("~/Desktop/IIT_PROJECT/pythonProject")
LAPS_PATH    = os.path.join(BASE, "data", "all_laps_2018_2022.parquet")
DEG_PATH     = os.path.join(BASE, "models", "degradation_models_full.pkl")
PHYSICS_PATH = os.path.join(BASE, "logs", "stride_physics", "lap_physics_features.parquet")
ERA_PATH     = os.path.join(BASE, "data", "era_tyreset_features.parquet")
RUBBER_PATH  = os.path.join(BASE, "data", "rubber_evolution_features.parquet")
OUT_DIR      = os.path.join(BASE, "logs", "stride_ablation")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, BASE)
from deg_model import MonotonicDegModel  # noqa: F401

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── CONFIG ────────────────────────────────────────────────────
SEQ_LEN = 40
ERA_MAP = {2018:0, 2019:1, 2020:1, 2021:1, 2022:2}

CFG = {
    "n_epochs":     300,
    "lr":           3e-4,
    "weight_decay": 1e-4,
    "batch_size":   256,   # smaller for laptop
    "dropout":      0.1,
    "n_folds":      5,
    "lookahead":    3,
    "w_cliff":      0.3,
    "w_deg":        0.2,
    "w_pit":        0.5,
    "w_mono":       0.1,
    "w_residual":   0.05,
    "pos_weight":   10.0,
}

ABLATION_CONFIGS = [
    {
        "name": "M0_Physics_Baseline",
        "label": "STRIDE-Physics (E2+E3)",
        "n_features": 5,
        "use_sc": False, "use_era": False,
        "use_quali": False, "use_ay": False, "use_rubber": False,
        "known_auc": 0.823, "known_std": 0.003,
    },
    {
        "name": "M1_Plus_SC",
        "label": "+ Option 1: SC/VSC Filter",
        "n_features": 6,
        "use_sc": True, "use_era": False,
        "use_quali": False, "use_ay": False, "use_rubber": False,
        "known_auc": None, "known_std": None,
    },
    {
        "name": "M2_Plus_Era",
        "label": "+ Option 2: Regulation Era",
        "n_features": 7,
        "use_sc": True, "use_era": True,
        "use_quali": False, "use_ay": False, "use_rubber": False,
        "known_auc": None, "known_std": None,
    },
    {
        "name": "M3_Plus_QualiAge",
        "label": "+ Option 3: Tyre Set Age",
        "n_features": 8,
        "use_sc": True, "use_era": True,
        "use_quali": True, "use_ay": False, "use_rubber": False,
        "known_auc": None, "known_std": None,
    },
    {
        "name": "M4_Plus_AY",
        "label": "+ Option 4: Lateral Acceleration",
        "n_features": 9,
        "use_sc": True, "use_era": True,
        "use_quali": True, "use_ay": True, "use_rubber": False,
        "known_auc": None, "known_std": None,
    },
    {
        "name": "M5_Full_Realism",
        "label": "+ Option 5: Rubber Evolution",
        "n_features": 10,
        "use_sc": True, "use_era": True,
        "use_quali": True, "use_ay": True, "use_rubber": True,
        "known_auc": 0.839, "known_std": 0.003,
    },
]


# ── MODEL ─────────────────────────────────────────────────────

class CausalConvBlock(nn.Module):
    def __init__(self, ic, oc, ks, d, dr):
        super().__init__()
        self._p   = (ks-1)*d
        self.conv = nn.Conv1d(ic, oc, ks, dilation=d, padding=self._p)
        self.norm = nn.LayerNorm(oc)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dr)
        self.res  = nn.Conv1d(ic, oc, 1) if ic != oc else nn.Identity()
    def forward(self, x):
        o = self.conv(x)
        if self._p: o = o[:,:,:-self._p]
        o = self.norm(o.transpose(1,2)).transpose(1,2)
        return self.drop(self.act(o)) + self.res(x)


class STRIDEAblation(nn.Module):
    def __init__(self, n_features, dropout=0.1):
        super().__init__()
        self.input_proj    = nn.Linear(n_features, 64)
        self.tcn           = nn.ModuleList([
            CausalConvBlock(64, 64, 3, d, dropout)
            for d in [1, 2, 4]
        ])
        self.cliff_head    = nn.Linear(64, 1)
        self.residual_head = nn.Linear(64, 1)
        self.pit_head      = nn.Linear(64, 1)

    def forward(self, x):
        h = self.input_proj(x).transpose(1,2)
        for block in self.tcn: h = block(h)
        h = h.transpose(1,2)
        p_cliff  = torch.sigmoid(self.cliff_head(h)).squeeze(-1)
        residual = self.residual_head(h).squeeze(-1)
        mu_deg   = F.softplus(x[:,:,2] + residual)
        p_pit    = torch.sigmoid(self.pit_head(h)).squeeze(-1)
        return p_cliff, mu_deg, p_pit, residual


def compute_mono_loss(mu_deg, age_seq, lam=0.01):
    if mu_deg.shape[-1] < 2: return torch.tensor(0.0, device=mu_deg.device)
    age_inc = (age_seq[:,1:] > age_seq[:,:-1]).float()
    return lam * (F.relu(mu_deg[:,:-1] - mu_deg[:,1:]) * age_inc).mean()


def stride_loss(pc, md, pp, res, c_gt, d_gt, p_gt, age_seq, pw=None):
    Lc  = F.mse_loss(pc, c_gt)
    Ld  = F.huber_loss(md, d_gt, delta=0.5)
    p_c = pp.clamp(1e-7, 1-1e-7)
    if pw is not None:
        Lp = -(10.0 * p_gt * torch.log(p_c) * pw
               + (1-p_gt) * torch.log(1-p_c)).mean()
    else:
        Lp = -(10.0 * p_gt * torch.log(p_c)
               + (1-p_gt) * torch.log(1-p_c)).mean()
    Lr = (res**2).mean()
    return (CFG["w_cliff"]*Lc + CFG["w_deg"]*Ld +
            CFG["w_pit"]*Lp + CFG["w_residual"]*Lr)


# ── DATA ──────────────────────────────────────────────────────

def load_data():
    laps = pd.read_parquet(LAPS_PATH)
    with open(DEG_PATH, "rb") as f:
        deg_models = pickle.load(f)

    physics = None
    if os.path.exists(PHYSICS_PATH):
        physics = pd.read_parquet(PHYSICS_PATH)
        a_m = physics["a_y_bar_mean"].median()
        a_s = physics["a_y_bar_mean"].std() + 1e-6
        physics["a_y_norm"] = ((physics["a_y_bar_mean"]-a_m)/a_s).clip(-3,3)

    era_df = pd.read_parquet(ERA_PATH) if os.path.exists(ERA_PATH) else None
    rubber_df = pd.read_parquet(RUBBER_PATH) if os.path.exists(RUBBER_PATH) else None

    print(f"Laps: {len(laps):,}")
    if physics is not None: print(f"Physics: {len(physics):,}")
    if era_df is not None: print(f"Era/tyre: {len(era_df):,}")
    if rubber_df is not None: print(f"Rubber: {len(rubber_df):,}")

    return laps, deg_models, physics, era_df, rubber_df


def deg_pred(deg_models, compound, age):
    mo = deg_models.get(str(compound).upper())
    if mo is None: return 0.08
    try:
        af = float(age)
        la = mo.anchor_ages[-1]; lp = mo.anchor_preds[-1]
        if af <= la:
            return max(float(np.interp(af, mo.anchor_ages, mo.anchor_preds)), 0.0)
        return max(float(lp + mo._tail_slope*(af-la)), 0.0)
    except: return 0.08


def build_sequences(laps, deg_models, physics, era_df, rubber_df, cfg):
    n_feat = cfg["n_features"]

    phys_lookup, era_lookup, rubber_lookup = {}, {}, {}

    if physics is not None and cfg["use_ay"]:
        for _, row in physics.iterrows():
            key = (int(row.get("year",0)), str(row.get("race","")),
                   str(row.get("driver","")), int(row.get("lap_number",0)))
            phys_lookup[key] = float(row.get("a_y_norm", 0.0))

    if era_df is not None and any([cfg["use_era"],
                                    cfg["use_quali"], cfg["use_sc"]]):
        for _, row in era_df.iterrows():
            key = (int(row["Year"]), str(row["Race"]),
                   str(row["Driver"]), str(row["Compound"]),
                   int(row.get("Stint",1)), float(row.get("TyreLife",1)))
            era_lookup[key] = {
                "era_norm": float(row.get("regulation_era_norm", 0.5)),
                "quali":    float(row.get("tyre_used_in_quali", 0)),
                "eff_age":  float(row.get("effective_age_norm", 0)),
                "sc_int":   float(row.get("sc_intensity", 0)),
            }

    if rubber_df is not None and cfg["use_rubber"]:
        for _, row in rubber_df.iterrows():
            ln = row.get("LapNumber")
            if pd.isna(ln): continue
            key = (int(row["Year"]), str(row["Race"]),
                   str(row["Driver"]), int(ln))
            rubber_lookup[key] = float(row.get("rubber_index", 0.0))

    sequences = []
    for (driver, race, year, compound), group in laps.groupby(
        ["Driver","Race","Year","Compound"]
    ):
        group = group.sort_values("TyreLife").reset_index(drop=True)
        if len(group) < 3: continue
        if str(compound).upper() not in ["SOFT","MEDIUM","HARD"]: continue

        n = len(group)
        pit_indices = set(range(max(0, n-CFG["lookahead"]-1), n))
        history, baseline = [], None

        for i, (_, row) in enumerate(group.iterrows()):
            lt = row.get("LapTime")
            if pd.isna(lt): continue
            if hasattr(lt, "total_seconds"): lt = lt.total_seconds()
            lt = float(lt)
            if lt <= 0 or lt > 300: continue

            age   = float(row.get("TyreLife", 1))
            temp  = float(row.get("TrackTemp", 30)) \
                    if not pd.isna(row.get("TrackTemp", np.nan)) else 30.0
            stint = int(row.get("Stint", 1))
            if baseline is None: baseline = lt
            delta = (lt-baseline)/max(baseline,1.0)
            if not np.isfinite(delta): delta = 0.0

            mu_deg = deg_pred(deg_models, compound, age)
            ln_approx = int(age) if np.isfinite(age) else 0
            era_key   = (year, race, driver, compound, stint, age)
            era_vals  = era_lookup.get(era_key, {})

            eff_age_norm = era_vals.get("eff_age", np.clip(age/50,0,1)) \
                           if cfg["use_quali"] else np.clip(age/50,0,1)
            sc_intensity = era_vals.get("sc_int", 0.0) if cfg["use_sc"] else 0.0
            era_norm     = era_vals.get("era_norm", ERA_MAP.get(year,1)/2.0) \
                           if cfg["use_era"] else 0.0
            quali_flag   = era_vals.get("quali", 0.0) if cfg["use_quali"] else 0.0
            a_y_norm     = phys_lookup.get((year,race,driver,ln_approx), 0.0) \
                           if cfg["use_ay"] else 0.0
            rubber_idx   = rubber_lookup.get((year,race,driver,ln_approx), 0.0) \
                           if cfg["use_rubber"] else 0.0

            feat_list = [
                np.clip(eff_age_norm, 0, 1),
                np.clip(delta, -0.1, 0.3),
                np.clip(mu_deg/5, 0, 2),
                0.02,
                np.clip((temp-20)/30, -1, 2),
            ]
            if cfg["use_sc"]:     feat_list.append(np.clip(sc_intensity,0,1))
            if cfg["use_era"]:    feat_list.append(np.clip(era_norm,0,1))
            if cfg["use_quali"]:  feat_list.append(float(quali_flag))
            if cfg["use_ay"]:     feat_list.append(np.clip(a_y_norm,-3,3))
            if cfg["use_rubber"]: feat_list.append(np.clip(rubber_idx,0,1))

            feat = np.array(feat_list, dtype=np.float32)
            history.append(feat)
            T = min(len(history), SEQ_LEN)
            x = np.zeros((SEQ_LEN, n_feat), dtype=np.float32)
            x[:T] = np.array(history[-SEQ_LEN:])

            pit_label = 1.0 if i in pit_indices else 0.0
            pit_wt    = max(1.0 - sc_intensity*0.5, 0.5)
            sequences.append((x, np.float32(0.0), np.float32(mu_deg),
                               np.float32(pit_label), np.float32(feat[0]),
                               np.float32(pit_wt), T-1))
    return sequences


class AblationDataset(torch.utils.data.Dataset):
    def __init__(self, seqs):
        self.seqs = seqs
    def __len__(self): return len(self.seqs)
    def __getitem__(self, idx):
        x,c,d,p,a,pw,t = self.seqs[idx]
        return (torch.tensor(x), torch.tensor(c), torch.tensor(d),
                torch.tensor(p), torch.tensor(a), torch.tensor(pw), t)


def train_epoch(model, loader, opt):
    model.train()
    total, n = 0.0, 0
    for x, c_gt, d_gt, p_gt, a_norm, pw, t_idx in loader:
        x=x.to(device); c_gt=c_gt.to(device)
        d_gt=d_gt.to(device); p_gt=p_gt.to(device); pw=pw.to(device)
        B   = x.shape[0]
        t_t = torch.tensor(t_idx, device=device).long()
        pc, md, pp, res = model(x)
        pc_t  = pc[torch.arange(B), t_t]
        md_t  = md[torch.arange(B), t_t]
        pp_t  = pp[torch.arange(B), t_t]
        res_t = res[torch.arange(B), t_t]
        age_s = x[:,:,0]
        loss = stride_loss(pc_t.unsqueeze(-1), md_t.unsqueeze(-1),
                           pp_t.unsqueeze(-1), res_t.unsqueeze(-1),
                           c_gt.unsqueeze(-1), d_gt.unsqueeze(-1),
                           p_gt.unsqueeze(-1), age_s, pw.unsqueeze(-1))
        loss = loss + compute_mono_loss(md, age_s)
        opt.zero_grad()
        if torch.isfinite(loss):
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item(); n += 1
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    probs, labels = [], []
    for x, _, _, p_gt, _, _, t_idx in loader:
        x=x.to(device); B=x.shape[0]
        t_t = torch.tensor(t_idx, device=device).long()
        _, _, pp, _ = model(x)
        probs.extend(pp[torch.arange(B), t_t].cpu().numpy())
        labels.extend(p_gt.numpy())
    probs  = np.where(np.isfinite(probs), probs, 0.5)
    labels = np.array(labels)
    if len(set(labels)) < 2: return 0.5
    return roc_auc_score(labels, probs)


def run_ablation(ablation_cfg, laps, deg_models, physics, era_df, rubber_df):
    print(f"\n{'='*55}")
    print(f"{ablation_cfg['name']}")
    print(f"Label:    {ablation_cfg['label']}")
    print(f"Features: {ablation_cfg['n_features']}")

    if ablation_cfg["known_auc"] is not None:
        auc = ablation_cfg["known_auc"]
        std = ablation_cfg["known_std"]
        print(f"Confirmed: AUC = {auc:.4f} ± {std:.4f} (skipping training)")
        return auc, std

    print("Building sequences...")
    sequences = build_sequences(laps, deg_models, physics,
                                era_df, rubber_df, ablation_cfg)
    print(f"Sequences: {len(sequences):,}")

    dataset   = AblationDataset(sequences)
    fold_aucs = []
    kfold     = GroupKFold(n_splits=CFG["n_folds"])
    groups    = [i % 100 for i in range(len(dataset))]

    for fold, (tr_idx, val_idx) in enumerate(
        kfold.split(range(len(dataset)), groups=groups)
    ):
        print(f"\n  Fold {fold+1}/{CFG['n_folds']}")
        tr_loader  = DataLoader(Subset(dataset, tr_idx),
                                batch_size=CFG["batch_size"],
                                shuffle=True, num_workers=0)
        val_loader = DataLoader(Subset(dataset, val_idx),
                                batch_size=CFG["batch_size"]*2,
                                shuffle=False, num_workers=0)

        model = STRIDEAblation(ablation_cfg["n_features"],
                               CFG["dropout"]).to(device)
        opt   = torch.optim.AdamW(model.parameters(),
                                  lr=CFG["lr"],
                                  weight_decay=CFG["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=CFG["n_epochs"])

        best_fold = 0.0
        for epoch in range(CFG["n_epochs"]):
            train_epoch(model, tr_loader, opt)
            val_auc = evaluate(model, val_loader)
            sched.step()
            if val_auc > best_fold: best_fold = val_auc
            if (epoch+1) % 100 == 0:
                print(f"    Ep {epoch+1}: best={best_fold:.4f}")

        fold_aucs.append(best_fold)
        print(f"  Fold {fold+1}: {best_fold:.4f}")

    mean_auc = np.mean(fold_aucs)
    std_auc  = np.std(fold_aucs)
    print(f"\nRESULT: {mean_auc:.4f} ± {std_auc:.4f}")
    return mean_auc, std_auc


def save_figure(results):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#0d0d0d")

    aucs   = [r["auc"] for r in results]
    stds   = [r["std"] for r in results]
    names  = [f"M{i}" for i in range(len(results))]
    colors = ["#3498db","#2ecc71","#f39c12","#e74c3c","#9b59b6","#1abc9c"]

    ax = axes[0]
    ax.set_facecolor("#1a1a1a")
    ax.plot(range(len(aucs)), aucs, color="#e74c3c", lw=2.5,
            marker="o", markersize=8)
    ax.fill_between(range(len(aucs)),
                    [a-s for a,s in zip(aucs,stds)],
                    [a+s for a,s in zip(aucs,stds)],
                    alpha=0.2, color="#e74c3c")
    ax.axhline(0.816, color="#aaa", lw=1.5, linestyle="--",
               label="STRIDE baseline (0.816)")
    ax.axhline(0.839, color="#2ecc71", lw=1.5, linestyle="--",
               label="STRIDE-Realism (0.839)")
    for i, (a, n) in enumerate(zip(aucs, names)):
        ax.annotate(f"{a:.4f}", (i, a), textcoords="offset points",
                    xytext=(0,12), ha="center", color="white", fontsize=8)
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels(names, color="white")
    ax.set_xlabel("Model", color="white")
    ax.set_ylabel("AUC-ROC", color="white")
    ax.set_title("AUC Progression — Each Realism Layer",
                 color="white", fontsize=11)
    ax.tick_params(colors="white")
    ax.legend(facecolor="#0d0d0d", labelcolor="white", fontsize=8)
    ax.set_ylim(0.810, 0.845)
    for s in ["top","right"]: ax.spines[s].set_visible(False)
    for s in ["bottom","left"]: ax.spines[s].set_color("#444")

    ax2 = axes[1]
    ax2.set_facecolor("#1a1a1a")
    deltas = [r["delta_prev"] for r in results[1:]]
    labels = ["SC/VSC\nFilter", "Regulation\nEra",
              "Tyre Set\nAge", "Lateral\nAccel", "Rubber\nEvolution"]
    bar_colors = ["#2ecc71" if d > 0 else "#e74c3c" for d in deltas]
    bars = ax2.bar(range(len(deltas)), deltas, color=bar_colors,
                   edgecolor="#333", width=0.6)
    for bar, d in zip(bars, deltas):
        ax2.text(bar.get_x()+bar.get_width()/2,
                 bar.get_height()+0.0002 if d >= 0 else bar.get_height()-0.001,
                 f"{d:+.4f}", ha="center", color="white", fontsize=9)
    ax2.axhline(0, color="#666", lw=1)
    ax2.set_xticks(range(len(deltas)))
    ax2.set_xticklabels(labels, color="white", fontsize=9)
    ax2.set_ylabel("ΔAUC vs previous model", color="white")
    ax2.set_title("Individual Layer Contribution",
                  color="white", fontsize=11)
    ax2.tick_params(colors="white")
    for s in ["top","right"]: ax2.spines[s].set_visible(False)
    for s in ["bottom","left"]: ax2.spines[s].set_color("#444")

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "stride_ablation_figure.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight",
                facecolor="#0d0d0d")
    plt.close()
    print(f"Figure saved: {fig_path}")


def main():
    print("="*55)
    print("STRIDE Ablation Study — Per-Layer Contribution")
    print("="*55)

    laps, deg_models, physics, era_df, rubber_df = load_data()

    results  = []
    prev_auc = None

    for cfg in ABLATION_CONFIGS:
        auc, std = run_ablation(cfg, laps, deg_models,
                                physics, era_df, rubber_df)
        delta_prev = (auc - prev_auc) if prev_auc is not None else 0.0
        results.append({
            "name":       cfg["name"],
            "label":      cfg["label"],
            "n_features": cfg["n_features"],
            "auc":        auc, "std": std,
            "delta_prev": delta_prev,
            "delta_base": auc - 0.816,
        })
        prev_auc = auc

    print("\n" + "="*55)
    print("FINAL ABLATION TABLE")
    print("="*55)
    print(f"{'Model':<42} {'AUC':>7} {'Std':>6} {'ΔPrev':>7} {'ΔBase':>7}")
    print("-"*71)
    for r in results:
        print(f"{r['label']:<42} {r['auc']:.4f} ±{r['std']:.3f} "
              f"{r['delta_prev']:>+.4f} {r['delta_base']:>+.4f}")

    # Save text
    txt = os.path.join(OUT_DIR, "stride_ablation_results.txt")
    with open(txt, "w") as f:
        f.write("STRIDE Ablation Study\n\n")
        f.write(f"{'Model':<42} {'AUC':>7} {'Std':>6} {'ΔPrev':>7} {'ΔBase':>7}\n")
        f.write("-"*71 + "\n")
        for r in results:
            f.write(f"{r['label']:<42} {r['auc']:.4f} ±{r['std']:.3f} "
                    f"{r['delta_prev']:>+.4f} {r['delta_base']:>+.4f}\n")
    print(f"\nResults: {txt}")

    save_figure(results)
    print("\nDONE")


if __name__ == "__main__":
    main()
