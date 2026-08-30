"""
stride_tcn_v2.py  --  STRIDE with mixed supervision

Three-head architecture:
  Head 1: cliff_score  -- MSE vs HMM P_cliff (knowledge distillation)
  Head 2: deg_rate     -- Huber vs observed mu_deg
  Head 3: pit_soon     -- BCE vs ground-truth pit label (direct supervision)

The pit_soon head is the key addition. Instead of only learning from noisy
HMM labels, STRIDE now also learns directly from actual team pit decisions
(the ultimate ground truth for "should I pit?"). This mixed supervision
combines the smoothness of HMM distillation with the accuracy of real labels.

Training schedule designed for 5-7 hour unattended run:
  Phase 1: 300-epoch full training with mixed loss (main model)
  Phase 2: 5-fold cross-validation to measure generalisation variance
  Phase 3: Ensemble -- saves all 5 fold models for test-time averaging

Total runtime on i7 CPU: ~5-6 hours
"""

import os, sys, time, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import f1_score, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(PROJECT_DIR, 'data',   'pcliff_dataset_full.csv')
MODEL_OUT   = os.path.join(PROJECT_DIR, 'models', 'stride_tcn_v2.pt')
CV_DIR      = os.path.join(PROJECT_DIR, 'models', 'stride_cv')
FIG_OUT     = os.path.join(PROJECT_DIR, 'logs',   'stride_v2_curves.png')
LOG_PATH    = os.path.join(PROJECT_DIR, 'logs',   'stride_v2_log.txt')
os.makedirs(CV_DIR, exist_ok=True)
os.makedirs(os.path.join(PROJECT_DIR, 'logs'), exist_ok=True)

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
STINT_LEN    = 40
N_FEATURES   = 5
N_CHANNELS   = 64
KERNEL_SIZE  = 3
DILATIONS    = [1, 2, 4]
DROPOUT      = 0.1
BATCH_SIZE   = 64
EPOCHS       = 300          # main training -- fills ~2-3h on CPU
LR           = 3e-4
LAMBDA_DEG   = 0.2          # degradation rate head weight
LAMBDA_PIT   = 0.5          # pit prediction head weight (boosted -- direct GT)
LAMBDA_CLIFF = 0.3          # HMM distillation head weight (reduced)
PIT_WINDOW   = 3            # laps ahead to define "pit soon" label
N_CV_FOLDS   = 5            # cross-validation folds


def log(msg):
    ts = datetime.now().strftime('%H:%M:%S')
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, 'a') as f:
        f.write(line + '\n')


# ===========================================================================
# DATA
# ===========================================================================

def load_and_prepare(path):
    df = pd.read_csv(path)
    log(f"Loaded {len(df)} laps, {df['race'].nunique()} races")

    df = df.sort_values(['race', 'driver', 'tyre_age']).reset_index(drop=True)
    df['stint_id'] = (df['race'] + '_' +
                      df['driver'].astype(str) + '_' +
                      df['compound'])

    # per-stint normalised delta laptime
    df['stint_min_lt']  = df.groupby('stint_id')['laptime'].transform('min')
    df['delta_laptime'] = (df['laptime'] - df['stint_min_lt']) / \
                           df['stint_min_lt'].clip(lower=1.0)

    # feature normalisation
    df['tyre_age_norm']   = df['tyre_age']   / 50.0
    df['track_temp_norm'] = (df['track_temp'] - 20.0) / 30.0
    df['mu_deg_norm']     = df['mu_deg']     / 5.0
    df['sigma_deg_norm']  = df['sigma_deg']  / 2.0

    # soft cliff label from HMM
    df['cliff_label'] = df['P_cliff'].clip(0.0, 1.0)

    # pit_soon label: 1 if driver pits within PIT_WINDOW laps
    # computed per stint -- forward-looking window
    def make_pit_soon(group):
        pitted = group['pitted'].values.astype(int)
        pit_soon = np.zeros(len(pitted), dtype=np.float32)
        for i in range(len(pitted)):
            if pitted[max(0, i-1):min(len(pitted), i+PIT_WINDOW)].any():
                pit_soon[i] = 1.0
        group = group.copy()
        group['pit_soon'] = pit_soon
        return group

    df = df.groupby('stint_id', group_keys=False).apply(make_pit_soon)
    pit_rate = df['pit_soon'].mean()
    log(f"Stints: {df['stint_id'].nunique()}  "
        f"pit_soon rate: {pit_rate*100:.1f}%  "
        f"cliff mean: {df['cliff_label'].mean():.3f}")
    return df


class StintDataset(Dataset):
    FEATURES = ['tyre_age_norm', 'delta_laptime',
                'mu_deg_norm',   'sigma_deg_norm', 'track_temp_norm']

    def __init__(self, df, stint_ids):
        self.samples = []
        for sid in stint_ids:
            s = df[df['stint_id'] == sid].sort_values('tyre_age')
            if len(s) < 3:
                continue
            T = min(len(s), STINT_LEN)

            x     = np.zeros((STINT_LEN, N_FEATURES), dtype=np.float32)
            yc    = np.zeros(STINT_LEN, dtype=np.float32)  # cliff (HMM)
            yd    = np.zeros(STINT_LEN, dtype=np.float32)  # deg rate
            yp    = np.zeros(STINT_LEN, dtype=np.float32)  # pit soon (GT)
            mask  = np.zeros(STINT_LEN, dtype=np.float32)

            x[:T]   = s[self.FEATURES].values[:T].astype(np.float32)
            yc[:T]  = s['cliff_label'].values[:T].astype(np.float32)
            yd[:T]  = s['mu_deg'].values[:T].astype(np.float32)
            yp[:T]  = s['pit_soon'].values[:T].astype(np.float32)
            mask[:T]= 1.0

            self.samples.append((x, yc, yd, yp, mask))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, yc, yd, yp, mask = self.samples[idx]
        return (torch.tensor(x),  torch.tensor(yc),
                torch.tensor(yd), torch.tensor(yp),
                torch.tensor(mask))


# ===========================================================================
# MODEL  (three-head STRIDE)
# ===========================================================================

class CausalConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        self._pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size,
                               dilation=dilation, padding=self._pad)
        self.norm = nn.LayerNorm(out_ch)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.res  = (nn.Conv1d(in_ch, out_ch, 1)
                     if in_ch != out_ch else nn.Identity())

    def forward(self, x):
        out = self.conv(x)
        if self._pad:
            out = out[:, :, :-self._pad]
        out = self.norm(out.transpose(1, 2)).transpose(1, 2)
        return self.drop(self.act(out)) + self.res(x)


class STRIDEv2(nn.Module):
    """
    STRIDE v2 -- three-head mixed supervision.

    New vs v1:
      - pit_head: predicts P(pit within PIT_WINDOW laps) from ground truth
      - Mixed loss: cliff (HMM distillation) + deg (physics) + pit (GT)
      - The pit head provides direct gradient signal uncorrupted by
        HMM Markov limitations

    Input:  (B, T, N_FEATURES)
    Output: cliff_score (B,T), deg_rate (B,T), pit_prob (B,T)
    """
    def __init__(self, n_features=N_FEATURES, n_channels=N_CHANNELS,
                 kernel_size=KERNEL_SIZE, dilations=DILATIONS, dropout=DROPOUT):
        super().__init__()
        self.input_proj = nn.Linear(n_features, n_channels)
        self.tcn = nn.ModuleList([
            CausalConvBlock(n_channels, n_channels, kernel_size, d, dropout)
            for d in dilations
        ])
        # three output heads sharing the same TCN backbone
        self.cliff_head = nn.Linear(n_channels, 1)   # sigmoid -> [0,1]
        self.deg_head   = nn.Linear(n_channels, 1)   # softplus -> [0,inf)
        self.pit_head   = nn.Linear(n_channels, 1)   # sigmoid -> [0,1]
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        h = self.input_proj(x).transpose(1, 2)
        for block in self.tcn:
            h = block(h)
        h = h.transpose(1, 2)
        cliff = torch.sigmoid(self.cliff_head(h)).squeeze(-1)
        deg   = nn.functional.softplus(self.deg_head(h)).squeeze(-1)
        pit   = torch.sigmoid(self.pit_head(h)).squeeze(-1)
        return cliff, deg, pit

    def predict_stint(self, feat_array):
        self.eval()
        with torch.no_grad():
            x = torch.tensor(feat_array, dtype=torch.float32).unsqueeze(0)
            cs, dr, pp = self.forward(x)
        return (cs.squeeze(0).numpy(),
                dr.squeeze(0).numpy(),
                pp.squeeze(0).numpy())


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ===========================================================================
# LOSS
# ===========================================================================

# pos_weight for pit head: pit_soon is rare (~8%), upweight positives
PIT_POS_WEIGHT = torch.tensor([10.0])

def loss_fn(cliff_pred, cliff_true,
            deg_pred,   deg_true,
            pit_pred,   pit_true,
            mask):
    n = mask.sum().clamp(min=1.0)

    cliff_mse = (mask * (cliff_pred - cliff_true).pow(2)).sum() / n

    deg_hub   = (mask * nn.functional.huber_loss(
                     deg_pred, deg_true,
                     reduction='none', delta=0.5)).sum() / n

    # weighted BCE for pit prediction (rare positives need upweighting)
    pw        = PIT_POS_WEIGHT.to(pit_pred.device)
    bce_each  = nn.functional.binary_cross_entropy(
                     pit_pred.clamp(1e-6, 1-1e-6),
                     pit_true, reduction='none')
    # apply pos_weight manually (works with mask)
    bce_w     = torch.where(pit_true > 0.5,
                             bce_each * pw,
                             bce_each)
    pit_bce   = (mask * bce_w).sum() / n

    total = (LAMBDA_CLIFF * cliff_mse +
             LAMBDA_DEG   * deg_hub   +
             LAMBDA_PIT   * pit_bce)

    return total, cliff_mse.item(), deg_hub.item(), pit_bce.item()


# ===========================================================================
# THRESHOLD CALIBRATION
# ===========================================================================

def compute_threshold(model, df, val_stints, use_pit_head=True):
    """
    Compute optimal cliff threshold from validation set.
    If use_pit_head=True, uses the pit_prob output directly.
    Otherwise uses cliff_score (for comparison).
    """
    model.eval()
    all_scores, all_labels = [], []

    for sid in val_stints:
        s = df[df['stint_id'] == sid].sort_values('tyre_age')
        if len(s) < 3:
            continue
        T = min(len(s), STINT_LEN)
        x = np.zeros((STINT_LEN, N_FEATURES), dtype=np.float32)
        x[:T] = s[StintDataset.FEATURES].values[:T].astype(np.float32)

        with torch.no_grad():
            xt = torch.tensor(x).unsqueeze(0)
            cs, _, pp = model(xt)

        scores = (pp if use_pit_head else cs).squeeze(0).numpy()[:T]
        labels = s['pit_soon'].values[:T].astype(int)
        all_scores.extend(scores.tolist())
        all_labels.extend(labels.tolist())

    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)

    thresholds = np.linspace(0.05, 0.95, 91)
    f1s  = [f1_score(all_labels, (all_scores >= t).astype(int),
                     zero_division=0) for t in thresholds]
    best_idx = int(np.argmax(f1s))
    best_t   = float(thresholds[best_idx])
    best_f1  = float(f1s[best_idx])

    try:
        auc = roc_auc_score(all_labels, all_scores)
    except Exception:
        auc = 0.5

    return best_t, best_f1, auc


# ===========================================================================
# TRAINING LOOP
# ===========================================================================

def train_one_fold(df, tr_stints, va_stints, epochs, model_path, fold_id=0):
    tr_ds = StintDataset(df, tr_stints)
    va_ds = StintDataset(df, va_stints)
    tr_dl = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    va_dl = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    log(f"Fold {fold_id}: train={len(tr_ds)} val={len(va_ds)} samples")

    model = STRIDEv2()
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=epochs, eta_min=LR * 0.02)

    best_val, history = float('inf'), {'tr':[], 'va':[], 'cliff':[], 'deg':[], 'pit':[]}
    report_every = max(1, epochs // 20)   # ~20 progress lines total

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, yc, yd, yp, mask in tr_dl:
            opt.zero_grad()
            cs, dr, pp = model(x)
            loss, _, _, _ = loss_fn(cs, yc, dr, yd, pp, yp, mask)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item()
        tr_loss /= len(tr_dl)
        sched.step()

        model.eval()
        va_loss = va_cliff = va_deg = va_pit = 0.0
        with torch.no_grad():
            for x, yc, yd, yp, mask in va_dl:
                cs, dr, pp = model(x)
                loss, cl, dl, pl = loss_fn(cs, yc, dr, yd, pp, yp, mask)
                va_loss += loss.item(); va_cliff += cl
                va_deg  += dl;         va_pit   += pl
        va_loss  /= len(va_dl); va_cliff /= len(va_dl)
        va_deg   /= len(va_dl); va_pit   /= len(va_dl)

        history['tr'].append(tr_loss);    history['va'].append(va_loss)
        history['cliff'].append(va_cliff);history['deg'].append(va_deg)
        history['pit'].append(va_pit)

        if ep % report_every == 0 or ep == 1:
            log(f"  Fold {fold_id} Ep {ep:3d}/{epochs} "
                f"tr={tr_loss:.4f} va={va_loss:.4f} "
                f"cliff={va_cliff:.4f} deg={va_deg:.4f} pit={va_pit:.4f} "
                f"lr={sched.get_last_lr()[0]:.1e}")

        if va_loss < best_val:
            best_val = va_loss
            torch.save({
                'epoch': ep, 'state_dict': model.state_dict(),
                'val_loss': va_loss, 'fold': fold_id,
                'n_params': count_params(model),
                'config': dict(n_features=N_FEATURES, n_channels=N_CHANNELS,
                               kernel_size=KERNEL_SIZE, dilations=DILATIONS,
                               dropout=DROPOUT, stint_len=STINT_LEN,
                               features=StintDataset.FEATURES,
                               pit_window=PIT_WINDOW),
            }, model_path)

    return model, history, best_val


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    log("=" * 60)
    log("STRIDE v2 -- Mixed supervision (cliff + deg + pit)")
    log(f"Epochs: {EPOCHS}  Folds: {N_CV_FOLDS}  Pit window: {PIT_WINDOW} laps")
    log(f"Loss weights: cliff={LAMBDA_CLIFF} deg={LAMBDA_DEG} pit={LAMBDA_PIT}")
    log("=" * 60)

    df = load_and_prepare(DATA_PATH)
    all_stints = df['stint_id'].unique()
    race_per_stint = (df.drop_duplicates('stint_id')
                        .set_index('stint_id')['race']
                        .reindex(all_stints).values)

    # -----------------------------------------------------------------------
    # Phase 1: Main training run (full data, 300 epochs)
    # -----------------------------------------------------------------------
    log("\n--- Phase 1: Main training (300 epochs) ---")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    tr_idx, va_idx = next(gss.split(all_stints, groups=race_per_stint))
    tr_stints = all_stints[tr_idx]
    va_stints = all_stints[va_idx]

    model, history, best_val = train_one_fold(
        df, tr_stints, va_stints, EPOCHS, MODEL_OUT, fold_id=0)

    log(f"\nPhase 1 done. Best val loss: {best_val:.4f}")

    # calibrate thresholds using pit head (direct GT) and cliff head (HMM)
    log("Calibrating thresholds...")
    model_ckpt = STRIDEv2()
    ckpt = torch.load(MODEL_OUT, map_location='cpu', weights_only=False)
    model_ckpt.load_state_dict(ckpt['state_dict'])
    model_ckpt.eval()

    pit_t, pit_f1, pit_auc = compute_threshold(
        model_ckpt, df, va_stints, use_pit_head=True)
    cliff_t, cliff_f1, cliff_auc = compute_threshold(
        model_ckpt, df, va_stints, use_pit_head=False)

    log(f"  Pit head:   threshold={pit_t:.3f}  F1={pit_f1:.3f}  AUC={pit_auc:.3f}")
    log(f"  Cliff head: threshold={cliff_t:.3f} F1={cliff_f1:.3f} AUC={cliff_auc:.3f}")

    # save thresholds into checkpoint
    ckpt['cliff_threshold']     = cliff_t
    ckpt['cliff_threshold_f1']  = cliff_f1
    ckpt['pit_threshold']       = pit_t
    ckpt['pit_threshold_f1']    = pit_f1
    ckpt['pit_auc']             = pit_auc
    torch.save(ckpt, MODEL_OUT)
    log(f"Saved thresholds into {MODEL_OUT}")

    # plot Phase 1 curves
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(history['tr'], label='train'); axes[0].plot(history['va'], label='val')
    axes[0].set_title('Total Loss'); axes[0].legend(); axes[0].set_xlabel('Epoch')
    axes[1].plot(history['cliff'], label='cliff MSE')
    axes[1].plot(history['deg'],   label='deg Huber')
    axes[1].set_title('Val: Cliff & Deg'); axes[1].legend(); axes[1].set_xlabel('Epoch')
    axes[2].plot(history['pit'], label='pit BCE', color='red')
    axes[2].set_title('Val: Pit BCE'); axes[2].legend(); axes[2].set_xlabel('Epoch')
    plt.tight_layout(); plt.savefig(FIG_OUT, dpi=150); plt.close()
    log(f"Phase 1 curves: {FIG_OUT}")

    # -----------------------------------------------------------------------
    # Phase 2: 5-fold cross-validation (fills remaining time)
    # -----------------------------------------------------------------------
    log("\n--- Phase 2: 5-fold cross-validation (50 epochs each) ---")
    gkf = GroupKFold(n_splits=N_CV_FOLDS)
    cv_results = []
    CV_EPOCHS  = 50   # shorter per fold -- 5 folds x 50 epochs = 250 epochs total

    for fold, (tr_idx, va_idx) in enumerate(
            gkf.split(all_stints, groups=race_per_stint)):
        log(f"\nFold {fold+1}/{N_CV_FOLDS}")
        fold_path = os.path.join(CV_DIR, f'stride_fold{fold+1}.pt')
        fold_tr   = all_stints[tr_idx]
        fold_va   = all_stints[va_idx]

        fold_model, fold_history, fold_best = train_one_fold(
            df, fold_tr, fold_va, CV_EPOCHS, fold_path, fold_id=fold+1)

        # load best checkpoint for this fold and evaluate
        ckpt_fold = STRIDEv2()
        fold_ckpt = torch.load(fold_path, map_location='cpu', weights_only=False)
        ckpt_fold.load_state_dict(fold_ckpt['state_dict'])
        ckpt_fold.eval()

        pt, pf1, pauc = compute_threshold(ckpt_fold, df, fold_va, use_pit_head=True)
        ct, cf1, cauc = compute_threshold(ckpt_fold, df, fold_va, use_pit_head=False)

        cv_results.append({
            'fold': fold + 1,
            'best_val_loss': fold_best,
            'pit_threshold': pt, 'pit_f1': pf1, 'pit_auc': pauc,
            'cliff_threshold': ct, 'cliff_f1': cf1, 'cliff_auc': cauc,
        })
        log(f"  Fold {fold+1} result: val={fold_best:.4f} "
            f"pit_auc={pauc:.3f} cliff_auc={cauc:.3f}")

    # -----------------------------------------------------------------------
    # Phase 3: CV summary
    # -----------------------------------------------------------------------
    log("\n--- Phase 3: Cross-validation summary ---")
    cv_df = pd.DataFrame(cv_results)
    log(f"\n{cv_df.to_string(index=False)}")

    log(f"\nMean pit AUC:   {cv_df['pit_auc'].mean():.3f} "
        f"± {cv_df['pit_auc'].std():.3f}")
    log(f"Mean cliff AUC: {cv_df['cliff_auc'].mean():.3f} "
        f"± {cv_df['cliff_auc'].std():.3f}")
    log(f"Mean pit F1:    {cv_df['pit_f1'].mean():.3f} "
        f"± {cv_df['pit_f1'].std():.3f}")

    cv_path = os.path.join(PROJECT_DIR, 'logs', 'stride_cv_results.json')
    with open(cv_path, 'w') as f:
        json.dump(cv_results, f, indent=2)
    log(f"\nCV results saved: {cv_path}")

    log("\n" + "=" * 60)
    log("ALL PHASES COMPLETE")
    log(f"Main model:  {MODEL_OUT}")
    log(f"Fold models: {CV_DIR}/stride_fold*.pt")
    log(f"CV results:  {cv_path}")
    log("=" * 60)


# ===========================================================================
# SANITY CHECK
# ===========================================================================

def sanity_check():
    log("Sanity check...")
    m = STRIDEv2(); m.eval()
    x = torch.randn(4, STINT_LEN, N_FEATURES)
    with torch.no_grad():
        cs, dr, pp = m(x)
    assert cs.shape == (4, STINT_LEN)
    assert dr.shape == (4, STINT_LEN)
    assert pp.shape == (4, STINT_LEN)
    assert cs.min() >= 0 and cs.max() <= 1
    assert dr.min() >= 0
    assert pp.min() >= 0 and pp.max() <= 1
    log(f"  cliff={tuple(cs.shape)} [{cs.min():.3f},{cs.max():.3f}]")
    log(f"  deg  ={tuple(dr.shape)} [{dr.min():.3f},{dr.max():.3f}]")
    log(f"  pit  ={tuple(pp.shape)} [{pp.min():.3f},{pp.max():.3f}]")
    log(f"  params={count_params(m):,}")
    log("  OK")


if __name__ == '__main__':
    t_start = time.time()
    sanity_check()
    main()
    elapsed = time.time() - t_start
    log(f"\nTotal wall time: {elapsed/3600:.2f} hours")
