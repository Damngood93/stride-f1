"""
train_agent.py  --  PPO+STRIDE integration
Retrains the PPO agent using STRIDE's pit_prob as an observation feature
instead of the HMM's P_cliff. This closes the loop between STRIDE and the
PPO agent, making them a fully integrated system.

Key change: race_env.py currently gets P_cliff from IMMEstimator.
We replace that with StrideObserver which runs STRIDE in real-time
and feeds pit_prob into the PPO observation vector.

Run:
  python train_agent.py

Expected runtime: ~12 hours (15M steps)
Model saved to: models/ppo_stride_final
"""

import os, sys, pickle
import numpy as np
import torch
import torch.nn as nn

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
STRIDE_PATH = os.path.join(PROJECT_DIR, 'models', 'stride_tcn_v2.pt')
MODEL_OUT   = os.path.join(PROJECT_DIR, 'models', 'ppo_stride_final')
LOG_DIR     = os.path.join(PROJECT_DIR, 'logs')
os.makedirs(MODEL_OUT, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

sys.path.insert(0, PROJECT_DIR)

# ── STRIDE observer (wraps STRIDE for real-time use in race_env.py) ──────────

N_FEATURES=5; N_CHANNELS=64; DILATIONS=[1,2,4]; STINT_LEN=40

class CausalConvBlock(nn.Module):
    def __init__(self,ic,oc,ks,d,dr):
        super().__init__()
        self._p=(ks-1)*d
        self.conv=nn.Conv1d(ic,oc,ks,dilation=d,padding=self._p)
        self.norm=nn.LayerNorm(oc); self.act=nn.GELU(); self.drop=nn.Dropout(dr)
        self.res=nn.Conv1d(ic,oc,1) if ic!=oc else nn.Identity()
    def forward(self,x):
        o=self.conv(x)
        if self._p: o=o[:,:,:-self._p]
        o=self.norm(o.transpose(1,2)).transpose(1,2)
        return self.drop(self.act(o))+self.res(x)

class STRIDEv2(nn.Module):
    def __init__(self):
        super().__init__()
        self.ip=nn.Linear(N_FEATURES,N_CHANNELS)
        self.tcn=nn.ModuleList([CausalConvBlock(N_CHANNELS,N_CHANNELS,3,d,0.1) for d in DILATIONS])
        self.ch=nn.Linear(N_CHANNELS,1); self.dh=nn.Linear(N_CHANNELS,1); self.ph=nn.Linear(N_CHANNELS,1)
    def forward(self,x):
        h=self.ip(x).transpose(1,2)
        for b in self.tcn: h=b(h)
        h=h.transpose(1,2)
        return torch.sigmoid(self.ch(h)).squeeze(-1), \
               nn.functional.softplus(self.dh(h)).squeeze(-1), \
               torch.sigmoid(self.ph(h)).squeeze(-1)


class StrideObserver:
    """
    Drop-in replacement for IMMEstimator in race_env.py.
    Provides the same step() API but uses STRIDE internally.

    Usage in race_env.py -- replace:
        from imm_estimator import IMMEstimator
        self.imm = IMMEstimator(compound, race_id, temp)
        mu, sigma, p_cliff, phase = self.imm.step(...)
    with:
        from ppo_stride_integration import StrideObserver
        self.imm = StrideObserver(compound)
        mu, sigma, p_cliff, phase = self.imm.step(...)

    p_cliff in the return value is now STRIDE's pit_prob [0,1],
    which is directly interpretable as probability of needing to pit
    within the next 3 laps. The PPO observation space is unchanged.
    """

    _model = None   # class-level cache: load once, share across all envs

    @classmethod
    def _get_model(cls):
        if cls._model is None:
            ckpt = torch.load(STRIDE_PATH, map_location='cpu', weights_only=False)
            m = STRIDEv2()
            m.load_state_dict(ckpt['state_dict'])
            m.eval()
            cls._model = m
            print(f"StrideObserver: STRIDE loaded "
                  f"(val_loss={ckpt['val_loss']:.4f})")
        return cls._model

    def __init__(self, compound, race_id=None, track_temp_baseline=35.0):
        self.compound        = compound
        self.track_temp      = track_temp_baseline
        self._history        = []
        self._stint_baseline = None
        self._model          = self._get_model()

        # load deg models for mu_deg feature
        try:
            deg_path = os.path.join(PROJECT_DIR, 'models', 'degradation_models_full.pkl')
            if not os.path.exists(deg_path):
                deg_path = os.path.join(PROJECT_DIR, 'models', 'degradation_models.pkl')
            with open(deg_path, 'rb') as f:
                self._deg = pickle.load(f)
        except Exception:
            self._deg = {}

    def _deg_pred(self, age):
        m = self._deg.get(self.compound)
        if m is None:
            return 0.08
        if hasattr(m, 'predict_single'):
            return m.predict_single(age)
        return float(m.predict([[age]])[0])

    def step(self, observed_laptime, tyre_age, track_temp,
             sc_flag=False, rainfall=False, base_laptime=None):
        """
        Same API as IMMEstimator.step().
        Returns: (mu_deg, sigma_deg, pit_prob, phase)
        where pit_prob replaces P_cliff in the PPO observation vector.
        """
        if base_laptime is None:
            base_laptime = observed_laptime
        if self._stint_baseline is None:
            self._stint_baseline = observed_laptime

        delta = (observed_laptime - self._stint_baseline) / \
                max(self._stint_baseline, 1.0)
        if not np.isfinite(delta):
            delta = 0.0

        mu = max(self._deg_pred(tyre_age), 0.0)
        feat = np.array([
            np.clip(tyre_age / 50.0, 0, 1),
            np.clip(delta, -0.1, 0.3),
            np.clip(mu / 5.0, 0, 2),
            0.01,
            np.clip((track_temp - 20.0) / 30.0, -1, 2),
        ], dtype=np.float32)

        self._history.append(feat)
        T = min(len(self._history), STINT_LEN)
        x = np.zeros((STINT_LEN, N_FEATURES), dtype=np.float32)
        x[:T] = np.array(self._history[-STINT_LEN:])

        with torch.no_grad():
            xt = torch.tensor(x).unsqueeze(0)
            _, deg_rate, pit_prob = self._model(xt)

        mu_out    = float(deg_rate[0, T-1].item())
        sigma_out = 0.02
        p_cliff   = float(pit_prob[0, T-1].item())  # this is actually pit_prob
        phase     = 1 if p_cliff > 0.8 else 0

        return mu_out, sigma_out, p_cliff, phase

    def reset(self, compound, race_id=None, track_temp_baseline=35.0):
        self.__init__(compound, race_id, track_temp_baseline)


# ── PPO retraining (runs on lab PC) ─────────────────────────────────────────

def retrain_ppo_with_stride():
    """
    Retrain PPO agent using STRIDE observations.
    Identical to the v5.2 training run but with StrideObserver
    replacing IMMEstimator in race_env.py.
    """
    import os
    os.environ['TORCH_COMPILE_DISABLE'] = '1'
    os.environ['TORCHDYNAMO_DISABLE']   = '1'

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.callbacks import EvalCallback
    from race_env import F1RaceEnv

    # monkey-patch IMMEstimator with StrideObserver in race_env module
    import race_env as re_module
    re_module.IMMEstimator = StrideObserver
    print("Patched race_env.IMMEstimator -> StrideObserver")

    PARQUET = os.path.join(PROJECT_DIR, 'data', 'all_laps_2018_2022.parquet')
    N_ENVS  = 8

    def make_env(max_laps=58):
        def _init():
            return F1RaceEnv(data_path=PARQUET, max_laps=max_laps)
        return _init

    # Curriculum: same 3-stage as v5.2
    stages = [
        (20, 3_000_000,  'stage1'),
        (40, 5_000_000,  'stage2'),
        (58, 7_000_000,  'stage3'),
    ]

    model = None
    for max_laps, n_steps, tag in stages:
        print(f"\n--- {tag}: max_laps={max_laps}, steps={n_steps} ---")
        env = SubprocVecEnv([make_env(max_laps)] * N_ENVS)

        if model is None:
            model = PPO(
                'MlpPolicy', env,
                learning_rate=3e-4,
                n_steps=2048, batch_size=256,
                n_epochs=10, gamma=0.995,
                ent_coef=0.01, clip_range=0.2,
                verbose=1,
                tensorboard_log=os.path.join(LOG_DIR, 'ppo_stride_tb'),
            )
        else:
            model.set_env(env)

        model.learn(total_timesteps=n_steps, reset_num_timesteps=False)
        env.close()

    model_path = MODEL_OUT
    model.save(model_path)
    print(f"\nPPO+STRIDE model saved: {model_path}")

    # Quick eval
    eval_env = SubprocVecEnv([make_env(58)] * 4)
    from stable_baselines3.common.evaluation import evaluate_policy
    mean_r, std_r = evaluate_policy(model, eval_env, n_eval_episodes=50)
    eval_env.close()
    print(f"PPO+STRIDE eval: mean_reward={mean_r:.2f} ± {std_r:.2f}")
    print("Compare to PPO+HMM v5.2: mean_reward=-555.66")
    return mean_r


if __name__ == '__main__':
    print("Testing StrideObserver on 10 synthetic laps...")
    obs = StrideObserver('SOFT')
    for lap in range(1, 11):
        lt = 90.0 + lap * 0.15
        mu, sig, pp, ph = obs.step(lt, lap+2, 35.0, base_laptime=90.0)
        print(f"  Lap {lap+2}: pit_prob={pp:.3f}  phase={ph}")
    print("\nStrideObserver OK")
    print("\nTo retrain PPO+STRIDE (warning: ~12h on CPU):")
    print("  python train_agent.py  # uncomment retrain_ppo_with_stride() below")
    # retrain_ppo_with_stride()  # uncomment on lab PC
