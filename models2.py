# rllib_custom_model.py
import numpy as np
import gymnasium as gym
import math as math
from typing import Dict, Any
from gymnasium import spaces
import torch
import torch.nn as nn
import torch.nn.functional as F
from noOgata_fixedTimeGrid import MarketMakerEnv
from ray import air, tune
import ray
from ray.rllib.env.wrappers.pettingzoo_env import PettingZooEnv
from pettingzoo.utils import ParallelEnv
from gymnasium import spaces as gspaces
import numpy as np
import torch.nn as nn

from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.rllib.core.rl_module.torch.torch_rl_module import TorchRLModule
from ray.rllib.algorithms.ppo.ppo_catalog import PPOCatalog
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.models.modelv2 import ModelV2

BASE_LOCAL_SCALARS = [
    "inv",
    "cash",
    "market_mid",
    "market_price",
    "time",
    "priv_signal",
    "has_signal",
]
REGIME_LOCAL_SCALARS = [
    "regime_known",
    "regime_informed_ratio",
    "regime_sigma",
]
# LOB information from other participants as seen by the agent
LOCAL_VECS_LOB  = ["other_bid_liquidity", "other_ask_liquidity"]

# Agent’s own open orders at each level
LOCAL_VECS_AGENT = ["own_bid_volumes", "own_ask_volumes"]


class SelfAttention(nn.Module):
    def __init__(self, dim_token_features, dim_key, d_out):
        super().__init__()
        self.Wq = nn.Linear(dim_token_features, dim_key)
        self.Wk = nn.Linear(dim_token_features,dim_key)
        self.Wv = nn.Linear(dim_token_features,d_out)
    def forward(self, X):  # , X:[B,N,dim_token_features]
        Q = self.Wq(X)                           # [B,N,dim_key]
        K = self.Wk(X)                           # [B,N,dim_key]
        V = self.Wv(X)                           # [B,N,d_out]
        attn = torch.softmax((Q @ K.transpose(1,2)) / math.sqrt(K.size(-1)), dim=-1)  # [B,N,N]
        return (attn @ V)            # [B,N,d_out]


class CrossAttention(nn.Module):
    def __init__(self, dim_query, dim_context, dim_key, d_out):
        super().__init__()
        self.Wq = nn.Linear(dim_query,   dim_key)
        self.Wk = nn.Linear(dim_context, dim_key)
        self.Wv = nn.Linear(dim_context, d_out)

    def forward(self, Q_in, K_in):
        """
        Q_in: [B, L, dim_query]   – own tokens per level
        K_in: [B, L, dim_context] – other-liquidity tokens per level
        """
        Q = self.Wq(Q_in)          # [B, L, dim_key]
        K = self.Wk(K_in)          # [B, L, dim_key]
        V = self.Wv(K_in)          # [B, L, d_out]

        attn = torch.softmax(
            (Q @ K.transpose(1, 2)) / math.sqrt(K.size(-1)),
            dim=-1,
        )                           # [B, L, L]

        return attn @ V             # [B, L, d_out]



class MAPPOCentralized(TorchModelV2, nn.Module):
    """
    Actor: local-only encoders + cross-attention over local tokens.
    Critic: centralized; reads obs['state'] and obs['agent_id'], attends over global LOB/agent tokens.
    """
    def __init__(self, obs_space, action_space, num_outputs, model_config, name, **kwargs):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)

        cfg = model_config.get("custom_model_config", {})
        self.L = int(cfg["L_levels"])      # max_prev_levels
        self.M = int(cfg["M_levels"])      # max_open_levels
        self.N = int(cfg["n_agents"])      # number of agents
        # Backward compatibility:
        # old checkpoints (e.g. high_vol/low_vol) had actor scalar input dim=7.
        # We default to False unless explicitly passed by setup.
        self.include_regime_obs = bool(cfg.get("include_regime_obs", False))

        # unwrap; ensure top-level Dict
        orig_obs_space = getattr(obs_space, "original_space", obs_space)
        assert isinstance(orig_obs_space, gspaces.Dict), "Top-level obs must be Dict."

        # local keys = all except centralized critic inputs
        self.local_keys = [k for k in orig_obs_space.spaces.keys() if k not in ("state", "agent_id")]
        self.dim_local = int(sum(np.prod(orig_obs_space.spaces[k].shape) for k in self.local_keys)) #shape of flattened input dimension of actors local encoder, basically total size of input

        # scalar keys 
        scalar_candidates = list(BASE_LOCAL_SCALARS)
        if self.include_regime_obs:
            scalar_candidates.extend(REGIME_LOCAL_SCALARS)
        self.scalar_keys = [k for k in orig_obs_space.spaces.keys() if k in scalar_candidates]
        self.dim_scalar = int(sum(np.prod(orig_obs_space.spaces[k].shape) for k in self.scalar_keys))

        # LOB specific keys for a particular agent 
        self.local_lob_keys = [k for k in orig_obs_space.spaces.keys() if k in LOCAL_VECS_LOB]
        #self.dim_local_lob = int(sum(np.prod(orig_obs_space.spaces[k].shape) for k in self.local_lob_keys))
        self.lob_token_dim   = len(self.local_lob_keys)

        # agents specific keys
        self.local_agents_keys = [k for k in orig_obs_space.spaces.keys() if k in LOCAL_VECS_AGENT]
        #self.dim_local_agents = int(sum(np.prod(orig_obs_space.spaces[k].shape) for k in self.local_agents_keys))
        self.agent_token_dim = len(self.local_agents_keys)

        # Shapes of per-agent LOB arrays:
        # own_bid_volumes:      (L, S_own)
        # other_bid_liquidity:  (L, S_other)
        own_shape   = orig_obs_space.spaces["own_bid_volumes"].shape
        other_shape = orig_obs_space.spaces["other_bid_liquidity"].shape
        assert own_shape[0] == self.L and other_shape[0] == self.L, \
            "L_levels in config does not match obs shapes"

        self.S_own   = own_shape[1]
        self.S_other = other_shape[1]

        # Per-level feature dimensions for local LOB encoders
        # (we have 2 arrays for own, 2 arrays for others: bid + ask)
        self.own_token_dim   = self.S_own   * len(self.local_agents_keys)   # 2 * S_own
        self.other_token_dim = self.S_other * len(self.local_lob_keys)      # 2 * S_other


        # Number of tokens in each attention branch, inferred from obs shapes
        if self.local_lob_keys:
            lob_shape = orig_obs_space.spaces[self.local_lob_keys[0]].shape  # e.g. (L, n_periods)
            self.num_lob_tokens = int(np.prod(lob_shape))
        else:
            self.num_lob_tokens = 0

        if self.local_agents_keys:
            agent_shape = orig_obs_space.spaces[self.local_agents_keys[0]].shape  # e.g. (L, n_periods)
            self.num_agent_lob_tokens = int(np.prod(agent_shape))
        else:
            self.num_agent_lob_tokens = 0


        # ---- Actor encoders (local only) ----
        scalar_out = 64
        dim_lob_attention_output = self.lob_token_dim
        dim_agents_attention_output  = self.agent_token_dim

        self.scalar_out_dim = scalar_out
        self.lob_attention_output_dim = dim_lob_attention_output

        self.scalar_enc = nn.Sequential(nn.Linear(self.dim_scalar, scalar_out), 
                                        nn.Tanh(),)
        
        self.use_history = "history" in orig_obs_space.spaces
        self.history_out_dim = 0

        if self.use_history:
            hist_shape = orig_obs_space.spaces["history"].shape  # (H, F)
            assert len(hist_shape) == 2, f"Expected history shape (H, F), got {hist_shape}"
            self.H_hist = int(hist_shape[0])
            self.F_hist = int(hist_shape[1])

            self.history_hidden_dim = 32
            self.history_gru = nn.GRU(
                input_size=self.F_hist,
                hidden_size=self.history_hidden_dim,
                batch_first=True,
            )
            self.history_out_dim = self.history_hidden_dim

        # Own-order per-level tokens: [my_bid_vol, my_ask_vol, my_count]
        self.cross_attn_out_dim = 32
        self.cross_attn_local = CrossAttention(
            dim_query=self.own_token_dim,
            dim_context=self.other_token_dim,
            dim_key=64,
            d_out=self.cross_attn_out_dim,
        )
        

        actor_input_dim = scalar_out + self.history_out_dim + self.L * self.cross_attn_out_dim

        # ---- Actor Mixture-of-Experts ----
        actor_moe = cfg.get("actor_moe", {}) if isinstance(cfg, dict) else {}
        self.actor_moe_enabled = bool(actor_moe.get("enabled", True))

        # Modes:
        # - "inv_only":            2 experts (inv<0, inv>0)          [uninformed]
        # - "inv_mispricing":      4 experts (inv sign x mp sign)    [informed; mp uses priv_signal]
        # - "inv_est_mispricing":  4 experts (inv sign x mp_hat sign)[estimator; mp_hat learned from public/history]
        self.actor_moe_mode = str(actor_moe.get("mode", "inv_only")).lower()

        self.actor_gate_type = str(actor_moe.get("gate_type", "hard")).lower()   # "hard" or "soft"
        self.actor_gate_slope_inv = float(actor_moe.get("inv_gate_slope", 1.0))
        self.actor_gate_slope_mp  = float(actor_moe.get("mp_gate_slope", 10.0))
        self.actor_deadband_inv = float(actor_moe.get("inv_deadband", 0.0))
        self.actor_deadband_mp  = float(actor_moe.get("mp_deadband", 0.0))

        # For inv_est_mispricing: optional learned fundamental estimate from public/history (no supervised loss).
        self.use_mp_estimator = (self.actor_moe_mode == "inv_est_mispricing")
        self.mp_est_add_to_features = bool(actor_moe.get("append_mp_hat_to_actor_in", True))

        # Fundamental estimator input: uses already-built actor features (scalar_out + history + cross_out)
        fund_est_in_dim = actor_input_dim
        if self.use_mp_estimator:
            self.fund_est_net = nn.Sequential(
                nn.Linear(fund_est_in_dim, 128),
                nn.Tanh(),
                nn.Linear(128, 1),  # outputs fund_hat (estimated fundamental)
            )


        # Expert input dim: optionally add mp_hat as an extra feature to expert heads (estimator type)
        self.actor_expert_in_dim = actor_input_dim + (1 if (self.use_mp_estimator and self.mp_est_add_to_features) else 0)

        def _actor_mlp():
            return nn.Sequential(
                nn.Linear(self.actor_expert_in_dim, 256),
                nn.Tanh(),
                nn.Linear(256, num_outputs),
            )

        # Create experts
        if (not self.actor_moe_enabled) or self.actor_moe_mode == "none":
            self.actor_head = _actor_mlp()
            self.actor_experts = None
        else:
            if self.actor_moe_mode == "inv_only":
                self.actor_experts = nn.ModuleList([_actor_mlp(), _actor_mlp()])  # [neg, pos]
            elif self.actor_moe_mode in ("inv_mispricing", "inv_est_mispricing"):
                # order: [neg_under, neg_over, pos_under, pos_over]
                self.actor_experts = nn.ModuleList([_actor_mlp(), _actor_mlp(), _actor_mlp(), _actor_mlp()])
            else:
                raise ValueError(f"Unknown actor_moe.mode={self.actor_moe_mode}")

        self._last_actor_gate = None
        self._last_mp_hat = None
        self._last_fund_hat = None





         # ---- Critic scalar encoder (centralized) ----
        # We encode all scalar information (global scalars + all agents' scalars + history embedding)
        # with a single MLP. This avoids attention on scalar tokens and allows early interaction
        # between current scalars and history.
        #
        # Global scalars: [mid, last, fund, t_norm, psi, sigma] -> 6
        # Per-agent scalars: [inv, cash, alpha, phi, priv, has_signal] -> 6
        # plus "is_current_agent" from one-hot id -> 1
        # Total per agent -> 7, hence N*7 scalars.

        self.global_scalar_input_dim = 6
        self.agent_scalar_token_feature_dim = 7

        self.critic_scalar_input_dim = (
            self.global_scalar_input_dim
            + self.N * self.agent_scalar_token_feature_dim
            + self.history_out_dim
        )
        self.critic_scalar_output_dim = 64
        self.critic_scalar_enc = nn.Sequential(
            nn.Linear(self.critic_scalar_input_dim, self.critic_scalar_output_dim),
            nn.Tanh(),
        )

        # Global LOB cross-attention (current agent queries all agents/levels context)
        self.global_agents_token_feature_dim = 2 * self.S_own + 2 * self.S_other
        self.cross_attn_global = CrossAttention(
            dim_query=self.global_agents_token_feature_dim,
            dim_context=self.global_agents_token_feature_dim,
            dim_key=64,
            d_out=self.cross_attn_out_dim,
        )

        critic_input_dim = (
            self.critic_scalar_output_dim
            + self.L * self.cross_attn_out_dim
        )

        # --- Critic MoE (inventory x mispricing; 4 experts) ---
        moe_cfg = cfg.get("critic_moe", {}) if isinstance(cfg, dict) else {}
        self.moe_enabled = bool(moe_cfg.get("enabled", True))

        # Mispricing gate (under/over): reuses existing _moe_weights()
        self.moe_gate_type = str(moe_cfg.get("gate_type", "hard")).lower()   # "hard" or "soft"
        self.moe_gate_slope = float(moe_cfg.get("gate_slope", 10.0))         # used only for "soft"
        self.moe_deadband = float(moe_cfg.get("deadband", 0.0))              # |mid-fund| <= deadband => 0.5/0.5
        self.moe_price_source = str(moe_cfg.get("price_source", "mid")).lower()  # "mid" or "last"

        # Inventory gate (neg/pos) for CURRENT agent inventory
        self.moe_inv_gate_type = str(moe_cfg.get("inv_gate_type", self.moe_gate_type)).lower()
        self.moe_inv_gate_slope = float(moe_cfg.get("inv_gate_slope", 1.0))
        self.moe_inv_deadband = float(moe_cfg.get("inv_deadband", 0.0))

        def _critic_mlp():
            return nn.Sequential(
                nn.Linear(critic_input_dim, 256),
                nn.Tanh(),
                nn.Linear(256, 1),
            )

        # Experts ordered as: [neg_under, neg_over, pos_under, pos_over]
        self.v_experts = nn.ModuleList([_critic_mlp(), _critic_mlp(), _critic_mlp(), _critic_mlp()])

        self._last_mispricing = None
        self._last_inv_cur = None
        self._last_gate_w = None  # [B,4] = [w_neg_under, w_neg_over, w_pos_under, w_pos_over]
        self._vf = None
        self._last_critic_in = None



    # ---- helpers ----
    def _flat(self, obs, keys):
        xs = [obs[k].float().view(obs[k].shape[0], -1) for k in keys]
        return torch.cat(xs, dim=1) if xs else torch.zeros((obs[keys[0]].shape[0],0), device=obs[keys[0]].device)
    
    def _make_tokens(self, obs, keys):
        """
        obs: dict of tensors from RLlib
        keys: list of string keys; each obs[k] is [B, T]
        returns: [B, T, F] where F = len(keys)
        """
        if not keys:
            return None
        x0 = obs[keys[0]].float()
        B, T = x0.shape[0], int(np.prod(x0.shape[1:]))
        cols = []
        for k in keys:
            x = obs[k].float().view(B, T, 1)   # [B, T, 1]
            cols.append(x)
        return torch.cat(cols, dim=-1)         # [B, T, F]
    
    def _make_own_tokens(self, obs):
        """
        Build per-level own-order feature vectors.

        Returns
        -------
        own_concat : [B, L, own_token_dim]
            Concatenation of own bid and own ask volumes per level.
        """
        own_bid = obs["own_bid_volumes"].float()  # [B, L, S_own]
        own_ask = obs["own_ask_volumes"].float()  # [B, L, S_own]

        B, L, S_own = own_bid.shape
        assert L == self.L and S_own == self.S_own, "own_bid_volumes shape mismatch"
        assert own_ask.shape == own_bid.shape, "own_ask_volumes shape mismatch"

        # 2 * S_own features per level
        own_concat = torch.cat([own_bid, own_ask], dim=-1)  # [B, L, 2 * S_own]
        return own_concat

    def _make_other_tokens(self, obs):
        """
        Build per-level 'other agents liquidity' feature vectors.

        Returns
        -------
        other_concat : [B, L, other_token_dim]
            Concatenation of other bid and other ask liqudity segments per level.
        """
        other_bid = obs["other_bid_liquidity"].float()  # [B, L, S_other]
        other_ask = obs["other_ask_liquidity"].float()  # [B, L, S_other]

        B, L, S_other = other_bid.shape
        assert L == self.L and S_other == self.S_other, "other_bid_liquidity shape mismatch"
        assert other_ask.shape == other_bid.shape, "other_ask_liquidity shape mismatch"

        # 2 * S_other features per level
        other_concat = torch.cat([other_bid, other_ask], dim=-1)  # [B, L, 2 * S_other]
        return other_concat

    def _parse_global_state(self, global_state_batch: torch.Tensor):
        """
        global_state_batch: [B, state_size]
        Returns:
            global_scalar_features_batch: [B, 6] 
            global_lob_tokens_per_level_batch: [B, L, 3]
            agent_scalar_features_per_agent_batch: [B, N, 6]
        """
        batch_size = global_state_batch.shape[0]
        idx = 0

        # Global scalars: [mid, last, fund, t_norm]
        global_scalar_features_batch = global_state_batch[:, idx:idx + self.global_scalar_input_dim]  # [B, 6]

        idx += self.global_scalar_input_dim

        # Per-agent scalars
        inv_cash_flat_batch = global_state_batch[:, idx:idx + 2 * self.N]  # [B, 2N]
        idx += 2 * self.N

        alpha_phi_flat_batch = global_state_batch[:, idx:idx + 2 * self.N] # [B, 2N]
        idx += 2 * self.N

        priv_flat_batch = global_state_batch[:, idx:idx + self.N]          # [B, N]
        idx += self.N

        has_signal_flat_batch = global_state_batch[:, idx:idx + self.N]    # [B, N]
        idx += self.N

        # Build per-agent scalar tokens: [B, N, 6]
        inv_cash_batch = inv_cash_flat_batch.view(batch_size, self.N, 2)    # [B, N, 2]

        alpha_phi_batch = alpha_phi_flat_batch.view(batch_size, self.N, 2)  # [B, N, 2]
        priv_batch = priv_flat_batch.view(batch_size, self.N, 1)            # [B, N, 1]
        has_signal_batch = has_signal_flat_batch.view(batch_size, self.N, 1)# [B, N, 1]

        agent_scalar_features_per_agent_batch = torch.cat(
            [inv_cash_batch, alpha_phi_batch, priv_batch, has_signal_batch],
            dim=-1,
        )    

        n_own   = self.N * self.L * self.S_own
        n_other = self.N * self.L * self.S_other

        all_own_bid_volumes_flat_batch = global_state_batch[:, idx:idx + n_own]
        idx += n_own

        all_other_bid_liquidity_flat_batch = global_state_batch[:, idx:idx + n_other]
        idx += n_other

        all_own_ask_volumes_flat_batch = global_state_batch[:, idx:idx + n_own]
        idx += n_own

        all_other_ask_liquidity_flat_batch = global_state_batch[:, idx:idx + n_other]
        idx += n_other

        assert idx == global_state_batch.shape[1]

        all_own_bid_volumes_batch = all_own_bid_volumes_flat_batch.view(batch_size, self.N, self.L, self.S_own)
        all_other_bid_liquidity_batch = all_other_bid_liquidity_flat_batch.view(batch_size, self.N, self.L, self.S_other)
        all_own_ask_volumes_batch = all_own_ask_volumes_flat_batch.view(batch_size, self.N, self.L, self.S_own)
        all_other_ask_liquidity_batch = all_other_ask_liquidity_flat_batch.view(batch_size, self.N, self.L, self.S_other)

                                                                # [B, N, 6]

        return (
                global_scalar_features_batch,
                agent_scalar_features_per_agent_batch,
                all_own_bid_volumes_batch,
                all_other_bid_liquidity_batch,
                all_own_ask_volumes_batch,
                all_other_ask_liquidity_batch,
            )
    def _moe_weights(self, mispricing: torch.Tensor):
        """
        mispricing: [B] = (market - fundamental)
        Returns: w_under, w_over each [B], summing to 1.
        """
        mp = mispricing
        if self.moe_deadband > 0.0:
            near = (mp.abs() <= self.moe_deadband)
        else:
            near = None

        if self.moe_gate_type == "soft":
            # p_over in (0,1)
            p_over = torch.sigmoid(self.moe_gate_slope * mp)
            w_over = p_over
            w_under = 1.0 - p_over
            if near is not None:
                w_under = torch.where(near, torch.full_like(w_under, 0.5), w_under)
                w_over  = torch.where(near, torch.full_like(w_over,  0.5), w_over)
            return w_under, w_over

        # "hard" gating (strict specialization; only one expert gets gradient per sample)
        w_over = (mp > 0.0).float()
        w_under = 1.0 - w_over
        if near is not None:
            w_under = torch.where(near, torch.full_like(w_under, 0.5), w_under)
            w_over  = torch.where(near, torch.full_like(w_over,  0.5), w_over)
        return w_under, w_over
    
    def _gate_signed(self, x: torch.Tensor, slope: float, deadband: float, gate_type: str):
        """
        Returns weights for negative vs positive regimes.
        x: [B]
        """
        if deadband > 0.0:
            near = (x.abs() <= deadband)
        else:
            near = None

        if gate_type == "soft":
            p_pos = torch.sigmoid(slope * x)
            w_pos = p_pos
            w_neg = 1.0 - p_pos
        else:
            w_pos = (x > 0.0).float()
            w_neg = 1.0 - w_pos

        if near is not None:
            w_pos = torch.where(near, torch.full_like(w_pos, 0.5), w_pos)
            w_neg = torch.where(near, torch.full_like(w_neg, 0.5), w_neg)

        return w_neg, w_pos

    def _combine_2x2(self, w_neg, w_pos, w_under, w_over):
        # [neg_under, neg_over, pos_under, pos_over]
        return (
            w_neg * w_under,
            w_neg * w_over,
            w_pos * w_under,
            w_pos * w_over,
        )

    @staticmethod
    def _resize_linear_weight(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor | None:
        """
        Resize 2D linear weights by overlap copy + zero padding/truncation.
        Keeps out_features dimension unchanged.
        """
        if src.ndim != 2 or tgt.ndim != 2:
            return None
        if src.shape[0] != tgt.shape[0]:
            return None
        if src.shape[1] == tgt.shape[1]:
            return src
        out = tgt.new_zeros(tgt.shape)
        cols = min(src.shape[1], tgt.shape[1])
        out[:, :cols] = src[:, :cols]
        return out

    def load_state_dict(self, state_dict, strict: bool = True):
        # Backward-compat for old checkpoints where actor scalar dim was 7 (without regime scalars).
        adapted = dict(state_dict)
        own = self.state_dict()

        for k, src in list(adapted.items()):
            if k not in own:
                continue
            tgt = own[k]
            if not isinstance(src, torch.Tensor) or not isinstance(tgt, torch.Tensor):
                continue
            if tuple(src.shape) == tuple(tgt.shape):
                continue

            if k.endswith("scalar_enc.0.weight"):
                new_w = self._resize_linear_weight(src, tgt)
                if new_w is not None:
                    adapted[k] = new_w
                    continue

            # Optional fallback if global-scalar part changed in some runs.
            if k.endswith("critic_scalar_enc.0.weight"):
                new_w = self._resize_linear_weight(src, tgt)
                if new_w is not None:
                    adapted[k] = new_w
                    continue

        return super().load_state_dict(adapted, strict=strict)


    # ---- RLlib hooks ----
    def forward(self, input_dict, state, seq_lens):

        obs = input_dict["obs"]

        # Actor: strictly local
        # Scalar inputs are encoded by an MLP

        # 1) Scalars
        scalar_in = self._flat(obs, self.scalar_keys)

        scalar_out = self.scalar_enc(scalar_in)         # [B, scalar_out]
        B = scalar_in.shape[0]

        # --- history embedding ---
        history_emb = None
        if self.use_history:
            hist = obs["history"].float()  # [B, H, F]
            # safety checks (fail fast if env/connector returns wrong shape)
            if hist.ndim != 3 or hist.shape[-1] != self.F_hist:
                raise ValueError(f"obs['history'] expected [B,{self.H_hist},{self.F_hist}], got {tuple(hist.shape)}")

            _, h_n = self.history_gru(hist)   # h_n: [1, B, hidden]
            history_emb = h_n.squeeze(0)      # [B, hidden]

        # 2) Per-level own vs other liquidity
        own_tokens_per_level = self._make_own_tokens(obs)     # [B, L, own_token_dim]
        other_tokens_per_level = self._make_other_tokens(obs) # [B, L, other_token_dim]

        # Cross-attention: each level's own-vector attends over all levels of other-liquidity.
        cross_out = self.cross_attn_local(
            own_tokens_per_level,
            other_tokens_per_level,
        )  # [B, L, cross_attn_out_dim]

        cross_out_flat = cross_out.view(B, -1)  # [B, L * cross_attn_out_dim]

        # 3) Final actor head
        if history_emb is None:
            actor_in = torch.cat([scalar_out, cross_out_flat], dim=1)
        else:
            actor_in = torch.cat([scalar_out, history_emb, cross_out_flat], dim=1)

        # ---- Actor forward (possibly MoE) ----
        if (not getattr(self, "actor_moe_enabled", False)) or self.actor_experts is None:
            logits = self.actor_head(actor_in)
        else:
            # inventory scalar is in obs["inv"] shape [B,1]
            inv = obs["inv"].float().view(-1)  # [B]
            w_inv_neg, w_inv_pos = self._gate_signed(
                inv, self.actor_gate_slope_inv, self.actor_deadband_inv, self.actor_gate_type
            )

            # determine mispricing signal for gating when needed
            if self.actor_moe_mode == "inv_only":
                # 2 experts: inv<0 vs inv>0
                x_in = actor_in
                e0 = self.actor_experts[0](x_in)  # neg
                e1 = self.actor_experts[1](x_in)  # pos
                logits = w_inv_neg.unsqueeze(-1) * e0 + w_inv_pos.unsqueeze(-1) * e1
                self._last_actor_gate = torch.stack([w_inv_neg.detach(), w_inv_pos.detach()], dim=1)

            else:
                mid = obs["market_mid"].float().view(-1)

                if self.actor_moe_mode == "inv_mispricing":
                    # informed: use private signal as fundamental proxy
                    priv = obs["priv_signal"].float().view(-1)
                    mp = mid - priv  # [B]
                    self._last_mp_hat = None
                    self._last_fund_hat = None
                else:
                    # estimator: learn fund_hat from public/history features (no privileged target)
                    fund_hat = self.fund_est_net(actor_in).squeeze(-1)  # [B]
                    mp = mid - fund_hat                                 # [B] = mp_hat
                    self._last_fund_hat = fund_hat.detach()
                    self._last_mp_hat = mp.detach()


                w_under, w_over = self._gate_signed(
                    mp, self.actor_gate_slope_mp, self.actor_deadband_mp, self.actor_gate_type
                )

                # optionally append mp (or mp_hat) as a feature for estimator policy
                if self.use_mp_estimator and self.mp_est_add_to_features:
                    x_in = torch.cat([actor_in, mp.unsqueeze(-1)], dim=1)
                else:
                    x_in = actor_in

                w0, w1, w2, w3 = self._combine_2x2(w_inv_neg, w_inv_pos, w_under, w_over)

                e0 = self.actor_experts[0](x_in)  # neg_under
                e1 = self.actor_experts[1](x_in)  # neg_over
                e2 = self.actor_experts[2](x_in)  # pos_under
                e3 = self.actor_experts[3](x_in)  # pos_over

                logits = (
                    w0.unsqueeze(-1) * e0
                    + w1.unsqueeze(-1) * e1
                    + w2.unsqueeze(-1) * e2
                    + w3.unsqueeze(-1) * e3
                )
                self._last_actor_gate = torch.stack([w0.detach(), w1.detach(), w2.detach(), w3.detach()], dim=1)


        # Critic: centralized

        state_glob = obs["state"].float()

        # agent_id is one-hot over agents. We use it in two ways:
        # (i) as a per-agent "is_current_agent" scalar feature, and
        # (ii) to select the current agent's per-level queue tokens in the global cross-attention.
        agent_id_oh = obs["agent_id"].float().view(-1, self.N)   # [B, N]

        (
            global_scalar_features_batch,
            agent_scalar_features_per_agent_batch,
            all_own_bid_volumes_batch,
            all_other_bid_liquidity_batch,
            all_own_ask_volumes_batch,
            all_other_ask_liquidity_batch,
        ) = self._parse_global_state(state_glob)

        batch_size = state_glob.shape[0]

        # 1) Scalar encoding (global scalars + all agents' scalars + history embedding)
        is_current_agent_feature_batch = agent_id_oh.unsqueeze(-1)  # [B, N, 1]
        agent_tokens_per_agent_batch = torch.cat(
            [agent_scalar_features_per_agent_batch, is_current_agent_feature_batch],
            dim=-1,
        )  # [B, N, 7]
        agent_tokens_flat_batch = agent_tokens_per_agent_batch.view(batch_size, -1)  # [B, N*7]

        if history_emb is None:
            scalar_critic_in = torch.cat(
                [global_scalar_features_batch, agent_tokens_flat_batch],
                dim=1,
            )  # [B, 4 + N*7]
        else:
            scalar_critic_in = torch.cat(
                [global_scalar_features_batch, agent_tokens_flat_batch, history_emb],
                dim=1,
            )  # [B, 4 + N*7 + H]

        scalar_critic_out = self.critic_scalar_enc(scalar_critic_in)  # [B, critic_scalar_output_dim]

        # 2) Global LOB cross-attention
        global_agents_tokens_per_level_batch = torch.cat(
            [
                all_own_bid_volumes_batch,
                all_own_ask_volumes_batch,
                all_other_bid_liquidity_batch,
                all_other_ask_liquidity_batch,
            ],
            dim=-1,
        )  # [B, N, L, 2*S_own + 2*S_other]

        # current agent per-level tokens: [B, L, F]
        w = agent_id_oh.unsqueeze(-1).unsqueeze(-1)  # [B, N, 1, 1]
        current_agent_tokens_per_level_batch = (global_agents_tokens_per_level_batch * w).sum(dim=1)  # [B, L, F]

        # context: all agents/levels flattened: [B, N*L, F]
        context_tokens_batch = global_agents_tokens_per_level_batch.view(batch_size, self.N * self.L, -1)

        # cross-attention: current agent attends to all agents/levels
        global_agents_cross_out_per_level_batch = self.cross_attn_global(
            current_agent_tokens_per_level_batch,
            context_tokens_batch,
        )  # [B, L, cross_attn_out_dim]

        global_agents_cross_out_flat_batch = global_agents_cross_out_per_level_batch.view(batch_size, -1)

        # 3) Final critic input and value
        critic_input_features_batch = torch.cat(
            [scalar_critic_out, global_agents_cross_out_flat_batch],
            dim=1,
        )

        self._last_critic_in = critic_input_features_batch
        # --- MoE value (inventory x mispricing) ---
        # global_scalar_features_batch = [mid, last, fund, t_norm]
        mid  = global_scalar_features_batch[:, 0]
        last = global_scalar_features_batch[:, 1]
        fund = global_scalar_features_batch[:, 2]

        market = mid if self.moe_price_source == "mid" else last
        mispricing = market - fund  # [B]; <0 underpricing, >0 overpricing

        # Under/over weights
        w_under, w_over = self._moe_weights(mispricing)  # [B], [B]

        # Current-agent inventory from centralized per-agent scalars using agent_id one-hot
        inv_all = agent_scalar_features_per_agent_batch[:, :, 0]  # [B, N] (inv is index 0)
        inv_cur = (inv_all * agent_id_oh).sum(dim=1)              # [B]
        w_inv_neg, w_inv_pos = self._gate_signed(
            inv_cur, self.moe_inv_gate_slope, self.moe_inv_deadband, self.moe_inv_gate_type
        )

        # 2x2 weights: [neg_under, neg_over, pos_under, pos_over]
        w0, w1, w2, w3 = self._combine_2x2(w_inv_neg, w_inv_pos, w_under, w_over)

        v0 = self.v_experts[0](critic_input_features_batch).squeeze(-1)
        v1 = self.v_experts[1](critic_input_features_batch).squeeze(-1)
        v2 = self.v_experts[2](critic_input_features_batch).squeeze(-1)
        v3 = self.v_experts[3](critic_input_features_batch).squeeze(-1)

        self._last_mispricing = mispricing.detach()
        self._last_inv_cur = inv_cur.detach()
        self._last_gate_w = torch.stack([w0.detach(), w1.detach(), w2.detach(), w3.detach()], dim=1)  # [B,4]

        self._vf = (w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3)



        return logits, state
    


    def _encode_state(self, obs):
        state = obs["state"]
        return state.float().view(state.shape[0], -1)


    def value_function(self):
        if self._vf is None and self._last_critic_in is not None:
            v0 = self.v_experts[0](self._last_critic_in).squeeze(-1)
            v1 = self.v_experts[1](self._last_critic_in).squeeze(-1)
            v2 = self.v_experts[2](self._last_critic_in).squeeze(-1)
            v3 = self.v_experts[3](self._last_critic_in).squeeze(-1)

            if (self._last_mispricing is None) or (self._last_inv_cur is None):
                self._vf = v0
            else:
                w_under, w_over = self._moe_weights(self._last_mispricing)
                w_inv_neg, w_inv_pos = self._gate_signed(
                    self._last_inv_cur, self.moe_inv_gate_slope, self.moe_inv_deadband, self.moe_inv_gate_type
                )
                w0, w1, w2, w3 = self._combine_2x2(w_inv_neg, w_inv_pos, w_under, w_over)
                self._vf = (w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3)
        return self._vf
