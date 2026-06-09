# mm_setup.py
import random
import numpy as np
import torch
import ray
from typing import Dict, Any, Tuple

from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.models import ModelCatalog
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
from ray.tune.registry import register_env

from pettingzoo.utils import ParallelEnv

from models2 import MAPPOCentralized   
from hawkes_kernel import _block_from_norms, _alphas_from_block_ogata
from calibration import TradersParamsCalibrator
from Ogata_fixedTimeGrid import MarketMakerEnv, PettingZooMarketMakerEnv
from scaler import SelectiveObsNormalizer
from callbacks import CombinedCallbacks


train_size = 10*8192
#For refined params: {'mu_0': 1.5, 'mu_d1': 1.0, 'mu_d2': 1.0, 'beta_lvl_0': 3.7, 'beta_lvl_1': 4.2, 'zeta': 7.9}, 
#        "mu_ask": (3.0,2.0,0.5),         "eta": 2.8, "zeta": 25,        "beta_all": (2.1,3.6),    
CONFIG: Dict[str, Any] = {
    "seed": 42,

    "simulation": {
        "T": 60.0,
        "n_periods": 600,
        "proportion_informed": 0.1,
    },

    "hawkes": {
        "K": 3,
        "R": 2,
        # norms for same-side and cross-side blocks
        "alpha_AA_norms": (0.3, 0.12, 0.07),   # ask←ask, bid←bid
        "alpha_AB_norms": (0.07, 0.035, 0.02), # ask←bid, bid←ask
        "beta_all": (3.7,4.2),               
        "w": (0.7, 0.3),                       # mixture weights
        "mu_ask": (3.5,2.5,1.5),
        "bin_sizes": (1.3,1.8,2.3),
        "eta": 2.8,
        "zeta": 70,
        "alpha_scale": 0.1,                    
        "fundamental_model": "bm",# "gbm", "bm", "event_info", "gbm_option_bs"
        "event_prior_pi": 0.5,
        "event_sigma": 0.05,
        "taker_size_mode": "fixed",
        "fixed_size_bin_edges": [40, 80, 200],
        "mm_max_levels_per_side": None,   # hard cap on unique price-levels per side (bid/ask)
        "mm_max_qty_per_side": 60,    # volume-aware cap per side (total resting qty per side)
        "mm_cancel_policy": "least_competitive_oldest",
    },

    "env": {
        "n_agents": 16,
        "initial_price": 1.0,
        "rate": 0.0,
        "mu": 0.0,
        "sigma": 0.005,
        "option_type": "call",          # "call" or "put"
        "option_strike": 1.0,
        "inventory_limit": 40,
        "price_upper_bound": 10.0,
        "price_lower_bound": 0.0,
        "tick_size": 0.01,
        "max_ticks": 4,
        "max_prev_levels": 6,
        "max_open_levels": 6,
        "_use_hawkes_warm_start": True,
        "training_gamma": 1,
        "rebate": 0.002,
        "post_background_liq": True,
        "order_ttl_steps": 10,   # cancel if age is old unless protected by keep_top_k
        "keep_top_k": 2,         # top k offers to keep per MM even if old
        "obs_history_len": 8,
    },

    # mapping mm_X -> type label
    "mm_types": {
        "mm_0": "agg",
        "mm_1": "agg",
        "mm_2": "agg",
        "mm_3": "agg",
        "mm_4": "cons",
        "mm_5": "cons",
        "mm_6": "cons",
        "mm_7": "cons",
        "mm_8": "quasi-inf-agg",
        "mm_9": "quasi-inf-agg",
        "mm_10": "quasi-inf-agg",
        "mm_11": "quasi-inf-agg",
        "mm_12": "quasi-inf-cons",
        "mm_13": "quasi-inf-cons",
        "mm_14": "quasi-inf-cons",
        "mm_15": "quasi-inf-cons",
    },

    # parameters per mm *type* (not per ID)
    "mm_type_params": {
        "cons":        {"phi": 0.0003,  "alpha": 0.003,  "signal_sigma": 0.0},
        "exp-cons":    {"phi": 0.0005,  "alpha": 0.005,   "signal_sigma": 0.0},
        "quasi-inf-cons": {"phi": 0.0003,  "alpha": 0.003,  "signal_sigma": 0.00001},
        "agg":         {"phi": 0.0001, "alpha": 0.001, "signal_sigma": 0.0},
        "exp_agg":     {"phi": 0.0,  "alpha": 0.0,   "signal_sigma": 0.0},
        "quasi-inf-agg": {"phi": 0.0001, "alpha": 0.001, "signal_sigma": 0.00001},
    },

    "ppo": {
        "gamma": 0.95,
        "lambda_": 0.95,
        "lr": 0.001,
        "lr_schedule": [[0, 0.0009],[15*train_size, 0.0001], [100*train_size, 0.00005]],
        "clip_param": 0.15,
        "train_batch_size": train_size,
        "num_sgd_iter": 10,
        "vf_loss_coeff": 1,
        "vf_clip_param": 2,
        "entropy_coeff": 0,
        "entropy_schedule": ((0, 0.003), (80*train_size, 0)),
        "sgd_minibatch_size": train_size//2,
        "num_env_runners": 0,
        "num_envs_per_env_runner": 1,
        "count_steps_by": "agent_steps",
        "kl_target": 0.08,
        "kl_target_schedule": [
        [0,  0.08],
        [10, 0.08],
        [25, 0.02],
        [45, 0.01],
        [100, 0.005],
        ],
        "kl_coeff": 0.2,
        "grad_clip": 50,
        #per-policy overrides
        "per_policy": 
        {"quasi-inf-agg": {
            "lr_schedule": [[0, 0.0008],[15*train_size, 0.0003],[40*train_size, 0.0001], [100*train_size, 0.00005]],
            #"entropy_schedule": ((0, 0.003),(20,0.0005), (50*train_size, 0)),
            "model": {
                "custom_model_config": {
                    "actor_moe": {
                        "enabled": True,
                        "mode": "inv_mispricing",
                    },
                },
            },
        },

        "agg": {
            "lr_schedule": [[0, 0.0008],[15*train_size, 0.0003], [40*train_size, 0.0001],[100*train_size, 0.000005]],
            #"entropy_schedule": ((0, 0.001), (60*train_size, 0)),

            },

        "cons": {"lr_schedule": [[0, 0.0009],[15*train_size, 0.0003], [40*train_size, 0.0001],[100*train_size, 0.00005]],
                 #"entropy_schedule": ((0, 0.005), (60*train_size, 0)),
                 },

        "quasi-inf-cons": {
            "lr_schedule": [[0, 0.0009],[15*train_size, 0.0003],[40*train_size, 0.0001], [100*train_size, 0.00005]],
            #"entropy_schedule": ((0, 0.005),(20,0.0005), (50*train_size, 0)),
            "model": {
                "custom_model_config": {
                    "actor_moe": {
                        "enabled": True,
                        "mode": "inv_mispricing",
                    },
                },
            },
    },
}},
    "regime":{
        "enabled": False,
        "modes": "all", #"step0" | "fixed_step_fixed_regime" | "fixed_step_different_regimes" | "random_step_fixed_regime" |"random_step_different_regimes" |"fixed_multi_step_different_regimes"  |"random_multi_step_different_regimes"| "all"
        "step0_setup": {
            "known":True,
            "information_regimes":[0.0,0.1,0.3,0.5,0.7,1.0],
            "volatility_regimes":[0.001,0.005,0.01,0.02],
        },
        "fixed_step_fixed_regime_setup":{
            "known":False,
            "step":50,
            "informed_ratio":0.1,
            "volatility":0.02,
        },
        "fixed_step_different_regimes_setup":{
            "known":True,
            "step":50,
            "information_regimes":[0.0,0.01,0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99,1.0],
            "volatility_regimes":[0.001,0.005,0.01,0.02],
        },
        "random_step_fixed_regime_setup":{
            "known":False,
            "random_step_range":(20,80),
            "informed_ratio":0.1,
            "volatility":0.02,
        },
        "random_step_different_regimes_setup":{
            "known":False,
            "random_step_range":(10,90),
            "information_regimes":[0.0,0.01,0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99,1.0],
            "volatility_regimes":[0.001,0.005,0.01,0.02],
        },
        "fixed_multi_step_different_regimes_setup":{
            "known":False,
            "steps":[20,50,80],
            "information_regimes":[0.0,0.01,0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99,1.0],
            "volatility_regimes":[0.001,0.005,0.01,0.02],
        },
        "random_multi_step_different_regimes_setup":{
            "known":False,
            "random_steps_range":(10,90),
            "n_regime_changes":3,
            "information_regimes":[0.0,0.01,0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99,1.0],
            "volatility_regimes":[0.001,0.005,0.01,0.02],
        },
        "all_setup": {
            "known":True,
            "lambda":5/10,
            "information_regimes":[0.0,0.01,0.05,0.1,0.2,0.3,
                                   #0.4,0.5,0.6,0.7,0.8,0.9,
                                   0.95,0.99,1.0],
            "volatility_regimes":[0.001,0.005,0.01,0.02],
        },
    }
}


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def build_traders_args(config: Dict[str, Any] = CONFIG) -> Dict[str, Any]:
    sim = config["simulation"]
    hk = config["hawkes"]
    option_type = config["env"]["option_type"]
    option_strike = config["env"]["option_strike"]

    T = sim["T"]
    n_periods = sim["n_periods"]
    proportion_informed = sim["proportion_informed"]
    
    K = hk["K"]
    R = hk["R"]

    beta_all = np.array(hk["beta_all"], dtype=np.float64)
    w = np.array(hk["w"], dtype=np.float64)

    A_AA = _block_from_norms(*hk["alpha_AA_norms"])     # ask←ask
    A_BB = A_AA.copy()                                  # bid←bid
    A_AB = _block_from_norms(*hk["alpha_AB_norms"])     # ask←bid
    A_BA = A_AB.copy()                                  # bid←ask

    alpha_AA = _alphas_from_block_ogata(A_AA, beta_all, w)
    alpha_BB = _alphas_from_block_ogata(A_BB, beta_all, w)
    alpha_AB = _alphas_from_block_ogata(A_AB, beta_all, w)
    alpha_BA = _alphas_from_block_ogata(A_BA, beta_all, w)

    alpha_all = np.zeros((2 * K, 2 * K, R), dtype=np.float64)
    alpha_all[0:K,   0:K,   :] = alpha_AA
    alpha_all[0:K,   K:2 * K, :] = alpha_AB
    alpha_all[K:2*K, 0:K,     :] = alpha_BA
    alpha_all[K:2*K, K:2 * K, :] = alpha_BB

    mu_ask = np.array(hk["mu_ask"], dtype=np.float64)
    mu_bid = mu_ask.copy()

    eta_ask = np.full(K, hk["eta"], dtype=np.float64)
    eta_bid = np.full(K, hk["eta"], dtype=np.float64)
    zeta_ask = np.full(K, hk["zeta"], dtype=np.float64)
    zeta_bid = np.full(K, hk["zeta"], dtype=np.float64)
    bin_sizes = np.array(hk["bin_sizes"], dtype=np.float64)

    traders_args = dict(
        kernel_type="sum_exp",
        alpha_all=hk["alpha_scale"] * alpha_all,
        beta_all=beta_all,
        mu_ask=mu_ask,
        mu_bid=mu_bid,
        psi=proportion_informed,
        eta_ask=eta_ask,
        eta_bid=eta_bid,
        zeta_ask=zeta_ask,
        zeta_bid=zeta_bid,
        bin_sizes= bin_sizes,
        taker_size_mode = hk["taker_size_mode"],
        fixed_size_bin_edges = hk["fixed_size_bin_edges"],
        fundamental_model=hk["fundamental_model"],
        event_prior_pi=hk["event_prior_pi"],
        event_sigma=hk["event_sigma"],
        option_strike=option_strike,
        option_type=option_type,
        T=T,
    )
    mu = config["env"].get("mu", None)
    if mu is not None:
        traders_args["mu"] = float(mu)
    return traders_args

def build_env_kwargs(
    traders_args: Dict[str, Any],
    config: Dict[str, Any] = CONFIG,
) -> Dict[str, Any]:
    sim = config["simulation"]
    env_cfg = config["env"]
    mm_types = config["mm_types"]
    mm_type_params = config["mm_type_params"]

    K = config["hawkes"]["K"]

    mm_params = {
        mm_id: mm_type_params[mm_type]
        for mm_id, mm_type in mm_types.items()
    }

    env_kwargs = dict(
        traders_args=traders_args,
        mm_params=mm_params,
        number_of_size_bins=K,
        n_agents=env_cfg["n_agents"],
        n_periods=sim["n_periods"],
        proportion_informed=sim["proportion_informed"],
        initial_price=env_cfg["initial_price"],
        rate=env_cfg["rate"],
        sigma=env_cfg["sigma"],
        T=sim["T"],
        inventory_limit=env_cfg["inventory_limit"],
        price_upper_bound=env_cfg["price_upper_bound"],
        price_lower_bound=env_cfg["price_lower_bound"],
        tick_size=env_cfg["tick_size"],
        max_ticks=env_cfg["max_ticks"],
        max_prev_levels=env_cfg["max_prev_levels"],
        max_open_levels=env_cfg["max_open_levels"],
        _use_hawkes_warm_start=env_cfg["_use_hawkes_warm_start"],
        training_gamma=env_cfg["training_gamma"],
        rebate=env_cfg["rebate"],
        post_background_liq=env_cfg["post_background_liq"],
        order_ttl_steps=env_cfg["order_ttl_steps"],
        keep_top_k=env_cfg["keep_top_k"],
        obs_history_len=env_cfg["obs_history_len"],
        regime_cfg=config.get("regime", None),
    )
    return env_kwargs


def build_raw_env_and_spaces(
    env_kwargs: Dict[str, Any],
) -> Tuple[Any, Any, Any, int, int, int]:
    raw_env = PettingZooMarketMakerEnv(**env_kwargs)
    obs_space = raw_env.observation_space(raw_env.possible_agents[0])
    act_space = raw_env.action_space(raw_env.possible_agents[0])
    n_agents = raw_env.env.n_agents
    L_levels = raw_env.env.max_prev_levels
    M_levels = raw_env.env.max_open_levels
    return raw_env, obs_space, act_space, n_agents, L_levels, M_levels


def build_policies(obs_space, act_space, n_agents: int, L_levels: int, M_levels: int, config=CONFIG):
    mm_types = config["mm_types"]
    ppo_cfg = config["ppo"]

    def _sched_to_list(x):
        if x is None:
            return None
        return [list(p) for p in x]

    def _deep_merge(a, b):
        out = dict(a)
        for k, v in (b or {}).items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = _deep_merge(out[k], v)
            else:
                out[k] = v
        return out

    per_policy = ppo_cfg.get("per_policy", {})

    def make_policy_config(policy_id: str):
        base = {
            "model": {
                "custom_model": "mappo_attn",
                "custom_model_config": {
                    "L_levels": L_levels,
                    "M_levels": M_levels,
                    "n_agents": n_agents,
                    "include_regime_obs": bool(config.get("regime", {}).get("enabled", False)),
                "critic_moe": {
                    "enabled": True,
                    "gate_type": "soft",       # "hard" enforces specialization by regime
                    "price_source": "mid",     # "mid" or "last"
                    "deadband": 0.0,           # optional, e.g. 0.01 to avoid flip-flopping near fair value
                    "gate_slope": 10.0,        # only used if gate_type == "soft"
                },
                },
            },

            # defaults (fallbacks) for per-policy tuning:
            "lr_schedule": ppo_cfg.get("lr_schedule", None),
            "entropy_coeff_schedule": _sched_to_list(ppo_cfg.get("entropy_schedule", None)),
            "clip_param": ppo_cfg.get("clip_param", None),
            "vf_clip_param": ppo_cfg.get("vf_clip_param", None),
            "vf_loss_coeff": ppo_cfg.get("vf_loss_coeff", None),
            "kl_target": ppo_cfg.get("kl_target", None),
            "kl_coeff": ppo_cfg.get("kl_coeff", None),

        }

        override = dict(per_policy.get(policy_id, {}))

        # shorthand key
        if "entropy_schedule" in override and "entropy_coeff_schedule" not in override:
            override["entropy_coeff_schedule"] = _sched_to_list(override.pop("entropy_schedule"))
        elif "entropy_coeff_schedule" in override:
            override["entropy_coeff_schedule"] = _sched_to_list(override["entropy_coeff_schedule"])

        return _deep_merge(base, override)

    active_policy_ids = set(mm_types.values())
    policies = {
        p_id: (None, obs_space, act_space, make_policy_config(p_id))
        for p_id in active_policy_ids
    }

    def map_fn(agent_id, *_, **__):
        return f"{mm_types[agent_id]}"

    return policies, map_fn


def register_environment(env_kwargs: Dict[str, Any], config: Dict[str, Any] = CONFIG):
    def env_factory(env_config):
        kwargs = {**env_kwargs, **env_config}
        base_env = PettingZooMarketMakerEnv(**kwargs)
        return ParallelPettingZooEnv(base_env)

    register_env("mm_env", env_factory)
    return env_factory


def build_ppo_config(
    obs_space,
    act_space,
    n_agents: int,
    L_levels: int,
    M_levels: int,
    policies,
    map_fn,
    config: Dict[str, Any] = CONFIG,
) -> PPOConfig:
    ppo = config["ppo"]
    seed = config["seed"]

    cfg = (
        PPOConfig()
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .environment(
            env="mm_env",
            env_config={"seed": seed, "kl_target_schedule": ppo.get("kl_target_schedule")},
        )
        .framework("torch")
        .env_runners(
            num_env_runners=ppo["num_env_runners"],
            num_envs_per_env_runner=ppo["num_envs_per_env_runner"],
            rollout_fragment_length="auto",
            create_env_on_local_worker=True,


            env_to_module_connector=lambda env, spaces, device: SelectiveObsNormalizer(
                multi_agent=True,
                update_stats=True,
                clip_by_value=10.0,
                normalize_state=True,
                normalize_keys=[
                    "inv",
                    "cash",
                    "market_mid",
                    "market_price",
                    "priv_signal",
                    "own_bid_volumes",
                    "own_ask_volumes",
                    "other_bid_liquidity",
                    "other_ask_liquidity",
                ],
                max_update_steps = 2*train_size
            ),
        )
        .training(
            model={
                "custom_model": "mappo_attn",
                "custom_model_config": {
                    "L_levels": L_levels,
                    "M_levels": M_levels,
                    "n_agents": n_agents,
                    "include_regime_obs": bool(config.get("regime", {}).get("enabled", False)),

                    "critic_moe": {
                        "enabled": True,
                        "gate_type": "soft",       # "hard" enforces specialization by regime
                        "price_source": "mid",     # "mid" or "last"
                        "deadband": 0.0,           # optional, e.g. 0.01 to avoid flip-flopping near fair value
                        "gate_slope": 10.0,        # only used if gate_type == "soft"

                        "inv_gate_type": "soft",  # inventory gate type
                        "inv_gate_slope": 1.0,
                        "inv_deadband": 0.0,
                },

                    "actor_moe": {
                        "enabled": True,
                        "mode": "inv_only",   # default for agg/cons
                        "gate_type": "soft",
                        "inv_gate_slope": 1.0,
                        "inv_deadband": 0.0,
                        "mp_gate_slope": 10.0,
                        "mp_deadband": 0.0,
                    },


                },

                # "fcnet_hiddens": [256, 256], # The sizes of the hidden layers
                # "fcnet_activation": "relu",   # Standard activation
                
                "vf_share_layers": False,
                
            },
            gamma=ppo["gamma"],
            use_gae=True,
            lambda_=ppo["lambda_"],
            #lr=ppo["lr"],
            lr_schedule=ppo["lr_schedule"],
            clip_param=ppo["clip_param"],
            grad_clip=ppo["grad_clip"],
            train_batch_size=ppo["train_batch_size"],
            num_sgd_iter=ppo["num_sgd_iter"],
            vf_loss_coeff=ppo["vf_loss_coeff"],
            use_critic=True,
            entropy_coeff_schedule=[list(p) for p in ppo["entropy_schedule"]],
            #entropy_coeff=ppo["entropy_coeff"],
            vf_clip_param=ppo["vf_clip_param"],
            kl_target=ppo["kl_target"],
            kl_coeff=ppo["kl_coeff"],

        )
        .multi_agent(
            policies=policies,
            policy_mapping_fn=map_fn,
            policies_to_train=list(policies.keys()),
            count_steps_by=ppo["count_steps_by"],
        )
        .resources(
            num_gpus=0,
        )
        .reporting(
            min_sample_timesteps_per_iteration= 0#4096,
        )
    )
    cfg = cfg.callbacks(
        CombinedCallbacks
    )

    cfg = cfg.reporting(keep_per_episode_custom_metrics=True)
    
    cfg.sgd_minibatch_size = ppo["sgd_minibatch_size"]
    return cfg


def global_rllib_setup(config: Dict[str, Any] = CONFIG):
    """
    Full wiring for training:
    - sets seeds
    - registers custom model
    - builds traders_args, env_kwargs, raw_env, spaces
    - registers env and builds PPO config

    Returns (cfg, env_kwargs, raw_env, OBS_SPACE, ACT_SPACE, N_AGENTS, L_LEVELS, M_LEVELS, policies, map_fn)
    """
    set_global_seed(config["seed"])

    ray.init(ignore_reinit_error=True, include_dashboard=False)
    ModelCatalog.register_custom_model("mappo_attn", MAPPOCentralized)

    traders_args = build_traders_args(config)
    env_kwargs = build_env_kwargs(traders_args, config)
    raw_env, OBS_SPACE, ACT_SPACE, N_AGENTS, L_LEVELS, M_LEVELS = build_raw_env_and_spaces(env_kwargs)
    policies, map_fn = build_policies(OBS_SPACE, ACT_SPACE, N_AGENTS, L_LEVELS, M_LEVELS, config)
    env_factory = register_environment(env_kwargs, config)
    cfg = build_ppo_config(OBS_SPACE, ACT_SPACE, N_AGENTS, L_LEVELS, M_LEVELS, policies, map_fn, config)

    return cfg, env_kwargs, raw_env, OBS_SPACE, ACT_SPACE, N_AGENTS, L_LEVELS, M_LEVELS, policies, map_fn, env_factory
