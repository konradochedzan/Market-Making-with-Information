import ray
from ray.rllib.algorithms.ppo import PPO
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
from ray.rllib.models import ModelCatalog
from models2 import MAPPOCentralized
#from noOgata_fixedTimeGrid import MarketMakerEnv, PettingZooMarketMakerEnv
from Ogata_fixedTimeGrid import MarketMakerEnv, PettingZooMarketMakerEnv
import numpy as np
import copy
import optuna
import string
from optuna.trial import TrialState

ModelCatalog.register_custom_model("mappo_attn", MAPPOCentralized)

def _wasserstein_1d(x, y, n_quant=256):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2:
        return 0.0

    q = (np.arange(n_quant) + 0.5) / n_quant
    xq = np.quantile(x, q)
    yq = np.quantile(y, q)
    return float(np.mean(np.abs(xq - yq)))

def _ecf_distance(x, y, omegas=None, frequency = 32):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2:
        return 0.0

    if omegas is None:
        omegas = np.linspace(0.2, 3.0, frequency)

    # E[e^{i w X}] = mean(cos) + i mean(sin)
    cx = np.mean(np.cos(np.outer(omegas, x)), axis=1)
    sx = np.mean(np.sin(np.outer(omegas, x)), axis=1)
    cy = np.mean(np.cos(np.outer(omegas, y)), axis=1)
    sy = np.mean(np.sin(np.outer(omegas, y)), axis=1)

    return float(np.mean((cx - cy) ** 2 + (sx - sy) ** 2))

class TradersParamsCalibrator():
    def __init__(self, algo, dictionary_traders_param_ranges, 
                 env_kwargs_fixed, mm_types, do_uninformed = False, include_effective = True, step = 0.1, moments_up_to = 4,
                 n_startup_trials = 30,multivariate = True, 
                 is_ogata = True, market_price_type = "mid"):
        
        self.algo = algo
        self.dictionary_traders_param_ranges = dictionary_traders_param_ranges
        self.include_effective = include_effective
        self.env_kwargs_fixed = env_kwargs_fixed
        self.env_kwargs_fixed['include_effective'] = self.include_effective
        self.mm_types = mm_types
        self.do_uninformed = do_uninformed
        self.tick_size = env_kwargs_fixed.get("tick_size", 0.01)
        self.initial_fundamental = env_kwargs_fixed.get("initial_fundamental", 1)
        self._base_env_kwargs = copy.deepcopy(env_kwargs_fixed)
        self._base_traders_args = copy.deepcopy(env_kwargs_fixed["traders_args"])
        self.best_params_ = None
        self.best_value_ = None
        self.study = None
        self.step = step
        self.moments_up_to = moments_up_to
        self.multivariate = multivariate
        self.n_startup_trials = n_startup_trials
        self.is_ogata = is_ogata
        self.market_price_type = market_price_type

         # quantize ranges to step

        for name, (low, high) in dictionary_traders_param_ranges.items():
            low_c  = np.round(low  / step) * step
            high_c = np.round(high / step) * step
            if high_c < low_c:
                high_c = low_c
            self.dictionary_traders_param_ranges[name] = (float(low_c), float(high_c))
    
        
    def map_fn(self, agent_id, *_, **__):
        return f"{self.mm_types[agent_id]}"

    def create_env(self, env_kwargs):
        env = ParallelPettingZooEnv(PettingZooMarketMakerEnv(**env_kwargs))
        return env
    
    def _unwrap_base_env(self, env):
        """
        Follow .env / .par_env / .unwrapped links until we reach
        the underlying MarketMakerEnv instance.
        """
        base_env = env
        seen = set()

        while True:
            next_env = None
            for attr in ("env", "par_env", "_env", "unwrapped"):
                if hasattr(base_env, attr):
                    cand = getattr(base_env, attr)
                    if cand is not None and cand is not base_env:
                        next_env = cand
                        break

            if next_env is None or id(next_env) in seen:
                break

            seen.add(id(next_env))
            base_env = next_env

        return base_env
    
    def rollout_episode(self, env, max_steps, explore=False):
        obs, infos = env.reset()
        done_all = False
        step = 0

        market_prices = []
        fundamentals = []
        market_mids = []

        while not done_all:
            actions = {}
            for agent_id, agent_obs in obs.items():
                policy_id = self.map_fn(agent_id)
                policy = self.algo.get_policy(policy_id)

                action, _, _ = policy.compute_single_action(
                    agent_obs,
                    explore=explore,
                )
                actions[agent_id] = action

            obs, rewards, terminations, truncations, infos = env.step(actions)

            ref_agent = next(iter(infos.keys()))
            market_prices.append(infos[ref_agent]["market_price"])
            fundamentals.append(infos[ref_agent]["fundamental_price"])
            market_mids.append(infos[ref_agent]["market_mid"])

            done_all = terminations.get("__all__", False) or truncations.get("__all__", False)

            step += 1
            if max_steps is not None and step >= max_steps:
                break

        base_env = self._unwrap_base_env(env)
        
        if self.is_ogata:
            dense_market = np.asarray(base_env.event_market_prices, dtype=float)
            dense_fundamental = np.asarray(base_env.event_fundamental_prices, dtype=float)
            dense_mid = np.asarray(base_env.event_market_mids, dtype=float)
            if dense_market.shape[0] >= 2 and dense_fundamental.shape[0] == dense_market.shape[0] and dense_mid.shape[0] == dense_market.shape[0]:
                market_prices = dense_market
                fundamentals  = dense_fundamental
                market_mids  = dense_mid
            else:
                raise ValueError("In rollout_episode the length of fundamental and market prices series do not equal or dense_market.shape[0] < 2!")
        return {
            "market_prices": np.array(market_prices, dtype=float),
            "fundamentals": np.array(fundamentals, dtype=float),
            "market_mids": np.array(market_mids, dtype=float),
        }
    
    def objective(self, market_prices, fundamentals, informed = 1, moments_up_to = 4):

        market_returns = np.diff(market_prices)/self.tick_size
        fundamental_returns = np.diff(fundamentals)/self.tick_size
        dist = _wasserstein_1d(market_returns, fundamental_returns)
        if informed == 1:
            correlation_returns = np.corrcoef(market_returns, fundamental_returns)[0, 1] # order of ~1 targeted 
            mse_prices = np.mean(((np.asarray(market_prices) - np.asarray(fundamentals)) / self.tick_size) ** 2) # average distance around 0.01 - 0.02 so MSE ~ 0.0001 - 0.0004

            max_difference = np.max(np.abs(market_prices - fundamentals)/self.tick_size) # max should be around couple ticks, around 0.03 should already be quite bad

            objective_value = 0.8*correlation_returns - mse_prices - 0.7*dist - 0.3*(max_difference/5 )** 2
        else:
            raise NotImplementedError("Objective for uninformed traders not implemented yet.")
        return objective_value

    def _build_env_kwargs_for_theta(self, theta_dict):
        """
        Given a dict of scalar parameters (from BO), construct env_kwargs
        with modified traders_args.
        """

        env_kwargs = copy.deepcopy(self.env_kwargs_fixed)
        traders_args = copy.deepcopy(env_kwargs["traders_args"])
        for name, value in theta_dict.items():
            v = float(np.round(value/self.step)*self.step)  # quantise to step 
            if name.endswith("_scale"):
                base_name = name.replace("_scale", "")
                # scale existing vector or scalar
                traders_args[base_name] = np.array(traders_args[base_name]) * v

            elif name == "eta":
                base_name_ask = "eta_ask"
                base_name_bid = "eta_bid"
                traders_args[base_name_ask] = v
                traders_args[base_name_bid] = v


            elif name == "zeta_sc":
                base_name_ask = "zeta_ask"
                base_name_bid = "zeta_bid"
                traders_args[base_name_ask] = np.array(traders_args[base_name_ask]) * v
                traders_args[base_name_bid] = np.array(traders_args[base_name_bid]) * v
            elif name == "zeta":
                zeta_val = float(np.round(v * 10.0, 0))
                for base in ("zeta_ask", "zeta_bid"):
                    cur = traders_args[base]
                    if isinstance(cur, (list, tuple, np.ndarray)):
                        traders_args[base] = np.full_like(np.asarray(cur, dtype=float), zeta_val, dtype=float)
                        traders_args[base] = traders_args[base].tolist()
                    else:
                        traders_args[base] = zeta_val


            elif name == "mu_sc":
                base_name_ask = "mu_ask"
                base_name_bid = "mu_bid"
                traders_args[base_name_ask] = np.array(traders_args[base_name_ask]) * v
                traders_args[base_name_bid] = np.array(traders_args[base_name_bid]) * v
            elif name.startswith("mu_lvl_"):
                base_name_ask = "mu_ask"
                base_name_bid = "mu_bid"
                level = int(name.split("_")[-1])
                traders_args[base_name_ask][level] = v
                traders_args[base_name_bid][level] = v

            elif name == "mu_0":
                base_name_ask = "mu_ask"
                base_name_bid = "mu_bid"
                traders_args[base_name_ask][-1] = v
                traders_args[base_name_bid][-1] = v

            elif name.startswith("mu_d"):
                base_name_ask = "mu_ask"
                base_name_bid = "mu_bid"
                level = int(name.split("_")[1][-1])
                traders_args[base_name_ask][-level-1] = traders_args[base_name_ask][-level] + v
                traders_args[base_name_bid][-level-1] = traders_args[base_name_ask][-level] + v

            elif name == "bin_edge0":
                base_name = "bin_sizes"
                traders_args[base_name][0] = v
            elif name.startswith("bin_d"):
                base_name = "bin_sizes"
                level = int(name.split("_")[1][-1])
                traders_args[base_name][level] = traders_args[base_name][level-1] + v

            else:
                # scalar parameter directly in traders_args
                traders_args[name] = v

        env_kwargs["traders_args"] = traders_args
        return env_kwargs
    
    def denormalize_best_params(self, theta_dict=None):
        """
        Map scale parameters back to actual values for printing.
        Returns a dict with both raw scales and resulting underlying values.
        """
        if theta_dict is None:
            if self.best_params_ is None:
                raise ValueError("No best_params_ stored yet.")
            theta_dict = self.best_params_

        base_env = self._base_env_kwargs
        base_tr = self._base_traders_args

        result = {}

        for name, v in theta_dict.items():
            v = float(np.round(v/self.step)*self.step)  # quantise to step
            if name.endswith("_scale"):
                base_name = name.replace("_scale", "")
                base_val = np.array(base_tr[base_name])
                scaled = base_val * v
                result[name] = v
                result[f"{base_name}"] = scaled


            elif name == "eta":
                base_val_ask = np.array(base_tr["eta_ask"])
                base_val_bid = np.array(base_tr["eta_bid"])
                result[name] = v
                result["eta_ask"] = v
                result["eta_bid"] = v


            elif name == "zeta_sc":
                base_val_ask = np.array(base_tr["zeta_ask"])
                base_val_bid = np.array(base_tr["zeta_bid"])
                scaled_ask = base_val_ask * v
                scaled_bid = base_val_bid * v
                result[name] = v
                result["zeta_ask"] = scaled_ask
                result["zeta_bid"] = scaled_bid
            elif name == "zeta":
                zeta_val = float(np.round(v * 10.0, 0))
                result[name] = zeta_val

                for base in ("zeta_ask", "zeta_bid"):
                    base_val = base_tr[base]
                    if isinstance(base_val, (list, tuple, np.ndarray)):
                        result[base] = np.full_like(np.asarray(base_val, dtype=float), zeta_val, dtype=float)
                        result[base] = result[base].tolist()
                    else:
                        result[base] = zeta_val


            elif name == "mu_sc":
                base_val_ask = np.array(base_tr["mu_ask"])
                base_val_bid = np.array(base_tr["mu_bid"])
                scaled_ask = base_val_ask * v
                scaled_bid = base_val_bid * v
                result[name] = v
                result["mu_ask"] = scaled_ask
                result["mu_bid"] = scaled_bid
            elif name.startswith("mu_lvl_"):
                base_name_ask = "mu_ask"
                base_name_bid = "mu_bid"
                level = int(name.split("_")[-1])
                if result.get(base_name_ask, None) is None:
                    result[base_name_ask] = np.array(base_tr[base_name_ask])
                if result.get(base_name_bid, None) is None:
                    result[base_name_bid] = np.array(base_tr[base_name_bid])
                result[base_name_ask][level] = v
                result[base_name_bid][level] = v

            elif name == "mu_0":
                base_name_ask = "mu_ask"
                base_name_bid = "mu_bid"
                result[f"{base_name_ask}[-1]"] = v
                result[f"{base_name_bid}[-1]"] = v

            elif name.startswith("mu_d"):
                base_name_ask = "mu_ask"
                base_name_bid = "mu_bid"
                level = int(name.split("_")[1][-1])
                edge_val = np.array(base_tr[base_name_ask][-level]) + v
                result[name] = v
                result[f"{base_name_ask}[{-level-1}]"] = edge_val

                edge_val = np.array(base_tr[base_name_bid][-level]) + v
                result[name] = v
                result[f"{base_name_bid}[{-level-1}]"] = edge_val

            
            elif name.startswith("beta_lvl_"):
                base_name = "beta_all"
                if result.get(base_name, None) is None:
                    max_level = max([int(n.split("_")[-1]) for n in theta_dict.keys() if n.startswith("beta_lvl_")])
                    result[base_name] = [0.0] * (max_level+1)
                level = int(name.split("_")[-1])
                result[base_name][level] = v


            elif name == "bin_edge0":
                base_name = "bin_sizes"
                result[name] = v
                result[f"{base_name}[0]"] = v
                
            elif name.startswith("bin_d"):
                base_name = "bin_sizes"
                level = int(name.split("_")[1][-1])
                edge_val = np.array(base_tr[base_name][level-1]) + v
                result[name] = v
                result[f"{base_name}[{level}]"] = edge_val
                
            else:
                # plain scalar traders_args parameter
                base_name = name
                result[name] = v
                result[f"{base_name}"] = v

        return result

    def calibrate(self, num_trials=30, min_episodes = 10, max_episodes = 40, max_steps=None, step = 0.1, 
        study_name="mm_calibration", storage_url=None, load_if_exists=True,):
        """
        Bayesian optimisation of traders parameters using Optuna.
        num_trials    : number of theta evaluations (BO steps)
        num_episodes  : episodes per theta (coarse; you can re-evaluate best later)
        """

        def trial_objective(trial: optuna.Trial) -> float:
            # Sample from prior bounds
            t = trial.number
            if num_trials <=1:
                num_episodes = max_episodes
            elif t < num_trials // 3:
                num_episodes = min_episodes
            elif t < 2 * num_trials // 3 and t >= num_trials // 3:
                num_episodes = (min_episodes + max_episodes) // 2
            else:
                num_episodes = max_episodes

            theta = {}
            for name, (low, high) in self.dictionary_traders_param_ranges.items():

                low_c  = np.round(low  / step) * step # helps with floating point issues
                high_c = np.round(high / step) * step

                if high_c < low_c:
                    high_c = low_c
                    print("Warning: high < low after quantization; adjusting.")

                # Discrete grid at step 0.1
                theta[name] = trial.suggest_float(
                    name,
                    float(low_c),
                    float(high_c),
                    step=step,
                )
            print(theta)
            # Build env kwargs with these parameters
            env_kwargs = self._build_env_kwargs_for_theta(theta)
            env = self.create_env(env_kwargs)

            # Evaluate objective over several episodes
            vals = []
            for _ in range(num_episodes):
                stats = self.rollout_episode(env, max_steps=max_steps, explore=False)
                if self.market_price_type=="market":
                    val = self.objective(
                        stats["market_prices"],
                        stats["fundamentals"],
                        moments_up_to=self.moments_up_to,
                    )
                elif self.market_price_type=="mid":
                    val = self.objective(
                        stats["market_mids"],
                        stats["fundamentals"],
                        moments_up_to=self.moments_up_to,
                    )
                vals.append(val)

            env.close() 

            J_theta = float(np.mean(vals))
            # Optuna minimises by default
            return -J_theta
        
        sampler = optuna.samplers.TPESampler( # there is a little bit more here that we could play with
            multivariate=self.multivariate,      # params are correlated

            n_startup_trials=self.n_startup_trials, # initial random trials to split to good/bad regions, should be: total number of trials>...>= number of params
        )
        if storage_url is not None:
            study = optuna.create_study(
                direction="minimize",
                study_name=study_name,
                storage=storage_url,
                load_if_exists=load_if_exists,
                sampler=sampler,
            )
        else:
            study = optuna.create_study(direction="minimize", sampler=sampler)

        study.optimize(trial_objective, n_trials=num_trials)
        self.study = study
        self.best_params_ = study.best_params
        self.best_value_ = -study.best_value  # flip sign back

        return self.best_params_, self.best_value_
    
    def refine_best(self, min_K =0, K = 5, episodes = 200, max_steps = None, moments_up_to = None, study_name=None, storage_url=None,):
        """
        Re-evaluate best found parameters over more episodes.
        K          : number of episodes
        """
        if moments_up_to is None:
            moments_up_to = self.moments_up_to
        if self.study is None:
            # fallback to stored attributes if not passed explicitly
            if study_name is None:
                study_name = getattr(self, "study_name", None)
            if storage_url is None:
                storage_url = getattr(self, "storage_url", None)

            if study_name is None or storage_url is None:
                raise ValueError(
                    "No study loaded and no (study_name, storage_url) provided. "
                    "Specify them in refine_best(...) or run calibrate(...) first."
                )

            self.study = optuna.load_study(
                study_name=study_name,
                storage=storage_url,
            )

        study = self.study
       
        current_keys = set(self.dictionary_traders_param_ranges.keys())

        completed = [
            t for t in self.study.trials
            if t.state == TrialState.COMPLETE
            and set(t.params.keys()) == current_keys
        ]

        if not completed:
            raise ValueError("No completed trials matching current parameter set.")
        # we minimised -J, so lower value => better J
        completed_sorted = sorted(completed, key=lambda t: t.value)
        top = completed_sorted[min_K:K]
        results = []
        for tr in top:
            theta = {}
            for name, v in tr.params.items():
                val = np.round(v / self.step) * self.step
                theta[name] = val

            env_kwargs = self._build_env_kwargs_for_theta(theta)
            env = self.create_env(env_kwargs)

            vals = []
            for _ in range(episodes):
                stats = self.rollout_episode(env, max_steps=max_steps, explore=False)
                if self.market_price_type=="market":   
                    val = self.objective(
                        stats["market_prices"],
                        stats["fundamentals"],
                        informed=0 if self.do_uninformed else 1,
                        moments_up_to=moments_up_to,
                    )
                elif self.market_price_type=="mid":
                    val = self.objective(
                        stats["market_mids"],
                        stats["fundamentals"],
                        informed=0 if self.do_uninformed else 1,
                        moments_up_to=moments_up_to,
                    )
                vals.append(val)
            env.close()

            J_ref = float(np.mean(vals))
            std_J_ref = float(np.std(vals))
            results.append((theta, J_ref, std_J_ref))
            print(f"For refined params: {theta}, \n refined J: {J_ref}, \n std: {std_J_ref}")

        # sort by refined J descending
        results.sort(key=lambda x: x[1], reverse=True)
        return results
    
    @staticmethod
    def moment_n(data, n, central = False):
        if central:
            mean = np.mean(data)
            return np.mean(np.power(data - mean, n))
        return np.mean(np.power(data, n))