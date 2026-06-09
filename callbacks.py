from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.policy.sample_batch import SampleBatch
from ray.rllib.evaluation.postprocessing import Postprocessing
import numpy as np





def _normalize_kl_target_schedule(schedule):
    """Accept list of (iter, kl_target) or [iter, kl_target]. Return sorted list of (int, float)."""
    if not schedule:
        return []
    pts = []
    for p in schedule:
        if isinstance(p, (list, tuple)) and len(p) == 2:
            try:
                it = int(p[0])
                val = float(p[1])
            except Exception:
                continue
            if it < 0 or (not np.isfinite(val)) or val <= 0.0:
                continue
            pts.append((it, val))
    pts.sort(key=lambda x: x[0])
    # dedup by iteration (keep last)
    ded = {}
    for it, val in pts:
        ded[it] = val
    return sorted(ded.items(), key=lambda x: x[0])


def _piecewise_linear(it, points):
    """Linearly interpolate value from a sorted list of (iteration, value)."""
    if not points:
        return None
    if it <= points[0][0]:
        return float(points[0][1])
    for (i0, v0), (i1, v1) in zip(points[:-1], points[1:]):
        if i0 <= it <= i1:
            if i1 == i0:
                return float(v1)
            f = (it - i0) / (i1 - i0)
            return float(v0 + f * (v1 - v0))
    return float(points[-1][1])


class KLTargetScheduleCallbacks(DefaultCallbacks):
    """Schedule PPO kl_target by training_iteration.

    Schedule is read from:
        algorithm.config["env_config"]["kl_target_schedule"]
    and should be a list like: [[0, 0.08], [10, 0.08], [25, 0.02], ...]
    Works when num_env_runners=0 (local worker only).
    """

    def __init__(self, schedule_key: str = "kl_target_schedule", metric_key: str = "scheduled_kl_target"):
        super().__init__()
        self._schedule_key = schedule_key
        self._metric_key = metric_key
        self._schedule = None
        self._last = None

    def _cfg_dict(self, algorithm):
        cfg = getattr(algorithm, "config", {}) or {}
        if hasattr(cfg, "to_dict"):
            try:
                cfg = cfg.to_dict()
            except Exception:
                pass
        return cfg if isinstance(cfg, dict) else {}

    def _load_schedule_once(self, algorithm):
        if self._schedule is not None:
            return self._schedule

        cfg = self._cfg_dict(algorithm)
        sched = None
        env_cfg = cfg.get("env_config")
        if isinstance(env_cfg, dict):
            sched = env_cfg.get(self._schedule_key)
        if sched is None:
            sched = cfg.get(self._schedule_key)

        self._schedule = _normalize_kl_target_schedule(sched)
        return self._schedule

    @staticmethod
    def _set_policy_target(pol, new_target: float):
        # Common attribute names across RLlib versions.
        for attr in ("kl_target", "_kl_target"):
            if hasattr(pol, attr):
                try:
                    setattr(pol, attr, float(new_target))
                except Exception:
                    pass
        # Some code paths read from config dict.
        try:
            if hasattr(pol, "config") and isinstance(pol.config, dict):
                pol.config["kl_target"] = float(new_target)
        except Exception:
            pass

    @staticmethod
    def _set_algorithm_target(algorithm, new_target: float):
        cfg = getattr(algorithm, "config", None)
        # AlgorithmConfig-style
        if hasattr(cfg, "kl_target"):
            try:
                cfg.kl_target = float(new_target)
                return
            except Exception:
                pass
        # dict-style
        try:
            if isinstance(cfg, dict):
                cfg["kl_target"] = float(new_target)
        except Exception:
            pass

    def _apply_local(self, algorithm, new_target: float):
        # Preferred: local worker policy_map (covers multiagent).
        ws = getattr(algorithm, "workers", None)
        try:
            if callable(ws):
                ws = ws()
        except Exception:
            ws = None

        if ws is not None and hasattr(ws, "local_worker"):
            try:
                lw = ws.local_worker()
                if hasattr(lw, "policy_map"):
                    for _, pol in lw.policy_map.items():
                        self._set_policy_target(pol, new_target)
                    return
            except Exception:
                pass

        # Fallback: use get_policy (default or per-id).
        try:
            cfg = self._cfg_dict(algorithm)
            pids = []
            ma = cfg.get("multiagent")
            if isinstance(ma, dict) and isinstance(ma.get("policies"), dict):
                pids = list(ma["policies"].keys())
            if pids:
                for pid in pids:
                    pol = algorithm.get_policy(pid)
                    if pol is not None:
                        self._set_policy_target(pol, new_target)
            else:
                pol = algorithm.get_policy()
                if pol is not None:
                    self._set_policy_target(pol, new_target)
        except Exception:
            pass

    def on_train_result(self, *, algorithm, result, **kwargs):
        sched = self._load_schedule_once(algorithm)
        if not sched:
            return

        it = result.get("training_iteration", None)

        if it is None:
            it = getattr(algorithm, "training_iteration", None)
        if it is None:
            it = getattr(algorithm, "iteration", None)
        if it is None and hasattr(algorithm, "_iteration"):
            it = getattr(algorithm, "_iteration", None)

        if it is None:
            # Worker global vars fallback
            try:
                lw = algorithm.workers.local_worker()
                gv = getattr(lw, "global_vars", {}) or {}
                it = gv.get("training_iteration", 0)
            except Exception:
                it = 0

        it = int(it)
        new_target = _piecewise_linear(it, sched)
        if new_target is None:
            return
        if self._last is not None and abs(new_target - self._last) <= 1e-12:
            return

        self._set_algorithm_target(algorithm, new_target)
        self._apply_local(algorithm, new_target)

        # Inject into learner_stats so it shows up in your per-policy stats printout,
        # without occupying top-level result["custom_metrics"] (which your script short-circuits on).
        try:
            info = result.get("info", {}) or {}
            learner = info.get("learner", {}) or {}
            if isinstance(learner, dict):
                for pid, pinfo in learner.items():
                    if not isinstance(pinfo, dict):
                        continue
                    # Common layout: pinfo["learner_stats"]
                    if isinstance(pinfo.get("learner_stats"), dict):
                        pinfo["learner_stats"][self._metric_key] = float(new_target)
                        continue
                    # Sometimes nested per tower: pinfo["tower_0"]["learner_stats"]
                    for _, v in pinfo.items():
                        if isinstance(v, dict) and isinstance(v.get("learner_stats"), dict):
                            v["learner_stats"][self._metric_key] = float(new_target)
        except Exception:
            pass

        self._last = float(new_target)
class AdvantageStatsCallbacks(DefaultCallbacks):
    def on_learn_on_batch(self, *, policy, train_batch, result, **kwargs):
        # Try standard PPO key first.
        adv = train_batch.get(Postprocessing.ADVANTAGES)  # == "advantages"
        if adv is None:
            adv = train_batch.get("advantages")

        # Fallback: value_targets - vf_preds (if available).
        if adv is None and Postprocessing.VALUE_TARGETS in train_batch and "vf_preds" in train_batch:
            adv = train_batch[Postprocessing.VALUE_TARGETS] - train_batch["vf_preds"]

        if adv is None:
            # One-time debug so you can see what is actually in the batch.
            if not getattr(policy, "_printed_no_adv_keys", False):
                print("No advantages found. train_batch keys:", list(train_batch.keys()))
                policy._printed_no_adv_keys = True
            return

        adv = np.asarray(adv)
        stats = {
            "adv_mean": float(adv.mean()),
            "adv_std": float(adv.std()),
            "adv_abs_mean": float(np.abs(adv).mean()),
        }

        # Store on the Policy object so the driver callback can read it (works for local learning).
        policy._last_adv_stats = stats

        # Also put into result (harmless if RLlib drops these keys).
        result.update(stats)

    def on_train_result(self, *, algorithm, result, **kwargs):
        learner = result.get("info", {}).get("learner", {})
        if not isinstance(learner, dict):
            return

        for pid, pinfo in learner.items():
            pol = algorithm.get_policy(pid)
            stats = getattr(pol, "_last_adv_stats", None) if pol is not None else None
            if not isinstance(stats, dict):
                continue

            # Find the learner_stats dict (handles both direct and tower_0 nesting).
            learner_stats = None
            if isinstance(pinfo, dict) and "learner_stats" in pinfo:
                learner_stats = pinfo["learner_stats"]
            elif isinstance(pinfo, dict):
                for _, v in pinfo.items():
                    if isinstance(v, dict) and "learner_stats" in v:
                        learner_stats = v["learner_stats"]
                        break

            if isinstance(learner_stats, dict):
                learner_stats.update(stats)


class RewardBreakdownCallbacks(DefaultCallbacks):
    """
    Logs reward breakdown per POLICY (policy_id), not mixed across agents.
    Pulls per-step components from env infos (reward_delta_wealth, etc.).
    """

    @staticmethod
    def _pid_for(episode, agent_id):
        # Newer API: module_for(); older: policy_for()
        if hasattr(episode, "policy_for"):
            return episode.policy_for(agent_id)
        if hasattr(episode, "module_for"):
            return episode.module_for(agent_id)
        return "default_policy"

    @staticmethod
    def _mean(xs):
        return float(np.mean(xs)) if xs else 0.0

    @staticmethod
    def _sum(xs):
        return float(np.sum(xs)) if xs else 0.0

    def on_episode_start(self, *, episode, **kwargs):
        # {policy_id: {name: [values...]}}
        episode.user_data["rw_by_pid"] = {}

    def on_episode_step(self, *, episode, **kwargs):
        for agent_id in episode.get_agents():
            info = episode.last_info_for(agent_id)
            if not info or "reward_delta_wealth" not in info:
                continue

            pid = self._pid_for(episode, agent_id)
            buckets = episode.user_data["rw_by_pid"].setdefault(
                pid,
                {
                    "delta_wealth": [],
                    "running_inv_pen": [],
                    "terminal_inv_pen": [],
                    "reward_unscaled": [],
                    "reward_weighted": [],
                },
            )

            buckets["delta_wealth"].append(float(info["reward_delta_wealth"]))
            buckets["running_inv_pen"].append(float(info.get("reward_running_inv_pen", 0.0)))
            buckets["terminal_inv_pen"].append(float(info.get("reward_terminal_inv_pen", 0.0)))
            buckets["reward_unscaled"].append(float(info.get("reward_reward_unscaled", 0.0)))
            buckets["reward_weighted"].append(float(info.get("reward_weighted", 0.0)))

    def on_episode_end(self, *, episode, **kwargs):
        rw_by_pid = episode.user_data.get("rw_by_pid", {}) or {}

        for pid, b in rw_by_pid.items():
            n = len(b["delta_wealth"])

            # Use base names WITHOUT "_mean" so RLlib adds suffixes consistently.
            # Result keys become e.g. "{pid}__delta_wealth_step_mean", "{pid}__delta_wealth_sum_mean", etc.
            episode.custom_metrics[f"{pid}__n_samples"] = float(n)

            episode.custom_metrics[f"{pid}__delta_wealth_step"] = self._mean(b["delta_wealth"])
            episode.custom_metrics[f"{pid}__delta_wealth_sum"]  = self._sum(b["delta_wealth"])

            episode.custom_metrics[f"{pid}__running_inv_pen_step"] = self._mean(b["running_inv_pen"])
            episode.custom_metrics[f"{pid}__running_inv_pen_sum"]  = self._sum(b["running_inv_pen"])

            # terminal penalty is meaningful as sum (it is only nonzero at terminal step)
            episode.custom_metrics[f"{pid}__terminal_inv_pen_sum"] = self._sum(b["terminal_inv_pen"])

            episode.custom_metrics[f"{pid}__reward_unscaled_step"] = self._mean(b["reward_unscaled"])
            episode.custom_metrics[f"{pid}__reward_unscaled_sum"]  = self._sum(b["reward_unscaled"])

            # This is what you actually fed to RLlib (weight * reward_scaled), summed over (agents of pid × steps)
            episode.custom_metrics[f"{pid}__reward_weighted_sum"] = self._sum(b["reward_weighted"])

class CombinedCallbacks(DefaultCallbacks):
    def __init__(self):
        super().__init__()
        self._adv = AdvantageStatsCallbacks()
        self._rw = RewardBreakdownCallbacks()

        self._kl = KLTargetScheduleCallbacks()
    def on_learn_on_batch(self, *args, **kwargs):
        self._adv.on_learn_on_batch(*args, **kwargs)

    def on_train_result(self, *args, **kwargs):
        self._adv.on_train_result(*args, **kwargs)

        self._kl.on_train_result(*args, **kwargs)
    def on_episode_start(self, *args, **kwargs):
        self._rw.on_episode_start(*args, **kwargs)

    def on_episode_step(self, *args, **kwargs):
        self._rw.on_episode_step(*args, **kwargs)

    def on_episode_end(self, *args, **kwargs):
        self._rw.on_episode_end(*args, **kwargs)


def to_scalar(x, agg="mean"):
    """Convert custom_metrics value to a scalar for printing."""
    if x is None:
        return None
    # already scalar
    if isinstance(x, (int, float, np.floating, np.integer)):
        return float(x)
    # list/tuple/ndarray
    if isinstance(x, (list, tuple, np.ndarray)):
        if len(x) == 0:
            return None
        arr = np.asarray(x, dtype=np.float64)
        if agg == "mean":
            return float(np.mean(arr))
        if agg == "sum":
            return float(np.sum(arr))
        if agg == "last":
            return float(arr[-1])
        return float(np.mean(arr))
    # fallback: try numpy conversion
    try:
        return float(x)
    except Exception:
        return None
def cm_get(custom_m: dict, base: str):
    """
    Works whether RLlib returns:
      - aggregated scalars under base+"_mean"/"_min"/"_max"
      - raw per-episode lists under base
      - or (if you accidentally named metrics with *_mean) base+"_mean_mean"
    """
    if base in custom_m:
        return custom_m[base]
    if f"{base}_mean" in custom_m:
        return custom_m[f"{base}_mean"]
    if f"{base}_mean_mean" in custom_m:
        return custom_m[f"{base}_mean_mean"]
    return None