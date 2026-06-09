import re
import glob
import json
import os
import re
import shutil
import gc
from collections import defaultdict
import numpy as np
import ray
from ray.rllib.algorithms.ppo import PPO
import copy
from setupOgata import *
EPS = 1e-8


def safe_rmtree(path: str, root: str):
    path = os.path.abspath(path)
    root = os.path.abspath(root)
    if not path.startswith(root + os.sep):
        raise ValueError(f"Refusing to delete outside root: {path}")
    shutil.rmtree(path)

def pick_metrics(result: dict, prefer_evaluation: bool) -> dict:
    """
    Returns a metrics dict regardless of whether RLlib reports under:
      - result["env_runners"] (newer layout)
      - result["evaluation"]["sampler_results"] (common old layout)
      - top-level keys (old layout)
    """
    src = result.get("evaluation", result) if prefer_evaluation else result
    if not isinstance(src, dict):
        return {}

    if "env_runners" in src and isinstance(src["env_runners"], dict):
        src = src["env_runners"]
    if "sampler_results" in src and isinstance(src["sampler_results"], dict):
        src = src["sampler_results"]

    return src if isinstance(src, dict) else {}

def _read_jsonl(path: str):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out

def _truncate_jsonl_inplace(path: str, max_iter: int):
    if not os.path.exists(path):
        return
    recs = _read_jsonl(path)
    recs = [r for r in recs if int(r.get("iter", 0)) <= int(max_iter)]
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

def _prune_future_checkpoints(run_dir: str, keep_through_iter: int):
    # Deletes iter_XXXX directories newer than the retained checkpoint.
    for nm in os.listdir(run_dir):
        m = re.fullmatch(r"iter_(\d+)", nm)
        if not m:
            continue
        it = int(m.group(1))
        p = os.path.join(run_dir, nm)
        if it > int(keep_through_iter) and os.path.isdir(p):
            safe_rmtree(p, run_dir)


def _raise_if_fresh_run_would_reuse_existing(run_dir: str):
    if os.path.exists(run_dir):
        raise FileExistsError(
            f"Fresh training would reuse existing artifacts in {run_dir}. "
            "Use overwrite_existing=True to replace them or resume_existing=True to continue."
        )

def _init_metric_dicts(policies_dict):
    pids = list(policies_dict.keys())
    return dict(
        training_entropy={pid: [] for pid in pids},
        training_mean_rewards={pid: [] for pid in pids},
        training_vf_losses={pid: [] for pid in pids},
        training_policy_losses={pid: [] for pid in pids},
        training_vf_exaplained_vars={pid: [] for pid in pids},
        training_total_losses={pid: [] for pid in pids},
        training_dw_sums={pid: [] for pid in pids},
        training_run_pen_sums={pid: [] for pid in pids},
        training_term_pen_sums={pid: [] for pid in pids},
        training_adv_means={pid: [] for pid in pids},
        training_adv_stds={pid: [] for pid in pids},
        training_adv_abs_means={pid: [] for pid in pids},
        training_kl={pid: [] for pid in pids},
    )

def _truncate_metric_dicts(metrics: dict, keep_len: int):
    for name, d in metrics.items():
        if not isinstance(d, dict):
            continue
        for pid, arr in d.items():
            if isinstance(arr, list):
                d[pid] = arr[:keep_len]

def _save_training_history(path: str, metrics: dict, last_iter: int):
    payload = {"last_iter": int(last_iter), "metrics": metrics}
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, path)

def _load_training_history(path: str, policies_dict, fallback_log_path: str = None):
    metrics = _init_metric_dicts(policies_dict)

    if os.path.exists(path):
        with open(path, "r") as f:
            payload = json.load(f)
        loaded = payload.get("metrics", {})
        # merge loaded -> metrics (keep current policy keys)
        for k, d in loaded.items():
            if k in metrics and isinstance(d, dict):
                for pid in metrics[k].keys():
                    if pid in d and isinstance(d[pid], list):
                        metrics[k][pid] = d[pid]
        last_iter = int(payload.get("last_iter", 0))
        return metrics, last_iter

    # fallback: if you have an old run_log, at least reconstruct rewards history
    last_iter = 0
    if fallback_log_path and os.path.exists(fallback_log_path):
        recs = _read_jsonl(fallback_log_path)
        recs.sort(key=lambda r: int(r.get("iter", 0)))
        # global reward was logged -> copy into every policy list (your plotting expects that)
        for r in recs:
            it = int(r.get("iter", 0))
            rew = r.get("episode_reward_mean", None)
            if rew is None:
                continue
            for pid in metrics["training_mean_rewards"].keys():
                metrics["training_mean_rewards"][pid].append(rew)
            last_iter = max(last_iter, it)

    return metrics, last_iter

def _get_lifetime_agent_steps_from_result(result: dict):
    # works across layouts
    er = result.get("env_runners", {}) or {}
    return (
        result.get("num_agent_steps_sampled_lifetime")
        or er.get("num_agent_steps_sampled_lifetime")
        or result.get("num_agent_steps_trained_lifetime")
        or er.get("num_agent_steps_trained_lifetime")
    )

def _sync_global_vars(algo, training_iteration: int, timestep: int):
    # Make sure per-policy PiecewiseSchedule uses the correct global timestep after resume.
    # Also expose training_iteration to anything that reads worker.global_vars.
    try:
        def _set(w):
            w.set_global_vars({"timestep": int(timestep), "training_iteration": int(training_iteration)})
        algo.workers.foreach_worker(_set)
    except Exception as e:
        print(f"[WARN] could not set global vars on workers: {e}")

    # Also set algorithm iteration counter if it exists (covers many callback patterns).
    if hasattr(algo, "_iteration"):
        try:
            algo._iteration = int(training_iteration)
        except Exception:
            pass

def _force_algo_iteration(algo, it: int):
    it = int(it)

    # Common RLlib attribute names across versions
    for attr in ("_iteration", "iteration", "training_iteration"):
        if hasattr(algo, attr):
            try:
                setattr(algo, attr, it)
            except Exception:
                pass

    # Some versions keep counters here
    if hasattr(algo, "_counters") and isinstance(getattr(algo, "_counters"), dict):
        try:
            algo._counters["training_iteration"] = it
        except Exception:
            pass

import math
import numpy as np
import matplotlib.pyplot as plt


def evaluate_policies_many_paths(
    algo,
    env_factory,
    mm_types,
    n_paths: int = 100,
    base_seed: int = 10_000,
    psi_round: int = 3,
    compute_regime_pnl: bool = True,
):
    """
    In a multi-agent-per-policy setup, the episode-level quantity for a policy is:
        average terminal wealth across all agents using that policy in that episode.

    Also computes the same distribution statistics for terminal CASH and terminal INVENTORY
    (episode-level averages per policy, same aggregation as wealth).

    Additional tracked metrics (per policy):
      - Sharpe ratio (terminal value distribution)
      - skewness (terminal value distribution)
      - average spread posted FROM ACTIONS (two-sided only) in ticks and in price units
      - average posted volume at each spread level (ask/bid) FROM ACTIONS
      - average cancel rate per open-level index (ask/bid) FROM ACTIONS
      - average inventory and average absolute inventory (time-averaged over all steps)
      - terminal distributions of inventory and cash

    Returns
    -------
    stats : dict
        {policy_id: {...}}
    policy_episode_returns : dict
        {policy_id: [episode_wealth_avg_1, ...]}  (per-episode, per-policy)
    extras : dict
        Additional raw series/arrays for plotting and deeper analysis.
    """

    episode_regime_switch_count = []
    episode_regime_unique_psi = []
    episode_regime_unique_sig = []

    def _unwrap_base_env(eval_env):
        base = eval_env
        for attr in ("par_env", "env", "unwrapped"):
            if hasattr(base, attr):
                base = getattr(base, attr)
        if hasattr(base, "unwrapped"):
            base = base.unwrapped
        return base

    def _best_bid_ask_excluding(orderBook, exclude_mm: str):
        mprice = float(orderBook.marketPrice)

        # best bid
        if getattr(orderBook, "openBids", None):
            best_bid = None
            for p in sorted(orderBook.openBids.keys(), reverse=True):
                qty_other = sum(q for mm_id, q in orderBook.openBids[p] if mm_id != exclude_mm)
                if qty_other > 0:
                    best_bid = float(p)
                    break
            if best_bid is None:
                best_bid = float(max(orderBook.openBids.keys()))
        else:
            best_bid = mprice

        # best ask
        if getattr(orderBook, "openAsks", None):
            best_ask = None
            for p in sorted(orderBook.openAsks.keys()):
                qty_other = sum(q for mm_id, q in orderBook.openAsks[p] if mm_id != exclude_mm)
                if qty_other > 0:
                    best_ask = float(p)
                    break
            if best_ask is None:
                best_ask = float(min(orderBook.openAsks.keys()))
        else:
            best_ask = mprice

        return best_bid, best_ask

    def _skewness_sample(x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        n = int(x.size)
        if n < 3:
            return 0.0
        mu = float(x.mean())
        y = x - mu
        m2 = float(np.mean(y * y))
        if m2 <= 0.0:
            return 0.0
        m3 = float(np.mean(y * y * y))
        g1 = m3 / (m2 ** 1.5)
        return float(np.sqrt(n * (n - 1)) / (n - 2) * g1)

    def _summ_stats(arr: np.ndarray):
        arr = np.asarray(arr, dtype=float)
        if arr.size == 0:
            return None
        out = {
            "n_paths": int(arr.size),
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "min": float(arr.min()),
            "max": float(arr.max()),
            "p5": float(np.percentile(arr, 5)),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "skew": float(_skewness_sample(arr)) if arr.size >= 3 else 0.0,
        }
        return out

    def _summ_vector_stats(arrs):
        if not arrs:
            return None

        flat = [np.asarray(a, dtype=float).ravel() for a in arrs]
        max_len = max(int(a.size) for a in flat)
        if max_len <= 0:
            return {
                "count": int(len(flat)),
                "mean": np.zeros(0, dtype=float),
                "std": np.zeros(0, dtype=float),
                "min": np.zeros(0, dtype=float),
                "max": np.zeros(0, dtype=float),
            }

        mat = np.full((len(flat), max_len), np.nan, dtype=float)
        for i, arr in enumerate(flat):
            if arr.size > 0:
                mat[i, : arr.size] = arr

        return {
            "count": int(len(flat)),
            "mean": np.nanmean(mat, axis=0),
            "std": np.nanstd(mat, axis=0, ddof=1) if len(flat) > 1 else np.zeros(max_len, dtype=float),
            "min": np.nanmin(mat, axis=0),
            "max": np.nanmax(mat, axis=0),
        }

    def _bucket_label(x, ndigits):
        try:
            val = float(x)
        except Exception:
            return "nan"
        if not np.isfinite(val):
            return "nan"
        s = f"{val:.{ndigits}f}".rstrip("0").rstrip(".")
        return s if s else "0"

    def _rounded_or_none(x, ndigits):
        try:
            val = float(x)
        except Exception:
            return None
        if not np.isfinite(val):
            return None
        return float(round(val, ndigits))

    def _regime_bucket_from_info(info):
        mode = str(info.get("regime_mode", ""))
        known = bool(round(float(info.get("regime_known", 0.0))))
        psi_val = _rounded_or_none(info.get("regime_informed_ratio", np.nan), psi_round)
        sigma_val = _rounded_or_none(info.get("regime_sigma", np.nan), 6)
        psi_label = _bucket_label(info.get("regime_informed_ratio", np.nan), psi_round)
        sigma_label = _bucket_label(info.get("regime_sigma", np.nan), 6)
        key = f"mode={mode}|known={int(known)}|psi={psi_label}|sigma={sigma_label}"
        meta = {
            "regime_mode": mode,
            "regime_known": bool(known),
            "regime_informed_ratio": psi_val,
            "regime_sigma": sigma_val,
            "psi_bucket": psi_label,
            "sigma_bucket": sigma_label,
        }
        return key, meta

    inv_mispricing_bucket_order = ("neg_under", "neg_over", "pos_under", "pos_over")
    inv_mispricing_bucket_meta_map = {
        "neg_under": {"inventory_sign": "neg", "mispricing_sign": "under"},
        "neg_over": {"inventory_sign": "neg", "mispricing_sign": "over"},
        "pos_under": {"inventory_sign": "pos", "mispricing_sign": "under"},
        "pos_over": {"inventory_sign": "pos", "mispricing_sign": "over"},
    }

    def _coerce_finite_float(x, default: float = 0.0) -> float:
        try:
            val = float(x)
        except Exception:
            return float(default)
        return float(val) if np.isfinite(val) else float(default)

    def _inv_mispricing_bucket_from_values(inventory, true_mispricing):
        inv_val = _coerce_finite_float(inventory, 0.0)
        mispricing_val = _coerce_finite_float(true_mispricing, 0.0)
        inv_sign = "pos" if inv_val > 0.0 else "neg"
        mispricing_sign = "over" if mispricing_val > 0.0 else "under"
        bucket_label = f"{inv_sign}_{mispricing_sign}"
        meta = {
            "bucket_label": bucket_label,
            "inventory_sign": inv_sign,
            "mispricing_sign": mispricing_sign,
        }
        return bucket_label, meta

    def _new_spread_bucket():
        return {
            "decision_count": 0,
            "quote_any_count": 0,
            "quote_two_sided_count": 0,
            "spread_ticks": [],
            "spread_price": [],
            "ask_offset_ticks": [],
            "bid_offset_ticks": [],
            "ask_half_spread": [],
            "bid_half_spread": [],
            "ask_size": [],
            "bid_size": [],
        }

    def _quote_prices_from_action(base, ask_spread: int, bid_spread: int):
        ob = base.orderBook
        mid = ob.marketMid if ob.marketMid is not None else ob.marketPrice
        mid = float(mid)
        tick = float(getattr(base, "tick_size", 1.0))

        canon = base._canon if hasattr(base, "_canon") else (lambda z: float(z))

        closest_ask = canon(math.ceil(mid / tick) * tick)
        closest_bid = canon(math.floor(mid / tick) * tick)

        ask_price = canon(closest_ask + float(ask_spread) * tick)
        bid_price = canon(closest_bid - float(bid_spread) * tick)

        if hasattr(base, "price_lower_bound") and hasattr(base, "price_upper_bound"):
            lo = float(base.price_lower_bound)
            hi = float(base.price_upper_bound)
            ask_price = float(np.clip(ask_price, lo, hi))
            bid_price = float(np.clip(bid_price, lo, hi))

        return float(ask_price), float(bid_price)

    def _liq_price_for_inv(base, aid: str, inv: float) -> float:
        if hasattr(base, "_best_bid_ask_excluding"):
            best_bid, best_ask = base._best_bid_ask_excluding(aid)
        else:
            best_bid, best_ask = _best_bid_ask_excluding(base.orderBook, aid)

        if inv > 0:
            return float(best_bid)
        if inv < 0:
            return float(best_ask)
        return float(base.orderBook.marketPrice)

    # unique policy ids
    policy_ids = sorted(set(mm_types.values()))

    # per-policy per-episode series (EACH EPISODE CONTRIBUTES ONE NUMBER PER POLICY)
    policy_episode_wealth = {pid: [] for pid in policy_ids}          # terminal wealth avg across agents of policy
    policy_episode_return = {pid: [] for pid in policy_ids}          # (terminal wealth avg - initial wealth avg)
    policy_episode_cash = {pid: [] for pid in policy_ids}            # terminal cash avg across agents of policy
    policy_episode_inventory = {pid: [] for pid in policy_ids}       # terminal inventory avg across agents of policy
    policy_episode_final_reward = {pid: [] for pid in policy_ids}    # terminal reward avg across agents of policy
    policy_episode_cumulative_reward_weighted = {pid: [] for pid in policy_ids}
    policy_episode_cumulative_reward_scaled = {pid: [] for pid in policy_ids}
    policy_episode_cumulative_reward_unscaled = {pid: [] for pid in policy_ids}
    policy_episode_cumulative_delta_wealth = {pid: [] for pid in policy_ids}
    policy_episode_cumulative_running_inv_pen = {pid: [] for pid in policy_ids}
    policy_episode_cumulative_terminal_inv_pen = {pid: [] for pid in policy_ids}

    # --- regime-conditioned episode series (per policy, keyed by rounded psi) ---
    # each entry holds a list over episodes: one number per episode per (policy, psi_bin)
    policy_episode_pnl_by_psi = {pid: {} for pid in policy_ids}
    policy_episode_pnlrate_by_psi = {pid: {} for pid in policy_ids}

    # how much time was spent in each psi bin (episode-level list; shared across policies)
    episode_time_by_psi = {}

    # per-policy action/time aggregates
    decision_count = {pid: 0 for pid in policy_ids}
    quote_any_count = {pid: 0 for pid in policy_ids}
    quote_two_sided_count = {pid: 0 for pid in policy_ids}

    # spreads from actions (two-sided only)
    spread_ticks_sum = {pid: 0.0 for pid in policy_ids}   # ticks, not price units
    spread_ticks_count = {pid: 0 for pid in policy_ids}
    spread_price_sum = {pid: 0.0 for pid in policy_ids}   # price units
    spread_price_count = {pid: 0 for pid in policy_ids}

    # per-side posted sizes/spreads (conditional on posting that side)
    ask_offset_ticks_sum = {pid: 0.0 for pid in policy_ids}   # ask_spread in ticks
    ask_offset_count = {pid: 0 for pid in policy_ids}
    bid_offset_ticks_sum = {pid: 0.0 for pid in policy_ids}   # bid_spread in ticks
    bid_offset_count = {pid: 0 for pid in policy_ids}

    ask_size_sum = {pid: 0.0 for pid in policy_ids}
    ask_size_count = {pid: 0 for pid in policy_ids}
    bid_size_sum = {pid: 0.0 for pid in policy_ids}
    bid_size_count = {pid: 0 for pid in policy_ids}

    # half-spreads relative to mid (from action-implied prices)
    ask_half_spread_sum = {pid: 0.0 for pid in policy_ids}   # price units
    ask_half_spread_count = {pid: 0 for pid in policy_ids}
    bid_half_spread_sum = {pid: 0.0 for pid in policy_ids}   # price units
    bid_half_spread_count = {pid: 0 for pid in policy_ids}

    # inventory time averages (measured after each step)
    inv_sum = {pid: 0.0 for pid in policy_ids}
    inv_abs_sum = {pid: 0.0 for pid in policy_ids}
    inv_count = {pid: 0 for pid in policy_ids}

    # per-level metrics (allocated lazily once we know dims)
    ask_vol_by_level = {}
    bid_vol_by_level = {}
    ask_post_count_by_level = {}
    bid_post_count_by_level = {}
    cancel_ask_sum_by_level = {}
    cancel_bid_sum_by_level = {}

    # generic summaries extracted from env infos
    policy_info_scalar_values = {pid: defaultdict(list) for pid in policy_ids}
    policy_info_vector_values = {pid: defaultdict(list) for pid in policy_ids}
    policy_info_categorical_counts = {pid: defaultdict(lambda: defaultdict(int)) for pid in policy_ids}
    policy_info_object_examples = {pid: {} for pid in policy_ids}
    policy_info_object_counts = {pid: defaultdict(int) for pid in policy_ids}
    policy_info_field_counts = {pid: defaultdict(int) for pid in policy_ids}

    # regime-conditioned step wealth change / quoting behavior
    policy_regime_delta_wealth = {pid: defaultdict(list) for pid in policy_ids}
    policy_regime_spread_buckets = {pid: {} for pid in policy_ids}
    policy_regime_bucket_meta = {pid: {} for pid in policy_ids}

    # volume-by-spread vectors conditioned on current informed ratio bucket
    policy_psi_ask_vol_by_level = {pid: {} for pid in policy_ids}
    policy_psi_bid_vol_by_level = {pid: {} for pid in policy_ids}
    policy_psi_ask_post_count_by_level = {pid: {} for pid in policy_ids}
    policy_psi_bid_post_count_by_level = {pid: {} for pid in policy_ids}
    policy_inv_mispricing_behavior_buckets = {pid: {} for pid in policy_ids}
    policy_inv_mispricing_bucket_meta = {pid: {} for pid in policy_ids}
    policy_inv_mispricing_state_change_values = {
        pid: defaultdict(lambda: defaultdict(list)) for pid in policy_ids
    }
    policy_inv_mispricing_ask_vol_by_level = {pid: {} for pid in policy_ids}
    policy_inv_mispricing_bid_vol_by_level = {pid: {} for pid in policy_ids}
    policy_inv_mispricing_ask_post_count_by_level = {pid: {} for pid in policy_ids}
    policy_inv_mispricing_bid_post_count_by_level = {pid: {} for pid in policy_ids}

    def _max_ticks_from_base(base, act_dict):
        max_ticks = int(getattr(base, "max_ticks", 0) or 0)
        if max_ticks <= 0:
            max_ticks = int(max(
                int(act_dict.get("ask_spread", 0)),
                int(act_dict.get("bid_spread", 0)),
                0,
            ) + 1)
        return max_ticks

    def _ensure_level_arrays(pid: str, base, act_dict):
        if pid in ask_vol_by_level:
            return

        max_ticks = _max_ticks_from_base(base, act_dict)
        max_open_levels = int(getattr(base, "max_open_levels", 0) or 0)

        if max_open_levels <= 0:
            ca = np.asarray(act_dict.get("cancel_ask_mask", []))
            cb = np.asarray(act_dict.get("cancel_bid_mask", []))
            max_open_levels = int(max(ca.size, cb.size, 0))

        ask_vol_by_level[pid] = np.zeros(max_ticks, dtype=float)
        bid_vol_by_level[pid] = np.zeros(max_ticks, dtype=float)
        ask_post_count_by_level[pid] = np.zeros(max_ticks, dtype=int)
        bid_post_count_by_level[pid] = np.zeros(max_ticks, dtype=int)

        cancel_ask_sum_by_level[pid] = np.zeros(max_open_levels, dtype=float)
        cancel_bid_sum_by_level[pid] = np.zeros(max_open_levels, dtype=float)

    def _ensure_regime_spread_bucket(pid: str, reg_key: str):
        if reg_key not in policy_regime_spread_buckets[pid]:
            policy_regime_spread_buckets[pid][reg_key] = _new_spread_bucket()
        return policy_regime_spread_buckets[pid][reg_key]

    def _ensure_psi_level_arrays(pid: str, psi_label: str, base, act_dict):
        if psi_label in policy_psi_ask_vol_by_level[pid]:
            return

        max_ticks = _max_ticks_from_base(base, act_dict)

        policy_psi_ask_vol_by_level[pid][psi_label] = np.zeros(max_ticks, dtype=float)
        policy_psi_bid_vol_by_level[pid][psi_label] = np.zeros(max_ticks, dtype=float)
        policy_psi_ask_post_count_by_level[pid][psi_label] = np.zeros(max_ticks, dtype=int)
        policy_psi_bid_post_count_by_level[pid][psi_label] = np.zeros(max_ticks, dtype=int)

    def _ensure_inv_mispricing_behavior_bucket(pid: str, bucket_label: str):
        if bucket_label not in policy_inv_mispricing_behavior_buckets[pid]:
            policy_inv_mispricing_behavior_buckets[pid][bucket_label] = _new_spread_bucket()
        return policy_inv_mispricing_behavior_buckets[pid][bucket_label]

    def _ensure_inv_mispricing_level_arrays(pid: str, bucket_label: str, base, act_dict):
        if bucket_label in policy_inv_mispricing_ask_vol_by_level[pid]:
            return

        max_ticks = _max_ticks_from_base(base, act_dict)
        policy_inv_mispricing_ask_vol_by_level[pid][bucket_label] = np.zeros(max_ticks, dtype=float)
        policy_inv_mispricing_bid_vol_by_level[pid][bucket_label] = np.zeros(max_ticks, dtype=float)
        policy_inv_mispricing_ask_post_count_by_level[pid][bucket_label] = np.zeros(max_ticks, dtype=int)
        policy_inv_mispricing_bid_post_count_by_level[pid][bucket_label] = np.zeros(max_ticks, dtype=int)

    def _record_info_value(pid: str, field: str, value):
        policy_info_field_counts[pid][field] += 1

        if value is None:
            policy_info_categorical_counts[pid][field]["None"] += 1
            return

        if isinstance(value, (str, bytes)):
            policy_info_categorical_counts[pid][field][str(value)] += 1
            return

        if isinstance(value, (bool, np.bool_, int, float, np.integer, np.floating)):
            val = float(value)
            if np.isfinite(val):
                policy_info_scalar_values[pid][field].append(val)
            else:
                policy_info_categorical_counts[pid][field][str(value)] += 1
            return

        try:
            arr = np.asarray(value)
        except Exception:
            arr = None

        if arr is not None and arr.dtype.kind in "biuf":
            if arr.ndim == 0:
                val = float(arr)
                if np.isfinite(val):
                    policy_info_scalar_values[pid][field].append(val)
                else:
                    policy_info_categorical_counts[pid][field][str(value)] += 1
                return

            if arr.ndim == 1:
                policy_info_vector_values[pid][field].append(np.asarray(arr, dtype=float).ravel())
                return

        if field not in policy_info_object_examples[pid]:
            policy_info_object_examples[pid][field] = copy.deepcopy(value)
        policy_info_object_counts[pid][field] += 1

    for ep in range(n_paths):
        seed = base_seed + ep

        eval_env = env_factory({"seed": seed})
        reset_out = eval_env.reset(seed=seed)
        if isinstance(reset_out, tuple) and len(reset_out) == 2:
            obs, infos = reset_out
        else:
            obs, infos = reset_out, {}

        base = _unwrap_base_env(eval_env)
        tick = float(getattr(base, "tick_size", 1.0))

        # --- initial wealth per agent (for Sharpe on returns)
        init_wealth_agents = {}
        mm_names = getattr(base, "mms_names", None)
        if mm_names is None:
            mm_names = list(getattr(base, "mms", {}).keys())

        for aid in mm_names:
            if aid == "mm_background":
                continue
            if aid not in mm_types:
                continue
            mm = base.mms[aid]
            inv0 = float(mm.inventory)
            cash0 = float(mm.cash)
            p0 = _liq_price_for_inv(base, aid, inv0)
            init_wealth_agents[aid] = cash0 + inv0 * p0

        episode_agent_cumulative_reward_weighted = {aid: 0.0 for aid in init_wealth_agents.keys()}
        episode_agent_cumulative_reward_scaled = {aid: 0.0 for aid in init_wealth_agents.keys()}
        episode_agent_cumulative_reward_unscaled = {aid: 0.0 for aid in init_wealth_agents.keys()}
        episode_agent_cumulative_delta_wealth = {aid: 0.0 for aid in init_wealth_agents.keys()}
        episode_agent_cumulative_running_inv_pen = {aid: 0.0 for aid in init_wealth_agents.keys()}
        episode_agent_cumulative_terminal_inv_pen = {aid: 0.0 for aid in init_wealth_agents.keys()}

        done_all = False
        guard_steps = 0

        while not done_all:
            actions = {}
            decision_mid = base.orderBook.marketMid if base.orderBook.marketMid is not None else base.orderBook.marketPrice
            decision_mid = float(decision_mid)
            if hasattr(base, "fundamental_price_history") and len(base.fundamental_price_history) > 0:
                decision_fundamental = float(base.fundamental_price_history[-1])
            else:
                decision_fundamental = float(decision_mid)

            # collect action-based metrics BEFORE stepping (beginning-of-step reference)
            for aid, ob in obs.items():
                pol_id = mm_types[aid]
                out = algo.compute_single_action(ob, explore=False, policy_id=pol_id)
                act = out[0] if isinstance(out, (tuple, list)) else out
                decision_inventory = float(base.mms[aid].inventory) if aid in getattr(base, "mms", {}) else 0.0
                decision_true_mispricing = float(decision_mid - decision_fundamental)
                inv_mispricing_bucket, inv_mispricing_meta = _inv_mispricing_bucket_from_values(
                    decision_inventory,
                    decision_true_mispricing,
                )

                a = {
                    "ask_spread":      int(act["ask_spread"]),
                    "bid_spread":      int(act["bid_spread"]),
                    "ask_size":        int(act["ask_size"]),
                    "bid_size":        int(act["bid_size"]),
                    "mid_at_decision": float(decision_mid),
                    "fundamental_price_at_decision": float(decision_fundamental),
                    "inventory_at_decision": float(decision_inventory),
                    "true_mispricing_at_decision": float(decision_true_mispricing),
                    "inv_mispricing_bucket": str(inv_mispricing_bucket),
                    #"cancel_ask_mask": np.asarray(act["cancel_ask_mask"], dtype=np.int8),
                    #"cancel_bid_mask": np.asarray(act["cancel_bid_mask"], dtype=np.int8),
                }
                actions[aid] = a
                policy_inv_mispricing_bucket_meta[pol_id][inv_mispricing_bucket] = dict(inv_mispricing_meta)

                decision_count[pol_id] += 1
                _ensure_level_arrays(pol_id, base, a)

                ask_sp = a["ask_spread"]
                bid_sp = a["bid_spread"]
                ask_sz = a["ask_size"]
                bid_sz = a["bid_size"]
                """
                # cancel intent rates per open-level index (mean per decision)
                ca = np.asarray(a["cancel_ask_mask"], dtype=float).ravel()
                cb = np.asarray(a["cancel_bid_mask"], dtype=float).ravel()
                Lca = min(ca.size, cancel_ask_sum_by_level[pol_id].size)
                Lcb = min(cb.size, cancel_bid_sum_by_level[pol_id].size)
                if Lca > 0:
                    cancel_ask_sum_by_level[pol_id][:Lca] += ca[:Lca]
                if Lcb > 0:
                    cancel_bid_sum_by_level[pol_id][:Lcb] += cb[:Lcb]
                """
                # posted volumes by chosen spread level (from actions)
                if 0 <= ask_sp < ask_vol_by_level[pol_id].size and ask_sz > 0:
                    ask_vol_by_level[pol_id][ask_sp] += float(ask_sz)
                    ask_post_count_by_level[pol_id][ask_sp] += 1
                if 0 <= bid_sp < bid_vol_by_level[pol_id].size and bid_sz > 0:
                    bid_vol_by_level[pol_id][bid_sp] += float(bid_sz)
                    bid_post_count_by_level[pol_id][bid_sp] += 1

                # quote frequency + sizes
                if ask_sz > 0 or bid_sz > 0:
                    quote_any_count[pol_id] += 1
                if ask_sz > 0 and bid_sz > 0:
                    quote_two_sided_count[pol_id] += 1

                if ask_sz > 0:
                    ask_size_sum[pol_id] += float(ask_sz)
                    ask_size_count[pol_id] += 1
                    ask_offset_ticks_sum[pol_id] += float(ask_sp)
                    ask_offset_count[pol_id] += 1

                if bid_sz > 0:
                    bid_size_sum[pol_id] += float(bid_sz)
                    bid_size_count[pol_id] += 1
                    bid_offset_ticks_sum[pol_id] += float(bid_sp)
                    bid_offset_count[pol_id] += 1

                # action-implied prices and mid at decision time (for spreads/half-spreads)
                mid = float(decision_mid)
                ask_p, bid_p = _quote_prices_from_action(base, ask_sp, bid_sp)
                a["ask_price"] = float(ask_p)
                a["bid_price"] = float(bid_p)

                # half-spreads (side-conditional)
                if ask_sz > 0:
                    ask_half_spread_sum[pol_id] += float(ask_p - mid)
                    ask_half_spread_count[pol_id] += 1
                if bid_sz > 0:
                    bid_half_spread_sum[pol_id] += float(mid - bid_p)
                    bid_half_spread_count[pol_id] += 1

                # full spread (two-sided only)
                if ask_sz > 0 and bid_sz > 0:
                    spread_ticks_sum[pol_id] += float(ask_sp + bid_sp)  # ticks
                    spread_ticks_count[pol_id] += 1

                    spread_price_sum[pol_id] += float(ask_p - bid_p)    # price units
                    spread_price_count[pol_id] += 1

            obs, rews, terms, truncs, infos = eval_env.step(actions)
            done_all = bool(terms.get("__all__", False) or truncs.get("__all__", False))

            # inventory time-averages AFTER stepping
            mm_names_now = getattr(base, "mms_names", None)
            if mm_names_now is None:
                mm_names_now = list(getattr(base, "mms", {}).keys())
            for aid in mm_names_now:
                if aid == "mm_background":
                    continue
                if aid not in mm_types:
                    continue
                mm = base.mms[aid]
                pid = mm_types[aid]
                inv = float(mm.inventory)
                inv_sum[pid] += inv
                inv_abs_sum[pid] += abs(inv)
                inv_count[pid] += 1

            # info-based summaries and regime-conditioned action metrics
            for aid, info in infos.items():
                if aid == "__all__" or aid not in mm_types:
                    continue

                pid = mm_types[aid]
                act = actions.get(aid, {})
                reg_key, reg_meta = _regime_bucket_from_info(info)
                inv_mispricing_bucket = str(act.get("inv_mispricing_bucket", "neg_under"))
                policy_regime_bucket_meta[pid][reg_key] = reg_meta

                for field, value in info.items():
                    _record_info_value(pid, field, value)

                episode_agent_cumulative_reward_weighted[aid] += float(
                    rews.get(aid, info.get("reward_weighted", 0.0))
                )
                episode_agent_cumulative_reward_scaled[aid] += float(info.get("reward_reward_scaled", 0.0))
                episode_agent_cumulative_reward_unscaled[aid] += float(info.get("reward_reward_unscaled", 0.0))
                episode_agent_cumulative_delta_wealth[aid] += float(info.get("reward_delta_wealth", 0.0))
                episode_agent_cumulative_running_inv_pen[aid] += float(info.get("reward_running_inv_pen", 0.0))
                episode_agent_cumulative_terminal_inv_pen[aid] += float(info.get("reward_terminal_inv_pen", 0.0))

                if "reward_delta_wealth" in info:
                    policy_regime_delta_wealth[pid][reg_key].append(float(info["reward_delta_wealth"]))

                ask_sp = int(act.get("ask_spread", 0))
                bid_sp = int(act.get("bid_spread", 0))
                ask_sz = int(act.get("ask_size", 0))
                bid_sz = int(act.get("bid_size", 0))
                mid = float(act.get("mid_at_decision", info.get("market_mid", 0.0) or 0.0))
                ask_p = float(act.get("ask_price", mid))
                bid_p = float(act.get("bid_price", mid))

                def _record_bucket_action_metrics(bucket_ref):
                    bucket_ref["decision_count"] += 1
                    if ask_sz > 0 or bid_sz > 0:
                        bucket_ref["quote_any_count"] += 1
                    if ask_sz > 0 and bid_sz > 0:
                        bucket_ref["quote_two_sided_count"] += 1

                    if ask_sz > 0:
                        bucket_ref["ask_offset_ticks"].append(float(ask_sp))
                        bucket_ref["ask_size"].append(float(ask_sz))
                        bucket_ref["ask_half_spread"].append(float(ask_p - mid))
                    if bid_sz > 0:
                        bucket_ref["bid_offset_ticks"].append(float(bid_sp))
                        bucket_ref["bid_size"].append(float(bid_sz))
                        bucket_ref["bid_half_spread"].append(float(mid - bid_p))
                    if ask_sz > 0 and bid_sz > 0:
                        bucket_ref["spread_ticks"].append(float(ask_sp + bid_sp))
                        bucket_ref["spread_price"].append(float(ask_p - bid_p))

                _record_bucket_action_metrics(_ensure_regime_spread_bucket(pid, reg_key))
                _record_bucket_action_metrics(_ensure_inv_mispricing_behavior_bucket(pid, inv_mispricing_bucket))

                psi_label = reg_meta["psi_bucket"]
                _ensure_psi_level_arrays(pid, psi_label, base, act)
                _ensure_inv_mispricing_level_arrays(pid, inv_mispricing_bucket, base, act)

                if ask_sz > 0:
                    if 0 <= ask_sp < policy_psi_ask_vol_by_level[pid][psi_label].size:
                        policy_psi_ask_vol_by_level[pid][psi_label][ask_sp] += float(ask_sz)
                        policy_psi_ask_post_count_by_level[pid][psi_label][ask_sp] += 1
                    if 0 <= ask_sp < policy_inv_mispricing_ask_vol_by_level[pid][inv_mispricing_bucket].size:
                        policy_inv_mispricing_ask_vol_by_level[pid][inv_mispricing_bucket][ask_sp] += float(ask_sz)
                        policy_inv_mispricing_ask_post_count_by_level[pid][inv_mispricing_bucket][ask_sp] += 1
                if bid_sz > 0:
                    if 0 <= bid_sp < policy_psi_bid_vol_by_level[pid][psi_label].size:
                        policy_psi_bid_vol_by_level[pid][psi_label][bid_sp] += float(bid_sz)
                        policy_psi_bid_post_count_by_level[pid][psi_label][bid_sp] += 1
                    if 0 <= bid_sp < policy_inv_mispricing_bid_vol_by_level[pid][inv_mispricing_bucket].size:
                        policy_inv_mispricing_bid_vol_by_level[pid][inv_mispricing_bucket][bid_sp] += float(bid_sz)
                        policy_inv_mispricing_bid_post_count_by_level[pid][inv_mispricing_bucket][bid_sp] += 1

                bucket_state_values = policy_inv_mispricing_state_change_values[pid][inv_mispricing_bucket]
                if "reward_delta_inventory" in info:
                    bucket_state_values["delta_inventory"].append(float(info["reward_delta_inventory"]))
                if "reward_delta_cash" in info:
                    bucket_state_values["delta_cash"].append(float(info["reward_delta_cash"]))
                if "reward_delta_wealth" in info:
                    bucket_state_values["delta_wealth"].append(float(info["reward_delta_wealth"]))
                bucket_state_values["reward_scaled"].append(float(info.get("reward_reward_scaled", 0.0)))

            guard_steps += 1
            if guard_steps > 10_000:
                raise RuntimeError(f"Guard triggered in episode {ep}")
        
        applied = getattr(base, "_regime_applied_events", [])
        avg_switches = max(0, len(applied) - 1)
        psi_set = sorted({round(float(x[1]), psi_round) for x in applied})
        sig_set = sorted({round(float(x[2]), 6) for x in applied})

        episode_regime_switch_count.append(avg_switches)
        episode_regime_unique_psi.append(psi_set)
        episode_regime_unique_sig.append(sig_set)

        # ---------- terminal wealth/cash/inventory per agent ----------
        final_wealth_agents = {}
        final_cash_agents = {}
        final_inv_agents = {}
        final_reward_agents = {}

        mm_names = getattr(base, "mms_names", None)
        if mm_names is None:
            mm_names = list(getattr(base, "mms", {}).keys())

        for aid in mm_names:
            if aid == "mm_background":
                continue
            if aid not in mm_types:
                continue

            mm = base.mms[aid]
            inv = float(mm.inventory)
            cash = float(mm.cash)
            p = _liq_price_for_inv(base, aid, inv)
            wealth = cash + inv * p

            final_wealth_agents[aid] = float(wealth)
            final_cash_agents[aid] = float(cash)
            final_inv_agents[aid] = float(inv)
            if aid in infos and "reward_reward_scaled" in infos[aid]:
                final_reward_agents[aid] = float(infos[aid]["reward_reward_scaled"])
        # ---------- regime-conditioned PnL attribution (event-time, not step-time) ----------
        if compute_regime_pnl:
            if not hasattr(base, "pnl_by_informed_ratio_from_events"):
                raise AttributeError(
                    "Base env missing pnl_by_informed_ratio_from_events(). "
                    "Add event_regime_psi logging + extractor to Ogata_fixedTimeGrid.py."
                )

            pnl_by_psi_agent, time_by_psi = base.pnl_by_informed_ratio_from_events(psi_round=psi_round)

            # store time exposure (episode-level)
            for psi_k, dt in time_by_psi.items():
                episode_time_by_psi.setdefault(psi_k, []).append(float(dt))

            # aggregate per policy: average across agents using that policy (ONE number per (policy, psi) per episode)
            for pid in policy_ids:
                aids = [aid for aid in final_wealth_agents.keys() if mm_types[aid] == pid]
                if len(aids) == 0:
                    continue

                for psi_k, dt in time_by_psi.items():
                    avg_pnl = float(np.mean([pnl_by_psi_agent.get(aid, {}).get(psi_k, 0.0) for aid in aids]))
                    policy_episode_pnl_by_psi[pid].setdefault(psi_k, []).append(avg_pnl)

                    rate = avg_pnl / float(dt) if float(dt) > 0 else 0.0
                    policy_episode_pnlrate_by_psi[pid].setdefault(psi_k, []).append(float(rate))

        # ---------- aggregate to policy: ONE NUMBER PER POLICY PER EPISODE ----------
        per_policy_sum_w = {pid: 0.0 for pid in policy_ids}
        per_policy_sum_w0 = {pid: 0.0 for pid in policy_ids}
        per_policy_sum_cash = {pid: 0.0 for pid in policy_ids}
        per_policy_sum_inv = {pid: 0.0 for pid in policy_ids}
        per_policy_sum_final_reward = {pid: 0.0 for pid in policy_ids}
        per_policy_sum_cum_reward_weighted = {pid: 0.0 for pid in policy_ids}
        per_policy_sum_cum_reward_scaled = {pid: 0.0 for pid in policy_ids}
        per_policy_sum_cum_reward_unscaled = {pid: 0.0 for pid in policy_ids}
        per_policy_sum_cum_delta_wealth = {pid: 0.0 for pid in policy_ids}
        per_policy_sum_cum_running_inv_pen = {pid: 0.0 for pid in policy_ids}
        per_policy_sum_cum_terminal_inv_pen = {pid: 0.0 for pid in policy_ids}
        per_policy_count = {pid: 0 for pid in policy_ids}

        for aid in final_wealth_agents.keys():
            pid = mm_types[aid]
            per_policy_sum_w[pid] += float(final_wealth_agents[aid])
            per_policy_sum_w0[pid] += float(init_wealth_agents.get(aid, 0.0))
            per_policy_sum_cash[pid] += float(final_cash_agents[aid])
            per_policy_sum_inv[pid] += float(final_inv_agents[aid])
            per_policy_sum_final_reward[pid] += float(final_reward_agents.get(aid, 0.0))
            per_policy_sum_cum_reward_weighted[pid] += float(episode_agent_cumulative_reward_weighted.get(aid, 0.0))
            per_policy_sum_cum_reward_scaled[pid] += float(episode_agent_cumulative_reward_scaled.get(aid, 0.0))
            per_policy_sum_cum_reward_unscaled[pid] += float(episode_agent_cumulative_reward_unscaled.get(aid, 0.0))
            per_policy_sum_cum_delta_wealth[pid] += float(episode_agent_cumulative_delta_wealth.get(aid, 0.0))
            per_policy_sum_cum_running_inv_pen[pid] += float(episode_agent_cumulative_running_inv_pen.get(aid, 0.0))
            per_policy_sum_cum_terminal_inv_pen[pid] += float(episode_agent_cumulative_terminal_inv_pen.get(aid, 0.0))
            per_policy_count[pid] += 1

        for pid in policy_ids:
            if per_policy_count[pid] > 0:
                avg_wT = per_policy_sum_w[pid] / per_policy_count[pid]
                avg_w0 = per_policy_sum_w0[pid] / per_policy_count[pid]
                avg_cashT = per_policy_sum_cash[pid] / per_policy_count[pid]
                avg_invT = per_policy_sum_inv[pid] / per_policy_count[pid]
                avg_final_reward = per_policy_sum_final_reward[pid] / per_policy_count[pid]
                avg_cum_reward_weighted = per_policy_sum_cum_reward_weighted[pid] / per_policy_count[pid]
                avg_cum_reward_scaled = per_policy_sum_cum_reward_scaled[pid] / per_policy_count[pid]
                avg_cum_reward_unscaled = per_policy_sum_cum_reward_unscaled[pid] / per_policy_count[pid]
                avg_cum_delta_wealth = per_policy_sum_cum_delta_wealth[pid] / per_policy_count[pid]
                avg_cum_running_inv_pen = per_policy_sum_cum_running_inv_pen[pid] / per_policy_count[pid]
                avg_cum_terminal_inv_pen = per_policy_sum_cum_terminal_inv_pen[pid] / per_policy_count[pid]

                policy_episode_wealth[pid].append(float(avg_wT))
                policy_episode_return[pid].append(float(avg_wT - avg_w0))
                policy_episode_cash[pid].append(float(avg_cashT))
                policy_episode_inventory[pid].append(float(avg_invT))
                policy_episode_final_reward[pid].append(float(avg_final_reward))
                policy_episode_cumulative_reward_weighted[pid].append(float(avg_cum_reward_weighted))
                policy_episode_cumulative_reward_scaled[pid].append(float(avg_cum_reward_scaled))
                policy_episode_cumulative_reward_unscaled[pid].append(float(avg_cum_reward_unscaled))
                policy_episode_cumulative_delta_wealth[pid].append(float(avg_cum_delta_wealth))
                policy_episode_cumulative_running_inv_pen[pid].append(float(avg_cum_running_inv_pen))
                policy_episode_cumulative_terminal_inv_pen[pid].append(float(avg_cum_terminal_inv_pen))

    # ---------- summary stats ----------
    stats = {}
    for pid in policy_ids:
        w = np.asarray(policy_episode_wealth[pid], dtype=float)
        r = np.asarray(policy_episode_return[pid], dtype=float)
        c = np.asarray(policy_episode_cash[pid], dtype=float)
        invT = np.asarray(policy_episode_inventory[pid], dtype=float)
        fr = np.asarray(policy_episode_final_reward[pid], dtype=float)
        crw = np.asarray(policy_episode_cumulative_reward_weighted[pid], dtype=float)
        crs = np.asarray(policy_episode_cumulative_reward_scaled[pid], dtype=float)
        cru = np.asarray(policy_episode_cumulative_reward_unscaled[pid], dtype=float)
        cdw = np.asarray(policy_episode_cumulative_delta_wealth[pid], dtype=float)
        crip = np.asarray(policy_episode_cumulative_running_inv_pen[pid], dtype=float)
        ctip = np.asarray(policy_episode_cumulative_terminal_inv_pen[pid], dtype=float)

        if w.size == 0:
            continue

        w_stats = _summ_stats(w)
        c_stats = _summ_stats(c)
        inv_stats = _summ_stats(invT)
        fr_stats = _summ_stats(fr) if fr.size > 0 else None
        crw_stats = _summ_stats(crw) if crw.size > 0 else None
        crs_stats = _summ_stats(crs) if crs.size > 0 else None
        cru_stats = _summ_stats(cru) if cru.size > 0 else None
        cdw_stats = _summ_stats(cdw) if cdw.size > 0 else None
        crip_stats = _summ_stats(crip) if crip.size > 0 else None
        ctip_stats = _summ_stats(ctip) if ctip.size > 0 else None

        # Sharpe on RETURNS only (not a distribution property)
        r_mean = float(r.mean()) if r.size > 0 else 0.0
        r_std = float(r.std(ddof=1)) if r.size > 1 else 0.0
        sharpe = float(r_mean / r_std) if r_std > 0 else 0.0

        # action/time averages
        dcnt = int(decision_count[pid])
        invcnt = int(inv_count[pid])

        avg_spread_ticks = float(spread_ticks_sum[pid] / spread_ticks_count[pid]) if spread_ticks_count[pid] > 0 else 0.0
        avg_spread_price = float(spread_price_sum[pid] / spread_price_count[pid]) if spread_price_count[pid] > 0 else 0.0

        avg_ask_offset_ticks = float(ask_offset_ticks_sum[pid] / ask_offset_count[pid]) if ask_offset_count[pid] > 0 else 0.0
        avg_bid_offset_ticks = float(bid_offset_ticks_sum[pid] / bid_offset_count[pid]) if bid_offset_count[pid] > 0 else 0.0

        avg_ask_size = float(ask_size_sum[pid] / ask_size_count[pid]) if ask_size_count[pid] > 0 else 0.0
        avg_bid_size = float(bid_size_sum[pid] / bid_size_count[pid]) if bid_size_count[pid] > 0 else 0.0

        quote_rate_any = float(quote_any_count[pid] / dcnt) if dcnt > 0 else 0.0
        quote_rate_two_sided = float(quote_two_sided_count[pid] / dcnt) if dcnt > 0 else 0.0

        avg_inv = float(inv_sum[pid] / invcnt) if invcnt > 0 else 0.0
        avg_abs_inv = float(inv_abs_sum[pid] / invcnt) if invcnt > 0 else 0.0

        avg_ask_half_spread = float(ask_half_spread_sum[pid] / ask_half_spread_count[pid]) if ask_half_spread_count[pid] > 0 else 0.0
        avg_bid_half_spread = float(bid_half_spread_sum[pid] / bid_half_spread_count[pid]) if bid_half_spread_count[pid] > 0 else 0.0
        
        ask_avg_vol_given_post_by_level = {}
        bid_avg_vol_given_post_by_level = {}
        sums = np.asarray(bid_vol_by_level[pid], dtype=float)
        cnts = np.asarray(bid_post_count_by_level[pid], dtype=float)
        avg = np.divide(sums, cnts, out=np.zeros_like(sums), where=cnts > 0)
        bid_avg_vol_given_post_by_level[pid] = avg
        sums = np.asarray(ask_vol_by_level[pid], dtype=float)
        cnts = np.asarray(ask_post_count_by_level[pid], dtype=float)
        avg = np.divide(sums, cnts, out=np.zeros_like(sums), where=cnts > 0)
        ask_avg_vol_given_post_by_level[pid] = avg

        # flatten wealth/cash/inventory stats with prefixes (same fields as wealth)
        stats[pid] = {
            # wealth distribution stats (per-episode, per-policy)
            "n_paths": w_stats["n_paths"],
            "mean": w_stats["mean"],
            "std": w_stats["std"],
            "min": w_stats["min"],
            "max": w_stats["max"],
            "p5": w_stats["p5"],
            "p50": w_stats["p50"],
            "p95": w_stats["p95"],
            "skew_wealth": w_stats["skew"],

            # cash distribution stats (per-episode, per-policy)
            "cash_mean": c_stats["mean"],
            "cash_std": c_stats["std"],
            "cash_min": c_stats["min"],
            "cash_max": c_stats["max"],
            "cash_p5": c_stats["p5"],
            "cash_p50": c_stats["p50"],
            "cash_p95": c_stats["p95"],
            "cash_skew": c_stats["skew"],

            # inventory distribution stats (per-episode, per-policy)
            "inv_mean": inv_stats["mean"],
            "inv_std": inv_stats["std"],
            "inv_min": inv_stats["min"],
            "inv_max": inv_stats["max"],
            "inv_p5": inv_stats["p5"],
            "inv_p50": inv_stats["p50"],
            "inv_p95": inv_stats["p95"],
            "inv_skew": inv_stats["skew"],

            # terminal reward distribution stats (per-episode, per-policy)
            "final_reward_mean": fr_stats["mean"] if fr_stats is not None else 0.0,
            "final_reward_std": fr_stats["std"] if fr_stats is not None else 0.0,
            "final_reward_min": fr_stats["min"] if fr_stats is not None else 0.0,
            "final_reward_max": fr_stats["max"] if fr_stats is not None else 0.0,
            "final_reward_p5": fr_stats["p5"] if fr_stats is not None else 0.0,
            "final_reward_p50": fr_stats["p50"] if fr_stats is not None else 0.0,
            "final_reward_p95": fr_stats["p95"] if fr_stats is not None else 0.0,
            "final_reward_skew": fr_stats["skew"] if fr_stats is not None else 0.0,

            # cumulative reward / reward decomposition stats (per-episode, per-policy)
            "cumulative_reward_weighted_mean": crw_stats["mean"] if crw_stats is not None else 0.0,
            "cumulative_reward_weighted_std": crw_stats["std"] if crw_stats is not None else 0.0,
            "cumulative_reward_weighted_min": crw_stats["min"] if crw_stats is not None else 0.0,
            "cumulative_reward_weighted_max": crw_stats["max"] if crw_stats is not None else 0.0,
            "cumulative_reward_weighted_p5": crw_stats["p5"] if crw_stats is not None else 0.0,
            "cumulative_reward_weighted_p50": crw_stats["p50"] if crw_stats is not None else 0.0,
            "cumulative_reward_weighted_p95": crw_stats["p95"] if crw_stats is not None else 0.0,
            "cumulative_reward_weighted_skew": crw_stats["skew"] if crw_stats is not None else 0.0,

            "cumulative_reward_scaled_mean": crs_stats["mean"] if crs_stats is not None else 0.0,
            "cumulative_reward_scaled_std": crs_stats["std"] if crs_stats is not None else 0.0,
            "cumulative_reward_scaled_min": crs_stats["min"] if crs_stats is not None else 0.0,
            "cumulative_reward_scaled_max": crs_stats["max"] if crs_stats is not None else 0.0,
            "cumulative_reward_scaled_p5": crs_stats["p5"] if crs_stats is not None else 0.0,
            "cumulative_reward_scaled_p50": crs_stats["p50"] if crs_stats is not None else 0.0,
            "cumulative_reward_scaled_p95": crs_stats["p95"] if crs_stats is not None else 0.0,
            "cumulative_reward_scaled_skew": crs_stats["skew"] if crs_stats is not None else 0.0,

            "cumulative_reward_unscaled_mean": cru_stats["mean"] if cru_stats is not None else 0.0,
            "cumulative_reward_unscaled_std": cru_stats["std"] if cru_stats is not None else 0.0,
            "cumulative_reward_unscaled_min": cru_stats["min"] if cru_stats is not None else 0.0,
            "cumulative_reward_unscaled_max": cru_stats["max"] if cru_stats is not None else 0.0,
            "cumulative_reward_unscaled_p5": cru_stats["p5"] if cru_stats is not None else 0.0,
            "cumulative_reward_unscaled_p50": cru_stats["p50"] if cru_stats is not None else 0.0,
            "cumulative_reward_unscaled_p95": cru_stats["p95"] if cru_stats is not None else 0.0,
            "cumulative_reward_unscaled_skew": cru_stats["skew"] if cru_stats is not None else 0.0,

            "cumulative_delta_wealth_mean": cdw_stats["mean"] if cdw_stats is not None else 0.0,
            "cumulative_delta_wealth_std": cdw_stats["std"] if cdw_stats is not None else 0.0,
            "cumulative_delta_wealth_min": cdw_stats["min"] if cdw_stats is not None else 0.0,
            "cumulative_delta_wealth_max": cdw_stats["max"] if cdw_stats is not None else 0.0,
            "cumulative_delta_wealth_p5": cdw_stats["p5"] if cdw_stats is not None else 0.0,
            "cumulative_delta_wealth_p50": cdw_stats["p50"] if cdw_stats is not None else 0.0,
            "cumulative_delta_wealth_p95": cdw_stats["p95"] if cdw_stats is not None else 0.0,
            "cumulative_delta_wealth_skew": cdw_stats["skew"] if cdw_stats is not None else 0.0,

            "cumulative_running_inv_pen_mean": crip_stats["mean"] if crip_stats is not None else 0.0,
            "cumulative_running_inv_pen_std": crip_stats["std"] if crip_stats is not None else 0.0,
            "cumulative_running_inv_pen_min": crip_stats["min"] if crip_stats is not None else 0.0,
            "cumulative_running_inv_pen_max": crip_stats["max"] if crip_stats is not None else 0.0,
            "cumulative_running_inv_pen_p5": crip_stats["p5"] if crip_stats is not None else 0.0,
            "cumulative_running_inv_pen_p50": crip_stats["p50"] if crip_stats is not None else 0.0,
            "cumulative_running_inv_pen_p95": crip_stats["p95"] if crip_stats is not None else 0.0,
            "cumulative_running_inv_pen_skew": crip_stats["skew"] if crip_stats is not None else 0.0,

            "cumulative_terminal_inv_pen_mean": ctip_stats["mean"] if ctip_stats is not None else 0.0,
            "cumulative_terminal_inv_pen_std": ctip_stats["std"] if ctip_stats is not None else 0.0,
            "cumulative_terminal_inv_pen_min": ctip_stats["min"] if ctip_stats is not None else 0.0,
            "cumulative_terminal_inv_pen_max": ctip_stats["max"] if ctip_stats is not None else 0.0,
            "cumulative_terminal_inv_pen_p5": ctip_stats["p5"] if ctip_stats is not None else 0.0,
            "cumulative_terminal_inv_pen_p50": ctip_stats["p50"] if ctip_stats is not None else 0.0,
            "cumulative_terminal_inv_pen_p95": ctip_stats["p95"] if ctip_stats is not None else 0.0,
            "cumulative_terminal_inv_pen_skew": ctip_stats["skew"] if ctip_stats is not None else 0.0,

            # Sharpe on RETURNS only (per-episode, per-policy)
            "return_mean": r_mean,
            "return_std": r_std,
            "sharpe": sharpe,

            # action-based quoting behavior
            "avg_spread_posted_ticks": avg_spread_ticks,                    # mean(ask_spread+bid_spread), two-sided only
            "avg_spread_posted_price": avg_spread_price,                    # mean(ask_price-bid_price), two-sided only
            "avg_ask_offset_ticks": avg_ask_offset_ticks,                   # mean ask_spread | ask posted
            "avg_bid_offset_ticks": avg_bid_offset_ticks,                   # mean bid_spread | bid posted
            "avg_ask_size_posted": avg_ask_size,
            "avg_bid_size_posted": avg_bid_size,
            "quote_rate_any_side": quote_rate_any,
            "quote_rate_two_sided": quote_rate_two_sided,

            # half-spreads relative to mid (mean, side-conditional)
            "avg_ask_half_spread": avg_ask_half_spread,                     # price units
            "avg_bid_half_spread": avg_bid_half_spread,                     # price units
            "avg_ask_half_spread_ticks": (avg_ask_half_spread / tick) if tick > 0 else 0.0,
            "avg_bid_half_spread_ticks": (avg_bid_half_spread / tick) if tick > 0 else 0.0,

            # inventory behavior (time-averaged, post-step state)
            "avg_inventory": avg_inv,
            "avg_abs_inventory": avg_abs_inv,

            "ask_avg_vol_given_post_by_level": ask_avg_vol_given_post_by_level,
            "bid_avg_vol_given_post_by_level": bid_avg_vol_given_post_by_level,
        }

    def _spread_bucket_summary(bucket, tick_size):
        out = {
            "decision_count": int(bucket["decision_count"]),
            "quote_count_any_side": int(bucket["quote_any_count"]),
            "quote_count_two_sided": int(bucket["quote_two_sided_count"]),
            "quote_rate_any_side": float(bucket["quote_any_count"] / bucket["decision_count"]) if bucket["decision_count"] > 0 else 0.0,
            "quote_rate_two_sided": float(bucket["quote_two_sided_count"] / bucket["decision_count"]) if bucket["decision_count"] > 0 else 0.0,
        }

        metric_map = {
            "spread_ticks": "spread_ticks",
            "spread_price": "spread_price",
            "ask_offset_ticks": "ask_offset_ticks",
            "bid_offset_ticks": "bid_offset_ticks",
            "ask_half_spread": "ask_half_spread",
            "bid_half_spread": "bid_half_spread",
            "ask_size": "ask_size",
            "bid_size": "bid_size",
        }
        for src_key, out_key in metric_map.items():
            arr = np.asarray(bucket[src_key], dtype=float)
            st = _summ_stats(arr) if arr.size > 0 else None
            out[f"{out_key}_stats"] = st
            out[f"avg_{out_key}"] = float(st["mean"]) if st is not None else 0.0

        out["avg_ask_half_spread_ticks"] = (
            out["avg_ask_half_spread"] / tick_size if tick_size > 0 else 0.0
        )
        out["avg_bid_half_spread_ticks"] = (
            out["avg_bid_half_spread"] / tick_size if tick_size > 0 else 0.0
        )
        return out

    policy_regime_pnl_stats = {
        pid: {psi_k: _summ_stats(np.asarray(vals, dtype=float))
            for psi_k, vals in policy_episode_pnl_by_psi[pid].items()}
        for pid in policy_ids
    }
    policy_regime_pnlrate_stats = {
        pid: {psi_k: _summ_stats(np.asarray(vals, dtype=float))
            for psi_k, vals in policy_episode_pnlrate_by_psi[pid].items()}
        for pid in policy_ids
    }
    policy_info_scalar_stats = {
        pid: {
            field: _summ_stats(np.asarray(vals, dtype=float))
            for field, vals in policy_info_scalar_values[pid].items()
            if len(vals) > 0
        }
        for pid in policy_ids
    }
    policy_info_vector_stats = {
        pid: {
            field: _summ_vector_stats(vals)
            for field, vals in policy_info_vector_values[pid].items()
            if len(vals) > 0
        }
        for pid in policy_ids
    }
    policy_info_categorical_counts_out = {
        pid: {field: dict(counts) for field, counts in policy_info_categorical_counts[pid].items()}
        for pid in policy_ids
    }
    policy_info_object_examples_out = {
        pid: dict(policy_info_object_examples[pid])
        for pid in policy_ids
    }
    policy_info_object_counts_out = {
        pid: dict(policy_info_object_counts[pid])
        for pid in policy_ids
    }
    policy_info_field_counts_out = {
        pid: dict(policy_info_field_counts[pid])
        for pid in policy_ids
    }
    policy_regime_step_wealth_change_stats = {
        pid: {
            reg_key: {
                **dict(policy_regime_bucket_meta[pid].get(reg_key, {})),
                "step_wealth_change_stats": _summ_stats(np.asarray(vals, dtype=float)),
            }
            for reg_key, vals in policy_regime_delta_wealth[pid].items()
            if len(vals) > 0
        }
        for pid in policy_ids
    }
    policy_regime_spread_stats = {
        pid: {
            reg_key: {
                **dict(policy_regime_bucket_meta[pid].get(reg_key, {})),
                **_spread_bucket_summary(bucket, tick),
            }
            for reg_key, bucket in policy_regime_spread_buckets[pid].items()
        }
        for pid in policy_ids
    }
    policy_psi_ask_avg_vol_by_level = {pid: {} for pid in policy_ids}
    policy_psi_bid_avg_vol_by_level = {pid: {} for pid in policy_ids}
    for pid in policy_ids:
        for psi_label, sums in policy_psi_ask_vol_by_level[pid].items():
            cnts = np.asarray(policy_psi_ask_post_count_by_level[pid][psi_label], dtype=float)
            avg = np.divide(np.asarray(sums, dtype=float), cnts, out=np.zeros_like(np.asarray(sums, dtype=float)), where=cnts > 0)
            policy_psi_ask_avg_vol_by_level[pid][psi_label] = {
                "regime_informed_ratio": None if psi_label == "nan" else float(psi_label),
                "avg_vol_by_level": avg,
                "post_count_by_level": cnts.astype(int),
            }
        for psi_label, sums in policy_psi_bid_vol_by_level[pid].items():
            cnts = np.asarray(policy_psi_bid_post_count_by_level[pid][psi_label], dtype=float)
            avg = np.divide(np.asarray(sums, dtype=float), cnts, out=np.zeros_like(np.asarray(sums, dtype=float)), where=cnts > 0)
            policy_psi_bid_avg_vol_by_level[pid][psi_label] = {
                "regime_informed_ratio": None if psi_label == "nan" else float(psi_label),
                "avg_vol_by_level": avg,
                "post_count_by_level": cnts.astype(int),
            }
    policy_inv_mispricing_behavior_stats = {pid: {} for pid in policy_ids}
    policy_inv_mispricing_state_change_stats = {pid: {} for pid in policy_ids}
    policy_inv_mispricing_ask_avg_vol_by_level = {pid: {} for pid in policy_ids}
    policy_inv_mispricing_bid_avg_vol_by_level = {pid: {} for pid in policy_ids}
    state_change_metric_names = ("delta_inventory", "delta_cash", "delta_wealth", "reward_scaled")
    for pid in policy_ids:
        default_len = max(
            int(ask_vol_by_level[pid].size) if pid in ask_vol_by_level else 0,
            int(bid_vol_by_level[pid].size) if pid in bid_vol_by_level else 0,
        )
        zero_float = np.zeros(default_len, dtype=float)
        zero_int = np.zeros(default_len, dtype=int)
        for bucket_label in inv_mispricing_bucket_order:
            base_meta = dict(inv_mispricing_bucket_meta_map[bucket_label])
            base_meta.update(policy_inv_mispricing_bucket_meta[pid].get(bucket_label, {}))
            base_meta["bucket_label"] = bucket_label

            behavior_bucket = policy_inv_mispricing_behavior_buckets[pid].get(bucket_label, _new_spread_bucket())
            policy_inv_mispricing_behavior_stats[pid][bucket_label] = {
                **base_meta,
                **_spread_bucket_summary(behavior_bucket, tick),
            }

            state_rec = {
                **base_meta,
                "decision_count": int(behavior_bucket["decision_count"]),
            }
            state_values = policy_inv_mispricing_state_change_values[pid].get(bucket_label, {})
            for metric_name in state_change_metric_names:
                arr = np.asarray(state_values.get(metric_name, []), dtype=float)
                st = _summ_stats(arr) if arr.size > 0 else None
                state_rec[f"{metric_name}_stats"] = st
                state_rec[f"avg_{metric_name}"] = float(st["mean"]) if st is not None else 0.0
            policy_inv_mispricing_state_change_stats[pid][bucket_label] = state_rec

            ask_sums = np.asarray(
                policy_inv_mispricing_ask_vol_by_level[pid].get(bucket_label, zero_float),
                dtype=float,
            )
            ask_cnts = np.asarray(
                policy_inv_mispricing_ask_post_count_by_level[pid].get(bucket_label, zero_int),
                dtype=float,
            )
            ask_avg = np.divide(
                ask_sums,
                ask_cnts,
                out=np.zeros_like(ask_sums),
                where=ask_cnts > 0,
            )
            policy_inv_mispricing_ask_avg_vol_by_level[pid][bucket_label] = {
                **base_meta,
                "avg_vol_by_level": ask_avg,
                "post_count_by_level": ask_cnts.astype(int),
            }

            bid_sums = np.asarray(
                policy_inv_mispricing_bid_vol_by_level[pid].get(bucket_label, zero_float),
                dtype=float,
            )
            bid_cnts = np.asarray(
                policy_inv_mispricing_bid_post_count_by_level[pid].get(bucket_label, zero_int),
                dtype=float,
            )
            bid_avg = np.divide(
                bid_sums,
                bid_cnts,
                out=np.zeros_like(bid_sums),
                where=bid_cnts > 0,
            )
            policy_inv_mispricing_bid_avg_vol_by_level[pid][bucket_label] = {
                **base_meta,
                "avg_vol_by_level": bid_avg,
                "post_count_by_level": bid_cnts.astype(int),
            }
    extras = {
        # per-policy per-episode series (policy-level, not per-agent)
        "policy_episode_wealth": policy_episode_wealth,
        "policy_episode_return": policy_episode_return,
        "policy_episode_cash": policy_episode_cash,
        "policy_episode_inventory": policy_episode_inventory,
        "policy_episode_final_reward": policy_episode_final_reward,
        "policy_episode_cumulative_reward_weighted": policy_episode_cumulative_reward_weighted,
        "policy_episode_cumulative_reward_scaled": policy_episode_cumulative_reward_scaled,
        "policy_episode_cumulative_reward_unscaled": policy_episode_cumulative_reward_unscaled,
        "policy_episode_cumulative_delta_wealth": policy_episode_cumulative_delta_wealth,
        "policy_episode_cumulative_running_inv_pen": policy_episode_cumulative_running_inv_pen,
        "policy_episode_cumulative_terminal_inv_pen": policy_episode_cumulative_terminal_inv_pen,

        # action-level arrays
        
        "ask_vol_by_level": ask_vol_by_level,
        "bid_vol_by_level": bid_vol_by_level,
        "ask_post_count_by_level": ask_post_count_by_level,
        "bid_post_count_by_level": bid_post_count_by_level,
        "cancel_ask_sum_by_level": cancel_ask_sum_by_level,
        "cancel_bid_sum_by_level": cancel_bid_sum_by_level,
        "decision_count": decision_count,

        # regime-conditioned raw series
        "policy_episode_pnl_by_psi": policy_episode_pnl_by_psi,
        "policy_episode_pnlrate_by_psi": policy_episode_pnlrate_by_psi,
        "episode_time_by_psi": episode_time_by_psi,

        "policy_regime_pnl_stats": policy_regime_pnl_stats,
        "policy_regime_pnlrate_stats": policy_regime_pnlrate_stats,
        "policy_info_scalar_stats": policy_info_scalar_stats,
        "policy_info_vector_stats": policy_info_vector_stats,
        "policy_info_categorical_counts": policy_info_categorical_counts_out,
        "policy_info_object_examples": policy_info_object_examples_out,
        "policy_info_object_counts": policy_info_object_counts_out,
        "policy_info_field_counts": policy_info_field_counts_out,
        "policy_regime_step_wealth_change_stats": policy_regime_step_wealth_change_stats,
        "policy_regime_spread_stats": policy_regime_spread_stats,
        "policy_psi_ask_avg_vol_by_level": policy_psi_ask_avg_vol_by_level,
        "policy_psi_bid_avg_vol_by_level": policy_psi_bid_avg_vol_by_level,
        "policy_inv_mispricing_behavior_stats": policy_inv_mispricing_behavior_stats,
        "policy_inv_mispricing_state_change_stats": policy_inv_mispricing_state_change_stats,
        "policy_inv_mispricing_ask_avg_vol_by_level": policy_inv_mispricing_ask_avg_vol_by_level,
        "policy_inv_mispricing_bid_avg_vol_by_level": policy_inv_mispricing_bid_avg_vol_by_level,
    }
    extras["episode_regime_switch_count"] = episode_regime_switch_count
    extras["episode_regime_unique_psi"] = episode_regime_unique_psi
    extras["episode_regime_unique_sig"] = episode_regime_unique_sig
    return stats, policy_episode_wealth, extras


def _inf_folder_name(x: float, decimals: int = 6) -> str:
    # inf0.1, inf0.01, inf1
    s = f"{float(x):.{decimals}f}".rstrip("0").rstrip(".")
    return f"inf{s}"

def _regime_setup_key(mode: str) -> str:
    mode = str(mode)
    if mode == "step0":
        return "step0_setup"
    if mode == "all":
        return "all_setup"

    allowed = {
        "fixed_step_fixed_regime",
        "fixed_step_different_regimes",
        "random_step_fixed_regime",
        "random_step_different_regimes",
        "fixed_multi_step_different_regimes",
        "random_multi_step_different_regimes",
    }
    if mode not in allowed:
        raise ValueError(
            f"Unknown regime mode={mode!r}. Allowed: {sorted(list(allowed | {'step0','all'}))}"
        )
    return f"{mode}_setup"


def _make_config_for_regime_mode(mode: str, known_override, *, base_seed=None, base_config=None) -> dict:
    """
    Returns a deep-copied config where only regime mode / known are modified.
    known_override:
      - None  -> keep whatever is already in the config for that mode
      - bool  -> force that value into the per-mode setup's 'known' field
    """
    base_cfg = base_config if base_config is not None else CONFIG
    cfg = copy.deepcopy(base_cfg)

    if "regime" not in cfg or cfg["regime"] is None or not isinstance(cfg["regime"], dict):
        raise KeyError("Config must contain a dict at key 'regime'.")

    cfg["regime"]["enabled"] = True
    cfg["regime"]["modes"] = str(mode)

    setup_key = _regime_setup_key(str(mode))
    if setup_key not in cfg["regime"] or not isinstance(cfg["regime"][setup_key], dict):
        raise KeyError(f"Config['regime'] missing expected setup dict: {setup_key!r}")

    if known_override is not None:
        cfg["regime"][setup_key]["known"] = bool(known_override)

    if base_seed is not None:
        cfg["seed"] = int(base_seed)

    return cfg


def _assert_regime_config_matches(cfg_run: dict, expected_cfg: dict) -> None:
    exp_reg = (expected_cfg or {}).get("regime", None)
    got_reg = (cfg_run or {}).get("regime", None)
    if exp_reg is None and got_reg is None:
        return
    if exp_reg is None or got_reg is None:
        raise RuntimeError(f"Regime config mismatch: expected regime={type(exp_reg)}, got regime={type(got_reg)}")

    exp_mode = exp_reg.get("modes", None)
    got_mode = got_reg.get("modes", None)
    if str(exp_mode) != str(got_mode):
        raise RuntimeError(f"Regime mode mismatch: expected {exp_mode!r}, got {got_mode!r}")

    setup_key = _regime_setup_key(str(exp_mode))
    exp_known = bool((exp_reg.get(setup_key, {}) or {}).get("known", True))
    got_known = bool((got_reg.get(setup_key, {}) or {}).get("known", True))
    if exp_known != got_known:
        raise RuntimeError(f"Regime known mismatch for mode={exp_mode!r}: expected {exp_known}, got {got_known}")
    
def cm_get(custom_metrics: dict, key: str):
    if not custom_metrics:
        return None
    return custom_metrics.get(key, None)


def to_scalar(x, agg: str = "mean"):
    if x is None:
        return None
    if isinstance(x, (float, int, np.floating, np.integer)):
        return float(x)
    try:
        arr = np.asarray(x, dtype=np.float64)
        if arr.size == 0:
            return None
        if agg == "mean":
            return float(np.nanmean(arr))
        if agg == "sum":
            return float(np.nansum(arr))
        if agg == "max":
            return float(np.nanmax(arr))
        if agg == "min":
            return float(np.nanmin(arr))
        return float(np.nanmean(arr))
    except Exception:
        return None


def _checkpoint_has_required_files(ckpt_dir: str) -> bool:
    # tolerate different RLlib versions
    return (
        os.path.exists(os.path.join(ckpt_dir, "rllib_checkpoint.json"))
        or os.path.exists(os.path.join(ckpt_dir, "algorithm_state.pkl"))
        or os.path.exists(os.path.join(ckpt_dir, "checkpoint.json"))
    )

def _find_latest_iter_checkpoint(run_dir: str):
    """
    Returns (resume_iter:int, checkpoint_dir:str) for the latest iter_XXXX in run_dir.
    Raises FileNotFoundError if none found.
    """
    best_k = None
    best_path = None
    for nm in os.listdir(run_dir):
        m = re.match(r"iter_(\d+)$", nm)
        if not m:
            continue
        k = int(m.group(1))
        p = os.path.join(run_dir, nm)
        if not os.path.isdir(p):
            continue
        if best_k is None or k > best_k:
            best_k = k
            best_path = p
    if best_k is None or best_path is None:
        raise FileNotFoundError(f"No iter_XXXX checkpoints found under: {run_dir}")
    if not _checkpoint_has_required_files(best_path):
        raise RuntimeError(f"Latest iter dir exists but does not look like a checkpoint: {best_path}")
    return best_k, best_path

def train_one_informed_ratio(
    *,
    informed_ratio: float,
    base_out_dir: str,
    num_iterations: int,
    overwrite_existing: bool = False,
    base_seed: int = None,
    resume_existing: bool = False,
    require_existing_when_resume: bool = True,
):
    """
    Fresh train:
      - creates a new base_out_dir/inf{ratio}/ and runs num_iterations from scratch.
      - raises if that run directory already exists unless overwrite_existing=True.

    Resume train (resume_existing=True):
      - loads latest checkpoint in base_out_dir/inf{ratio}/iter_XXXX and continues for num_iterations more.
      - next checkpoints are iter_{XXXX+1}, ..., iter_{XXXX+num_iterations}.
    """
    run_dir = os.path.join(base_out_dir, _inf_folder_name(informed_ratio))
    os.makedirs(base_out_dir, exist_ok=True)

    run_log_path = os.path.join(run_dir, "train_log.jsonl")
    training_history_path = os.path.join(run_dir, "training_history.json")
    config_used_path = os.path.join(run_dir, "config_used.json")

    # Overwrite forces a fresh run.
    if overwrite_existing and os.path.exists(run_dir):
        safe_rmtree(run_dir, base_out_dir)

    # Decide: resume vs fresh
    do_resume = bool(resume_existing) and (not overwrite_existing)

    if do_resume:
        if not os.path.isdir(run_dir):
            if require_existing_when_resume:
                raise FileNotFoundError(f"Resume requested but run_dir does not exist: {run_dir}")
            do_resume = False

    if do_resume:
        if os.path.isfile(config_used_path):
            with open(config_used_path, "r") as f:
                cfg_run = json.load(f)
        else:
            cfg_run = copy.deepcopy(CONFIG)
            cfg_run["simulation"]["proportion_informed"] = float(informed_ratio)
            if base_seed is not None:
                cfg_run["seed"] = int(base_seed)
    else:
        _raise_if_fresh_run_would_reuse_existing(run_dir)
        cfg_run = copy.deepcopy(CONFIG)
        cfg_run["simulation"]["proportion_informed"] = float(informed_ratio)
        if base_seed is not None:
            cfg_run["seed"] = int(base_seed)

    # Safety: ensure config matches requested informed_ratio
    if float(cfg_run["simulation"]["proportion_informed"]) != float(informed_ratio):
        raise RuntimeError(
            f"Config mismatch for {run_dir}: "
            f"config_used proportion_informed={cfg_run['simulation']['proportion_informed']} "
            f"but requested informed_ratio={informed_ratio}"
        )

    os.makedirs(run_dir, exist_ok=True)

    # Persist the exact config used (ensures it exists even for older runs)
    with open(config_used_path, "w") as f:
        json.dump(cfg_run, f, indent=2)

    # Build wiring (policies etc.). This also registers env/model; safe for resume.
    cfg, env_kwargs, raw_env, OBS_SPACE, ACT_SPACE, N_AGENTS, L_LEVELS, M_LEVELS, policies, map_fn, env_factory = global_rllib_setup(
        config=cfg_run
    )

    if do_resume:
        resume_iter, checkpoint_dir = _find_latest_iter_checkpoint(run_dir)
        print(f"\n=== RESUMING: informed_ratio={informed_ratio} from iter_{resume_iter:04d} -> {run_dir} ===")

        algo = PPO.from_checkpoint(checkpoint_dir)
        _force_algo_iteration(algo, int(resume_iter))

        # Ensure logs/history do not exceed the checkpoint iteration (defensive)
        _prune_future_checkpoints(run_dir, int(resume_iter))
        _truncate_jsonl_inplace(run_log_path, int(resume_iter))

        metrics, last_hist_iter = _load_training_history(training_history_path, policies, fallback_log_path=run_log_path)
        keep_len = min(int(resume_iter), int(last_hist_iter)) if last_hist_iter else int(resume_iter)
        _truncate_metric_dicts(metrics, keep_len)

        start_iter = int(resume_iter)

        # Scheduler continuity (best-effort before first train() call)
        approx_agent_steps = int(start_iter) * int(cfg_run["ppo"]["train_batch_size"])
        _sync_global_vars(algo, training_iteration=start_iter, timestep=approx_agent_steps)

    else:
        print(f"\n=== FRESH TRAIN: informed_ratio={informed_ratio} -> {run_dir} ===")
        algo = cfg.build()
        metrics = _init_metric_dicts(policies)
        start_iter = 0
        _sync_global_vars(algo, training_iteration=0, timestep=0)

    # Aliases into metrics dict (same as your existing code)
    training_entropy = metrics["training_entropy"]
    training_mean_rewards = metrics["training_mean_rewards"]
    training_vf_losses = metrics["training_vf_losses"]
    training_policy_losses = metrics["training_policy_losses"]
    training_vf_exaplained_vars = metrics["training_vf_exaplained_vars"]
    training_total_losses = metrics["training_total_losses"]
    training_dw_sums = metrics["training_dw_sums"]
    training_run_pen_sums = metrics["training_run_pen_sums"]
    training_term_pen_sums = metrics["training_term_pen_sums"]
    training_adv_means = metrics["training_adv_means"]
    training_adv_stds = metrics["training_adv_stds"]
    training_adv_abs_means = metrics["training_adv_abs_means"]
    training_kl = metrics["training_kl"]

    print(f"\nStarting training for {num_iterations} iterations (continuing from iter={start_iter})...")
    for offset in range(int(num_iterations)):
        global_iter = start_iter + offset + 1

        print(f"\n{'='*60}")
        print(f"Iteration {global_iter}/{start_iter + num_iterations} (psi={informed_ratio})")
        print(f"{'='*60}")

        result = algo.train()

        lifetime_agent_steps = _get_lifetime_agent_steps_from_result(result)
        if lifetime_agent_steps is not None:
            _sync_global_vars(algo, training_iteration=global_iter, timestep=int(lifetime_agent_steps))

        train_m = pick_metrics(result, prefer_evaluation=False)
        episode_reward_mean = train_m.get("episode_reward_mean", result.get("episode_reward_mean", 0.0))
        episode_len_mean = train_m.get("episode_len_mean", result.get("episode_len_mean", 0.0))

        print(f"\nResults:")
        print(f"  Episode Reward Mean: {float(episode_reward_mean):.2f}")
        print(f"  Episode Length Mean: {float(episode_len_mean):.2f}")
        train_policy_reward_mean = dict(train_m.get("policy_reward_mean", {}) or {})
        for policy in policies.keys():
            pol_reward = train_policy_reward_mean.get(policy, 0.0)
            print(f"  Policy Reward ({policy}): {float(pol_reward):.2f}")

        _src = pick_metrics(result, prefer_evaluation=True) or train_m
        _pol_means = dict((_src.get("policy_reward_mean", {}) or {}))

        # Save checkpoint
        persistent_checkpoint_path = os.path.join(run_dir, f"iter_{global_iter:04d}")
        if os.path.exists(persistent_checkpoint_path):
            safe_rmtree(persistent_checkpoint_path, run_dir)
        os.makedirs(persistent_checkpoint_path, exist_ok=True)

        algo.save_checkpoint(persistent_checkpoint_path)

        if not os.path.isdir(persistent_checkpoint_path) or not _checkpoint_has_required_files(persistent_checkpoint_path):
            raise RuntimeError(f"Checkpoint seems incomplete: {persistent_checkpoint_path}")

        rec = {
            "iter": int(global_iter),
            "informed_ratio": float(informed_ratio),
            "episode_reward_mean": float(episode_reward_mean),
            "episode_len_mean": float(episode_len_mean),
            "policy_reward_mean": {k: float(v) for k, v in _pol_means.items()},
            "num_env_steps_sampled_lifetime": result.get(
                "num_env_steps_sampled_lifetime",
                (result.get("env_runners", {}) or {}).get("num_env_steps_sampled_lifetime"),
            ),
            "num_agent_steps_sampled_lifetime": result.get(
                "num_agent_steps_sampled_lifetime",
                (result.get("env_runners", {}) or {}).get("num_agent_steps_sampled_lifetime"),
            ),
            "ckpt_path": persistent_checkpoint_path,
        }
        with open(run_log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

        # Learner stats (per-policy) + custom metrics (kept consistent with your previous prints)
        info = result.get("info", {}) or {}
        learner = info.get("learner", {}) or {}

        custom_m = (
            result.get("custom_metrics")
            or result.get("env_runners", {}).get("custom_metrics")
            or pick_metrics(result, prefer_evaluation=False).get("custom_metrics")
            or {}
        )

        printed_header = False
        for pid in policies.keys():
            stats = (learner.get(pid, {}) or {}).get("learner_stats", {}) or {}
            if not stats:
                continue

            vf_loss = stats.get("vf_loss", None)
            pi_loss = stats.get("policy_loss", stats.get("pi_loss", None))
            entropy = stats.get("entropy", None)
            entropy_coeff = stats.get("entropy_coeff", None)
            kl = stats.get("kl", None)
            vf_explained_var = stats.get("vf_explained_var", None)
            advantage_mean = stats.get("adv_mean", None)
            advantage_std = stats.get("adv_std", None)
            advantage_abs_mean = stats.get("adv_abs_mean", None)
            grad_gnorm = stats.get("grad_gnorm", None)
            total_loss = stats.get("total_loss", None)
            lr = stats.get("cur_lr", None)
            pol_reward = train_policy_reward_mean.get(pid, None)

            training_entropy[pid].append(entropy)
            training_mean_rewards[pid].append(pol_reward)
            training_vf_losses[pid].append(vf_loss)
            training_policy_losses[pid].append(pi_loss)
            training_vf_exaplained_vars[pid].append(vf_explained_var)
            training_total_losses[pid].append(total_loss)
            training_adv_means[pid].append(advantage_mean)
            training_adv_stds[pid].append(advantage_std)
            training_adv_abs_means[pid].append(advantage_abs_mean)
            training_kl[pid].append(kl)

            if not printed_header:
                print(f"\nLearning Stats (per policy):")
                printed_header = True

            parts = [f"  {pid}:"]
            if vf_loss is not None: parts.append(f"vf_loss={float(vf_loss):.4f}")
            if pi_loss is not None: parts.append(f"policy_loss={float(pi_loss):.4f}")
            if entropy is not None: parts.append(f"entropy={float(entropy):.4f}")
            if entropy_coeff is not None: parts.append(f"entropy_coeff={float(entropy_coeff):.6f}")
            if lr is not None: parts.append(f"lr={float(lr):.6f}")
            if kl is not None: parts.append(f"kl={float(kl):.6f}")
            if vf_explained_var is not None: parts.append(f"vf_explained_var={float(vf_explained_var):.4f}")
            if advantage_mean is not None and advantage_std is not None:
                parts.append(f"adv_mean={float(advantage_mean):.4f}")
                parts.append(f"adv_std={float(advantage_std):.4f}")
            if advantage_abs_mean is not None: parts.append(f"adv_abs_mean={float(advantage_abs_mean):.4f}")
            if grad_gnorm is not None: parts.append(f"grad_gnorm={float(grad_gnorm):.4f}")
            if total_loss is not None: parts.append(f"total_loss={float(total_loss):.4f}")
            print(" ".join(parts))

            n = cm_get(custom_m, f"{pid}__n_samples")
            dws = cm_get(custom_m, f"{pid}__delta_wealth_sum")
            rp = cm_get(custom_m, f"{pid}__running_inv_pen_sum")
            tp = cm_get(custom_m, f"{pid}__terminal_inv_pen_sum")

            parts2 = []
            n_s = to_scalar(n, agg="mean")
            if n_s is not None: parts2.append(f"n={n_s:.0f}")
            if dws is not None: parts2.append(f"dw_sum={to_scalar(dws):.6f}")
            if rp is not None: parts2.append(f"run_pen_sum={to_scalar(rp):.6f}")
            if tp is not None: parts2.append(f"term_pen_sum={to_scalar(tp):.6f}")
            if parts2:
                print(" ".join(parts2))

            training_dw_sums[pid].append(to_scalar(dws))
            training_run_pen_sums[pid].append(to_scalar(rp))
            training_term_pen_sums[pid].append(to_scalar(tp))

        _save_training_history(training_history_path, metrics, last_iter=global_iter)

    print(f"Training completed for informed_ratio={informed_ratio} -> {run_dir}")

    try:
        algo.stop()
    except Exception:
        pass
    del algo
    gc.collect()

    return run_dir

def train_one_regime_mode(
    *,
    regime_mode: str,
    base_out_dir: str,
    num_iterations: int,
    run_tag: str = None,
    known_override = None,   # None / True / False
    overwrite_existing: bool = False,
    base_seed: int = None,
    resume_existing: bool = False,
    require_existing_when_resume: bool = True,
    base_config: dict = None,
):
    """
    Fresh train:
      - creates a new run directory and runs num_iterations from scratch.
      - raises if that run directory already exists unless overwrite_existing=True.

    Resume train (resume_existing=True):
      - loads latest checkpoint in base_out_dir/inf{ratio}/iter_XXXX and continues for num_iterations more.
      - next checkpoints are iter_{XXXX+1}, ..., iter_{XXXX+num_iterations}.
    """
    tag = str(run_tag) if run_tag is not None else str(regime_mode)
    run_dir = os.path.join(base_out_dir, tag)
    os.makedirs(base_out_dir, exist_ok=True)

    run_log_path = os.path.join(run_dir, "train_log.jsonl")
    training_history_path = os.path.join(run_dir, "training_history.json")
    config_used_path = os.path.join(run_dir, "config_used.json")

    # Overwrite forces a fresh run.
    if overwrite_existing and os.path.exists(run_dir):
        safe_rmtree(run_dir, base_out_dir)

    # Decide: resume vs fresh
    do_resume = bool(resume_existing) and (not overwrite_existing)

    if do_resume:
        if not os.path.isdir(run_dir):
            if require_existing_when_resume:
                raise FileNotFoundError(f"Resume requested but run_dir does not exist: {run_dir}")
            do_resume = False

    cfg_expected = _make_config_for_regime_mode(
        str(regime_mode),
        known_override,
        base_seed=base_seed,
        base_config=base_config,
    )

    if do_resume:
        if os.path.isfile(config_used_path):
            with open(config_used_path, "r") as f:
                cfg_run = json.load(f)
        else:
            cfg_run = copy.deepcopy(cfg_expected)
    else:
        _raise_if_fresh_run_would_reuse_existing(run_dir)
        cfg_run = copy.deepcopy(cfg_expected)

    # Safety: ensure config matches requested regime_mode (+ known if overridden)
    _assert_regime_config_matches(cfg_run, cfg_expected)
    os.makedirs(run_dir, exist_ok=True)

    # Persist the exact config used (ensures it exists even for older runs)
    with open(config_used_path, "w") as f:
        json.dump(cfg_run, f, indent=2)

    # Build wiring (policies etc.). This also registers env/model; safe for resume.
    cfg, env_kwargs, raw_env, OBS_SPACE, ACT_SPACE, N_AGENTS, L_LEVELS, M_LEVELS, policies, map_fn, env_factory = global_rllib_setup(
        config=cfg_run
    )

    if do_resume:
        resume_iter, checkpoint_dir = _find_latest_iter_checkpoint(run_dir)
        print(f"\n=== RESUMING: regime_mode={regime_mode} tag={tag} from iter_{resume_iter:04d} -> {run_dir} ===")

        algo = PPO.from_checkpoint(checkpoint_dir)
        _force_algo_iteration(algo, int(resume_iter))

        # Ensure logs/history do not exceed the checkpoint iteration (defensive)
        _prune_future_checkpoints(run_dir, int(resume_iter))
        _truncate_jsonl_inplace(run_log_path, int(resume_iter))

        metrics, last_hist_iter = _load_training_history(training_history_path, policies, fallback_log_path=run_log_path)
        keep_len = min(int(resume_iter), int(last_hist_iter)) if last_hist_iter else int(resume_iter)
        _truncate_metric_dicts(metrics, keep_len)

        start_iter = int(resume_iter)

        # Scheduler continuity (best-effort before first train() call)
        approx_agent_steps = int(start_iter) * int(cfg_run["ppo"]["train_batch_size"])
        _sync_global_vars(algo, training_iteration=start_iter, timestep=approx_agent_steps)

    else:
        print(f"\n=== FRESH TRAIN: regime_mode={regime_mode} tag={tag} -> {run_dir} ===")
        algo = cfg.build()
        metrics = _init_metric_dicts(policies)
        start_iter = 0
        _sync_global_vars(algo, training_iteration=0, timestep=0)

    # Aliases into metrics dict (same as your existing code)
    training_entropy = metrics["training_entropy"]
    training_mean_rewards = metrics["training_mean_rewards"]
    training_vf_losses = metrics["training_vf_losses"]
    training_policy_losses = metrics["training_policy_losses"]
    training_vf_exaplained_vars = metrics["training_vf_exaplained_vars"]
    training_total_losses = metrics["training_total_losses"]
    training_dw_sums = metrics["training_dw_sums"]
    training_run_pen_sums = metrics["training_run_pen_sums"]
    training_term_pen_sums = metrics["training_term_pen_sums"]
    training_adv_means = metrics["training_adv_means"]
    training_adv_stds = metrics["training_adv_stds"]
    training_adv_abs_means = metrics["training_adv_abs_means"]
    training_kl = metrics["training_kl"]

    print(f"\nStarting training for {num_iterations} iterations (continuing from iter={start_iter})...")
    for offset in range(int(num_iterations)):
        global_iter = start_iter + offset + 1

        print(f"\n{'='*60}")
        print(f"Iteration {global_iter}/{start_iter + num_iterations} (regime_mode={regime_mode}, tag={tag})")
        print(f"{'='*60}")

        result = algo.train()

        lifetime_agent_steps = _get_lifetime_agent_steps_from_result(result)
        if lifetime_agent_steps is not None:
            _sync_global_vars(algo, training_iteration=global_iter, timestep=int(lifetime_agent_steps))

        train_m = pick_metrics(result, prefer_evaluation=False)
        episode_reward_mean = train_m.get("episode_reward_mean", result.get("episode_reward_mean", 0.0))
        episode_len_mean = train_m.get("episode_len_mean", result.get("episode_len_mean", 0.0))

        print(f"\nResults:")
        print(f"  Episode Reward Mean: {float(episode_reward_mean):.2f}")
        print(f"  Episode Length Mean: {float(episode_len_mean):.2f}")
        train_policy_reward_mean = dict(train_m.get("policy_reward_mean", {}) or {})
        for policy in policies.keys():
            pol_reward = train_policy_reward_mean.get(policy, 0.0)
            print(f"  Policy Reward ({policy}): {float(pol_reward):.2f}")

        _src = pick_metrics(result, prefer_evaluation=True) or train_m
        _pol_means = dict((_src.get("policy_reward_mean", {}) or {}))

        # Save checkpoint
        persistent_checkpoint_path = os.path.join(run_dir, f"iter_{global_iter:04d}")
        if os.path.exists(persistent_checkpoint_path):
            safe_rmtree(persistent_checkpoint_path, run_dir)
        os.makedirs(persistent_checkpoint_path, exist_ok=True)

        algo.save_checkpoint(persistent_checkpoint_path)

        if not os.path.isdir(persistent_checkpoint_path) or not _checkpoint_has_required_files(persistent_checkpoint_path):
            raise RuntimeError(f"Checkpoint seems incomplete: {persistent_checkpoint_path}")

        rec = {
            "iter": int(global_iter),
            "regime_mode": str(regime_mode),
            "run_tag": str(tag),
            "episode_reward_mean": float(episode_reward_mean),
            "episode_len_mean": float(episode_len_mean),
            "policy_reward_mean": {k: float(v) for k, v in _pol_means.items()},
            "num_env_steps_sampled_lifetime": result.get(
                "num_env_steps_sampled_lifetime",
                (result.get("env_runners", {}) or {}).get("num_env_steps_sampled_lifetime"),
            ),
            "num_agent_steps_sampled_lifetime": result.get(
                "num_agent_steps_sampled_lifetime",
                (result.get("env_runners", {}) or {}).get("num_agent_steps_sampled_lifetime"),
            ),
            "ckpt_path": persistent_checkpoint_path,
        }
        with open(run_log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

        # Learner stats (per-policy) + custom metrics (kept consistent with your previous prints)
        info = result.get("info", {}) or {}
        learner = info.get("learner", {}) or {}

        custom_m = (
            result.get("custom_metrics")
            or result.get("env_runners", {}).get("custom_metrics")
            or pick_metrics(result, prefer_evaluation=False).get("custom_metrics")
            or {}
        )

        printed_header = False
        for pid in policies.keys():
            stats = (learner.get(pid, {}) or {}).get("learner_stats", {}) or {}
            if not stats:
                continue

            vf_loss = stats.get("vf_loss", None)
            pi_loss = stats.get("policy_loss", stats.get("pi_loss", None))
            entropy = stats.get("entropy", None)
            entropy_coeff = stats.get("entropy_coeff", None)
            kl = stats.get("kl", None)
            vf_explained_var = stats.get("vf_explained_var", None)
            advantage_mean = stats.get("adv_mean", None)
            advantage_std = stats.get("adv_std", None)
            advantage_abs_mean = stats.get("adv_abs_mean", None)
            grad_gnorm = stats.get("grad_gnorm", None)
            total_loss = stats.get("total_loss", None)
            lr = stats.get("cur_lr", None)
            pol_reward = train_policy_reward_mean.get(pid, None)

            training_entropy[pid].append(entropy)
            training_mean_rewards[pid].append(pol_reward)
            training_vf_losses[pid].append(vf_loss)
            training_policy_losses[pid].append(pi_loss)
            training_vf_exaplained_vars[pid].append(vf_explained_var)
            training_total_losses[pid].append(total_loss)
            training_adv_means[pid].append(advantage_mean)
            training_adv_stds[pid].append(advantage_std)
            training_adv_abs_means[pid].append(advantage_abs_mean)
            training_kl[pid].append(kl)

            if not printed_header:
                print(f"\nLearning Stats (per policy):")
                printed_header = True

            parts = [f"  {pid}:"]
            if vf_loss is not None: parts.append(f"vf_loss={float(vf_loss):.4f}")
            if pi_loss is not None: parts.append(f"policy_loss={float(pi_loss):.4f}")
            if entropy is not None: parts.append(f"entropy={float(entropy):.4f}")
            if entropy_coeff is not None: parts.append(f"entropy_coeff={float(entropy_coeff):.6f}")
            if lr is not None: parts.append(f"lr={float(lr):.6f}")
            if kl is not None: parts.append(f"kl={float(kl):.6f}")
            if vf_explained_var is not None: parts.append(f"vf_explained_var={float(vf_explained_var):.4f}")
            if advantage_mean is not None and advantage_std is not None:
                parts.append(f"adv_mean={float(advantage_mean):.4f}")
                parts.append(f"adv_std={float(advantage_std):.4f}")
            if advantage_abs_mean is not None: parts.append(f"adv_abs_mean={float(advantage_abs_mean):.4f}")
            if grad_gnorm is not None: parts.append(f"grad_gnorm={float(grad_gnorm):.4f}")
            if total_loss is not None: parts.append(f"total_loss={float(total_loss):.4f}")
            print(" ".join(parts))

            n = cm_get(custom_m, f"{pid}__n_samples")
            dws = cm_get(custom_m, f"{pid}__delta_wealth_sum")
            rp = cm_get(custom_m, f"{pid}__running_inv_pen_sum")
            tp = cm_get(custom_m, f"{pid}__terminal_inv_pen_sum")

            parts2 = []
            n_s = to_scalar(n, agg="mean")
            if n_s is not None: parts2.append(f"n={n_s:.0f}")
            if dws is not None: parts2.append(f"dw_sum={to_scalar(dws):.6f}")
            if rp is not None: parts2.append(f"run_pen_sum={to_scalar(rp):.6f}")
            if tp is not None: parts2.append(f"term_pen_sum={to_scalar(tp):.6f}")
            if parts2:
                print(" ".join(parts2))

            training_dw_sums[pid].append(to_scalar(dws))
            training_run_pen_sums[pid].append(to_scalar(rp))
            training_term_pen_sums[pid].append(to_scalar(tp))

        _save_training_history(training_history_path, metrics, last_iter=global_iter)

    print(f"Training completed for regime_mode={regime_mode} tag={tag} -> {run_dir}")

    try:
        algo.stop()
    except Exception:
        pass
    del algo
    gc.collect()

    return run_dir


def train_sweep_informed_ratios(
    informed_ratios,
    *,
    base_out_dir: str,
    num_iterations_per_ratio: int,
    overwrite_existing: bool = False,
    base_seed: int = None,
    resume_existing: bool = False,
    require_existing_when_resume: bool = True,
):
    """
    For each psi in informed_ratios:
      - fresh train (default), or
      - resume from latest checkpoint and continue for num_iterations_per_ratio more (resume_existing=True).
    """
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False)

    for psi in informed_ratios:
        train_one_informed_ratio(
            informed_ratio=float(psi),
            base_out_dir=base_out_dir,
            num_iterations=int(num_iterations_per_ratio),
            overwrite_existing=bool(overwrite_existing),
            base_seed=base_seed,
            resume_existing=bool(resume_existing),
            require_existing_when_resume=bool(require_existing_when_resume),
        )

    try:
        ray.shutdown()
    except Exception:
        pass

def train_sweep_regime_modes(
    regime_plan,
    *,
    base_checkpoints_dir: str,
    num_iterations_per_mode: int,
    overwrite_existing: bool = False,
    base_seed: int = None,
    resume_existing: bool = False,
    require_existing_when_resume: bool = True,
    base_config: dict = None,
):
    """
    Train multiple regime modes sequentially.

    regime_plan formats:
      1) ["random_step_different_regimes", "all"]
      2) [("fixed_step_fixed_regime", ["known", "unknown"]),
          ("random_step_different_regimes", ["known"])]
      3) [("fixed_step_fixed_regime", [True, False])]  # True==known, False==unknown
    """
    if not isinstance(regime_plan, (list, tuple)) or len(regime_plan) == 0:
        raise ValueError("regime_plan must be a non-empty list/tuple.")

    os.makedirs(base_checkpoints_dir, exist_ok=True)

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False)

    for entry in regime_plan:
        if isinstance(entry, str):
            mode = entry
            variants = [None]
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            mode, variants = entry
            if variants is None:
                variants = [None]
            elif isinstance(variants, (str, bool)):
                variants = [variants]
            else:
                variants = list(variants)
        else:
            raise ValueError(f"Invalid regime_plan entry: {entry!r}")

        for v in variants:
            known_override = None
            suffix = ""

            if v is None:
                known_override = None
                suffix = ""
            elif isinstance(v, bool):
                known_override = bool(v)
                suffix = "_known" if known_override else "_unknown"
            elif isinstance(v, str):
                vv = v.strip().lower()
                if vv not in ("known", "unknown"):
                    raise ValueError(f"Invalid known/unknown spec {v!r} for mode={mode!r}")
                known_override = (vv == "known")
                suffix = "_known" if known_override else "_unknown"
            else:
                raise ValueError(f"Invalid variant {v!r} for mode={mode!r}")

            run_tag = f"{str(mode)}{suffix}"

            train_one_regime_mode(
                regime_mode=str(mode),
                base_out_dir=base_checkpoints_dir,
                run_tag=run_tag,
                num_iterations=int(num_iterations_per_mode),
                known_override=known_override,
                overwrite_existing=bool(overwrite_existing),
                base_seed=base_seed,
                resume_existing=bool(resume_existing),
                require_existing_when_resume=bool(require_existing_when_resume),
                base_config=base_config,
            )

    try:
        ray.shutdown()
    except Exception:
        pass
