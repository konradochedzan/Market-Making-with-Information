import os
import re
import glob
import json
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any

import numpy as np
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"

# Your project imports
from running import evaluate_policies_many_paths, _inf_folder_name
from setupOgata import CONFIG, build_traders_args, build_env_kwargs
from Ogata_fixedTimeGrid import PettingZooMarketMakerEnv
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv

import ray


# -----------------------------
# Helpers
# -----------------------------
def select_iter_checkpoint(inf_run_dir: str, target_iter: int | None, mode: str = "exact") -> str:
    """
    mode:
      - "latest": ignore target_iter and take the largest iter_XXXX
      - "exact": require iter_XXXX == target_iter
      - "at_most": take the largest iter_XXXX <= target_iter
    """
    cand = []
    for p in glob.glob(os.path.join(inf_run_dir, "iter_*")):
        b = os.path.basename(p.rstrip(os.sep))
        m = re.match(r"iter_(\d+)", b)
        if m and os.path.isdir(p):
            cand.append((int(m.group(1)), p))
    if not cand:
        raise FileNotFoundError(f"No iter_* checkpoints found under: {inf_run_dir}")

    cand.sort(key=lambda t: t[0])
    if mode == "latest" or target_iter is None:
        return cand[-1][1]

    if mode == "exact":
        for it, p in cand:
            if it == int(target_iter):
                return p
        raise FileNotFoundError(f"iter_{int(target_iter):04d} not found under: {inf_run_dir}")

    if mode == "at_most":
        eligible = [t for t in cand if t[0] <= int(target_iter)]
        if not eligible:
            raise FileNotFoundError(f"No iter_XXXX <= {int(target_iter)} found under: {inf_run_dir}")
        return eligible[-1][1]

    raise ValueError(f"Unknown mode={mode}. Use 'latest', 'exact', or 'at_most'.")


def make_env_factory_for_informed_ratio(informed_ratio: float):
    """
    Builds an env_factory compatible with evaluate_policies_many_paths that sets
    proportion_informed = informed_ratio.
    """
    cfg = json.loads(json.dumps(CONFIG))  # safe deep copy (CONFIG is JSON-serializable)
    cfg["simulation"]["proportion_informed"] = float(informed_ratio)

    traders_args = build_traders_args(cfg)
    env_kwargs = build_env_kwargs(traders_args, cfg)

    def env_factory(env_config: Dict[str, Any]):
        kwargs = {**env_kwargs, **(env_config or {})}
        base_env = PettingZooMarketMakerEnv(**kwargs)
        return ParallelPettingZooEnv(base_env)

    mm_types = cfg["mm_types"]
    return env_factory, mm_types


def load_algo_from_checkpoint(ckpt_dir: str):
    """
    Tries multiple RLlib APIs for compatibility across versions.
    """
    # Newer RLlib: Algorithm.from_checkpoint
    try:
        from ray.rllib.algorithms.algorithm import Algorithm
        return Algorithm.from_checkpoint(ckpt_dir)
    except Exception:
        pass

    # Some versions support PPO.from_checkpoint
    try:
        from ray.rllib.algorithms.ppo import PPO
        if hasattr(PPO, "from_checkpoint"):
            return PPO.from_checkpoint(ckpt_dir)
    except Exception:
        pass

    # Older RLlib: build then restore
    try:
        from setupOgata import global_rllib_setup
        cfg, *_ = global_rllib_setup(CONFIG)
        algo = cfg.build()
        # restore can accept the checkpoint dir in many older versions;
        # if your version needs a file path, point it to the "checkpoint_*" file inside.
        algo.restore(ckpt_dir)
        return algo
    except Exception as e:
        raise RuntimeError(f"Failed to load checkpoint via known RLlib APIs: {ckpt_dir}\n{e}") from e


def total_wealth_sum_over_policies(stats: Dict[str, Dict[str, float]]) -> float:
    """
    Sum of per-policy mean terminal wealth (equal weight per policy),
    matching: 'points are not per policy but a sum over policies'.
    """
    return float(sum(v.get("mean", 0.0) for v in stats.values()))


@dataclass
class EvalPoint:
    eval_ratio: float
    train_ratio: float
    relation: str   # "self" | "lower" | "higher"
    color: str      # "black" | "blue" | "red"
    total_wealth_sum_policies_mean: float
    checkpoint_dir: str


# -----------------------------
# Main experiment
# -----------------------------
def run_neighbor_robustness(
    informed_ratios,
    base_out_dir,
    out_dir,
    n_paths,
    base_seed,
    target_iter: int | None = None,
    iter_mode: str = "exact",
    export_format: str = "pdf",
):
    os.makedirs(out_dir, exist_ok=True)
    export_format = str(export_format).lower()
    if export_format not in {"png", "pdf", "svg"}:
        raise ValueError("export_format must be one of: 'png', 'pdf', 'svg'.")

    # ensure monotone ordering so "lower/higher" are well-defined
    ratios = sorted([float(x) for x in informed_ratios])
    n = len(ratios)

    # Resolve training checkpoints
    ckpt_by_train_ratio: Dict[float, str] = {}
    for r in ratios:
        run_dir = os.path.join(base_out_dir, _inf_folder_name(r))
        ckpt_by_train_ratio[r] = select_iter_checkpoint(run_dir, target_iter=target_iter, mode=iter_mode)

    # Cache loaded algos and env_factories
    algo_cache: Dict[float, Any] = {}
    env_cache: Dict[float, Tuple[Any, Dict[str, str]]] = {}

    def get_algo(train_ratio: float):
        if train_ratio in algo_cache:
            return algo_cache[train_ratio]
        algo_cache[train_ratio] = load_algo_from_checkpoint(ckpt_by_train_ratio[train_ratio])
        return algo_cache[train_ratio]

    def get_env(eval_ratio: float):
        if eval_ratio in env_cache:
            return env_cache[eval_ratio]
        env_cache[eval_ratio] = make_env_factory_for_informed_ratio(eval_ratio)
        return env_cache[eval_ratio]

    points: List[EvalPoint] = []

    for i, eval_r in enumerate(ratios):
        env_factory, mm_types = get_env(eval_r)

        # self (black)
        train_r = eval_r
        algo = get_algo(train_r)
        stats, _, _ = evaluate_policies_many_paths(
            algo=algo,
            env_factory=env_factory,
            mm_types=mm_types,
            n_paths=int(n_paths),
            base_seed=int(base_seed),
            compute_regime_pnl=False,
        )
        points.append(
            EvalPoint(
                eval_ratio=eval_r,
                train_ratio=train_r,
                relation="self",
                color="black",
                total_wealth_sum_policies_mean=total_wealth_sum_over_policies(stats),
                checkpoint_dir=ckpt_by_train_ratio[train_r],
            )
        )

        # lower neighbor (blue): model trained on lower regime, evaluated on current
        if i > 0:
            train_r = ratios[i - 1]
            algo = get_algo(train_r)
            stats, _, _ = evaluate_policies_many_paths(
                algo=algo,
                env_factory=env_factory,
                mm_types=mm_types,
                n_paths=int(n_paths),
                base_seed=int(base_seed),
                compute_regime_pnl=False,
            )
            points.append(
                EvalPoint(
                    eval_ratio=eval_r,
                    train_ratio=train_r,
                    relation="lower",
                    color="blue",
                    total_wealth_sum_policies_mean=total_wealth_sum_over_policies(stats),
                    checkpoint_dir=ckpt_by_train_ratio[train_r],
                )
            )

        # higher neighbor (red): model trained on higher regime, evaluated on current
        if i < n - 1:
            train_r = ratios[i + 1]
            algo = get_algo(train_r)
            stats, _, _ = evaluate_policies_many_paths(
                algo=algo,
                env_factory=env_factory,
                mm_types=mm_types,
                n_paths=int(n_paths),
                base_seed=int(base_seed),
                compute_regime_pnl=False,
            )
            points.append(
                EvalPoint(
                    eval_ratio=eval_r,
                    train_ratio=train_r,
                    relation="higher",
                    color="red",
                    total_wealth_sum_policies_mean=total_wealth_sum_over_policies(stats),
                    checkpoint_dir=ckpt_by_train_ratio[train_r],
                )
            )

    # Save results
    results_json = {
        "base_out_dir": base_out_dir,
        "ratios_sorted": ratios,
        "n_paths": int(n_paths),
        "base_seed": int(base_seed),
        "points": [
            {
                "eval_ratio": p.eval_ratio,
                "train_ratio": p.train_ratio,
                "relation": p.relation,
                "color": p.color,
                "total_wealth_sum_policies_mean": p.total_wealth_sum_policies_mean,
                "checkpoint_dir": p.checkpoint_dir,
            }
            for p in points
        ],
    }
    with open(os.path.join(out_dir, "neighbor_robustness_results.json"), "w") as f:
        json.dump(results_json, f, indent=2)

    # Plot: black/self, red/higher-trained, blue/lower-trained
    fig_path = os.path.join(out_dir, f"neighbor_robustness_plot.{export_format}")

    x_black, y_black = [], []
    x_red, y_red = [], []
    x_blue, y_blue = [], []

    for p in points:
        if p.color == "black":
            x_black.append(p.eval_ratio)
            y_black.append(p.total_wealth_sum_policies_mean)
        elif p.color == "red":
            x_red.append(p.eval_ratio)
            y_red.append(p.total_wealth_sum_policies_mean)
        elif p.color == "blue":
            x_blue.append(p.eval_ratio)
            y_blue.append(p.total_wealth_sum_policies_mean)

    plt.figure(figsize=(10, 6))
    if x_black:
        plt.scatter(x_black, y_black, c="black", label="trained on same regime (black)")
    if x_red:
        plt.scatter(x_red, y_red, c="red", label="trained on higher regime (red)")
    if x_blue:
        plt.scatter(x_blue, y_blue, c="blue", label="trained on lower regime (blue)")

    # Linear regression on ALL points (black+red+blue)
    lr_payload = {}
    x_all = np.asarray([p.eval_ratio for p in points], dtype=float)
    y_all = np.asarray([p.total_wealth_sum_policies_mean for p in points], dtype=float)

    if len(x_all) >= 2:
        slope, intercept = np.polyfit(x_all, y_all, 1)
        yhat = slope * x_all + intercept
        ss_res = float(np.sum((y_all - yhat) ** 2))
        ss_tot = float(np.sum((y_all - float(np.mean(y_all))) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

        xs = np.linspace(min(ratios), max(ratios), 200)
        plt.plot(xs, slope * xs + intercept, linestyle="--", color="gray",
                label="OLS fit on ALL points")

        lr_payload = {"slope": float(slope), "intercept": float(intercept), "r2": r2}
        with open(os.path.join(out_dir, "linear_regression_all_points.json"), "w") as f:
            json.dump(lr_payload, f, indent=2)

        print("\nLinear regression on ALL points (y = a*x + b):")
        print(f"  a (slope)     = {slope:.8f}")
        print(f"  b (intercept) = {intercept:.8f}")
        print(f"  R^2           = {r2:.6f}")
    else:
        print("\nNot enough points to fit linear regression (need >= 2).")

    plt.xlabel("Informed ratio used for EVALUATION environment")
    plt.ylabel("Sum over policies: mean terminal wealth")
    plt.title("Neighbor robustness: train ratio vs evaluation ratio")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if export_format == "png":
        plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    else:
        plt.savefig(fig_path, format=export_format, bbox_inches="tight")
    plt.close()

    # Cleanup algos
    for a in algo_cache.values():
        try:
            a.stop()
        except Exception:
            pass

    return fig_path, results_json, lr_payload


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_out_dir", type=str, required=True,
                   help="Folder containing inf{ratio}/iter_XXXX checkpoints.")
    p.add_argument("--out_dir", type=str, default="neighbor_robustness_out",
                   help="Where to write results JSON + plot.")
    p.add_argument("--n_paths", type=int, default=100)
    p.add_argument("--base_seed", type=int, default=10000)

    # Default list exactly as in your message (note: 0.095 kept as-is)
    p.add_argument(
        "--ratios",
        type=float,
        nargs="+",
        default=[0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.095, 0.99, 1.0],
        help="List of informed ratios; neighbors are defined after sorting.",
    )
    return p.parse_args()