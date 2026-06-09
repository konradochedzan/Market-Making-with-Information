# compare_known_vs_unknown.py

import os
import re
import glob
import copy
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import ray
from ray.rllib.models import ModelCatalog
from ray.rllib.algorithms.ppo import PPO

from setupOgata import CONFIG, global_rllib_setup
from running import evaluate_policies_many_paths

def _append_rows_to_csv(csv_path: str, rows: list[dict]) -> None:
    if not rows:
        return
    df_new = pd.DataFrame(rows)
    header = not os.path.exists(csv_path)
    df_new.to_csv(csv_path, mode="a", header=header, index=False)


def _already_done_keys(csv_path: str) -> set[tuple]:
    """
    Returns a set of keys that are already computed, so we can skip on resume.
    Key includes: (folder, iteration_found, policy_id, known)
    """
    if not os.path.exists(csv_path):
        return set()
    df = pd.read_csv(csv_path)
    keys = set()
    for r in df.itertuples(index=False):
        keys.add((_canonical_folder_name(r.folder), int(r.iteration_found), r.policy_id, bool(r.known)))
    return keys
# -----------------------------
# Folder-name -> regime mode mapping
# -----------------------------
def _infer_regime_mode_from_folder(folder_name: str) -> str:
    """
    Accepts your naming like:
      - fixed_step_fixed_regime_known
      - fixed_step_random_regime_unknown   (mapped to fixed_step_different_regimes)
      - fixed_multi_step_different_regimes_known
    Returns a mode string that exists in setupOgata.CONFIG["regime"].
    """
    name = folder_name
    name = name.replace("_known", "").replace("_unknown", "")

    # your folder uses "random_regime" but CONFIG uses "different_regimes"
    name = name.replace("_random_regime", "_different_regimes")

    # must match the keys you actually have in CONFIG["regime"]:
    # step0, fixed_step_fixed_regime, fixed_step_different_regimes,
    # random_step_fixed_regime, random_step_different_regimes,
    # fixed_multi_step_different_regimes, random_multi_step_different_regimes, all
    return name


def _folder_aliases(folder_name: str) -> list[str]:
    aliases = {
        "fixed_step_random_regime_known": "fixed_step_different_regimes_known",
        "fixed_step_random_regime_unknown": "fixed_step_different_regimes_unknown",
        "fixed_step_different_regimes_known": "fixed_step_random_regime_known",
        "fixed_step_different_regimes_unknown": "fixed_step_random_regime_unknown",
    }
    out = [folder_name]
    alias = aliases.get(folder_name)
    if alias is not None:
        out.append(alias)
    return out


def _canonical_folder_name(folder_name: str) -> str:
    return {
        "fixed_step_random_regime_known": "fixed_step_different_regimes_known",
        "fixed_step_random_regime_unknown": "fixed_step_different_regimes_unknown",
    }.get(folder_name, folder_name)


def _resolve_run_dir(base_checkpoints_dir: str, folder_name: str) -> tuple[str, str]:
    tried = []
    for candidate in _folder_aliases(folder_name):
        run_dir = os.path.join(base_checkpoints_dir, candidate)
        tried.append(run_dir)
        if os.path.isdir(run_dir):
            return run_dir, _canonical_folder_name(candidate)
    raise FileNotFoundError(
        f"Run dir not found for {folder_name!r}. Tried: {', '.join(tried)}"
    )


def _regime_setup_key(mode: str) -> str:
    return f"{mode}_setup"


# -----------------------------
# Checkpoint discovery
# -----------------------------
def _parse_iter_from_iter_dirname(path: str) -> int:
    base = os.path.basename(path.rstrip(os.sep))
    m = re.fullmatch(r"iter_(\d+)", base)  # matches iter_0060, iter_0001, iter_0100
    if not m:
        raise ValueError(f"Could not parse iteration from iter dir name: {path}")
    return int(m.group(1)) if m else -1


def _looks_like_checkpoint_dir(path: str) -> bool:
    return any(
        os.path.exists(os.path.join(path, nm))
        for nm in ("algorithm_state.pkl", "checkpoint.json", "rllib_checkpoint.json")
    )


def find_checkpoint_dir(run_dir: str, iteration: int | None = None) -> tuple[str, int]:
    """
    Returns (checkpoint_path, iter_found)

    Supports layouts like:
      run_dir/
        iter_0060/
          checkpoint_000060/algorithm_state.pkl
        iter_0061/
          ...
    Also falls back to searching for algorithm_state.pkl.
    """
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"Run dir not found: {run_dir}")

    # accept both iter_0060 and iter_000060 etc (any digit count)
    iter_dirs = sorted(
        [p for p in glob.glob(os.path.join(run_dir, "iter_*")) if os.path.isdir(p)],
        key=_parse_iter_from_iter_dirname,
    )
    iter_dirs = [d for d in iter_dirs if _parse_iter_from_iter_dirname(d) >= 0]

    if iteration is not None:
        iteration = int(iteration)
        iter_dirs = [d for d in iter_dirs if _parse_iter_from_iter_dirname(d) == iteration]
        if not iter_dirs:
            raise FileNotFoundError(f"No iter_* dir for iteration={iteration} under {run_dir}")

    if iter_dirs:
        chosen = iter_dirs[-1]
        it = _parse_iter_from_iter_dirname(chosen)

        if _looks_like_checkpoint_dir(chosen):
            return chosen, it

        # prefer checkpoint_* subdirs containing algorithm_state.pkl
        ckpt_candidates = sorted(glob.glob(os.path.join(chosen, "checkpoint_*")))
        for c in reversed(ckpt_candidates):
            if _looks_like_checkpoint_dir(c):
                return c, it

        # fallback: any directory under chosen containing checkpoint metadata
        for root, _dirs, files in os.walk(chosen):
            if _looks_like_checkpoint_dir(root):
                return root, it

        raise FileNotFoundError(f"Could not find an RLlib checkpoint under: {chosen}")

    # fallback: no iter_* dirs; look anywhere for a checkpoint directory
    any_ckpts = []
    for root, _dirs, _files in os.walk(run_dir):
        if _looks_like_checkpoint_dir(root):
            any_ckpts.append(root)
    if not any_ckpts:
        raise FileNotFoundError(f"Could not find a checkpoint anywhere under: {run_dir}")

    any_ckpts = sorted(any_ckpts)
    return any_ckpts[-1], -1

# -----------------------------
# Core experiment
# -----------------------------
def compare_known_vs_unknown_mean_wealth(
    base_checkpoints_dir: str,
    regime_folder_pairs: list[tuple[str, str]],
    iteration: int | None = None,
    n_paths: int = 250,
    base_seed: int = 42,
    out_dir: str = "results_known_vs_unknown",
    compute_regime_pnl: bool = False,
) -> pd.DataFrame:
    """
    regime_folder_pairs: list of (known_folder_name, unknown_folder_name),
      e.g. [
        ("fixed_step_fixed_regime_known", "fixed_step_fixed_regime_unknown"),
        ("fixed_step_random_regime_known", "fixed_step_random_regime_unknown"),
        ("fixed_multi_step_different_regimes_known", "fixed_multi_step_different_regimes_unknown"),
      ]
    """

    os.makedirs(out_dir, exist_ok=True)
    df_path = os.path.join(out_dir, "known_vs_unknown_mean_wealth.csv")
    done = _already_done_keys(df_path)

    # ensure Ray+custom model are registered once
    ray.init(ignore_reinit_error=True, include_dashboard=False)

    # NOTE: global_rllib_setup registers the model too, but this keeps things robust
    # if you ever refactor global_rllib_setup.
    # If models2.MAPPOCentralized import inside setupOgata changes, global_rllib_setup will handle it.

    all_rows = []

    for known_folder, unknown_folder in regime_folder_pairs:
        pair_rows = []  # flushed after each pair

        for folder_name, known_flag in [(known_folder, True), (unknown_folder, False)]:
            run_dir, resolved_folder_name = _resolve_run_dir(base_checkpoints_dir, folder_name)
            ckpt_path, it_found = find_checkpoint_dir(run_dir, iteration=iteration)

            # Build config ...
            cfg = copy.deepcopy(CONFIG)
            cfg["regime"]["enabled"] = True

            mode = _infer_regime_mode_from_folder(resolved_folder_name)
            cfg["regime"]["modes"] = mode
            setup_key = _regime_setup_key(mode)
            cfg["regime"][setup_key]["known"] = bool(known_flag)

            _, _, _, _, _, _, _, _, _, _, env_factory = global_rllib_setup(cfg)

            algo = PPO.from_checkpoint(ckpt_path)

            mm_types = cfg["mm_types"]
            stats, policy_episode_wealth, _extras = evaluate_policies_many_paths(
                algo=algo,
                env_factory=env_factory,
                mm_types=mm_types,
                n_paths=n_paths,
                base_seed=base_seed,
                compute_regime_pnl=compute_regime_pnl,
            )

            for pid, wealth_list in policy_episode_wealth.items():
                key = (resolved_folder_name, int(it_found), pid, bool(known_flag))
                if key in done:
                    continue

                w = np.asarray(wealth_list, dtype=float)
                row = dict(
                    regime_mode=mode,
                    known=known_flag,
                    folder=resolved_folder_name,
                    iteration_found=int(it_found),
                    checkpoint_path=ckpt_path,
                    policy_id=pid,
                    mean_wealth=float(np.mean(w)) if len(w) else np.nan,
                    std_wealth=float(np.std(w, ddof=1)) if len(w) > 1 else np.nan,
                    n_episodes=int(len(w)),
                )
                pair_rows.append(row)
                done.add(key)

            try:
                algo.stop()
            except Exception:
                pass

        # flush after BOTH known+unknown in this regime pair
        _append_rows_to_csv(df_path, pair_rows)
        all_rows.extend(pair_rows)

    df = pd.read_csv(df_path) if os.path.exists(df_path) else pd.DataFrame()


    # -----------------------------
    # Plot: per regime, known vs unknown bars per policy
    # -----------------------------
    for mode in sorted(df["regime_mode"].unique()):
        sub = df[df["regime_mode"] == mode].copy()
        if sub.empty:
            continue

        # pivot: index=policy, columns=known, values=mean_wealth
        pv = sub.pivot_table(index="policy_id", columns="known", values="mean_wealth", aggfunc="mean")
        pv = pv.sort_index()

        policies = pv.index.tolist()
        x = np.arange(len(policies))
        width = 0.38

        known_vals = pv.get(True, pd.Series(index=pv.index, dtype=float)).values
        unk_vals = pv.get(False, pd.Series(index=pv.index, dtype=float)).values

        plt.figure(figsize=(12, 4))
        plt.bar(x - width / 2, known_vals, width, label="known=True")
        plt.bar(x + width / 2, unk_vals, width, label="known=False")
        plt.xticks(x, policies, rotation=30, ha="right")
        plt.ylabel("Mean terminal wealth")
        plt.title(f"Mean wealth per policy: known vs unknown ({mode})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"bar_known_vs_unknown__{mode}.png"), dpi=200)
        plt.close()

        # delta plot: known - unknown
        delta = (pv.get(True) - pv.get(False)).values
        plt.figure(figsize=(12, 4))
        plt.bar(x, delta)
        plt.xticks(x, policies, rotation=30, ha="right")
        plt.axhline(0.0)
        plt.ylabel("Mean wealth delta (known - unknown)")
        plt.title(f"Delta mean wealth per policy ({mode})")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"bar_delta_known_minus_unknown__{mode}.png"), dpi=200)
        plt.close()

    return df
