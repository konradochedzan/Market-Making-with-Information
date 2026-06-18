# Market Making with Information

This repository contains the research code for **The Impact of Market Informedness on Market Makers' Profitability** by **Konrad Ochędzan** and **Nino Antulov-Fantulin**.

The project began as a master's thesis by Konrad Ochędzan under the supervision of **Prof. Patrick Cheridito** (ETH Zurich) and **Nino Antulov-Fantulin** (ETH Zurich and Aisot Technologies). It is now continued as a publication project with Konrad Ochędzan as main author and Nino Antulov-Fantulin as co-author.

Preprint: [arXiv:2606.05882](https://arxiv.org/abs/2606.05882)

## Research Question

The project studies how the informational composition of market order flow affects the profitability of competing market makers. The central variable is the market informedness ratio

```math
\psi \in [0,1],
```

where $\psi$ is the fraction of market-taker flow that reacts to mispricing between a latent fundamental value and the observable market state. The key economic tension is that informed order flow is toxic for liquidity providers through adverse selection, but it can also improve price discovery by reducing persistent mispricing. In this richer limit-order-book setting, the paper finds that the price-discovery channel can dominate: market-maker profitability tends to increase as market informedness rises, although the relationship is stochastic and locally non-monotone.

## What This Repository Implements

This codebase implements the main simulation, training, evaluation, calibration, and plotting machinery behind the project. It is research code rather than a packaged Python library. The repository covers the most important model nuances:

- A discrete limit order book with FIFO queues, tick-size constraints, endogenous bid, ask, mid, microprice, and transaction prices.
- Multiple competing market makers with heterogeneous inventory penalties and information quality.
- Market-taker arrivals in continuous time between fixed market-maker decision times.
- Marked multivariate Hawkes order flow with buy/sell dimensions and discrete size bins.
- State-dependent informed and uninformed arrival gains driven by spread conditions and mispricing.
- MAPPO training with centralized training and decentralized execution (CTDE), implemented through RLlib and PettingZoo.
- Actor and critic networks with scalar encoders, queue-aware cross-attention, history encoding, and mixture-of-experts heads.
- Stationary informedness sweeps, non-stationary regime experiments, robustness evaluation, and publication-style plots.

## Market Model

Market makers act on a fixed decision grid

```math
0=t_0^{\mathrm{dec}} < t_1^{\mathrm{dec}} < \cdots < t_N^{\mathrm{dec}} = T,
```

while market takers arrive in continuous time inside each interval. The limit order book stores bid and ask queues at discrete tick prices. If $B_t$ and $A_t$ denote the best bid and best ask, and $Q_t^b$, $Q_t^a$ denote the corresponding best-level depths, the market mid and microprice are

```math
M_t = \frac{B_t + A_t}{2},
```

```math
P_t^{\mathrm{micro}}
=
\frac{A_t Q_t^b + B_t Q_t^a}{Q_t^a + Q_t^b}.
```

The latent fundamental value is modeled primarily as an arithmetic Brownian motion,

```math
S_t = S_0 + \sigma W_t,
```

with a zero lower bound in the simulator. Some agents observe a noisy private proxy

```math
\widetilde{S}_t^{(i)} = S_t + \varepsilon_t^{(i)}.
```

## Market-Taker Flow

Market-taker flow is a marked Hawkes process. There are $K$ size bins for market buys and $K$ size bins for market sells, hence $C=2K$ event types. The raw Hawkes intensity is

```math
\lambda_i^H(t)
=
\mu_i
+
\sum_{j=1}^{C}
\int_0^t
\phi_{i \leftarrow j}(t-s)\,dN_j(s),
\qquad i=1,\ldots,C,
```

with exponential kernels

```math
\phi_{i \leftarrow j}(u)
=
\sum_{r=1}^{R}
\alpha_{ijr}e^{-\beta_{ijr}u}.
```

The raw intensity is multiplied by a microstructure and information gain. Let

```math
I_t = S_t - P_t^{\mathrm{micro}},
```

and let $\delta_t^a=A_t-P_t^{\mathrm{micro}}$ and $\delta_t^b=P_t^{\mathrm{micro}}-B_t$. The effective ask-side and bid-side gains are mixtures of uninformed and informed components:

```math
G^a(x(t))
=
\psi e^{-\eta\delta_t^a+\zeta I_t}
+
(1-\psi)e^{-\eta\delta_t^a},
```

```math
G^b(x(t))
=
\psi e^{-\eta\delta_t^b-\zeta I_t}
+
(1-\psi)e^{-\eta\delta_t^b}.
```

The simulated effective intensity is therefore

```math
\lambda_i(t)=G_i(x(t))\lambda_i^H(t).
```

The code simulates these arrivals with an Ogata-style time-change/thinning procedure. Between events, Hawkes excitation decays deterministically. After an event, the executed market order changes the book, the Hawkes state jumps in the realized dimension, and the information gain is recomputed from the new microstructure state.

## Stability Results Represented by the Simulator

The paper proves finite-horizon stability guarantees for this state-dependent Hawkes mechanism. The important modeling point is that the exponential informed-trading gain can become large when mispricing is large, but the finite depth of the order book provides a stabilizing feedback: corrective market orders consume the relevant side of the book, and once that side is empty the corresponding intensity is shut down.

Let $T_{\mathrm{ecs}}$ denote the amount of time during $[0,T]$ when the corrective side of the book is empty. Let

```math
N_{\max}
=
\frac{2D_{\mathrm{tot}}N_{\mathrm{steps}}}{q_{\min}},
```

where $D_{\mathrm{tot}}$ bounds posted depth per side at each decision time, $q_{\min}$ is the minimum executable market-order size, and $N_{\mathrm{steps}}$ is the number of decision intervals. The main stability conclusions are:

1. **Non-explosion.** Under finite depth, a minimum executable size, bounded quote distances, empty-side shutdown, and a finite decision grid, the total number of market-taker events is bounded almost surely:

```math
N([0,T])
\le
N_{\max}.
```

2. **Exponential mispricing integrability.** Define

```math
\gamma
=
\psi e^{-\eta d_{\max}}\mu_{\min},
```

where $d_{\max}$ bounds admissible quote distances and $\mu_{\min}$ is the smallest baseline Hawkes intensity. On periods when the corrective side of the book is non-empty,

```math
\mathbb{E}
\left[
\int_0^T
e^{\zeta |I_{t^-}|}
\mathbf{1}_{\{\mathrm{corrective\ side\ nonempty}\}}
\,dt
\right]
\le
\frac{N_{\max}}{\gamma}.
```

On the whole interval,

```math
\mathbb{E}
\left[
\int_0^T
e^{\zeta |I_{t^-}|}
\,dt
\right]
\le
\frac{N_{\max}}{\gamma}
+
\mathbb{E}
\left[
e^{\zeta\sup_{t\le T}|I_{t^-}|}
T_{\mathrm{ecs}}
\right].
```

The additional term isolates the only problematic periods: times when corrective liquidity is absent.

3. **Occupation-time bound for large mispricing.** For every $M>0$,

```math
\mathbb{E}
\left[
\int_0^T
\mathbf{1}_{\{|I_{t^-}|>M\}}
\mathbf{1}_{\{\mathrm{corrective\ side\ nonempty}\}}
\,dt
\right]
\le
\frac{N_{\max}}{\gamma}e^{-\zeta M}.
```

On the full interval,

```math
\mathbb{E}
\left[
\int_0^T
\mathbf{1}_{\{|I_{t^-}|>M\}}
\,dt
\right]
\le
\frac{N_{\max}}{\gamma}e^{-\zeta M}
+
\mathbb{E}[T_{\mathrm{ecs}}].
```

This means that, away from liquidity dry-ups, the expected time spent at mispricing larger than $M$ decays exponentially in $M$.

4. **Pathwise supremum tail bound.** Let

```math
\Delta_P
=
2d_{\max}(N_{\max}+N_{\mathrm{steps}}),
\qquad
K_0
=
|I_0|+\Delta_P.
```

Under the Brownian fundamental specification, for every $K>K_0$,

```math
\mathbb{P}
\left(
\sup_{t\in[0,T]} |I_t| \le K
\right)
\ge
1
-
2\exp
\left(
-
\frac{(K-K_0)^2}{2\sigma^2T}
\right).
```

Equivalently,

```math
\mathbb{P}
\left(
\sup_{t\in[0,T]} |I_t| > K
\right)
\le
2\exp
\left(
-
\frac{(K-K_0)^2}{2\sigma^2T}
\right).
```

Consequently, the simulated market cannot generate unbounded mispricing on a finite horizon: the endogenous price component is controlled by finite book movements, and the remaining randomness comes from the Brownian fundamental. The same Gaussian tail estimate implies finite polynomial moments of $\sup_{t\le T}|I_t|$ and sub-Gaussian-square integrability below the natural Brownian threshold.

## Learning Problem

Each market maker chooses bid and ask quote levels and volumes. The action space is discrete:

- a bid price level relative to the mid,
- an ask price level relative to the mid,
- a bid volume bin,
- an ask volume bin.

Cancellations are handled deterministically rather than learned directly. The environment uses time-to-live cancellation, per-side order caps, and removal of stale quotes that move too far away from the mid after continuous-time taker trading.

The reward is based on changes in liquidation wealth with inventory penalties. If $c_n^{(i)}$ and $q_n^{(i)}$ are cash and inventory of agent $i$ at decision step $n$, and $P_{n,\mathrm{liq}}^{(i)}$ is the executable liquidation price excluding the agent's own resting orders, liquidation wealth is

```math
W_{n,\mathrm{liq}}^{(i)}
=
c_n^{(i)}
+
q_n^{(i)}P_{n,\mathrm{liq}}^{(i)}.
```

For non-terminal steps, the unscaled reward is

```math
\widetilde{r}_n^{(i)}
=
\Delta W_n^{(i)}
-
\phi_i(q_n^{(i)})^2\Delta t,
```

and at the terminal step the running penalty is replaced by a terminal inventory penalty,

```math
\widetilde{r}_N^{(i)}
=
\Delta W_N^{(i)}
-
\alpha_i(q_N^{(i)})^2.
```

The implementation scales rewards by the number of decision steps for numerical stability.

## Agent Types

The default configuration in `setupOgata.py` uses 16 market makers split into four policy families:

| Policy family | Agent IDs | Information | Inventory aversion |
| --- | --- | --- | --- |
| `agg` | `mm_0` to `mm_3` | no private fundamental signal | lower |
| `cons` | `mm_4` to `mm_7` | no private fundamental signal | higher |
| `quasi-inf-agg` | `mm_8` to `mm_11` | noisy private fundamental proxy | lower |
| `quasi-inf-cons` | `mm_12` to `mm_15` | noisy private fundamental proxy | higher |

The exact inventory penalties and signal noise levels are configured in `CONFIG["mm_type_params"]`.

## Neural Architecture

The custom RLlib model is implemented in `models2.py` as `MAPPOCentralized`.

The actor is decentralized. It observes only local and public information:

- scalar features such as inventory, cash, mid, last transaction price, time, private signal, and signal mask;
- queue-aware own and competing liquidity tensors around the mid;
- a short history window of recent market and agent variables.

The actor combines:

- an MLP scalar encoder,
- a GRU history encoder,
- cross-attention from the agent's own order tokens to other-liquidity tokens,
- a mixture-of-experts policy head.

The critic is centralized for CTDE training. It receives global scalars, all agents' scalar states, all agents' queue tensors, and the current agent identifier. Its value head is also mixture-of-experts, gated by inventory and true mispricing during training.

## Main Empirical Finding

The experiments compare learned policies across informedness ratios $\psi$, volatility regimes, longer horizons, and non-stationary regime-switching settings. The main finding is:

> In this endogenous limit-order-book environment, higher market informedness is generally associated with higher market-maker profitability.

The mechanism is not that market makers simply widen spreads monotonically as informedness rises. The paper finds that quoting width and posted volume do not have a clean monotone relation with $\psi$. Instead, higher informedness improves the market environment by reducing persistent mispricing. This reduces severe adverse-selection episodes that are especially damaging in poorly informed markets. The result differs from simpler settings where informed flow mainly acts as toxic order flow against a market maker quoting around an exogenous reference price.

The result is not strictly monotone. Training noise, stochastic order flow, agent heterogeneity, inventory constraints, and non-stationary regimes can generate local reversals. Still, the aggregate trend is positive in the baseline and remains visible across the non-stationary robustness experiments.

## Repository Structure

| File | Role |
| --- | --- |
| `Ogata_fixedTimeGrid.py` | Core PettingZoo market-making environment, order book, market makers, fundamental dynamics, continuous-time Hawkes taker simulation, observations, actions, rewards, regime logic, and event logging. |
| `setupOgata.py` | Central configuration and RLlib wiring: default parameters, Hawkes kernels, market-maker types, environment construction, policy mapping, PPO configuration, custom callbacks, and observation normalization. |
| `models2.py` | Custom MAPPO centralized model with local actor, centralized critic, cross-attention, GRU history encoder, and mixture-of-experts heads. |
| `running.py` | Training and evaluation utilities for informedness sweeps and regime-mode experiments, checkpointing, resuming, training-history persistence, and multi-path policy evaluation. |
| `calibration.py` | Optuna-based calibration utilities for Hawkes and trader parameters using price/fundamental matching objectives. |
| `callbacks.py` | RLlib callbacks for KL-target scheduling, advantage diagnostics, and reward-component logging. |
| `scaler.py` | Selective observation normalizer for RLlib connector pipelines. |
| `hawkes_kernel.py` | Helpers for constructing Hawkes excitation blocks and exponential-kernel amplitudes from target integrated norms. |
| `derivatives.py` | Black-Scholes pricing and option payoff helpers used by optional derivative-style fundamental models. |
| `plotting.py` | Evaluation and publication-style plotting utilities for training curves, price paths, inventories, wealth, depth, regimes, and policy diagnostics. |
| `robustness_eval.py` | Robustness checks evaluating checkpoints across neighboring informedness regimes. |
| `compare_known_vs_unknown.py` | Evaluation utilities comparing regime-aware and regime-unaware policies in non-stationary settings. |
| `calibration_run.ipynb` | Notebook entry point for calibration workflows. |
| `test_ogata.ipynb` | Notebook used for environment checks and Ogata/Hawkes simulation inspection. |
| `mm_calibration2.db` | SQLite database for Optuna calibration studies. |

## Workflow Guide

There is no command-line entry point or package metadata in the current repository. Workflows are driven from Python scripts and notebooks.

### 1. Inspect and Modify the Experiment Configuration

The central configuration object is `CONFIG` in `setupOgata.py`. It controls the simulation horizon, Hawkes parameters, market-maker population, inventory penalties, PPO hyperparameters, and non-stationary regime logic.

The most frequently changed fields are:

- `CONFIG["simulation"]["proportion_informed"]` for the stationary informedness ratio $\psi$;
- `CONFIG["simulation"]["T"]` and `CONFIG["simulation"]["n_periods"]` for the time horizon and decision grid;
- `CONFIG["env"]["sigma"]` for fundamental volatility;
- `CONFIG["hawkes"]` for baseline intensities, excitation blocks, decay rates, spread sensitivity $\eta$, and mispricing sensitivity $\zeta$;
- `CONFIG["mm_types"]` and `CONFIG["mm_type_params"]` for the population composition and inventory/information heterogeneity;
- `CONFIG["regime"]` for non-stationary experiments.

### 2. Build the Environment and PPO Configuration

Use `global_rllib_setup` to construct the PettingZoo environment, register the RLlib custom model, build the multi-agent policy map, and create the PPO configuration:

```python
from setupOgata import CONFIG, global_rllib_setup

(
    cfg,
    env_kwargs,
    raw_env,
    obs_space,
    act_space,
    n_agents,
    l_levels,
    m_levels,
    policies,
    map_fn,
    env_factory,
) = global_rllib_setup(CONFIG)
```

This is the basic setup step used internally by training and evaluation helpers.

### 3. Run a Short Environment Check

For debugging the simulator before training, instantiate `PettingZooMarketMakerEnv` through the setup utilities and step it with sampled actions:

```python
from setupOgata import CONFIG, build_traders_args, build_env_kwargs
from Ogata_fixedTimeGrid import PettingZooMarketMakerEnv

traders_args = build_traders_args(CONFIG)
env_kwargs = build_env_kwargs(traders_args, CONFIG)
env = PettingZooMarketMakerEnv(**env_kwargs)

obs, infos = env.reset(seed=42)
actions = {
    agent: env.action_space(agent).sample()
    for agent in env.agents
}
obs, rewards, terminations, truncations, infos = env.step(actions)
```

The notebook `test_ogata.ipynb` is intended for this kind of simulator inspection, especially continuous-time event paths, Hawkes intensities, market prices, and fundamental values.

### 4. Calibrate Market-Taker Parameters

Calibration utilities live in `calibration.py`, with notebook support in `calibration_run.ipynb`. The calibrator evaluates candidate Hawkes and informed-flow parameters by rolling out trained or provisional policies and comparing market-price dynamics with the fundamental process.

The implemented objective uses distributional and pathwise diagnostics such as:

- Wasserstein distance between market and fundamental returns;
- empirical characteristic-function distance;
- return correlation;
- mean squared price/fundamental deviation in tick units;
- maximum price/fundamental deviation.

The Optuna study database `mm_calibration2.db` stores calibration trials. A typical calibration workflow is:

1. Build or load an RLlib algorithm.
2. Define parameter ranges for Hawkes baselines, decay rates, excitation scales, $\eta$, and $\zeta`.
3. Instantiate `TradersParamsCalibrator`.
4. Run Optuna trials from the notebook or a Python driver.
5. Transfer the selected parameters back into `CONFIG["hawkes"]`.

The idea is simple - in the case of full market informedness ($\psi = 1$) we want the market price to follow the fundamental value with highest precision.

### 5. Train One Stationary Informedness Regime

`train_one_informed_ratio` trains all policy families in a fixed-$\psi$ market and writes a checkpoint directory for that informedness level:

```python
from running import train_one_informed_ratio

train_one_informed_ratio(
    informed_ratio=0.10,
    base_out_dir="checkpoints",
    num_iterations=50,
)
```

Each run writes:

- `config_used.json`,
- `train_log.jsonl`,
- `training_history.json`,
- one RLlib checkpoint directory per iteration.

Set `resume_existing=True` to continue from the latest `iter_XXXX` checkpoint, or `overwrite_existing=True` to deliberately replace a previous run.

In `test_ogata.ipynb` we can also run this under section "Train a single model" where we can choose the `RESUME_FROM_CHECKPOINT` and `num_iterations` parameters. 

### 6. Train a Stationary Informedness Sweep

`train_sweep_informed_ratios` repeats stationary training across several values of $\psi$:

```python
from running import train_sweep_informed_ratios

train_sweep_informed_ratios(
    informed_ratios=[0.01, 0.05, 0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 0.99, 1.00],
    base_out_dir="checkpoints",
    num_iterations_per_ratio=50,
)
```

This is the workflow behind the baseline comparison of terminal wealth across informedness ratios. It trains a seperate model in each setup and then admits the model. Importantly, due to computational requirements the training takes several hours. 

### 7. Train Non-Stationary Regime Models

Non-stationary experiments are controlled by `CONFIG["regime"]`. The implementation supports fixed and random regime changes, single and multiple changes, known and unknown regime variants, and exponential waiting-time regimes. Regimes differ by how the volatility of the fundamental process and informed value change throughout a single episode.

```python
from running import train_sweep_regime_modes

train_sweep_regime_modes(
    regime_plan=[
    # ("fixed_step_fixed_regime", ["known", "unknown"]),
    # ("random_step_fixed_regime", ["known", "unknown"]),
    # ("random_step_different_regimes", ["known", "unknown"]),
    # ("fixed_step_different_regimes", ["known", "unknown"]),
    # ("fixed_multi_step_different_regimes", ["known", "unknown"]),
    # ("random_multi_step_different_regimes", ["known", "unknown"]),
    #("all", ["known", "unknown"]),
],
    base_checkpoints_dir="regime_checkpoints",
    num_iterations_per_mode=50,
)
```

Use the `known` variants when agents should observe regime information in their local state, and `unknown` variants when the regime changes but agents must infer it indirectly from market behavior. By leaving the whole array `["known", "unknown"]` we train both variants for a certain regime mode. 

### 8. Evaluate Policies on Many Paths

The main evaluation routine is `evaluate_policies_many_paths`. It computes per-policy terminal wealth, cash, inventory, Sharpe-style summaries, spread and volume diagnostics, cancellation rates, inventory-conditioned behavior, mispricing-conditioned behavior, and optional regime-level profit/loss summaries:

```python
from running import evaluate_policies_many_paths

stats, policy_episode_wealth, extras = evaluate_policies_many_paths(
    algo=algo,
    env_factory=env_factory,
    mm_types=CONFIG["mm_types"],
    n_paths=400,
    base_seed=10_000,
)
```

This function is used by the plotting and robustness scripts and is the main bridge between trained checkpoints and empirical tables.

### 9. Compare Neighboring Informedness Regimes

`robustness_eval.py` evaluates policies trained at one informedness ratio in neighboring informedness environments. This checks whether a policy trained at $\psi_i$ is locally robust when deployed at $\psi_{i-1}$ or $\psi_{i+1}$.

The main entry point is:

```python
from robustness_eval import run_neighbor_robustness

run_neighbor_robustness(
    informed_ratios=[0.01, 0.05, 0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 0.99, 1.00],
    base_out_dir="checkpoints",
    out_dir="robustness_results",
    n_paths=250,
    base_seed=10_000,
    target_iter=50,
    iter_mode="exact",
)
```

### 10. Compare Known and Unknown Regime Training

`compare_known_vs_unknown.py` compares policies trained with explicit regime information against policies trained without it. It loads corresponding checkpoint folders, evaluates the policies over many paths, and appends policy-level wealth summaries to CSV:

```python
from compare_known_vs_unknown import compare_known_vs_unknown_mean_wealth

df = compare_known_vs_unknown_mean_wealth(
    base_checkpoints_dir="regime_checkpoints",
    regime_folder_pairs=[
        ("fixed_step_fixed_regime_known", "fixed_step_fixed_regime_unknown"),
        ("fixed_step_different_regimes_known", "fixed_step_different_regimes_unknown"),
    ],
    iteration=50,
    n_paths=250,
    out_dir="results_known_vs_unknown",
)
```

### 11. Plot Training and Evaluation Results

Plotting utilities are collected in `plotting.py`. They cover training curves, price/fundamental paths, inventory and wealth trajectories, depth heatmaps, spread and posted-volume diagnostics, and regime plots. The plotting code is designed around saved checkpoints and the output dictionaries produced by `evaluate_policies_many_paths`.

For publication-style figures, the usual workflow is:

1. Load or restore the trained RLlib checkpoint.
2. Rebuild the matching environment from the saved `config_used.json`.
3. Evaluate the policy on many paths with fixed seeds.
4. Pass the resulting statistics and path data into the relevant `Plotter` methods.
5. Export figures as PDF/SVG/PNG depending on the target venue.

### 12. Work with Saved Checkpoints Safely

The training helpers are deliberately conservative about existing run directories:

- fresh training raises if the target run directory already exists;
- resuming checks for the latest valid `iter_XXXX` checkpoint;
- overwriting requires `overwrite_existing=True`;
- deletion is guarded by `safe_rmtree`, which refuses to delete outside the intended output root.

This matters because the experiments are expensive and checkpoint folders encode the configuration used for each result.

## Configuration Reference

The main experiment configuration is the `CONFIG` dictionary in `setupOgata.py`. This section describes the parameters that are parsed from it. Parameters closest to the paper's mathematical model are listed first; implementation-only and legacy parameters are collected near the end.

### Global Reproducibility

| Parameter | Meaning |
| --- | --- |
| `seed` | Global random seed used for Python, NumPy, PyTorch, environment construction, and training setup. |

### Simulation Parameters

These parameters define the episode horizon and the main paper variable, the informedness ratio.

| Parameter | Meaning |
| --- | --- |
| `simulation.T` | Terminal simulation horizon $T$. Market makers act over $[0,T]$, while taker events occur in continuous time inside this horizon. |
| `simulation.n_periods` | Number of market-maker decision intervals $N_{\mathrm{steps}}$. The default decision spacing is $T / n_{\mathrm{periods}}$. |
| `simulation.proportion_informed` | Baseline informedness ratio $\psi$, i.e. the fraction of market-taker intensity driven by the informed mispricing component. |

### Hawkes and Market-Taker Parameters

These parameters define the marked Hawkes process, the informed/uninformed gain functions, and the market-taker order-size mechanism.

| Parameter | Meaning |
| --- | --- |
| `hawkes.K` | Number of size bins per side. The Hawkes process has $2K$ dimensions: $K$ market-buy dimensions and $K$ market-sell dimensions. |
| `hawkes.R` | Number of exponential kernels per excitation pair in the sum-of-exponentials Hawkes specification. |
| `hawkes.alpha_AA_norms` | Integrated same-side excitation template. It is expanded into the ask-to-ask and bid-to-bid Hawkes excitation blocks. |
| `hawkes.alpha_AB_norms` | Integrated cross-side excitation template. It is expanded into the ask-to-bid and bid-to-ask Hawkes excitation blocks. |
| `hawkes.beta_all` | Exponential decay rates $\beta_r$ for the Hawkes kernels. Its length should match `hawkes.R`. |
| `hawkes.w` | Mixture weights across exponential kernels. The weights should sum to one. |
| `hawkes.mu_ask` | Baseline market-buy intensities by size bin. The bid-side baseline is copied from this vector in `build_traders_args`. |
| `hawkes.bin_sizes` | Size-bin scale parameters used by the queue-scaled market-taker size mechanism. |
| `hawkes.eta` | Spread sensitivity $\eta$. Larger values dampen market-taker arrivals more strongly when the relevant quote is far from the microprice. |
| `hawkes.zeta` | Mispricing sensitivity $\zeta$. Larger values strengthen the informed component's reaction to $I_t=S_t-P_t^{\mathrm{micro}}$. |
| `hawkes.alpha_scale` | Global multiplier applied to the constructed Hawkes excitation tensor `alpha_all`. |
| `hawkes.fundamental_model` | Categorical. Selects the latent fundamental model. Options parsed by the environment are `bm`, `gbm`, `event_info`, and `gbm_option_bs`. The paper-facing default is `bm`. |
| `hawkes.taker_size_mode` | Categorical. Options are `fixed` and the fallback `queue_scaled`. In `fixed`, size bins are absolute integer ranges. In `queue_scaled`, size bins scale with current best-side liquidity. |
| `hawkes.fixed_size_bin_edges` | Inclusive upper bounds for fixed taker-size bins. Required when `hawkes.taker_size_mode` is `fixed`; length must equal `hawkes.K`. |
| `hawkes.mm_max_levels_per_side` | Optional cap on the number of distinct active price levels per market maker per side. May be `None`, a scalar, or a side dictionary with `bid`/`ask`. |
| `hawkes.mm_max_qty_per_side` | Optional cap on total resting quantity per market maker per side. May be `None`, a scalar, or a side dictionary with `bid`/`ask`. |
| `hawkes.mm_cancel_policy` | Categorical. Options implemented are `least_competitive_oldest` and `oldest`. The first cancels the level farthest from mid, breaking ties by age; the second prioritizes age. |

### Environment and Limit-Order-Book Parameters

These parameters define the multi-agent LOB environment, the fundamental volatility, quote constraints, reward accounting, and observation shape.

| Parameter | Meaning |
| --- | --- |
| `env.n_agents` | Number of trainable market-maker agents. It should be consistent with the keys in `mm_types`. |
| `env.initial_price` | Initial market price and baseline fundamental level for the main `bm`/`gbm` models. |
| `env.rate` | Risk-free/drift parameter used by geometric Brownian and option-pricing variants. |
| `env.mu` | Drift of the arithmetic Brownian fundamental when present. In the default paper-facing setup this is zero. |
| `env.sigma` | Fundamental volatility $\sigma$. This is also changed by non-stationary volatility regimes. |
| `env.inventory_limit` | Maximum absolute inventory allowed for each market maker. |
| `env.price_upper_bound` | Upper bound imposed on admissible prices/fundamental values where relevant. |
| `env.price_lower_bound` | Lower bound imposed on admissible prices/fundamental values. The `bm` model uses this to keep the fundamental non-negative. |
| `env.tick_size` | Tick size $\Delta p$ used for price canonicalization and discrete quote levels. |
| `env.max_ticks` | Maximum distance from the mid at which an action may post a new quote. |
| `env.max_prev_levels` | Number of price levels around the mid included in the observation tensors. This is the `L` used by the actor/critic model. |
| `env.max_open_levels` | Maximum admissible distance from the mid for resting quotes. Quotes beyond this band are removed after taker-driven price changes. |
| `env.rebate` | Per-unit liquidity-provider rebate paid when a market maker's resting order is filled. |
| `env.post_background_liq` | Whether to post non-trainable background liquidity to reduce empty-book degeneracy. |
| `env.order_ttl_steps` | Time-to-live threshold, in decision steps, after which old quotes may be cancelled unless protected. |
| `env.keep_top_k` | Number of closest quotes per market maker per side protected from TTL cancellation. |
| `env.obs_history_len` | Length of the fixed history window included in each actor observation. |

### Market-Maker Population Parameters

`mm_types` maps each concrete agent id to a policy family. The policy family determines which shared RLlib policy controls the agent.

| Parameter | Meaning |
| --- | --- |
| `mm_types["mm_i"]` | Policy family assigned to agent `mm_i`. Default paper-facing families are `agg`, `cons`, `quasi-inf-agg`, and `quasi-inf-cons`. |

`mm_type_params` gives parameters for each policy family.

| Parameter | Meaning |
| --- | --- |
| `mm_type_params.<type>.phi` | Running inventory-aversion coefficient $\phi_i$ in the reward. |
| `mm_type_params.<type>.alpha` | Terminal inventory-aversion coefficient $\alpha_i$ in the reward. |
| `mm_type_params.<type>.signal_sigma` | Noise scale of the private fundamental signal. A value of zero means the agent receives no informative private signal indicator. |

The default active types are:

- `agg`: lower inventory aversion, no private signal;
- `cons`: higher inventory aversion, no private signal;
- `quasi-inf-agg`: lower inventory aversion, noisy private fundamental proxy;
- `quasi-inf-cons`: higher inventory aversion, noisy private fundamental proxy.

### Non-Stationary Regime Parameters

The `regime` block changes $\psi$ and $\sigma$ during an episode.

| Parameter | Meaning |
| --- | --- |
| `regime.enabled` | Whether regime switching is active. If `False`, the simulation uses the baseline `simulation.proportion_informed` and `env.sigma`. |
| `regime.modes` | Categorical. Options are `step0`, `fixed_step_fixed_regime`, `fixed_step_different_regimes`, `random_step_fixed_regime`, `random_step_different_regimes`, `fixed_multi_step_different_regimes`, `random_multi_step_different_regimes`, and `all`. |

Common setup fields:

| Parameter | Meaning |
| --- | --- |
| `<mode>_setup.known` | Whether agents observe the current regime variables in their local observation. |
| `<mode>_setup.information_regimes` | Candidate informedness ratios $\psi$ sampled by stochastic regime modes. |
| `<mode>_setup.volatility_regimes` | Candidate volatility values $\sigma$ sampled by stochastic regime modes. |
| `<mode>_setup.informed_ratio` | Fixed post-switch informedness ratio used by fixed-regime modes. |
| `<mode>_setup.volatility` | Fixed post-switch volatility used by fixed-regime modes. |

Mode-specific setup fields:

| Parameter | Meaning |
| --- | --- |
| `step0_setup` | Samples one pair from `information_regimes` and `volatility_regimes` at episode start. |
| `fixed_step_fixed_regime_setup.step` | Fixed decision step at which the environment switches to `informed_ratio` and `volatility`. |
| `fixed_step_different_regimes_setup.step` | Fixed decision step at which a new pair is sampled from the regime lists. |
| `random_step_fixed_regime_setup.random_step_range` | Inclusive step range from which the switch step is sampled before applying fixed `informed_ratio` and `volatility`. |
| `random_step_different_regimes_setup.random_step_range` | Inclusive step range from which the switch step is sampled before sampling a new regime pair. |
| `fixed_multi_step_different_regimes_setup.steps` | List of decision steps at which new regime pairs are sampled. |
| `random_multi_step_different_regimes_setup.random_steps_range` | Inclusive range from which multiple switch steps are sampled. |
| `random_multi_step_different_regimes_setup.n_regime_changes` | Number of random step-regime changes to schedule. |
| `all_setup.lambda` | Intensity of continuous-time exponential waiting times between regime changes in `all` mode. |

### PPO and Training Parameters

These parameters do not define the market model in the paper; they control the RLlib/PPO optimizer used to train policies.

| Parameter | Meaning |
| --- | --- |
| `ppo.gamma` | PPO discount factor. |
| `ppo.lambda_` | Generalized advantage estimation parameter. |
| `ppo.lr` | Base learning-rate field retained in the config; the active setup uses schedules. |
| `ppo.lr_schedule` | Global learning-rate schedule as `[timestep, value]` pairs. |
| `ppo.clip_param` | PPO clipping parameter. |
| `ppo.train_batch_size` | RLlib training batch size in agent steps. |
| `ppo.num_sgd_iter` | Number of SGD passes per PPO update. |
| `ppo.vf_loss_coeff` | Value-function loss coefficient. |
| `ppo.vf_clip_param` | Value-function clipping range. |
| `ppo.entropy_coeff` | Constant entropy coefficient retained in the config; the active setup uses `entropy_schedule`. |
| `ppo.entropy_schedule` | Entropy coefficient schedule as `(timestep, value)` pairs. |
| `ppo.sgd_minibatch_size` | PPO minibatch size. |
| `ppo.num_env_runners` | Number of RLlib environment runners. The default `0` keeps sampling local. |
| `ppo.num_envs_per_env_runner` | Number of vectorized environments per runner. |
| `ppo.count_steps_by` | Categorical RLlib setting. The default is `agent_steps`; another RLlib option is `env_steps`. |
| `ppo.kl_target` | Target KL divergence used by PPO. |
| `ppo.kl_target_schedule` | Iteration-indexed schedule for adapting the KL target through callbacks. |
| `ppo.kl_coeff` | Initial KL penalty coefficient. |
| `ppo.grad_clip` | Gradient clipping threshold. |
| `ppo.per_policy` | Optional per-policy overrides for learning schedules and model configuration. |

### Per-Policy Model Overrides

Entries under `ppo.per_policy.<policy_id>` override the default settings for a policy family. The active defaults use policy-specific learning-rate schedules and give quasi-informed policies an actor MoE that uses mispricing information.

| Parameter | Meaning |
| --- | --- |
| `ppo.per_policy.<policy_id>.lr_schedule` | Learning-rate schedule for that policy only. |
| `ppo.per_policy.<policy_id>.entropy_schedule` | Optional shorthand for a per-policy entropy schedule. It is converted internally to `entropy_coeff_schedule`. |
| `ppo.per_policy.<policy_id>.model.custom_model_config.actor_moe.enabled` | Whether the actor uses a mixture-of-experts head. |
| `ppo.per_policy.<policy_id>.model.custom_model_config.actor_moe.mode` | Categorical. Options parsed by `models2.py` are `none`, `inv_only`, `inv_mispricing`, and `inv_est_mispricing`. |
| `actor_moe.gate_type` | Categorical. Options are `hard` and `soft`. Controls deterministic versus sigmoid gating. |
| `actor_moe.inv_gate_slope` | Slope for soft inventory gating. |
| `actor_moe.inv_deadband` | Inventory interval around zero treated as neutral. |
| `actor_moe.mp_gate_slope` | Slope for soft mispricing gating. |
| `actor_moe.mp_deadband` | Mispricing interval around zero treated as neutral. |
| `actor_moe.append_mp_hat_to_actor_in` | Used only in `inv_est_mispricing`; appends the learned mispricing estimate to actor features. |

The generated default critic configuration also supports the following model parameters if overridden through `custom_model_config`:

| Parameter | Meaning |
| --- | --- |
| `critic_moe.enabled` | Whether the centralized critic uses a mixture-of-experts value head. |
| `critic_moe.gate_type` | Categorical. Options are `hard` and `soft`. |
| `critic_moe.price_source` | Categorical. Options are `mid` and `last`; selects the market price used to compute critic mispricing. |
| `critic_moe.deadband` | Mispricing interval around zero treated as neutral by critic gating. |
| `critic_moe.gate_slope` | Slope for soft critic mispricing gating. |
| `critic_moe.inv_gate_type` | Categorical. Options are `hard` and `soft`; controls critic inventory gating. |
| `critic_moe.inv_gate_slope` | Slope for soft critic inventory gating. |
| `critic_moe.inv_deadband` | Inventory interval around zero treated as neutral by critic gating. |

### Implementation and Legacy Parameters

The following parameters are useful for running experiments but are not central objects of the paper's main mathematical model.

| Parameter | Meaning |
| --- | --- |
| `env.option_type` | Categorical. Options are `call` and `put`. Used only by the optional `gbm_option_bs` derivative-style fundamental model. |
| `env.option_strike` | Strike used by the optional `gbm_option_bs` model. |
| `env._use_hawkes_warm_start` | Whether to initialize raw Hawkes intensities near the stationary mean of the linear Hawkes process. This is an implementation choice to reduce burn-in. |
| `env.training_gamma` | Legacy environment-side discounting/reward-weighting parameter. PPO's active discounting is controlled by `ppo.gamma`. |
| `hawkes.event_prior_pi` | Legacy parameter for the `event_info` model, not part of the main Brownian-fundamental paper setup. |
| `hawkes.event_sigma` | Legacy parameter for the `event_info` model, not part of the main Brownian-fundamental paper setup. |
| `hawkes.fundamental_model = "event_info"` | Legacy event-information model branch. Some paths are incomplete and raise `NotImplementedError` in fundamental evolution. |
| `hawkes.fundamental_model = "gbm_option_bs"` | Experimental derivative-pricing branch where the traded fundamental is a Black-Scholes option value driven by an underlying GBM. |
| `mm_type_params.exp-cons` | Extra inactive market-maker type retained from earlier experiments. It is not used unless referenced in `mm_types`. |
| `mm_type_params.exp_agg` | Extra inactive market-maker type retained from earlier experiments. It is not used unless referenced in `mm_types`. |
| `ppo.lr` and `ppo.entropy_coeff` | Retained scalar hyperparameters; the current PPO config uses schedules instead. |
| Background-liquidity internals | Additional constructor arguments exist in `Ogata_fixedTimeGrid.py` for background-liquidity shape (`max_ticks_liquidity`, `background_best_depth_frac`, `background_min_depth`, `background_max_depth`, `background_slope`). They are not currently exposed in `CONFIG` by `build_env_kwargs`. |
| Optional `traders_args` hooks | The environment can parse additional direct `traders_args` fields such as `volume_levels`, `timestep_function`, `zeta_function_ask`, `zeta_function_bid`, `derivative_signal_space`, `option_sigma`, and `bs_min_tau`. These are not part of the current top-level `CONFIG` and are mainly hooks for experimentation. |

## Dependencies

The code relies on the scientific Python and reinforcement-learning stack used by the scripts:

- Python
- NumPy
- pandas
- matplotlib
- PyTorch
- Ray RLlib
- PettingZoo
- Gymnasium
- Optuna
- dm-tree / `tree`
- Jupyter, for the notebooks


## Outputs and Artifacts

Training functions write run directories containing:

- `config_used.json` with the exact configuration for the run,
- `train_log.jsonl` with per-iteration training summaries,
- `training_history.json` with policy-level metrics,
- `iter_XXXX/` RLlib checkpoints.

Evaluation and plotting functions can produce CSV summaries and figures for terminal wealth, cash, inventory, spreads, posted volumes, cancellation behavior, price/fundamental paths, depth heatmaps, and non-stationary regime diagnostics.

## Current Status

This repository is the working research implementation for the publication project. It is intended to document and reproduce the central simulator, learning setup, calibration machinery, and evaluation logic, not to provide a polished public package. Before using it as a fresh standalone clone, expect to verify dependency versions, checkpoint compatibility, local paths for saved experiments, and any legacy imports from earlier simulator variants.

## Generative AI Use

The code in this repository was written principally by Konrad Ochędzan. Generative AI assistance, specifically ChatGPT, has been used as an editorial and programming aid for selected code and text revisions. The research design, mathematical formulation, implementation decisions, validation of outputs, and final responsibility for the code and manuscript content remain with Konrad Ochędzan. ChatGPT is not an author or contributor in the scholarly-authorship sense, and its use should be understood as assisted editing and development support under human review.

## Citation

If you use this work, cite the preprint:

```bibtex
@misc{ochedzan2026marketinformedness,
  title  = {Market Informedness and Market-Maker Profitability: The Trade-Off Between Adverse Selection and Price Discovery},
  author = {Konrad Ochędzan and Nino Antulov-Fantulin},
  year   = {2026},
  eprint = {2606.05882},
  archivePrefix = {arXiv},
  primaryClass = {q-fin.TR},
  url    = {https://arxiv.org/abs/2606.05882}
}
```
