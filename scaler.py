# selective_obs_normalizer.py
from typing import Any, Collection, Dict, List, Optional, Union

import gymnasium as gym
import numpy as np
import tree
from gymnasium.spaces import Box, Discrete, MultiDiscrete

from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core.rl_module.rl_module import RLModule
from ray.rllib.utils.annotations import override
from ray.rllib.utils.filter import MeanStdFilter as _MeanStdFilter, RunningStat
from ray.rllib.utils.typing import AgentID, EpisodeType, StateDict
from ray.util.annotations import PublicAPI


@PublicAPI(stability="alpha")
class SelectiveObsNormalizer(ConnectorV2):
    """Mean/std normalize only selected obs keys + normalize `state` except the has_signal slice.

    - Normalizes only keys that make sense (prices/wealth/volumes/liquidity).
    - Leaves `time`, `has_signal`, and `agent_id` unchanged.
    - Normalizes `state` but keeps the per-agent has_signal slice unchanged:
        state layout assumed as:
        [4 global scalars] +
        [inv(N), cash(N), alpha(N), phi(N), priv(N), has_signal(N)] +
        [queue tensors ...]
      i.e. has_signal slice is [4+5N : 4+6N].
    """

    def __init__(
        self,
        *,
        normalize_keys: Optional[List[str]] = None,
        normalize_state: bool = True,
        multi_agent: bool = True,
        de_mean_to_zero: bool = True,
        de_std_to_one: bool = True,
        clip_by_value: Optional[float] = 10.0,
        update_stats: bool = True,
        max_update_steps: int = 100_000,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self._multi_agent = multi_agent
        self.normalize_state = normalize_state

        # Default to keys that are continuous and high dynamic range in setup.
        self.normalize_keys = set(
            normalize_keys
            or [
                "inv",
                "cash",
                "market_mid",
                "market_price",
                "priv_signal",
                "own_bid_volumes",
                "own_ask_volumes",
                "other_bid_liquidity",
                "other_ask_liquidity",
            ]
        )
        self.normalize_keys.discard("regime_known")
        self.normalize_keys.discard("regime_informed_ratio")
        self.normalize_keys.discard("regime_sigma")
        self._history_col_to_key = {
            0: "market_mid",     # best_bid  -> reuse market_mid scaler
            1: "market_mid",     # best_ask  -> reuse market_mid scaler
            2: "market_price",
            3: "priv_signal",
            4: "inv",
            5: "cash",
        }
        self.de_mean_to_zero = de_mean_to_zero
        self.de_std_to_one = de_std_to_one
        self.clip_by_value = clip_by_value
        self._update_stats = update_stats

        # Per-agent filters:
        # - dict filter for selected obs keys
        # - vector filter for `state` excluding has_signal slice
        self._filters: Optional[Dict[AgentID, _MeanStdFilter]] = None
        self._state_filters: Optional[Dict[AgentID, _MeanStdFilter]] = None

        self.max_update_steps = max_update_steps 
        self._total_steps_seen = 0

    @override(ConnectorV2)
    def recompute_output_observation_space(
        self,
        input_observation_space: gym.Space,
        input_action_space: gym.Space,
    ) -> gym.Space:
        # Keep same structure; only widen Box bounds for keys we normalize (optional clip).
        if self.clip_by_value is None:
            return input_observation_space

        if isinstance(input_observation_space, gym.spaces.Dict):
            new_spaces = {}
            for k, sp in input_observation_space.spaces.items():
                if isinstance(sp, Box) and (
                    k in self.normalize_keys or (self.normalize_state and k == "state") or (k == "history")
                ):
                    new_spaces[k] = Box(
                        low=-self.clip_by_value,
                        high=self.clip_by_value,
                        shape=sp.shape,
                        dtype=sp.dtype,
                    )
                else:
                    new_spaces[k] = sp
            return gym.spaces.Dict(new_spaces)

        # Non-dict obs spaces: normalize whole Box.
        if isinstance(input_observation_space, Box):
            return Box(
                low=-self.clip_by_value,
                high=self.clip_by_value,
                shape=input_observation_space.shape,
                dtype=input_observation_space.dtype,
            )
        return input_observation_space

    def _init_new_filters(self) -> None:
        assert isinstance(
            self.input_observation_space, gym.spaces.Dict
        ), "SelectiveObsNormalizer expects a Dict observation space."

        n_agents = int(np.prod(self.input_observation_space.spaces["agent_id"].shape))

        # Build dict-shape for the selected keys.
        key_shapes: Dict[str, Any] = {}
        for k in self.normalize_keys:
            sp = self.input_observation_space.spaces.get(k, None)
            if sp is None:
                continue
            if isinstance(sp, (Discrete, MultiDiscrete)):
                continue
            if isinstance(sp, Box):
                key_shapes[k] = np.array(sp.shape)
            else:
                # If you ever have nested dicts, you can extend this.
                continue

        # Build `state` shape excluding has_signal slice.
        state_no_mask_dim = None
        if self.normalize_state and "state" in self.input_observation_space.spaces:
            state_dim = int(np.prod(self.input_observation_space.spaces["state"].shape))
            # Remove has_signal (N) from state normalization vector.
            regime_skip_dim = 2 if ("regime_informed_ratio" in self.input_observation_space.spaces and "regime_sigma" in self.input_observation_space.spaces) else 0
            state_no_mask_dim = state_dim - n_agents - regime_skip_dim
            if state_no_mask_dim <= 0:
                raise ValueError(
                    f"state_dim={state_dim} not compatible with n_agents={n_agents}."
                )

        # Create per-agent filter dict.
        if not self._multi_agent:
            agent_ids = [None]
        else:
            # Filters get created lazily per agent id in __call__ when needed.
            agent_ids = []

        self._filters = {}
        self._state_filters = {}

        # If multi-agent, we create filters on-demand (first time we see an agent_id).
        if agent_ids:
            for aid in agent_ids:
                self._filters[aid] = _MeanStdFilter(
                    key_shapes,
                    demean=self.de_mean_to_zero,
                    destd=self.de_std_to_one,
                    clip=self.clip_by_value,
                )
                if state_no_mask_dim is not None:
                    self._state_filters[aid] = _MeanStdFilter(
                        np.array((state_no_mask_dim,)),
                        demean=self.de_mean_to_zero,
                        destd=self.de_std_to_one,
                        clip=self.clip_by_value,
                    )

    def _ensure_agent_filters(self, agent_id: AgentID) -> None:
        if self._filters is None or self._state_filters is None:
            self._init_new_filters()

        if agent_id in self._filters:
            return

        # Create filters for this agent_id on first sight.
        assert isinstance(self.input_observation_space, gym.spaces.Dict)
        key_shapes: Dict[str, Any] = {}
        for k in self.normalize_keys:
            sp = self.input_observation_space.spaces.get(k, None)
            if isinstance(sp, Box):
                key_shapes[k] = np.array(sp.shape)

        # Infer N and state_no_mask_dim again.
        n_agents = int(np.prod(self.input_observation_space.spaces["agent_id"].shape))

        state_no_mask_dim = None
        if self.normalize_state and "state" in self.input_observation_space.spaces:
            state_dim = int(np.prod(self.input_observation_space.spaces["state"].shape))
            regime_skip_dim = 2 if ("regime_informed_ratio" in self.input_observation_space.spaces and "regime_sigma" in self.input_observation_space.spaces) else 0
            state_no_mask_dim = state_dim - n_agents - regime_skip_dim

        self._filters[agent_id] = _MeanStdFilter(
            key_shapes,
            demean=self.de_mean_to_zero,
            destd=self.de_std_to_one,
            clip=self.clip_by_value,
        )
        if state_no_mask_dim is not None:
            self._state_filters[agent_id] = _MeanStdFilter(
                np.array((state_no_mask_dim,)),
                demean=self.de_mean_to_zero,
                destd=self.de_std_to_one,
                clip=self.clip_by_value,
            )

    @override(ConnectorV2)
    def __call__(
        self,
        *,
        rl_module: RLModule,
        batch: Dict[str, Any],
        episodes: List[EpisodeType],
        explore: Optional[bool] = None,
        persistent_data: Optional[dict] = None,
        **kwargs,
    ) -> Any:
        if self._filters is None or self._state_filters is None:
            self._init_new_filters()

        batch_steps = sum(len(e) for e in episodes)
        self._total_steps_seen += batch_steps

        # Update running stats only during exploration/sample collection.
        do_update = bool(
                    self._update_stats and 
                    self._total_steps_seen < self.max_update_steps and 
                    (explore is None or explore)
                )

        # Replace observations inside episodes (classic preprocessor behavior). :contentReference[oaicite:0]{index=0}
        for sa_episode in self.single_agent_episode_iterator(episodes):
            self._ensure_agent_filters(sa_episode.agent_id)

            obs = sa_episode.get_observations(indices=-1)

            # If obs isn't a dict, just leave it.
            if not isinstance(obs, dict):
                sa_episode.set_observations(at_indices=-1, new_data=obs)
                sa_episode.observation_space = self.observation_space
                continue

            new_obs = dict(obs)

            # 1) Normalize selected top-level keys.
            to_norm = {}
            for k in self.normalize_keys:
                if k in obs:
                    v = obs[k]
                    if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number):
                        v = np.clip(v, -1e6, 1e6)
                        to_norm[k] = v.astype(np.float32, copy=False)
            if len(to_norm) > 0:
                normed = self._filters[sa_episode.agent_id](to_norm, update=do_update)
                for k, v in normed.items():
                    new_obs[k] = v
            # 1b) Normalize `history` using already-existing per-key running stats.
            #     IMPORTANT: do NOT update stats from history (avoids double counting).
            if "history" in obs and isinstance(obs["history"], np.ndarray):
                hist = obs["history"].astype(np.float32, copy=False)
                hist = np.clip(hist, -1e6, 1e6)

                # Expect (H, F). If layout changes, adjust mapping in __init__.
                if hist.ndim == 2 and hist.shape[1] >= max(self._history_col_to_key.keys()) + 1:
                    out_hist = hist.copy()

                    # Access per-key RunningStat objects 
                    rs_tree = getattr(self._filters[sa_episode.agent_id], "running_stats", None)
                    if isinstance(rs_tree, dict):
                        for col, key in self._history_col_to_key.items():
                            rs = rs_tree.get(key, None)
                            if rs is None:
                                continue

                            mean = getattr(rs, "mean", None)
                            var = getattr(rs, "var", None)
                            std = getattr(rs, "std", None)

                            # RLlib RunningStat commonly provides mean/var; compute std if needed.
                            if std is None and var is not None:
                                std = np.sqrt(var + 1e-12)

                            if mean is None or std is None:
                                continue

                            # work in (H,1) to broadcast correctly even if mean/std are shape (1,)
                            x = out_hist[:, col:col + 1]

                            if self.de_mean_to_zero:
                                x = x - mean
                            if self.de_std_to_one:
                                x = x / (std + 1e-8)

                            if self.clip_by_value is not None:
                                x = np.clip(x, -self.clip_by_value, self.clip_by_value)

                            out_hist[:, col] = x[:, 0]

                        new_obs["history"] = out_hist
            # 2) Normalize `state` except has_signal slice AND (if present) regime scalars [psi, sigma].
            if self.normalize_state and "state" in obs and sa_episode.agent_id in self._state_filters:
                state = obs["state"].astype(np.float32, copy=False)
                state = np.clip(state, -1e6, 1e6)

                # In this env, agent_id is one-hot length N.
                n_agents = int(np.prod(np.asarray(obs["agent_id"]).shape))

                # Detect whether state includes regime scalars in the global prefix:
                # expected global prefix:
                #   4 -> [mid, last, fund, t_norm]
                #   6 -> [mid, last, fund, t_norm, psi, sigma]
                has_regime_obs = ("regime_informed_ratio" in obs) and ("regime_sigma" in obs)
                global_dim = 6 if has_regime_obs else 4

                # Build boolean mask of indices to normalize.
                # Exclude:
                #  - regime scalars at indices [4:6] if global_dim==6
                #  - per-agent has_signal slice: [global_dim + 5N : global_dim + 6N]
                state_dim = state.shape[0]
                norm_mask = np.ones((state_dim,), dtype=bool)

                if global_dim == 6 and state_dim >= 6:
                    norm_mask[4:6] = False  # do not normalize (psi, sigma)

                mask_start = global_dim + 5 * n_agents
                mask_end = global_dim + 6 * n_agents
                if mask_end <= state_dim:
                    norm_mask[mask_start:mask_end] = False
                else:
                    # Layout mismatch -> skip state normalization safely.
                    new_obs["state"] = state
                    sa_episode.set_observations(at_indices=-1, new_data=new_obs)
                    sa_episode.observation_space = self.observation_space
                    continue

                vec = state[norm_mask]
                # Safety: if filter shape doesn't match, skip.
                if vec.shape[0] != int(np.prod(self._state_filters[sa_episode.agent_id].shape)):
                    new_obs["state"] = state
                else:
                    vec_norm = self._state_filters[sa_episode.agent_id](vec, update=do_update)
                    out_state = state.copy()
                    out_state[norm_mask] = vec_norm
                    new_obs["state"] = out_state


            sa_episode.set_observations(at_indices=-1, new_data=new_obs)
            sa_episode.observation_space = self.observation_space

        return batch

    # ---- state handling (checkpointing + syncing) ----

    @staticmethod
    def _filter_to_state(f: _MeanStdFilter) -> Dict[str, Any]:
        return {
            "shape": f.shape,
            "de_mean_to_zero": f.demean,
            "de_std_to_one": f.destd,
            "clip_by_value": f.clip,
            "running_stats": [s.to_state() for s in tree.flatten(f.running_stats)],
        }

    @staticmethod
    def _state_to_filter(f: _MeanStdFilter, st: Dict[str, Any]) -> None:
        f.shape = st["shape"]
        f.demean = st["de_mean_to_zero"]
        f.destd = st["de_std_to_one"]
        f.clip = st["clip_by_value"]
        f.running_stats = tree.unflatten_as(
            f.shape, [RunningStat.from_state(s) for s in st["running_stats"]]
        )

    @override(ConnectorV2)
    def get_state(
        self,
        components: Optional[Union[str, Collection[str]]] = None,
        *,
        not_components: Optional[Union[str, Collection[str]]] = None,
        **kwargs,
    ) -> StateDict:
        if self._filters is None or self._state_filters is None:
            self._init_new_filters()

        out: Dict[AgentID, Dict[str, Any]] = {}
        for aid, f in self._filters.items():
            out[aid] = {"obs": self._filter_to_state(f)}
            if aid in self._state_filters:
                out[aid]["state"] = self._filter_to_state(self._state_filters[aid])
        final_state = {"filters": out, "total_steps_seen": self._total_steps_seen}
        return final_state

    @override(ConnectorV2)
    def set_state(self, state: StateDict) -> None:
        self._total_steps_seen = state.get("total_steps_seen", 0)
        filter_data = state.get("filters", state)
        if self._filters is None or self._state_filters is None:
            self._init_new_filters()

        for aid, st in state.items():
            self._ensure_agent_filters(aid)
            if "obs" in st:
                self._state_to_filter(self._filters[aid], st["obs"])
            if "state" in st and aid in self._state_filters:
                self._state_to_filter(self._state_filters[aid], st["state"])

    @override(ConnectorV2)
    def merge_states(self, states: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_steps = max([st.get("total_steps_seen", 0) for st in states])
        self._total_steps_seen = max_steps
        
        if self._filters is None or self._state_filters is None:
            self._init_new_filters()
        

        # Merge by applying each provided state's running stats onto our local filters.
        for st in states:
            for aid, per_agent in st.items():
                self._ensure_agent_filters(aid)

                # Merge obs-filter
                ref = per_agent.get("obs", None)
                if ref is not None:
                    tmp = _MeanStdFilter(
                        ref["shape"],
                        demean=ref["de_mean_to_zero"],
                        destd=ref["de_std_to_one"],
                        clip=ref["clip_by_value"],
                    )
                    tmp.buffer = tree.unflatten_as(
                        ref["shape"],
                        [RunningStat.from_state(s) for s in ref["running_stats"]],
                    )
                    self._filters[aid].apply_changes(tmp, with_buffer=False)

                # Merge state-filter
                ref_s = per_agent.get("state", None)
                if ref_s is not None and aid in self._state_filters:
                    tmp_s = _MeanStdFilter(
                        ref_s["shape"],
                        demean=ref_s["de_mean_to_zero"],
                        destd=ref_s["de_std_to_one"],
                        clip=ref_s["clip_by_value"],
                    )
                    tmp_s.buffer = tree.unflatten_as(
                        ref_s["shape"],
                        [RunningStat.from_state(s) for s in ref_s["running_stats"]],
                    )
                    self._state_filters[aid].apply_changes(tmp_s, with_buffer=False)

        return self.get_state()
