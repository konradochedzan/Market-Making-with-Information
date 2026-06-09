from __future__ import annotations
import ray
from ray.rllib.env.wrappers.pettingzoo_env import PettingZooEnv
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
from ray.rllib.algorithms.ppo import PPOConfig
from pettingzoo.utils import wrappers
from derivatives import _norm_cdf, black_scholes_price, option_payoff
from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional, List
import numpy as np
from gymnasium import spaces
from pettingzoo.utils import ParallelEnv, wrappers
import torch
import random
import numpy.linalg
import copy
from collections import deque


"""

In this approach we implement environment with dynamic, continuous time market taker behavior and fixed time grid for market makers actions.

For the market takers we use Ogata's thinning algorithm to simulate arrivals from a Hawkes process with exponential kernels in a continuous time framework.

"""




class OrderBook:
    def __init__(self, initial_price=1.0, tick_size=0.01, rebate = 0,  max_own_orders_per_level=None):
        self.openBids = {} #Dictionary of open bids price : [[mm_i, quantity] for i in n_agents]
        self.openAsks = {} #Dictionary of open asks price : [[mm_i, quantity] for i in n_agents]
        self.marketMid = initial_price
        self.marketPrice = initial_price #price of last transaction
        self.tick_size = float(tick_size)
        self._tick_dec = max(0, int(np.rint(-np.log10(self.tick_size))))
        self.rebate = rebate
        self.max_own_orders_per_level = max_own_orders_per_level

    def _canon(self, x: float) -> float:
        return float(np.round(x, self._tick_dec))
    
    def updateMarketMid(self): # remember to call this after every timestamp in environment
        if self.openBids.keys() and self.openAsks.keys():
            bestBid = max(self.openBids.keys())
            bestAsk = min(self.openAsks.keys())
            self.marketMid = (bestBid + bestAsk) / 2
        else:
            self.marketMid = None

    def addBids(self, mm_id, bids: dict):
        for price, quantity in bids.items():
            if quantity <= 0:
                continue
            price = self._canon(price)
            self.openBids.setdefault(price, []).append([mm_id, quantity])

    def addAsks(self, mm_id, asks: dict):
        for price, quantity in asks.items():
            if quantity <= 0:
                continue
            price = self._canon(price)
            self.openAsks.setdefault(price, []).append([mm_id, quantity])
    
    def removeBids(self, bid, quantity, agents):
        bid = self._canon(bid)
        if quantity < 0:
            raise ValueError("Quantity shouldn't be negative")
        if quantity == 0:
            self.updateMarketMid(); return
        if bid not in self.openBids:
            self.updateMarketMid(); return

        total_quantity = sum(q for _, q in self.openBids[bid])
        if total_quantity <= quantity:
            for mm_id, qty in self.openBids[bid]:
                if bid not in agents[mm_id].bids:
                    raise ValueError(
                        "Offers in the order book for bid level:", bid, " are: ",
                        self.openBids, ". Agent ", mm_id, "has open bids ",
                        agents[mm_id].bids, " and open asks ", agents[mm_id].asks
                    )
                agents[mm_id].fillBid(bid, qty, self.marketMid, rebate = self.rebate)
            del self.openBids[bid]
            quantity_outstanding = quantity - total_quantity
            next_best_bid = max(self.openBids.keys(), default=None)
            if next_best_bid is not None and quantity_outstanding > 0:
                self.removeBids(next_best_bid, quantity_outstanding, agents)
        else:
            remaining = quantity
            new_list = []
            for j, (mm_id, qty) in enumerate(self.openBids[bid]):
                if remaining == 0:
                    new_list.extend(self.openBids[bid][j:])
                    break
                if remaining >= qty:
                    agents[mm_id].fillBid(bid, qty, self.marketMid, rebate = self.rebate)
                    remaining -= qty
                else:
                    agents[mm_id].fillBid(bid, remaining, self.marketMid, rebate = self.rebate)
                    new_list.append([mm_id, qty - remaining])
                    remaining = 0
                    new_list.extend(self.openBids[bid][j+1:])
                    break
            self.openBids[bid] = new_list
        self.updateMarketMid()

    def removeAsks(self, ask, quantity, agents):
        ask = self._canon(ask)
        if quantity < 0:
            raise ValueError("Quantity shouldn't be negative")
        if quantity == 0:
            self.updateMarketMid(); return
        if ask not in self.openAsks:
            self.updateMarketMid(); return

        total_quantity = sum(q for _, q in self.openAsks[ask])
        if total_quantity <= quantity:
            for mm_id, qty in self.openAsks[ask]:
                if ask not in agents[mm_id].asks:
                    raise ValueError(
                        "Offers in the order book for ask level:", ask, " are: ",
                        self.openAsks, ". Agent ", mm_id, "has open asks ",
                        agents[mm_id].asks, " and open bids ", agents[mm_id].bids
                    )
                agents[mm_id].fillAsk(ask, qty, self.marketMid, rebate = self.rebate)
            del self.openAsks[ask]
            quantity_outstanding = quantity - total_quantity
            next_best_ask = min(self.openAsks.keys(), default=None)
            if next_best_ask is not None and quantity_outstanding > 0:
                self.removeAsks(next_best_ask, quantity_outstanding, agents)
        else:
            remaining = quantity
            new_list = []
            for j, (mm_id, qty) in enumerate(self.openAsks[ask]):
                if remaining == 0:
                    new_list.extend(self.openAsks[ask][j:])
                    break
                if remaining >= qty:
                    agents[mm_id].fillAsk(ask, qty, self.marketMid, rebate = self.rebate)
                    remaining -= qty
                else:
                    agents[mm_id].fillAsk(ask, remaining, self.marketMid, rebate = self.rebate)
                    new_list.append([mm_id, qty - remaining])
                    remaining = 0
                    new_list.extend(self.openAsks[ask][j+1:])
                    break
            self.openAsks[ask] = new_list
        self.updateMarketMid()
            

class MarketMaker:
    def __init__(self,mm_id, alpha=0.1, phi = 0.01, eta = 1, signal_sigma = 0, max_orders_per_level = 5):
        self.bids = {} #Dictionary of open bids price : quantity
        self.asks = {} #Dictionary of open asks price : quantity
        self.spread = 0 
        self.cash = 0
        self.inventory = 0
        self.wealth = 0
        self.wealth_history = [self.wealth]
        self.inventory_history = [self.inventory] #keep track of inventory history for reward calculation
        self.cash_history = [self.cash]
        self.last_reward_components = {}
        self.realized_pnl = 0
        self.alpha = alpha #inventory penalty at terminal time
        self.phi = phi #inventory penalty over time
        self.signal_sigma = signal_sigma
        self.mm_id = mm_id
        self.eta = eta
        self.max_orders_per_level = max_orders_per_level
        self.bid_age = {}  # price -> int age (steps since last (re)quote at that price)
        self.ask_age = {}  # price -> int age


    def updateSpread(self): #helper updating each mm's spread, remember to call after every timestamp in environment
        if self.bids and self.asks:
            bestBid = max(self.bids.keys(), default=0)
            bestAsk = min(self.asks.keys(), default=float('inf'))
            self.spread = bestAsk - bestBid
        else:
            self.spread = None

    def placeBids(self, bids: dict, orderBook: OrderBook):
            """
            Place new bid orders, respecting a per-level cap on the number of own orders.

            For each price:
                - if self.max_orders_per_level is None: behave as before;
                - else: if own orders at this price >= cap, skip this new order.
            """
            # normalize and drop non-positive quantities
            raw = {
                orderBook._canon(p): int(q)
                for p, q in bids.items()
                if int(q) > 0
            }
            if not raw:
                return

            if self.max_orders_per_level is None:
                norm = raw
            else:
                cap = self.max_orders_per_level
                norm = {}
                for price, qty in raw.items():
                    queue = orderBook.openBids.get(price, [])
                    own_count = sum(1 for mm_id, _ in queue if mm_id == self.mm_id)
                    if own_count >= cap:
                        # skip this extra order completely
                        continue
                    norm[price] = norm.get(price, 0) + qty  # aggregate if repeated in one call

            if not norm:
                return

            # update this agent's aggregated bids
            for p, q in norm.items():
                self.bids[p] = self.bids.get(p, 0) + q
                self.bid_age[p] = 0

            # append entries in the book
            orderBook.addBids(self.mm_id, norm)
            orderBook.updateMarketMid()
            self.updateSpread()


    def placeAsks(self, asks: dict, orderBook: OrderBook):
            """
            Same logic as placeBids, but for asks.
            """
            raw = {
                orderBook._canon(p): int(q)
                for p, q in asks.items()
                if int(q) > 0
            }
            if not raw:
                return

            if self.max_orders_per_level is None:
                norm = raw
            else:
                cap = self.max_orders_per_level
                norm = {}
                for price, qty in raw.items():
                    queue = orderBook.openAsks.get(price, [])
                    own_count = sum(1 for mm_id, _ in queue if mm_id == self.mm_id)
                    if own_count >= cap:
                        continue
                    norm[price] = norm.get(price, 0) + qty

            if not norm:
                return

            for p, q in norm.items():
                self.asks[p] = self.asks.get(p, 0) + q
                self.ask_age[p] = 0

            orderBook.addAsks(self.mm_id, norm)
            orderBook.updateMarketMid()
            self.updateSpread()

        
    def fillBid(self, bid, quantity, market_mid, rebate=0):
        if bid in self.bids.keys():
            self.inventory += quantity

            # pay bid, receive rebate
            self.cash -= bid * quantity
            self.cash += rebate * quantity    # rebate increases cash

            if market_mid is not None:
                self.realized_pnl += (market_mid - bid) * quantity
                self.realized_pnl += rebate * quantity   # optional: track rebate in pnl too, makes sense to include it as most exchanges use rebate 

            self.bids[bid] -= quantity
            if self.bids[bid] == 0:
                del self.bids[bid]
                if bid in self.bid_age:
                    del self.bid_age[bid]

            self.updateSpread()
        else:
            raise ValueError("Trying to fill a bid that does not exist")


    def fillAsk(self, ask, quantity, market_mid, rebate=0):
        if ask in self.asks.keys():
            self.inventory -= quantity

            # receive ask, receive rebate
            self.cash += ask * quantity
            self.cash += rebate * quantity 

            if market_mid is not None:
                self.realized_pnl += (ask - market_mid) * quantity
                self.realized_pnl += rebate * quantity   # optional

            self.asks[ask] -= quantity
            if self.asks[ask] == 0:
                del self.asks[ask]
                if ask in self.ask_age:
                    del self.ask_age[ask]
            self.updateSpread()
        else:
            raise ValueError("Trying to fill an ask that does not exist")

        
    def updateInventoryHistory(self):
        self.inventory_history.append(self.inventory)

    # def reward_function(self, final_cash, final_inventory, fundamental_price,micro_price, inventory_history, dt, final = False, proportion_informed = 0.5):
    #     """
    #     We base the reward function on the paper "Market Making with Fads, Informed, and Uninformed Traders".
    #     The difference is that we use the min(fundamental price, market price) at terminal time instead of the market price for the terminal liquidation.
    #     This is justified by the economic fact that at terminal time the liquidating entity is an informed trader.

    #     The inventory penalty is composed of two parts, one penalizing the terminal inventory quadratically and one penalizing the inventory over time quadratically.
    #     This can vary between different market makers showing different risk aversions or regulatory constraints.
    #     """

    #     psi = proportion_informed
    #     #if not final:
    #     #    return self.eta * ((self.cash + inventory_history[-1]*(1-psi)*market_price + psi * np.minimum(inventory_history[-1] * fundamental_price, inventory_history[-1] * market_price))) - self.phi * np.square(inventory_history[-1]) * dt
    #     if final:
    #         if final_cash != self.cash:
    #             raise ValueError("Something wrong with cash at the end of episode")
            
    #         return final_cash + final_inventory * (1-psi)*micro_price + psi*np.minimum(final_inventory* fundamental_price, final_inventory*micro_price) - self.alpha * np.square(final_inventory)
        
    #     return 0

    def reward_function(
        self,
        final_cash,
        final_inventory,
        best_bid,
        best_ask,
        inventory_path,
        dt,
        final=False,
        n_episodes=100,
        proportion_informed=0.1
    ):
        """
        Step reward = delta liquidation-wealth - running inventory penalty
        Terminal reward = delta liquidation-wealth - terminal inventory penalty

        Stores a breakdown in `self.last_reward_components` for logging/debugging.
        """

        # Safety check
        if final_cash != self.cash:
            raise ValueError("Something wrong with cash at the end of episode")

        # previous wealth is stored on the MM (env appends wealth_history each step)
        prev_wealth = float(self.wealth_history[-1]) if len(self.wealth_history) > 0 else 0.0

        # previous cash (we will append cash_history at end of env.step, same as wealth_history)
        prev_cash = float(self.cash_history[-1]) if hasattr(self, "cash_history") and len(self.cash_history) > 0 else 0.0

        # inventory_path is updated earlier in step() 
        # Use -2 if available to get the previous-step inventory.
        if inventory_path is not None and len(inventory_path) >= 2:
            prev_inventory = float(inventory_path[-2])
        elif inventory_path is not None and len(inventory_path) == 1:
            prev_inventory = float(inventory_path[-1])
        else:
            prev_inventory = 0.0

        # liquidation price for inventory
        if final_inventory > 0:
            liq_price = float(best_bid)
        elif final_inventory < 0:
            liq_price = float(best_ask)
        else:
            liq_price = 0.0

        current_wealth = float(final_cash) + float(final_inventory) * liq_price
        delta_wealth = current_wealth - prev_wealth

        delta_cash = float(final_cash) - prev_cash
        delta_inventory = float(final_inventory) - prev_inventory

        # penalties
        running_inv_pen = float(self.phi * (final_inventory ** 2) * dt) if not final else 0.0
        terminal_inv_pen = float(self.alpha * (final_inventory ** 2)) if final else 0.0

        reward_unscaled = float(delta_wealth - running_inv_pen - terminal_inv_pen)
        reward_scaled = (1.0 / float(n_episodes)) * reward_unscaled

        # store breakdown for logging
        self.last_reward_components = {
            "prev_wealth": prev_wealth,
            "current_wealth": current_wealth,
            "delta_wealth": float(delta_wealth),
            "prev_cash": prev_cash,
            "delta_cash": float(delta_cash),
            "prev_inventory": prev_inventory,
            "delta_inventory": float(delta_inventory),
            "liq_price": liq_price,
            "running_inv_pen": running_inv_pen,
            "terminal_inv_pen": terminal_inv_pen,
            "reward_unscaled": reward_unscaled,
            "reward_scaled": float(reward_scaled),
            "final": bool(final),
        }

        return reward_scaled



class MarketMakerEnv(ParallelEnv):
    def __init__(self, traders_args, number_of_size_bins=3, bin_sizes = None, proportion_informed=0.5,
                 
                  mm_params = None, n_agents=2,inventory_limit=100,max_ticks = 10,

                  n_periods=100, initial_price=1, rebate = 0, rate=0.0, sigma=0.01, T =1,  price_upper_bound=10, price_lower_bound=0,
                  tick_size = 0.01, max_prev_levels=15, max_open_levels=15, seed = 42, include_effective = True,training_gamma = 1, n_order_slots=5,
                  order_ttl_steps=10, keep_top_k=2,obs_history_len=1,

                  _use_hawkes_warm_start = True,

                  post_background_liq = False, max_ticks_liquidity = None, background_best_depth_frac = 1.0, background_min_depth = 0, background_max_depth = 100, background_slope = 0.1,
                  kl_target_schedule = None,

                  regime_cfg = None,
                  ):
        """
        We implement a more complex approach to modelling incoming market orders. The paper „Market Making with Fads, Informed, and Uninformed Traders”
        introduced a mixture of informed and uninformed traders, where the uninformed traders arrive according to a Poisson process with intensity decreasing in the spread
        and the informed traders arrive according to a Poisson process with intensity increasing in the mispricing allowing traders to buy cheap and sell expensive assets.
        We want to, however, include a more profound approach with varying volumes and self-exciting processes as seen in "The role of volume in order book dynamics: a multivariate Hawkes process analysis".
        Hence, we create a new model - Informed and Uninformed Traders with Marked Hawkes Arrivals (IUTMHA).
        Regime approach can be seen in the paper "Optimal market making under partial information with general intensities".
        
        Traders arguments:

        traders_args: dictionary with parameters for Hawkes process
        number_of_size_bins: number of bins to discretize the order sizes into
        bin_sizes: List of size bin edges for discretizing order sizes
        proportion_informed: proportion of informed traders in the market, the rest are uninformed

        Market makers params:

        mm_params: dictionary with parameters for each market maker, keys are mm names, values are another dictionary with agent specific parameters
        inventory_limit: Maximum absolute inventory allowed
        n_agents: number of market makers in the environment
        max_ticks: Maximum distance from mid price allowed for quotes being posted

        
        Environment params:

        n_periods: number of time steps in one episode
        initial_price: Starting fundamental and market price
        rebate: Rebate received per share for providing liquidity
        rate: Drift of fundamental price (risk-neutral drift)
        sigma: Volatility of fundamental price
        T: Total time horizon in years (or any other time unit which would lead to changing sigma and rate accordingly)
        price_upper_bound: Maximum allowed price for quotes
        price_lower_bound: Minimum allowed price for quotes
        tick_size: Size of one tick in price levels
        max_open_levels: Maximum spread from mid price allowed for quotes existing in LOB
        max_prev_levels: Number of previous levels of the order book observable in the observation space
        seed: Random seed for reproducibility
        include_effective: Whether to include effective intensities in Hawkes kernel stability check
        training_gamma: Discount factor for training with reversed discounting - we want to maximize terminal wealth primarily
        n_order_slots: Number of slots that we allow each agent to have for each level. This mild restriction helps significantly reduce computing time. In reality agents rarely are able to hold more than a couple positions at one level.

        
        Warm start params:

        _use_hawkes_warm_start: Whether to use Hawkes warm start with prior events

        
        Background liquidity params:

        post_background_liq: Whether to post background liquidity in the order book
        max_ticks_liquidity: Maximum distance from mid price for background liquidity in ticks
        background_best_depth_frac: Fraction of volume at best depth to use as scale for background liquidity at first level beyond best
        background_min_depth: Minimum depth at first level beyond best for background liquidity
        background_max_depth: Maximum depth at first level beyond best for background liquidity, prevent accumulation of too much liquidity
        background_slope: Linear slope for background liquidity depth across levels

        """
        dtype = np.asarray(traders_args['mu_ask']).dtype
        # Agents params
        self.n_agents = n_agents
        self.mms_names = [f"mm_{i}" for i in range(n_agents)]
        self.agents = self.mms_names[:]
        self.possible_agents = self.mms_names[:]
        self.proportion_informed = proportion_informed
        self.proportion_uninformed = 1 - proportion_informed
        self.mm_params = mm_params
        self.inventory_limit = inventory_limit
        # --- action-size levels (posted volume levels) ---
        # 0 means "do not place a new order" on that side.
        # Levels 1..m map to concrete share volumes via this list.
        default_volume_levels = [1, 5, 10, 20]
        self.volume_levels = traders_args.get("volume_levels", default_volume_levels)

        # Validate
        if not isinstance(self.volume_levels, (list, tuple)) or len(self.volume_levels) == 0:
            raise ValueError("traders_args['volume_levels'] must be a non-empty list/tuple of positive ints.")

        self.volume_levels = [int(v) for v in self.volume_levels]
        if any(v <= 0 for v in self.volume_levels):
            raise ValueError("All entries in traders_args['volume_levels'] must be positive.")


        self.n_volume_levels = len(self.volume_levels)

        # --- Per-MM outstanding order caps (per side) + auto-cancel policy ---
        # Caps apply to:
        #   1) number of unique active price-levels per side (count cap)
        #   2) total outstanding quantity per side (volume cap)

        def _to_side_dict(v, allow_none: bool):
            if v is None and allow_none:
                return {"bid": None, "ask": None}
            if isinstance(v, dict):
                vb = v.get("bid", v.get("bids", None))
                va = v.get("ask", v.get("asks", None))
                if (vb is None or va is None) and not allow_none:
                    raise ValueError("Side cap dict must include both 'bid' and 'ask'.")
                return {
                    "bid": None if vb is None else int(vb),
                    "ask": None if va is None else int(va),
                }
            return {"bid": None if (v is None and allow_none) else int(v),
                    "ask": None if (v is None and allow_none) else int(v)}

        self.mm_max_levels_per_side = _to_side_dict(
            traders_args.get("mm_max_levels_per_side", 3), allow_none=True
        )
        self.mm_max_qty_per_side = _to_side_dict(
            traders_args.get("mm_max_qty_per_side", None), allow_none=True
        )

        self.mm_cancel_policy = str(
            traders_args.get("mm_cancel_policy", "least_competitive_oldest")
        ).lower()


        self.mms = {name: MarketMaker(mm_id = name, phi = self.mm_params[name]["phi"], alpha = self.mm_params[name]["alpha"], signal_sigma = self.mm_params[name]["signal_sigma"], max_orders_per_level = n_order_slots) for name in self.mms_names}
        self.signal_sigma = {name: float(self.mm_params[name].get("signal_sigma", 0.0))
                     for name in self.mms_names}
        self._last_priv = {name: 0.0 for name in self.mms_names}
        self._last_has  = {name: 0.0 for name in self.mms_names}
        self.max_ticks = max_ticks # maximum distance from mid price allowed for quotes being posted

        # Background liquidity

        self.background_mm_id = "mm_background"
        # Non-trainable MM (for background as we want to prevent too volatile and empty LOB) we don't care about its wealth, but it must support fillBid/fillAsk.
        self.mms[self.background_mm_id] = MarketMaker(
            mm_id=self.background_mm_id,
            phi=0.0,
            alpha=0.0,
            signal_sigma=0.0,
            max_orders_per_level = n_order_slots
        )
        
        # Note: we do NOT add background_mm_id to self.mms_names or self.agents.
        # It participates in the book but is not an RL agent.

        self.post_background_liq = post_background_liq

        if max_ticks_liquidity is None:
            # default: within observable depth and within levels that won't be auto-returned
            self.max_ticks_liquidity = int(min(max_prev_levels, max_open_levels))
        else:
            self.max_ticks_liquidity = int(max_ticks_liquidity)

        # Scale of background depth at the first level beyond best:
        # target_depth(0) ≈ max(background_min_depth,
        #                        background_best_depth_frac * best_depth_side)

        self.background_best_depth_frac = float(background_best_depth_frac)
        self.background_min_depth = int(background_min_depth)
        self.background_max_depth = int(background_max_depth)
        # Linear slope in tick index: depth_k ≈ depth_0 * (1 + background_slope * k)
        self.background_slope = float(background_slope)


        # Environment params
        self.include_effective = include_effective
        self.lambdas_ask = [0 for _ in range(number_of_size_bins)] # baseline intensities for k size bins
        self.lambdas_bid = [0 for _ in range(number_of_size_bins)]
        self.current_step = 0 # remember to keep track of it in the step function
        self.current_time = 0.0
        self.training_gamma = training_gamma

        self.timestep_function = traders_args.get("timestep_function", lambda x: T / n_periods)
        self.zeta_function_ask = traders_args.get("zeta_function_ask", lambda x: traders_args.get("zeta_ask", 1))
        self.zeta_function_bid = traders_args.get("zeta_function_bid", lambda x: traders_args.get("zeta_bid", 1))

        fundamental_model = traders_args.get("fundamental_model", "gbm")
        self.fundamental_model = fundamental_model

        if fundamental_model == "event_info":
            self.event_prior_pi    = float(traders_args.get("event_prior_pi", 0.5))
            self.event_sigma = float(traders_args.get("event_sigma", 0.8))
            self.event_sigma_schedule = traders_args.get("event_sigma_schedule", None)
            self.clip_eps = float(traders_args.get("clip_eps", 1e-9))
            self.event_payout = float(traders_args.get("event_payout", 1.0))
            self.precompute_event_path = bool(traders_args.get("precompute_event_path", False))
            self.event_X          = None

            self.initial_price = self.event_prior_pi * self.event_payout
            self.price_lower_bound = 0
            self.price_upper_bound = self.event_payout
        elif fundamental_model == "gbm" or fundamental_model == "bm":
            self.sigma = traders_args.get("sigma", sigma)
            self.rate = traders_args.get("rate", rate)
            self.initial_price = initial_price 
            self.price_lower_bound = price_lower_bound
            self.price_upper_bound = price_upper_bound
            self.mu = float(traders_args.get("mu", self.rate))

        elif fundamental_model == "gbm_option_bs":
            self.sigma = traders_args.get("sigma", sigma)
            self.rate  = traders_args.get("rate", rate)

            # Underlying spot at t=0: store in traders_args so reset can reuse it
            # without introducing a new environment attribute.
            if "underlying_initial_price" not in traders_args:
                traders_args["underlying_initial_price"] = float(initial_price)
            S0 = float(traders_args["underlying_initial_price"])
            self.event_X = S0

            if "option_strike" not in traders_args:
                traders_args["option_strike"] = float(S0)
            if "option_type" not in traders_args:
                traders_args["option_type"] = "call"
            if "option_sigma" not in traders_args:
                traders_args["option_sigma"] = float(self.sigma)
            if "bs_min_tau" not in traders_args:
                traders_args["bs_min_tau"] = 1e-8

            K        = float(traders_args["option_strike"])
            opt_type = str(traders_args["option_type"]).lower()
            opt_sig  = float(traders_args["option_sigma"])
            min_tau  = float(traders_args["bs_min_tau"])

            tau0 = float(T)
            # Traded instrument initial price = BS(S0, K, rate, option_sigma, tau0)
            self.initial_price = float(black_scholes_price(
                S0, K, float(self.rate), opt_sig, max(tau0, 0.0),
                option_type=opt_type, q=0.0, min_tau=min_tau
            ))

            # Bounds for the traded instrument remain controlled by ctor args
            self.price_lower_bound = price_lower_bound
            self.price_upper_bound = price_upper_bound

        self.fundamental_time = 0.0
        self.rebate = rebate
        self.n_order_slots = n_order_slots
        self.orderBook = OrderBook(initial_price=self.initial_price, tick_size=tick_size, rebate = self.rebate, max_own_orders_per_level=self.n_order_slots,)
        
        self.n_periods = n_periods
        self.T = T # terminal time
        if self.timestep_function is None:
            self.dt = T / n_periods # length of one time step
        else:
            self.dt = self.timestep_function(0)

        self.fundamental_price_history = [self.initial_price] 
        self.transactions = [self.initial_price] # history of transaction prices, needed for observation space
        # --- Continuous Time Event Logging ---
        self.event_times: List[float] = []
        self.event_market_prices: List[float] = []
        self.event_market_mids: List[float] = []
        self.event_fundamental_prices: List[float] = []
        self.event_best_bids: List[float] = []
        self.event_best_asks: List[float] = []
        self.event_depth_bid: list[np.ndarray] = [] 
        self.event_depth_ask: list[np.ndarray] = [] 
        self.event_lambda_ask: list[np.ndarray] = [] 
        self.event_lambda_bid: list[np.ndarray] = []
        self.event_types: list[str] = []
        self.event_wealth: dict[str, list[float]] = {
            name: [] for name in self.mms_names
        }
        # --- Regime config ---
        self.regime_cfg = dict(regime_cfg) if regime_cfg is not None else {}

        _mode = self.regime_cfg.get("mode", self.regime_cfg.get("modes", "step0"))
        # if someone passes a list/tuple (common mistake), take the first entry
        if isinstance(_mode, (list, tuple)):
            _mode = _mode[0] if len(_mode) else "step0"
        self.regime_mode = str(_mode)
        self._regime_applied_events: list[tuple[float, float, float, str, int]] = []

        # enabled: respect explicit key; otherwise infer "enabled" from non-empty cfg
        if "enabled" in self.regime_cfg:
            self.regime_enabled = bool(self.regime_cfg["enabled"])
        else:
            self.regime_enabled = bool(self.regime_cfg) and (self.regime_mode.lower() != "none")

        self.event_regime_psi: List[float] = []
        self.event_regime_sigma: List[float] = []


        # --- Specific Ogata Trade Tracking (For Scatter Plots) ---
        self.ogata_event_times: List[float] = []
        self.ogata_event_prices: List[float] = []
        self.ogata_event_size_bins: List[int] = []  # Track which size bin triggered

        self.tick_size = tick_size # size of one tick in price levels
        self.max_open_levels = max_open_levels # maximum spread from mid price allowed for quotes existing in LOB
        self.max_prev_levels = max_prev_levels

        self.order_ttl_steps=order_ttl_steps

        self.keep_top_k=int(keep_top_k)

        self.obs_history_len = int(max(1, obs_history_len))
        self._hist_feat_dim = 6
        self._obs_hist = None

        # 4  -> [mid, last, fund, t_norm]
        # 6N -> inv/cash (2N) + alpha/phi (2N) + priv (N) + mask (N)
        # plus per-agent queue tensors:
        #   per agent: own_bid (L*S) + other_bid (L*(S+1)) + own_ask (L*S) + other_ask (L*(S+1))
        #           = 2*L*S + 2*L*(S+1) = 2*L*(2*S+1)
        self.state_size = (
            6
            + 6 * self.n_agents
            + self.n_agents * (2 * self.max_prev_levels * (2 * self.n_order_slots + 1))
        )


        # Traders Hawkes params
        
        self.traders_args = copy.deepcopy(traders_args)
        if "psi" not in self.traders_args:
            self.traders_args["psi"] = float(self.proportion_informed)
        if "sigma" not in self.traders_args:
            self.traders_args["sigma"] = float(self.sigma)

        self._baseline_psi = float(self.traders_args["psi"])
        self._baseline_sigma = float(self.sigma)
        self.taker_size_mode = str(self.traders_args.get("taker_size_mode", "queue_scaled")).lower()
        self.number_of_size_bins = np.asarray(self.traders_args.get("number_of_size_bins", 3))
        # --- Baseline regime (restored at EVERY reset so regimes never persist across episodes) ---
        self._base_regime_psi = float(np.clip(float(self.traders_args.get("psi", self.proportion_informed)), 0.0, 1.0))
        self._base_regime_sigma = float(self.traders_args.get("sigma", getattr(self, "sigma", 0.0)))

        # --- Episode counter for per-episode randomness even if reset(seed=...) repeats ---

        self._base_seed = int(seed) if seed is not None else None

        
        self.size_bin_edges = np.asarray(
    self.traders_args.get("bin_sizes", list(range(1, self.number_of_size_bins + 1))),
    dtype=np.float64)
        fixed_edges = self.traders_args.get("fixed_size_bin_edges", None)
        self.fixed_size_bin_edges = None if fixed_edges is None else np.asarray(fixed_edges, dtype=np.int64)
        if self.taker_size_mode == "fixed":
            if self.fixed_size_bin_edges is None:
                raise ValueError("taker_size_mode='fixed' requires traders_args['fixed_size_bin_edges']")
            if len(self.fixed_size_bin_edges) != self.number_of_size_bins:
                raise ValueError("Length of fixed_size_bin_edges must equal number_of_size_bins")
            if self.fixed_size_bin_edges[0] < 1 or np.any(np.diff(self.fixed_size_bin_edges) <= 0):
                raise ValueError("fixed_size_bin_edges must be strictly increasing and start >= 1")
        else:
            if len(self.size_bin_edges) != self.number_of_size_bins:
                raise ValueError("Length of bin_sizes must equal number_of_size_bins")

        assert len(self.size_bin_edges) == self.number_of_size_bins, "Length of bin_sizes must be equal to number_of_size_bins"


        self.lambda_I_ask_list = []
        self.lambda_U_ask_list = []
        self.lambda_ask_list = []
        self.lambda_I_bid_list = []
        self.lambda_U_bid_list = []
        self.lambda_bid_list = []


        if 'alpha_ask' in self.traders_args:
            K = int(np.asarray(self.traders_args['alpha_ask']).shape[0])
        elif 'mu_ask' in self.traders_args:
            K = int(np.asarray(self.traders_args['mu_ask']).shape[0])
        else:
            raise ValueError("Cannot infer K. Provide alpha_ask or mu_ask in traders_args.")

        self.K_bins = K
        # Ensure Hawkes K matches the number of size bins
        if self.number_of_size_bins != self.K_bins:
            raise ValueError(f"number_of_size_bins={self.number_of_size_bins} must equal Hawkes K={self.K_bins}")

        self.C = 2 * K                                            # total components across sides
        alpha_all, beta_all = self._assemble_alpha_beta_all()

        self.hawkes_alpha = alpha_all.astype(np.float64)  # (C, C, R)
        self.hawkes_beta  = beta_all.astype(np.float64)   # (C, C, R)

        # Baseline intensity mu_i for each Hawkes dimension i:
        mu_ask = np.asarray(self.traders_args['mu_ask'], dtype=np.float64)  # (K,)
        mu_bid = np.asarray(self.traders_args['mu_bid'], dtype=np.float64)  # (K,)
        self.hawkes_mu = np.concatenate([mu_ask, mu_bid])                   # (C,)

        # Continuous Hawkes excitation state Z_{i,j,r}(t)
        self.hawkes_Z = np.zeros_like(self.hawkes_alpha, dtype=np.float64)  # (C, C, R)
        self.hawkes_lambda_raw = self.hawkes_mu.copy()                      # (C,)

        # Time at which hawkes_Z and hawkes_lambda_raw are defined
        self.hawkes_last_time = 0.0

        self.area_remaining_to_next_event = float(np.random.exponential(1.0))

        self._obs_hist = {name: deque(maxlen=self.obs_history_len) for name in self.mms_names}

        # Warm start params

        self._use_hawkes_warm_start = _use_hawkes_warm_start



        # helper
        self.period_offers = []

        # spaces
        # configure environment
        L = self.max_prev_levels          
        M = self.max_open_levels          
        price_min, price_max = 0.0, 1e6
        self.max_qty_open = int(max(self.volume_levels))                 # per-agent, per-level
        self.max_qty_prev = int(max(self.volume_levels) * self.n_agents * self.n_periods) # aggregated book depth

        self._tick_dec = max(0, int(np.rint(-np.log10(self.tick_size))))

        self.observation_space = spaces.Dict({
            # private scalars
            "inv": spaces.Box(-np.inf, np.inf, (1,), np.float64),
            "cash":        spaces.Box(-np.inf, np.inf, (1,), np.float64),
            "priv_signal": spaces.Box(-np.inf, np.inf, (1,), np.float64),
            "has_signal":  spaces.Box(0.0, 1.0, (1,), np.float64),
            "time":                  spaces.Box(0,1, (1,), dtype=np.float64),

            # LOB information in a matrices representing volume of each offer at each level and 
            # matrices representing foreign volume between our offers 
            # (last one is liquidity behind our best offer, if we don't have an offer, that's just total liquidity at that level)

            "own_bid_volumes": spaces.Box(
                0, self.max_qty_open, shape=(L, self.n_order_slots), dtype=np.int64
            ),
            "other_bid_liquidity": spaces.Box(
                0, self.max_qty_prev, shape=(L, self.n_order_slots+1), dtype=np.int64
            ),
            "own_ask_volumes": spaces.Box(
                0, self.max_qty_open, shape=(L, self.n_order_slots), dtype=np.int64
            ),
            "other_ask_liquidity": spaces.Box(
                0, self.max_qty_prev, shape=(L, self.n_order_slots+1), dtype=np.int64
            ),

            # market mid is book variable, market price is last transaction

            "market_mid":            spaces.Box(price_min, price_max, (1,), dtype=np.float64),
            "market_price":          spaces.Box(price_min, price_max, (1,), dtype=np.float64),

            # since the hawkes process is non Markovian, we provide past observations as part of the observation space
            "history": spaces.Box(-np.inf, np.inf, (self.obs_history_len, self._hist_feat_dim), dtype=np.float64),
            
            # this is used for centralized critic
            "state":      spaces.Box(-np.inf, np.inf, (self.state_size,), np.float64), #this is the global state, decentralized agents do not access it, but the centralized critic does
            "agent_id": spaces.Box(0.0, 1.0, (self.n_agents,), np.int64), # one-hot encoding of agent id for centralized critic

            # regime info
            "regime_known": spaces.Box(0.0, 1.0, (1,), np.float64),
            "regime_informed_ratio": spaces.Box(0.0, 1.0, (1,), np.float64),
            "regime_sigma": spaces.Box(0.0, np.inf, (1,), np.float64),

        })

        self.action_space = spaces.Dict({
            "ask_spread": spaces.Discrete(self.max_ticks),
            "bid_spread": spaces.Discrete(self.max_ticks),
            # 0..m where 0 means "no new order", 1..m map to concrete volumes
            "ask_size":   spaces.Discrete(self.n_volume_levels + 1),
            "bid_size":   spaces.Discrete(self.n_volume_levels + 1),
        }) 

        SEED = seed
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    # regime helpers
    def _regime_get_setup(self):
        """Return the per-mode setup dict from self.regime_cfg."""
        mode = self.regime_mode
        if mode == "step0":
            return self.regime_cfg.get("step0_setup", {})
        elif mode == "fixed_step_fixed_regime":
            return self.regime_cfg.get("fixed_step_fixed_regime_setup", {})
        elif mode == "fixed_step_different_regimes":
            return self.regime_cfg.get("fixed_step_different_regimes_setup", {})
        elif mode == "random_step_fixed_regime":
            return self.regime_cfg.get("random_step_fixed_regime_setup", {})
        elif mode == "random_step_different_regimes":
            return self.regime_cfg.get("random_step_different_regimes_setup", {})
        elif mode == "fixed_multi_step_different_regimes":
            return self.regime_cfg.get("fixed_multi_step_different_regimes_setup", {})
        elif mode == "random_multi_step_different_regimes":
            return self.regime_cfg.get("random_multi_step_different_regimes_setup", {})
        elif mode == "all":
            return self.regime_cfg.get("all_setup", {})
        else:
            # safe fallback
            return {}

    def _regime_is_known(self) -> bool:
        setup = self._regime_get_setup()
        return bool(setup.get("known", True))
    
    def _regime_sample_pair(self, info_list, vol_list, prev=None, ensure_different=False, max_tries=50):
        info_list = list(info_list)
        vol_list = list(vol_list)
        if not info_list or not vol_list:
            raise ValueError("Regime lists must be non-empty.")

        for _ in range(max_tries):
            psi = float(np.random.choice(info_list))
            sig = float(np.random.choice(vol_list))
            if not ensure_different or prev is None or (psi, sig) != prev:
                return psi, sig
        # fallback if cannot find different
        return psi, sig
    
    def _apply_regime(self, psi: float, sigma: float, *, at_time: float, at_step: int, reason: str):
        psi = float(np.clip(psi, 0.0, 1.0))
        sigma = float(max(sigma, 0.0))

        # (A) taker mixture used by microstructure intensity:
        self.traders_args["psi"] = psi

        # (B) reward liquidation mix:
        self.proportion_informed = psi
        self.proportion_uninformed = 1.0 - psi

        # (C) fundamental volatility (BM/GBM and also underlying in gbm_option_bs path):
        self.sigma = sigma
        self.traders_args["sigma"] = sigma  # keep config consistent

        # keep current regime values for obs/info
        self._regime_current_psi = psi
        self._regime_current_sigma = sigma
        self._regime_last_change_time = float(at_time)
        self._regime_last_change_step = int(at_step)
        self._regime_last_change_reason = str(reason)
        # record applied regime change for analysis (works for ALL modes)
        rec = (float(at_time), float(psi), float(sigma), str(reason), int(at_step))
        if not hasattr(self, "_regime_applied_events") or self._regime_applied_events is None:
            self._regime_applied_events = []
        if self._regime_applied_events and abs(self._regime_applied_events[-1][0] - rec[0]) <= 1e-12:
            self._regime_applied_events[-1] = rec
        else:
            self._regime_applied_events.append(rec)

    def _regime_reset_schedule(self):
        self._regime_step_events = {}
        self._regime_time_events = []
        self._regime_time_event_idx = 0

        # default: current env params become the initial regime
        self._regime_current_psi = float(np.clip(float(self.traders_args.get("psi", self.proportion_informed)), 0.0, 1.0))
        self._regime_current_sigma = float(self.sigma)

        # always start applied log with the episode initial regime (even if regime_enabled=False)
        self._regime_applied_events = [
            (0.0, float(self._regime_current_psi), float(self._regime_current_sigma), "reset_initial", 0)
        ]

        if not self.regime_enabled:
            return

        setup = self._regime_get_setup()
        mode = self.regime_mode

        # Helper for adding step events at decision boundary "step"
        def add_step_event(step_i, psi, sig, reason):
            step_i = int(step_i)
            if 1 <= step_i <= self.n_periods:   # boundary times: step 1..n_periods
                self._regime_step_events[step_i] = (float(psi), float(sig), reason)

        if mode == "step0":
            psi, sig = self._regime_sample_pair(
                setup.get("information_regimes", []),
                setup.get("volatility_regimes", []),
                prev=None,
                ensure_different=False,
            )
            # apply immediately at t=0
            self._apply_regime(psi, sig, at_time=0.0, at_step=0, reason="step0_episode_sample")
            return

        if mode == "fixed_step_fixed_regime":
            add_step_event(setup["step"], setup["informed_ratio"], setup["volatility"], "fixed_step_fixed_regime")

        elif mode == "fixed_step_different_regimes":
            setup = self.regime_cfg["fixed_step_different_regimes_setup"]
            step_i = int(setup["step"])

            info_list = setup["information_regimes"]
            vol_list  = setup["volatility_regimes"]

            # Current regime (what we're in before switching)
            prev = (
                float(self.traders_args.get("psi", self.proportion_informed)),
                float(self.sigma),
            )

            # Sample a different pair than current
            psi_new, sig_new = self._regime_sample_pair(
                info_list,
                vol_list,
                prev=prev,
                ensure_different=True,
            )
            add_step_event(step_i, psi_new, sig_new, "fixed_step_different_regimes")



        elif mode == "random_step_fixed_regime":
            lo, hi = setup["random_step_range"]
            step_i = int(np.random.randint(lo, hi + 1))
            add_step_event(step_i, setup["informed_ratio"], setup["volatility"], "random_step_fixed_regime")

        elif mode == "random_step_different_regimes":
            lo, hi = setup["random_step_range"]
            step_i = int(np.random.randint(lo, hi + 1))
            prev = (self._regime_current_psi, self._regime_current_sigma)
            psi, sig = self._regime_sample_pair(
                setup.get("information_regimes", []),
                setup.get("volatility_regimes", []),
                prev=prev,
                ensure_different=True,
            )
            add_step_event(step_i, psi, sig, "random_step_different_regimes")

        elif mode == "fixed_multi_step_different_regimes":
            prev = (self._regime_current_psi, self._regime_current_sigma)
            for s in setup.get("steps", []):
                psi, sig = self._regime_sample_pair(
                    setup.get("information_regimes", []),
                    setup.get("volatility_regimes", []),
                    prev=prev,
                    ensure_different=True,
                )
                add_step_event(s, psi, sig, f"fixed_multi_step@{int(s)}")
                prev = (psi, sig)

        elif mode == "random_multi_step_different_regimes":
            lo, hi = setup["random_steps_range"]
            k = int(setup["n_regime_changes"])
            # sample unique boundary steps
            candidates = np.arange(lo, hi + 1)
            steps = np.random.choice(candidates, size=min(k, len(candidates)), replace=False)
            steps = sorted(int(x) for x in steps)

            prev = (self._regime_current_psi, self._regime_current_sigma)
            for s in steps:
                psi, sig = self._regime_sample_pair(
                    setup.get("information_regimes", []),
                    setup.get("volatility_regimes", []),
                    prev=prev,
                    ensure_different=True,
                )
                add_step_event(s, psi, sig, f"random_multi_step@{int(s)}")
                prev = (psi, sig)

        elif mode == "all":
            # continuous-time exponential waiting: times in (0, T)
            info_list = setup.get("information_regimes", [])
            vol_list = setup.get("volatility_regimes", [])

            # you did not include a lambda; use a safe default if absent:
            # mean waiting time ~ T/3  -> lambda ~ 3/T
            lam = float(setup.get("lambda", 3.0 / max(self.T, 1e-8)))

            # initial regime sample at t=0
            t = 0.0
            prev = (self._regime_current_psi, self._regime_current_sigma)
            
            while True:
                tau = float(np.random.exponential(1.0 / max(lam, 1e-12)))
                t = t + tau
                if t >= self.T:
                    break
                psi, sig = self._regime_sample_pair(info_list, vol_list, prev=prev, ensure_different=True)
                self._regime_time_events.append((t, psi, sig, "all_exp_wait"))
                prev = (psi, sig)

        # For all non-step0 modes: keep current initial regime (do not force sample) unless you want otherwise.

    def _regime_maybe_apply_step_boundary(self):
        if not self.regime_enabled:
            return

        step_i = int(self.current_step)
        evt = self._regime_step_events.get(step_i, None)
        if evt is None:
            return

        psi, sig, reason = evt
        self._apply_regime(psi, sig, at_time=float(self.current_time), at_step=step_i, reason=reason)
        self._log_event_snapshot(float(self.current_time), event_type="regime_switch_step")


        # Apply each scheduled step event only once.
        self._regime_step_events.pop(step_i, None)



    def _simulate_takers_with_time_regimes(self, t_start: float, t_end: float):
        if not self.regime_enabled or self.regime_mode != "all":
            self._simulate_takers_in_interval(t_start, t_end)
            return

        t = float(t_start)
        while self._regime_time_event_idx < len(self._regime_time_events):
            t_sw, psi, sig, reason = self._regime_time_events[self._regime_time_event_idx]
            if not (t < t_sw <= t_end):
                break
            # simulate up to switch time
            self._simulate_takers_in_interval(t, t_sw)
            # apply new regime at exact time
            self._apply_regime(psi, sig, at_time=t_sw, at_step=self.current_step, reason=reason)
            self._log_event_snapshot(t_sw, event_type="regime_switch")
            self._regime_time_event_idx += 1
            t = t_sw

        # finish interval
        if t < t_end:
            self._simulate_takers_in_interval(t, t_end)






    # fundamental price helpers

    def fundamental_evolve_to(self, t: float) -> float:
        """
        Evolve the fundamental price from self.fundamental_time to t >= self.fundamental_time
        according to the chosen model. Append the new value to history and return it.
        """
        t = float(t)
        dt = t - self.fundamental_time
        if dt < 0:
            raise ValueError("fundamental_evolve_to called with decreasing time")

        current_price = self.fundamental_price_history[-1]

        if dt == 0.0:
            # No evolution, but align time
            self.fundamental_time = t
            return current_price

        if self.fundamental_model == "gbm":
            drift = (self.mu - 0.5 * self.sigma**2) * dt
            diffusion = self.sigma * np.sqrt(dt) * np.random.normal()
            new_price = current_price * np.exp(drift + diffusion)

        elif self.fundamental_model == "bm":
            # Arithmetic Brownian Motion: S_{t+dt} = S_t + rate*dt + sigma*sqrt(dt)*Z
            new_price = current_price + (self.mu * dt) + (self.sigma * np.sqrt(dt) * np.random.normal())

            # Keep price usable elsewhere in the env (liquidation, intensities, etc.)
            if self.price_lower_bound is not None:
                new_price = max(float(self.price_lower_bound), float(new_price))
            if self.price_upper_bound is not None:
                new_price = min(float(self.price_upper_bound), float(new_price))

        elif self.fundamental_model == "event_info":
            raise NotImplementedError("fundamental_model 'event_info' not implemented in fundamental_evolve_to")
        elif self.fundamental_model == "gbm_option_bs":
            # Underlying spot carried in existing attribute name self.event_X
            if self.event_X is None:
                if "underlying_initial_price" not in self.traders_args:
                    raise ValueError("gbm_option_bs requires traders_args['underlying_initial_price']")
                self.event_X = float(self.traders_args["underlying_initial_price"])

            S_prev = float(self.event_X)

            # Underlying GBM step (reuse self.rate/self.sigma)
            drift_u = (self.rate - 0.5 * self.sigma**2) * dt
            diff_u  = self.sigma * np.sqrt(dt) * np.random.normal()
            S_new = S_prev * np.exp(drift_u + diff_u)
            self.event_X = float(S_new)

            # Option parameters from traders_args
            K        = float(self.traders_args.get("option_strike", S_new))
            opt_type = str(self.traders_args.get("option_type", "call")).lower()
            opt_sig  = float(self.traders_args.get("option_sigma", self.sigma))
            min_tau  = float(self.traders_args.get("bs_min_tau", 1e-8))

            # Time-to-maturity uses terminal date already in self.T
            tau = max(float(self.T) - t, 0.0)

            # At/after maturity use payoff; otherwise BS
            if tau <= min_tau:
                new_price = float(option_payoff(S_new, K, opt_type))
            else:
                new_price = float(black_scholes_price(
                    S_new, K, float(self.rate), opt_sig, tau,
                    option_type=opt_type, q=0.0, min_tau=min_tau
                ))

        else:
            raise ValueError(f"Unknown fundamental model {self.fundamental_model}")

        self.fundamental_price_history.append(new_price)
        self.fundamental_time = t
        return new_price



    # Traders Hawkes helpers
    
    def _assemble_alpha_beta_all(self):
        """
        Returns:
        alpha_all: (2K, 2K, R)
        beta_all:  (2K, 2K, R)  (broadcasted if given as (R,))
        Supports:
        - traders_args['alpha_all'], ['beta_all']
        - four blocks alpha_AA, alpha_AB, alpha_BA, alpha_BB (and betas)
        - fallback: AA<-alpha_ask/beta_ask, BB<-alpha_bid/beta_bid, AB=BA=0
        """
        K = self.K_bins
        C = self.C

        if 'alpha_all' in self.traders_args and 'beta_all' in self.traders_args:
            alpha_all = np.asarray(self.traders_args['alpha_all'], dtype=np.float64)  # (2K,2K,R)
            beta_all  = np.asarray(self.traders_args['beta_all'],  dtype=np.float64)  # (R,) or (2K,2K,R)
            # Broadcast beta to (2K,2K,R)
            if beta_all.ndim == 1:
                beta_all = np.broadcast_to(beta_all.reshape(1,1,-1), alpha_all.shape)
            elif beta_all.shape != alpha_all.shape:
                raise ValueError("beta_all shape must match alpha_all or be (R,).")
            return alpha_all, beta_all

        # Blocks
        alpha_AA = np.asarray(self.traders_args.get('alpha_AA',
                        self.traders_args.get('alpha_ask', np.zeros((K, K, 1)))), dtype=np.float64)
        beta_AA  = np.asarray(self.traders_args.get('beta_AA',
                        self.traders_args.get('beta_ask',  np.ones((alpha_AA.shape[2],)))), dtype=np.float64)

        alpha_BB = np.asarray(self.traders_args.get('alpha_BB',
                        self.traders_args.get('alpha_bid', np.zeros((K, K, 1)))), dtype=np.float64)
        beta_BB  = np.asarray(self.traders_args.get('beta_BB',
                        self.traders_args.get('beta_bid',  np.ones((alpha_BB.shape[2],)))), dtype=np.float64)

        # Cross blocks default to zero if absent
        alpha_AB = np.asarray(self.traders_args.get('alpha_AB', np.zeros((K, K, alpha_AA.shape[2]))), dtype=np.float64)
        beta_AB  = np.asarray(self.traders_args.get('beta_AB',  np.ones((alpha_AB.shape[2],))),               dtype=np.float64)

        alpha_BA = np.asarray(self.traders_args.get('alpha_BA', np.zeros((K, K, alpha_BB.shape[2]))), dtype=np.float64)
        beta_BA  = np.asarray(self.traders_args.get('beta_BA',  np.ones((alpha_BA.shape[2],))),               dtype=np.float64)

        # unify R
        R = max(alpha_AA.shape[2], alpha_BB.shape[2], alpha_AB.shape[2], alpha_BA.shape[2])

        def pad_alpha(a):
            if a.shape[2] == R: return a
            out = np.zeros((a.shape[0], a.shape[1], R), dtype=np.float64)
            out[:, :, :a.shape[2]] = a
            return out

        def pad_beta(b, shape):
            if b.ndim == 1:
                if b.shape[0] == R:
                    return np.broadcast_to(b.reshape(1,1,R), shape)
                out = np.ones((R,), dtype=np.float64)
                out[:b.shape[0]] = b
                return np.broadcast_to(out.reshape(1,1,R), shape)
            # b is (K,K,R)
            if b.shape[2] == R and b.shape[:2] == shape[:2]:
                return b
            out = np.ones(shape, dtype=np.float64)
            r0 = min(R, b.shape[2])
            out[:, :, :r0] = b[:, :, :r0]
            return out

        alpha_AA, alpha_BB, alpha_AB, alpha_BA = map(pad_alpha, [alpha_AA, alpha_BB, alpha_AB, alpha_BA])

        beta_AA = pad_beta(beta_AA, (K, K, R))
        beta_BB = pad_beta(beta_BB, (K, K, R))
        beta_AB = pad_beta(beta_AB, (K, K, R))
        beta_BA = pad_beta(beta_BA, (K, K, R))

        alpha_all = np.zeros((C, C, R), dtype=np.float64)
        beta_all  = np.ones( (C, C, R), dtype=np.float64)

        alpha_all[0:K,   0:K,   :] = alpha_AA  # ask<-ask
        alpha_all[0:K,   K:2*K, :] = alpha_AB  # ask<-bid
        alpha_all[K:2*K, 0:K,   :] = alpha_BA  # bid<-ask
        alpha_all[K:2*K, K:2*K, :] = alpha_BB  # bid<-bid

        beta_all[0:K,    0:K,   :] = beta_AA
        beta_all[0:K,    K:2*K, :] = beta_AB
        beta_all[K:2*K,  0:K,   :] = beta_BA
        beta_all[K:2*K,  K:2*K, :] = beta_BB

        self.hawkes_alpha = alpha_all  # (C, C, R)
        self.hawkes_beta  = beta_all   # (C, C, R)  

        return alpha_all, beta_all
    
    def _hawkes_decay_to(self, t: float) -> None:
        """
        Propagate Hawkes state from self.hawkes_last_time to t (no jumps).
        """
        t = float(t)
        dt = t - self.hawkes_last_time
        if dt <= 0.0:
            return

        decay = np.exp(-self.hawkes_beta * dt)     # (C, C, R)
        self.hawkes_Z *= decay

        self.hawkes_lambda_raw = self.hawkes_mu + self.hawkes_Z.sum(axis=(1, 2))

        self.hawkes_last_time = t


    def _hawkes_jump(self, j: int) -> None:
        """
        Apply a Hawkes jump from an event in dimension j at current time self.hawkes_last_time.
        Assumes _hawkes_decay_to has been called up to event time.
        """
        self.hawkes_Z[:, j, :] += self.hawkes_alpha[:, j, :]
        self.hawkes_lambda_raw = self.hawkes_mu + self.hawkes_Z.sum(axis=(1, 2))


    def _hawkes_intensity_at(self, t: float) -> np.ndarray:
        """
        Decay Hawkes state to time t and return lambda_raw(t) (C-dimensional).
        """
        self._hawkes_decay_to(t)
        return self.hawkes_lambda_raw.copy()

    def _compute_microstructure_and_lambdas(self, t: float):
        """
        At time t:
        - decay Hawkes to t,
        - assume fundamental has already been evolved to t,
        - compute microstructure factors and resulting lambdas

        Returns:
            lambda_ask (K,), lambda_bid (K,), G_all (C,), lambda_raw_all (C,)
        """
        t = float(t)
        # Ensure Hawkes state is at t
        lambda_raw_all = self._hawkes_intensity_at(t)  # (C,)

        K = self.K_bins
        core_ask = lambda_raw_all[0:K]
        core_bid = lambda_raw_all[K:2*K]

        ob = self.orderBook
        market_price = ob.marketPrice

        # Best bid/ask
        bids_present = len(ob.openBids) > 0
        asks_present = len(ob.openAsks) > 0
        best_bid = max(ob.openBids.keys()) if bids_present else market_price
        best_ask = min(ob.openAsks.keys()) if asks_present else market_price

        # Microprice / mid
        bid_size = sum(q for _, q in ob.openBids.get(best_bid, []))
        ask_size = sum(q for _, q in ob.openAsks.get(best_ask, []))
        den = ask_size + bid_size
        if den > 0:
            micro_price = (best_ask * bid_size + best_bid * ask_size) / den
        else:
            micro_price = market_price

        # Fundamental at t must already be up to date
        fundamental = self.fundamental_price_history[-1]
        info = float(fundamental - micro_price)

        psi      = np.clip(np.asarray(self.traders_args['psi'], dtype=np.float64), 0.0, 1.0)
        eta_ask  = np.asarray(self.traders_args['eta_ask'],  dtype=np.float64)
        eta_bid  = np.asarray(self.traders_args['eta_bid'],  dtype=np.float64)
        zeta_ask = np.asarray(self.traders_args['zeta_ask'], dtype=np.float64)
        zeta_bid = np.asarray(self.traders_args['zeta_bid'], dtype=np.float64)

        ask_dev = float(best_ask - micro_price)
        bid_dev = float(micro_price - best_bid)

        gU_ask = np.exp(-eta_ask * ask_dev)
        gI_ask = np.exp(-eta_ask * ask_dev + zeta_ask * info)
        gU_bid = np.exp(-eta_bid * bid_dev)
        gI_bid = np.exp(-eta_bid * bid_dev - zeta_bid * info)

        g_eff_ask = psi * gI_ask + (1.0 - psi) * gU_ask
        g_eff_bid = psi * gI_bid + (1.0 - psi) * gU_bid

        # Ensure per-bin gains of shape (K,)
        g_eff_ask_arr = np.asarray(g_eff_ask, dtype=np.float64)
        g_eff_bid_arr = np.asarray(g_eff_bid, dtype=np.float64)

        if g_eff_ask_arr.ndim == 0:
            G_ask = np.full(K, float(g_eff_ask_arr), dtype=np.float64)
        else:
            G_ask = g_eff_ask_arr.reshape(-1)
            if G_ask.size != K:
                raise ValueError(f"g_eff_ask must be scalar or length K={K}, got {G_ask.size}")

        if g_eff_bid_arr.ndim == 0:
            G_bid = np.full(K, float(g_eff_bid_arr), dtype=np.float64)
        else:
            G_bid = g_eff_bid_arr.reshape(-1)
            if G_bid.size != K:
                raise ValueError(f"g_eff_bid must be scalar or length K={K}, got {G_bid.size}")
        if not asks_present: #kills base + excitation contributions for missing-side dimensions
            G_ask[:] = 0.0
        if not bids_present:
            G_bid[:] = 0.0

        # Effective per-bin intensities
        lambda_ask = G_ask * core_ask       # (K,)
        lambda_bid = G_bid * core_bid       # (K,)

        # Length-C gain vector (bin-indifferent, but repeated per bin)
        G_all = np.concatenate([G_ask, G_bid])  # (C = 2K,)

        return lambda_ask, lambda_bid, G_all, lambda_raw_all


    def update_lambdas(self, include_effective = True):
        """
        Kept mainly for logging and for backward compatibility.
        Uses continuous Hawkes intensities + microstructure helper.
        """
        t = float(self.current_time)

        # Fundamental must already be at this t
        # (fundamental_evolve_to should have been called externally)

        lambda_ask, lambda_bid, G_all, lambda_raw_all = self._compute_microstructure_and_lambdas(t)

        self.lambda_ask = lambda_ask
        self.lambda_bid = lambda_bid
        self.hawkes_gain_vector = G_all

        self.lambda_ask_list.append(lambda_ask.copy())
        self.lambda_bid_list.append(lambda_bid.copy())

    def _check_stability(self, warn_only: bool = False, include_effective: bool = True, G: Optional[np.ndarray] = None):
        """
        Base kernel stability: ρ(A^(W)) < 1. Raise if violated (unless warn_only=True).
        Optional instantaneous effective check: ρ(diag(G)·A^(W)) < 1; warn if violated.
        """
        raise NotImplementedError("Stability check not implemented for continuous time Hawkes processes.")
                
    def _hazard_increment_segment(self, t0: float, t1: float, G_all: np.ndarray) -> float:
        """
        Compute hazard increment assuming:
        - Hawkes state self.hawkes_Z is at t0
        - no Hawkes jumps between t0 and t1
        - G_all is constant on [t0, t1]
        - fundamental is constant on [t0, t1]
        """
        t0 = float(t0)
        t1 = float(t1)
        dt = t1 - t0
        if dt <= 0.0:
            return 0.0

        mu = self.hawkes_mu          # (C,)
        Z0 = self.hawkes_Z           # (C, C, R) at t0
        beta = self.hawkes_beta      # (C, C, R)

        const_term = float(np.dot(G_all, mu) * dt)

        frac = (1.0 - np.exp(-beta * dt)) / beta            # (C, C, R)
        term_exp = (G_all[:, None, None] * Z0) * frac       # (C, C, R)
        exc_term = float(term_exp.sum())

        return const_term + exc_term

    def _find_event_time_in_segment(self, t0: float, t1: float, G_all: np.ndarray, S_target: float) -> float:
        """
        Find t_event in [t0, t1] such that hazard increment from t0 to t_event equals S_target.
        Assumes:
        - Hawkes state is at t0
        - no jumps between t0 and t1
        - G_all constant
        """
        left = float(t0)
        right = float(t1)
        # Safety: ensure we actually bracket the root
        H_right = self._hazard_increment_segment(t0, t1, G_all)
        if H_right < S_target - 1e-12:
            raise RuntimeError("No root in segment: H(t1) < S_target in _find_event_time_in_segment")

        # Bisection
        for _ in range(40):  
            mid = 0.5 * (left + right)
            H_mid = self._hazard_increment_segment(t0, mid, G_all)
            if H_mid >= S_target:
                right = mid
            else:
                left = mid
        return 0.5 * (left + right)


    # agents helpers
    def _draw_priv_signal(self, name: str) -> tuple[float, float]:
        sig = self.signal_sigma[name]

        if self.fundamental_model == "event_info":
            p = float(np.clip(self.fundamental_price_history[-1]/self.event_payout, 0.0, 1.0))
            if sig > 0.0:
                s = float(np.clip(p + np.random.normal(0.0, sig), 0.0, 1.0))
                h = 1.0
            else:
                s, h = 0.0, 0.0
            self._last_priv[name] = s
            self._last_has[name]  = h
            return s,h
        elif self.fundamental_model == "gbm" or self.fundamental_model == "bm":
            if sig > 0.0:
                s = float(self.fundamental_price_history[-1] + np.random.normal(0.0, sig))
                h = 1.0
            else:
                s,h = 0.0,0.0

            self._last_priv[name] = s
            self._last_has[name]  = h
            return s, h
        elif self.fundamental_model == "gbm_option_bs":
            if sig > 0.0:
                # optional: whether the signal is about underlying or option value
                mode = str(self.traders_args.get("derivative_signal_space", "underlying")).lower()
                base = float(self.event_X) if mode == "underlying" else float(self.fundamental_price_history[-1])

                s = float(base + np.random.normal(0.0, sig))
                h = 1.0
            else:
                s, h = 0.0, 0.0

            self._last_priv[name] = s
            self._last_has[name]  = h
            return s, h
        else:
            raise ValueError("Unknown fundamental price model.")



    # order book connectors 

    def cancel_order(self, mm_id, mask_bid, mask_ask):
        """Cancels orders of a given mm's"""
        mid = self.orderBook.marketMid if self.orderBook.marketMid is not None else self.orderBook.marketPrice
        tick = self.tick_size
        M = int(self.max_open_levels)

        closest_ask = self.orderBook._canon(np.ceil(mid / tick) * tick)
        closest_bid = self.orderBook._canon(np.floor(mid / tick) * tick)
        ask_prices = [self.orderBook._canon(closest_ask + i * tick) for i in range(M)]
        bid_prices = [self.orderBook._canon(closest_bid  - i * tick) for i in range(M)]
        self._assert_book_consistency()



        for i in range(M):
            if mask_ask[i]:
                price = ask_prices[i]
                if price in self.mms[mm_id].asks:
                    del self.mms[mm_id].asks[price]
                if price in self.orderBook.openAsks:
                    self.orderBook.openAsks[price] = [pos for pos in self.orderBook.openAsks[price] if pos[0] != mm_id]
                    if not self.orderBook.openAsks[price]:
                        del self.orderBook.openAsks[price]

        # cancel bids at masked slots
        for i in range(M):
            if mask_bid[i]:
                price = bid_prices[i]
                if price in self.mms[mm_id].bids:
                    del self.mms[mm_id].bids[price]
                if price in self.orderBook.openBids:
                    self.orderBook.openBids[price] = [pos for pos in self.orderBook.openBids[price] if pos[0] != mm_id]
                    if not self.orderBook.openBids[price]:
                        del self.orderBook.openBids[price]

        self.orderBook.updateMarketMid()

    def return_order(self):
        """When a given bid/ask exceeds allowable distance from mid price, return it to the mm
        
        Important: The orderBook tracks [mm_id, quantity] pairs at each price level.
        Each MM's .bids and .asks dicts track their own total quantity at each price.
        When an order is filled, it's removed from the MM's dict but might still be 
        referenced in the orderBook until that specific [mm_id, qty] entry is consumed.
        """
        # Process bids - remove those too far from mid
        for bid_level in list(self.orderBook.openBids.keys()):
            if self.orderBook.marketMid is not None:
                if (self.orderBook.marketMid - bid_level) > self.max_open_levels * self.tick_size:
                    # Get all offers at this level (from all MMs)
                    offers_at_level = self.orderBook.openBids[bid_level][:]
                
                    for mm_id, qty in offers_at_level:
                        if bid_level in self.mms[mm_id].bids:
                            del self.mms[mm_id].bids[bid_level]
                        if bid_level in self.mms[mm_id].bid_age:
                            del self.mms[mm_id].bid_age[bid_level]

                    # Remove the entire level from the order book
                    del self.orderBook.openBids[bid_level]
        
        # Process asks - remove those too far from mid
        for ask_level in list(self.orderBook.openAsks.keys()):
            if self.orderBook.marketMid is not None:
                if (ask_level - self.orderBook.marketMid) > self.max_open_levels * self.tick_size:
                    # Get all offers at this level (from all MMs)
                    offers_at_level = self.orderBook.openAsks[ask_level][:]

                    for mm_id, qty in offers_at_level:
                        if ask_level in self.mms[mm_id].asks:
                            del self.mms[mm_id].asks[ask_level]
                        if ask_level in self.mms[mm_id].ask_age:
                            del self.mms[mm_id].ask_age[ask_level]
                    
                    # Remove the entire level from the order book
                    del self.orderBook.openAsks[ask_level]

    def _increment_order_ages(self):
        # ages are stored per MM per price-level
        for mm in self.mms.values():
            # sync: drop ages for prices that no longer exist
            for p in list(mm.bid_age.keys()):
                if p not in mm.bids:
                    del mm.bid_age[p]
            for p in list(mm.ask_age.keys()):
                if p not in mm.asks:
                    del mm.ask_age[p]

            # increment
            for p in mm.bid_age:
                mm.bid_age[p] += 1
            for p in mm.ask_age:
                mm.ask_age[p] += 1

    def _cancel_expired_orders_keep_top_k(self):
        ttl = self.order_ttl_steps
        if ttl is None:
            return

        mid = self.orderBook.marketMid if self.orderBook.marketMid is not None else self.orderBook.marketPrice
        k = max(int(self.keep_top_k), 0)

        # deterministic iteration order
        for mm_id in sorted(self.mms.keys()):
            mm = self.mms[mm_id]

            # compute protected top-k quotes per side (closest to mid)
            if k > 0:
                top_bids = set(sorted(mm.bids.keys(), key=lambda p: (mid - p))[:k])
                top_asks = set(sorted(mm.asks.keys(), key=lambda p: (p - mid))[:k])
            else:
                top_bids = set()
                top_asks = set()

            # cancel expired bids not protected
            for price, age in list(mm.bid_age.items()):
                if age >= ttl and price not in top_bids:
                    if price in mm.bids:
                        del mm.bids[price]
                    del mm.bid_age[price]

                    if price in self.orderBook.openBids:
                        self.orderBook.openBids[price] = [
                            pos for pos in self.orderBook.openBids[price]
                            if pos[0] != mm_id
                        ]
                        if not self.orderBook.openBids[price]:
                            del self.orderBook.openBids[price]

            # cancel expired asks not protected
            for price, age in list(mm.ask_age.items()):
                if age >= ttl and price not in top_asks:
                    if price in mm.asks:
                        del mm.asks[price]
                    del mm.ask_age[price]

                    if price in self.orderBook.openAsks:
                        self.orderBook.openAsks[price] = [
                            pos for pos in self.orderBook.openAsks[price]
                            if pos[0] != mm_id
                        ]
                        if not self.orderBook.openAsks[price]:
                            del self.orderBook.openAsks[price]

        self.orderBook.updateMarketMid()

    def _cancel_mm_price_level(self, mm_id: str, side: str, price: float) -> None:
        """Cancel ALL outstanding quantity of mm_id at a given price level on a given side."""
        mm = self.mms[mm_id]
        price = self.orderBook._canon(price)

        if side == "bid":
            if price in mm.bids:
                del mm.bids[price]
            if price in mm.bid_age:
                del mm.bid_age[price]
            if price in self.orderBook.openBids:
                self.orderBook.openBids[price] = [
                    pos for pos in self.orderBook.openBids[price] if pos[0] != mm_id
                ]
                if not self.orderBook.openBids[price]:
                    del self.orderBook.openBids[price]

        elif side == "ask":
            if price in mm.asks:
                del mm.asks[price]
            if price in mm.ask_age:
                del mm.ask_age[price]
            if price in self.orderBook.openAsks:
                self.orderBook.openAsks[price] = [
                    pos for pos in self.orderBook.openAsks[price] if pos[0] != mm_id
                ]
                if not self.orderBook.openAsks[price]:
                    del self.orderBook.openAsks[price]
        else:
            raise ValueError("side must be 'bid' or 'ask'")

    def _mm_side_levels_and_qty(self, mm: MarketMaker, side: str):
        if side == "bid":
            levels = list(mm.bids.keys())
            qty = int(sum(mm.bids.values()))
        else:
            levels = list(mm.asks.keys())
            qty = int(sum(mm.asks.values()))
        return levels, qty

    def _enforce_mm_side_caps(self, mm_id: str, side: str, mid: float, new_price: float, add_qty: int) -> None:
        """
        Always make room by cancelling existing levels on that side until BOTH caps fit:
          - count cap: max unique price-levels per side
          - volume cap: max total outstanding qty per side

        Cancel rule:
          - default: cancel least-competitive first, tie-break by oldest
          - optional: cancel oldest first
        Never rejects posting: it will cancel as much as needed.
        """
        cap_levels = self.mm_max_levels_per_side[side]
        cap_qty = self.mm_max_qty_per_side[side]

        add_qty = int(add_qty)
        if add_qty <= 0:
            return

        mm = self.mms[mm_id]
        new_price = self.orderBook._canon(new_price)

        # If cap_qty exists but is smaller than a single order, we still allow posting:
        # treat the effective cap as at least the incoming order size.
        if cap_qty is not None:
            cap_qty = max(int(cap_qty), add_qty)

        def current_state():
            levels, total_qty = self._mm_side_levels_and_qty(mm, side)
            n_levels = len(levels) + (0 if new_price in levels else 1)
            total_after = total_qty + add_qty
            return levels, n_levels, total_after

        def violates(n_levels_, total_after_):
            if cap_levels is not None and n_levels_ > cap_levels:
                return True
            if cap_qty is not None and total_after_ > cap_qty:
                return True
            return False

        def age_of(p):
            return int(mm.bid_age.get(p, 0)) if side == "bid" else int(mm.ask_age.get(p, 0))

        def distance_from_mid(p):
            # least competitive = farthest from mid on that side
            return float(mid - p) if side == "bid" else float(p - mid)

        levels, n_levels, total_after = current_state()

        # cancel until caps satisfied
        while violates(n_levels, total_after):
            candidates = [p for p in levels if p != new_price]
            if not candidates:
                # only remaining level is new_price (or none); cancel it if present and still violates,
                # then we'll post anyway (since action must always be posted).
                if new_price in levels:
                    self._cancel_mm_price_level(mm_id, side, new_price)
                break

            if self.mm_cancel_policy == "oldest":
                worst = max(candidates, key=lambda p: (age_of(p), distance_from_mid(p)))
            else:
                worst = max(candidates, key=lambda p: (distance_from_mid(p), age_of(p)))

            self._cancel_mm_price_level(mm_id, side, worst)
            levels, n_levels, total_after = current_state()

        self.orderBook.updateMarketMid()


    def _volume_from_level(self, level: int) -> int:
        """
        Map an action level to an actual posted volume.
        level = 0 -> 0 (no new order)
        level = 1..m -> volume_levels[level-1]
        """
        lvl = int(level)
        if lvl <= 0:
            return 0
        return int(self.volume_levels[lvl - 1])

    def post_offer(self, mm_id, tick_from_mid_ask, tick_from_mid_bid, size_ask, size_bid):
        mid = self.orderBook.marketMid or self.orderBook.marketPrice
        tick = self.tick_size

        closest_ask = self._canon(np.ceil(mid / tick) * tick)
        closest_bid = self._canon(np.floor(mid / tick) * tick)

        ask_price = np.clip(
            self._canon(closest_ask + tick_from_mid_ask * tick),
            self.price_lower_bound,
            self.price_upper_bound,
        )
        bid_price = np.clip(
            self._canon(closest_bid - tick_from_mid_bid * tick),
            self.price_lower_bound,
            self.price_upper_bound,
        )

        # Always post: make room first by canceling on that side if caps exceeded.
        if size_ask > 0:
            self._enforce_mm_side_caps(mm_id, side="ask", mid=mid, new_price=ask_price, add_qty=size_ask)
            self.mms[mm_id].placeAsks({ask_price: int(size_ask)}, self.orderBook)

        if size_bid > 0:
            self._enforce_mm_side_caps(mm_id, side="bid", mid=mid, new_price=bid_price, add_qty=size_bid)
            self.mms[mm_id].placeBids({bid_price: int(size_bid)}, self.orderBook)

        self._assert_book_consistency()




    def _apply_one_taker_trade(self, side: str, bin_idx: int) -> bool:
        """
        Execute a single taker trade given:
            side    in {"buy", "sell"}
            bin_idx in {0, ..., K_bins-1} (size bin index)

        This is the per-event logic currently implemented inside match_trades,
        but applied to exactly one Hawkes event.
        """
        # Buy: taker buys, consumes asks
        if side == "buy":
            if not self.orderBook.openAsks:
                # No asks to consume; nothing happens
                return False

            # Total liquidity at best ask
            ranges = self._taker_size_bin_ranges("ask")           # list of (low, high_excl) for each bin
            low, high_excl = ranges[bin_idx]

            if high_excl < low:
                raise ValueError(
                    "Upper bound of integral can't be smaller than its lower bound."
                )
            elif high_excl == low:
                qty = low
            else:
                # Random quantity within bin range
                qty = int(np.random.randint(low, high_excl, dtype=np.int64))

            # Consume from best ask
            best_ask = min(self.orderBook.openAsks.keys())
            self.orderBook.removeAsks(best_ask, qty, self.mms)

            # Update last trade price and record transaction
            self.orderBook.marketPrice = max(self.price_lower_bound, best_ask)
            self.transactions.append(best_ask)
            return True

        # Sell: taker sells, consumes bids
        else:  # side == "sell"
            if not self.orderBook.openBids:
                # No bids to consume; nothing happens
                return False

            # Total liquidity at best bid
            ranges = self._taker_size_bin_ranges("bid")
            low, high_excl = ranges[bin_idx]

            if high_excl < low:
                raise ValueError(
                    "Upper bound of integral can't be smaller than its lower bound."
                )
            elif high_excl == low:
                qty = low
            else:
                # Random quantity within bin range
                qty = int(np.random.randint(low, high_excl, dtype=np.int64))

            # Consume from best bid
            best_bid = max(self.orderBook.openBids.keys())
            self.orderBook.removeBids(best_bid, qty, self.mms)

            # Update last trade price and record transaction
            self.orderBook.marketPrice = max(self.price_lower_bound, best_bid)
            self.transactions.append(best_bid)
            return True


    def _simulate_takers_in_interval(self, t_start: float, t_end: float) -> None:
        """
        Simulate all taker arrivals in [t_start, t_end] using
        a Hawkes + microstructure intensity and *carrying* the
        waiting time (integrated intensity) across agent decision times.

        On entry:
            - self.current_time is assumed to be t_start
            - Hawkes state (self.hawkes_Z, self.hawkes_lambda_raw, self.hawkes_last_time)
            is at t_start or earlier; we will decay it to t_start.
            - Fundamental (self.fundamental_price_history[-1]) is at t_start or earlier;
            we will evolve it to t_start.
            - self.area_remaining_to_next_event is the remaining ∫ λ_total until next trade.

        On exit:
            - self.current_time == t_end
            - Hawkes and fundamental states are advanced to t_end
            - self.area_remaining_to_next_event is updated
            - zero, one, or many taker trades may have occurred inside the interval
        """
        import numpy as np

        t_start = float(t_start)
        t_end = float(t_end)
        t = t_start

        # Ensure Hawkes and fundamental are up to date at t_start
        self._hawkes_decay_to(t)
        self.fundamental_evolve_to(t)
        self.current_time = t

        # Local aliases for readability
        C = self.C
        K = self.K_bins

        def _integrated_intensity_over_segment(t0: float, t1: float, G_all: np.ndarray) -> float:
            """
            Compute ∫_{t0}^{t1} Λ_eff(u) du given:
                - Hawkes state self.hawkes_Z at time t0
                - G_all (microstructure multiplicative factors) constant on [t0, t1]
                - fundamental constant on [t0, t1]
            where Λ_eff(u) = Σ_i G_i * λ_i^Hawkes(u).

            We assume:
                - self._hawkes_decay_to(t0) has already been called
                - self.hawkes_Z, self.hawkes_lambda_raw are at time t0
            """
            t0 = float(t0)
            t1 = float(t1)
            dt = t1 - t0
            if dt <= 0.0:
                return 0.0

            mu = self.hawkes_mu               # (C,)
            Z0 = self.hawkes_Z                # (C, C, R) at t0
            beta = self.hawkes_beta           # (C, C, R)

            const_term = float(np.dot(G_all, mu) * dt)
        
            frac = (1.0 - np.exp(-beta * dt)) / beta      # (C, C, R)
            term_exp = (G_all[:, None, None] * Z0) * frac # (C, C, R)
            exc_term = float(term_exp.sum())

            return const_term + exc_term

        def _find_event_time_in_segment(t0: float, t1: float, G_all: np.ndarray, area_target: float) -> float:
            """
            Find t_event ∈ [t0, t1] such that
                ∫_{t0}^{t_event} Λ_eff(u) du = area_target,
            given the same assumptions as _integrated_intensity_over_segment.

            Uses bisection on t.
            """
            left = float(t0)
            right = float(t1)

            # Sanity: ensure target is actually reachable within [t0, t1]
            H_right = _integrated_intensity_over_segment(t0, t1, G_all)
            if H_right < area_target - 1e-12:
                raise RuntimeError(
                    "Target area not reached in segment: "
                    f"H({t1})={H_right:.6g} < area_target={area_target:.6g}"
                )

            for _ in range(40):  # enough for simulation precision
                mid = 0.5 * (left + right)
                H_mid = _integrated_intensity_over_segment(t0, mid, G_all)
                if H_mid >= area_target:
                    right = mid
                else:
                    left = mid

            return 0.5 * (left + right)

        # Main loop: advance t through [t_start, t_end]
        while True:
            if t >= t_end - 1e-15:
                # Reached the end of the interval; nothing more to simulate here
                break

            # Compute intensities at current time t
            lambda_ask, lambda_bid, G_all, lambda_raw_all = self._compute_microstructure_and_lambdas(t)
            self.lambda_ask = lambda_ask
            self.lambda_bid = lambda_bid
            self.hawkes_gain_vector = G_all

            # Integrated intensity if no event occurs up to t_end
            # (Hawkes state at t is already correct; no jumps within [t, t_end] in this "what-if")
            area_full = _integrated_intensity_over_segment(t, t_end, G_all)

            if area_full < self.area_remaining_to_next_event - 1e-12:
                # No taker event in [t, t_end]:
                # we consume area_full and carry the remaining area to next step
                self.area_remaining_to_next_event -= area_full

                # Advance Hawkes and fundamental to t_end
                self._hawkes_decay_to(t_end)
                self.fundamental_evolve_to(t_end)
                self.current_time = t_end
                t = t_end
                break

            # There *is* a taker event before t_end.
            # The event occurs at t_event in (t, t_end] when the integrated
            # intensity since t reaches area_remaining_to_next_event.
            area_target = self.area_remaining_to_next_event
            t_event = _find_event_time_in_segment(t, t_end, G_all, area_target)

            # Advance Hawkes and fundamental to t_event
            self._hawkes_decay_to(t_event)
            self.fundamental_evolve_to(t_event)
            self.current_time = t_event
            t = t_event

            # Recompute intensities at t_event for choosing event type
            lambda_ask_evt, lambda_bid_evt, G_evt, lambda_raw_evt = self._compute_microstructure_and_lambdas(t_event)
            lambda_eff_evt = G_evt * lambda_raw_evt
            Lambda_evt = float(lambda_eff_evt.sum())

            if Lambda_evt <= 0.0:
                # Pathological numerical case: treat as no event; move on to t_end
                # (this should not happen if parameters are well-behaved)
                raise ValueError("Lambda_evt <= 0.0, check if params are well-behaved.")

            # Choose Hawkes dimension j of the event
            probs = lambda_eff_evt / Lambda_evt
            j = int(np.random.choice(C, p=probs))

            # Map dimension j to side + size bin
            if j < K:
                side = "buy"      # taker buys, consumes asks
                bin_idx = j
            else:
                side = "sell"     # taker sells, consumes bids
                bin_idx = j - K

            did_trade = self._apply_one_taker_trade(side, bin_idx)
            if not did_trade:
                # Treat as "no executable event"; carry the same area target forward
                # and exit the interval safely (prevents infinite loops).
                self._hawkes_decay_to(t_end)
                self.fundamental_evolve_to(t_end)
                self.current_time = t_end
                break

            # Apply Hawkes jump for dimension j (updates lambda_Hawkes at t_event+) only for executed trades
            self._hawkes_jump(j)

            self.orderBook.updateMarketMid()


            if did_trade:
                # Trade price is the last transaction price we just appended
                trade_price = float(self.orderBook.marketPrice)

                # Ogata-specific logs (used for arrival timeline etc.)
                self.ogata_event_times.append(float(t_event))
                self.ogata_event_prices.append(trade_price)
                self.ogata_event_size_bins.append(int(bin_idx))

                # Update mid-price after trade
                self.orderBook.updateMarketMid()

                # Log this Ogata event (full market + wealth snapshot, incl. lambdas)
                self._log_event_snapshot(t_event, event_type="ogata")

            # After a trade, we draw area threshold for the next event
            self.area_remaining_to_next_event = float(np.random.exponential(1.0))

            # Loop again from t_event; there may be more than one trade in [t_start, t_end]

        # Safety: ensure state is exactly at t_end when leaving this function
        if self.current_time < t_end - 1e-15:
            self._hawkes_decay_to(t_end)
            self.fundamental_evolve_to(t_end)
            self.current_time = t_end


    # background liquidity functions

    def _clear_background_liquidity(self):
        """Remove all outstanding background orders from the book and from its MM state."""
        bg_id = self.background_mm_id
        bg_mm = self.mms[bg_id]

        # Clear MM's own records
        bg_mm.bids.clear()
        bg_mm.asks.clear()

        # Remove from order book (both sides) without generating fills
        for book in (self.orderBook.openBids, self.orderBook.openAsks):
            for price in list(book.keys()):
                new_list = [entry for entry in book[price] if entry[0] != bg_id]
                if new_list:
                    book[price] = new_list
                else:
                    del book[price]

    def _background_target_profile(self, side: str, prices: List[float]) -> Dict[float, int]:
        """
        Build a monotone, smooth target depth profile for the given side and price levels.

        side  : 'bid' or 'ask'
        prices: list of prices where index 0 is the current best on that side, if any.
                The slope of the profile starts at that best level.
        """
        if not prices:
            return {}

        # Depth at best level on that side
        best_liq = self._best_liquidity(side)  # >= 1 by construction
        base = int(
            min(self.background_max_depth,
            max(
                self.background_min_depth,
                round(self.background_best_depth_frac * best_liq)
            ))
        )
        if base <= 0:
            return {}

        targets: Dict[float, int] = {}
        for k, p in enumerate(prices):
            depth = int(round(base * (1.0 + self.background_slope * k))) #this is where we decide on a LOB slope - this doesn't have to be linear, could be exponential or logarithmic as well
            if depth <= 0:
                continue
            targets[p] = depth
        return targets

    def post_background_liquidity(self, number_ticks_from_mid = None, type_background = "basic"):
        """
        Background liquidity starts at the current best bid and best ask. The depth profile slope also starts at those best levels.
        
        No liquidity is posted inside the spread. If the spread is wide, background only "tops up" at best and places deeper levels further away.

        If a side has no best (no bids or no asks at all), background does nothing on that side, leaving control of that side completely to agents.
        """
        if type_background != "basic":
            raise ValueError("Only basic background implemented thus far!")

        # Ensure mid is up to date
        if self.orderBook.marketMid is None:
            self.orderBook.updateMarketMid()

        mid = self.orderBook.marketMid if self.orderBook.marketMid is not None else self.orderBook.marketPrice

        if mid is None:
            raise ValueError("We are missing mid in post_background_liquidity!")

        tick = self.tick_size
        bg_id = self.background_mm_id
        bg_mm = self.mms[bg_id]

        # Remove any previous background orders
        self._clear_background_liquidity()

        # Depth range (in ticks from best) we want to normalize
        L = int(self.max_ticks_liquidity if number_ticks_from_mid is None else number_ticks_from_mid)
        if L <= 0:
            return

        # Helper to compute aggregated depth at a given level
        def depth_at(book: Dict[float, List[Tuple[str, int]]], price: float) -> int:
            return int(sum(q for _, q in book.get(price, [])))

        # Current best prices (from agents + any existing non-background; background is cleared)
        has_bids = bool(self.orderBook.openBids)
        has_asks = bool(self.orderBook.openAsks)
        best_bid = max(self.orderBook.openBids.keys()) if has_bids else None
        best_ask = min(self.orderBook.openAsks.keys()) if has_asks else None

        # Construct price grids starting at best on each side.

        ask_prices: List[float] = []
        if has_asks:
            start_ask = self._canon(best_ask)
            p = start_ask
            for _ in range(L+1):
                if p > self.price_upper_bound:
                    break
                ask_prices.append(p)
                p = self._canon(p + tick)

        bid_prices: List[float] = []
        if has_bids:
            start_bid = self._canon(best_bid)
            p = start_bid
            for _ in range(L+1):
                if p < self.price_lower_bound:
                    break
                bid_prices.append(p)
                p = self._canon(p - tick)

        # Target depth profiles with slope starting at best
        ask_targets = self._background_target_profile("ask", ask_prices)
        bid_targets = self._background_target_profile("bid", bid_prices)

        # Remainder to post: target - current
        asks_to_post: Dict[float, int] = {}
        for idx, p in enumerate(ask_prices):
            if idx == 0:
                # NEVER add background at best ask level
                continue
            target = ask_targets.get(p, 0)
            if target <= 0:
                continue
            current = depth_at(self.orderBook.openAsks, p)
            missing = max(0, target - current)
            if missing > 0:
                asks_to_post[p] = missing

        bids_to_post: Dict[float, int] = {}
        bids_to_post: Dict[float, int] = {}
        for idx, p in enumerate(bid_prices):
            if idx == 0:
                # NEVER add background at best bid level
                continue
            target = bid_targets.get(p, 0)
            if target <= 0:
                continue
            current = depth_at(self.orderBook.openBids, p)
            missing = max(0, target - current)
            if missing > 0:
                bids_to_post[p] = missing

        # Post background orders at the end of the queues
        if asks_to_post:
            bg_mm.placeAsks(asks_to_post, self.orderBook)
        if bids_to_post:
            bg_mm.placeBids(bids_to_post, self.orderBook)

        self._assert_book_consistency()




    def _build_global_state(self):
        mid = self.orderBook.marketMid if self.orderBook.marketMid is not None else self.orderBook.marketPrice
        last = self.orderBook.marketPrice
        fund = self.fundamental_price_history[-1]
        known = 1.0 if self._regime_is_known() else 0.0
        psi_obs = self._regime_current_psi if known > 0.5 else 0.0
        sig_obs = self._regime_current_sigma if known > 0.5 else 0.0

        L = self.max_prev_levels
        tick = self.tick_size
        closest_ask = self._canon(np.ceil(mid / tick) * tick)
        closest_bid = self._canon(np.floor(mid / tick) * tick)

        inv_cash = []
        alpha_phi = []
        priv = []
        mask = []
        for name in self.mms_names:
            mm = self.mms[name]
            inv_cash.extend([float(mm.inventory), float(mm.cash)])
            alpha_phi.extend([float(mm.alpha), float(mm.phi)])
            priv.append(float(self._last_priv[name]))
            mask.append(float(self._last_has[name]))
        S = self.n_order_slots  
        # all-agents perspective tensors (agent-major, then level-major, matching self.mms_names order)
        all_own_bid_volumes  = np.zeros((self.n_agents, L, S),   dtype=np.float32)
        all_other_bid_liquidity = np.zeros((self.n_agents, L, S+1), dtype=np.float32)
        all_own_ask_volumes  = np.zeros((self.n_agents, L, S),   dtype=np.float32)
        all_other_ask_liquidity = np.zeros((self.n_agents, L, S+1), dtype=np.float32)

        for a_idx, name in enumerate(self.mms_names):
            for i in range(L):
                bl = self.orderBook._canon(closest_bid - i * tick)
                al = self.orderBook._canon(closest_ask + i * tick)

                if bl in self.orderBook.openBids:
                    queue = self.orderBook.openBids[bl]  # list of [mm_id, qty]
                    own_row, other_row = self.encode_level(queue, name, S)
                    all_own_bid_volumes[a_idx, i, :] = own_row
                    all_other_bid_liquidity[a_idx, i, :] = other_row

                if al in self.orderBook.openAsks:
                    queue = self.orderBook.openAsks[al]
                    own_row, other_row = self.encode_level(queue, name, S)
                    all_own_ask_volumes[a_idx, i, :] = own_row
                    all_other_ask_liquidity[a_idx, i, :] = other_row

        state = np.concatenate([
            [mid, last, fund, self.current_step / self.n_periods, float(psi_obs), float(sig_obs)], # global scalars

            np.array(inv_cash, dtype=np.float32), 
            np.array(alpha_phi, dtype=np.float32), 
            np.array(priv, dtype=np.float32),   
            np.array(mask, dtype=np.float32), # mask for private signal

            all_own_bid_volumes.reshape(-1),
            all_other_bid_liquidity.reshape(-1),
            all_own_ask_volumes.reshape(-1),
            all_other_ask_liquidity.reshape(-1),

            
        ]).astype(np.float32)
        return state
    
    def encode_level(self, queue, agent_name, n_slots):
        """
        queue: list of [mm_id, qty] at this price, in time-priority order (front -> back).
        agent_name: the MM id whose perspective we encode.
        n_slots: S = max number of own orders represented.

        Returns
        -------
        own_vols : np.ndarray, shape (S,)
            own_vols[i] = size of the i-th own order at this level (best -> worse),
            for i = 0..K-1 (K = number of own orders, clipped to S).
            own_vols[i] = 0 for i >= K.

        other_seg : np.ndarray, shape (S+1,)
            Fixed semantics:
              - other_seg[0] = liquidity of other agents BEFORE the best own order
                              (0 if K == 0, since there is no "best own" then).
              - other_seg[i] for 1 <= i <= S-1 =
                    liquidity of other agents strictly BETWEEN own order i
                    and own order i+1 (0 if that interval does not exist).
              - other_seg[S] = liquidity of other agents BEHIND the worst own order (if K > 0).
                              If K == 0 (no own orders), other_seg[S] = total liquidity
                              from other agents at this level.
        """
        S = n_slots
        own_vols  = np.zeros(S,      dtype=np.int64)
        other_seg = np.zeros(S + 1,  dtype=np.int64)

        if not queue:
            # Nothing at this level
            return own_vols, other_seg

        # 1) Find up to S own orders in this queue (best to worst)
        own_positions = []
        own_sizes = []
        for idx, (mm_id, qty) in enumerate(queue):
            if mm_id == agent_name:
                if len(own_positions) < S:
                    own_positions.append(idx)
                    own_sizes.append(qty)
                else:
                    # Own orders beyond S are completely ignored: they do not exist
                    # in this representation; they also shouldn't exist in the book
                    # if placeBids/placeAsks cap is enforced.
                    raise ValueError("More own orders at this level than n_slots allows.")

        K = len(own_positions)

        # 2) If there are no own orders at this price: all others go to slot S
        if K == 0:
            total_others = sum(q for mm_id, q in queue if mm_id != agent_name)
            other_seg[S] = total_others
            return own_vols, other_seg

        # 3) Fill own_vols[0..K-1] with the sizes of the own orders
        for i in range(K):
            own_vols[i] = own_sizes[i]

        # 4) other_seg[0]: other agents BEFORE first own order
        first_pos = own_positions[0]
        sum_before = 0
        for idx in range(first_pos):
            mm_id, qty = queue[idx]
            if mm_id != agent_name:
                sum_before += qty
        other_seg[0] = sum_before

        # 5) other_seg[1..K-1]: other agents BETWEEN own_i and own_{i+1}
        for i in range(1, K):
            prev_pos = own_positions[i - 1]
            cur_pos  = own_positions[i]
            seg_sum = 0
            for idx in range(prev_pos + 1, cur_pos):
                mm_id, qty = queue[idx]
                if mm_id != agent_name:
                    seg_sum += qty
            # map "between own_i and own_{i+1}" to index i
            if i < S:
                other_seg[i] = seg_sum

        # 6) other_seg[S]: other agents BEHIND the worst own order
        last_pos = own_positions[K - 1]
        sum_after = 0
        for idx in range(last_pos + 1, len(queue)):
            mm_id, qty = queue[idx]
            if mm_id != agent_name:
                sum_after += qty
        other_seg[S] = sum_after

        # slots i in [K .. S-1] that didn't get a segment stay 0
        return own_vols, other_seg


    def _canon(self, x: float) -> float:
        # round to exact tick to kill binary drift
        return float(np.round(x, self._tick_dec))
    
    def _microprice_from_book(self) -> float:
        ob = self.orderBook
        mprice = float(ob.marketPrice)

        if (not ob.openBids) or (not ob.openAsks):
            return mprice  # fallback when one side missing

        best_bid = max(ob.openBids.keys())
        best_ask = min(ob.openAsks.keys())

        bid_size = sum(q for _, q in ob.openBids.get(best_bid, []))
        ask_size = sum(q for _, q in ob.openAsks.get(best_ask, []))
        den = bid_size + ask_size
        if den <= 0:
            return 0.5 * (best_bid + best_ask)

        return float((best_ask * bid_size + best_bid * ask_size) / den)

    def _best_bid_ask_excluding(self, exclude_mm: str) -> Tuple[float, float]:
        """
        Return (best_bid, best_ask) where the best levels are computed using
        ONLY liquidity not belonging to exclude_mm.
        Falls back to the global best on that side if no other liquidity exists,
        and finally to marketPrice if the side is empty.
        """
        mprice = float(self.orderBook.marketPrice)

        # --- best bid excluding exclude_mm
        if self.orderBook.openBids:
            best_bid = None
            for p in sorted(self.orderBook.openBids.keys(), reverse=True):
                qty_other = sum(q for mm_id, q in self.orderBook.openBids[p] if mm_id != exclude_mm)
                if qty_other > 0:
                    best_bid = float(p)
                    break
            if best_bid is None:
                best_bid = float(max(self.orderBook.openBids.keys()))
        else:
            best_bid = mprice

        # --- best ask excluding exclude_mm
        if self.orderBook.openAsks:
            best_ask = None
            for p in sorted(self.orderBook.openAsks.keys()):
                qty_other = sum(q for mm_id, q in self.orderBook.openAsks[p] if mm_id != exclude_mm)
                if qty_other > 0:
                    best_ask = float(p)
                    break
            if best_ask is None:
                best_ask = float(min(self.orderBook.openAsks.keys()))
        else:
            best_ask = mprice

        return best_bid, best_ask


    def _assert_book_consistency(self):
        for p, offers in self.orderBook.openBids.items():
            for mm_id, _ in offers:
                assert p in self.mms[mm_id].bids, f"book bid {p} missing in {mm_id}.bids, the bids are {self.mms[mm_id].bids} and asks are {self.mms[mm_id].asks}"
        for p, offers in self.orderBook.openAsks.items():
            for mm_id, _ in offers:
                assert p in self.mms[mm_id].asks, f"book ask {p} missing in {mm_id}.asks, the bids are {self.mms[mm_id].bids} and asks are {self.mms[mm_id].asks}"

    # call after post_offer() and after cancel_order()
    def _best_liquidity(self, side: str) -> int:
        """Top-of-book total quantity on the side to be consumed."""
        if side == "ask":
            book = self.orderBook.openAsks
            if not book:
                return 1
            best = min(book.keys())
            return int(sum(q for _, q in book[best])) or 1
        else:
            book = self.orderBook.openBids
            if not book:
                return 1
            best = max(book.keys())
            return int(sum(q for _, q in book[best])) or 1

    def _bin_int_ranges_queue_scaled(self, best_liq: int):
        """
        Convert continuous edges to integer sampling ranges per bin.
        For bins 0..K-2: [low, high) exclusive upper.
        For bin K-1: [low, high] inclusive upper.
        Returns list of (low_inclusive, high_exclusive).
        """
        edges = self.size_bin_edges  # length K, nondecreasing
        K = len(edges)
        ranges = []
        lower_mults = np.concatenate([[0.0], edges[:-1]])  # lower edges in multipliers; bin0 low handled as 1
        for j in range(K):
            if j == 0:
                low = 1
            else:
                low = int(max(1, np.ceil(lower_mults[j] * best_liq)))
            high_cont = edges[j] * best_liq
            if j < K - 1:
                # exclusive upper
                high_excl = int(max(low + 1, np.ceil(high_cont)))
            else:
                # inclusive upper -> convert to exclusive by +1
                high_excl = int(max(low + 1, np.floor(high_cont) + 1))
            ranges.append((low, high_excl))
        return ranges
    
    def _bin_int_ranges_fixed(self):
        """
        fixed_size_bin_edges are inclusive upper bounds:
        edges = [e0, e1, ..., e_{K-1}]
        bin0: [1 .. e0]
        bin1: [e0+1 .. e1]
        ...
        Returns list of (low_inclusive, high_exclusive).
        """
        edges = self.fixed_size_bin_edges  # int, strictly increasing
        K = len(edges)
        ranges = []
        prev = 0
        for j in range(K):
            low = prev + 1
            high_excl = int(edges[j]) + 1
            ranges.append((low, high_excl))
            prev = int(edges[j])
        return ranges
    
    def _taker_size_bin_ranges(self, book_side: str):
        """
        book_side: "ask" or "bid" (the side being consumed)
        """
        if self.taker_size_mode == "fixed":
            return self._bin_int_ranges_fixed()
        # default: old behavior
        Q = self._best_liquidity(book_side)
        return self._bin_int_ranges_queue_scaled(Q)

    def _sample_total_qty(self, bin_counts: np.ndarray, side: str) -> int:
        """Sample integer sizes uniformly within dynamic bin intervals and sum."""
        K = len(bin_counts)
        ranges = self._taker_size_bin_ranges(side)
        total = 0
        for j in range(K):
            n = int(bin_counts[j])
            if n <= 0:
                continue
            low, high_excl = ranges[j]
            if high_excl <= low:
                total += n * low
            else:
                total += int(np.random.randint(low, high_excl, size=n, dtype=np.int64).sum())
        return total
    
    # infos helpers

    def _snapshot_book_depth(self):
        """

        Snapshot depth around the current mid:
        returns (prev_bids, prev_asks, best_bid, best_ask)
        where prev_* are arrays of length max_prev_levels presenting the volume at each level.

        """
        ob = self.orderBook
        mid = ob.marketMid if ob.marketMid is not None else ob.marketPrice
        tick = self.tick_size
        L = self.max_prev_levels

        closest_ask = ob._canon(np.ceil(mid / tick) * tick)
        closest_bid = ob._canon(np.floor(mid / tick) * tick)

        prev_b = np.zeros(L, dtype=np.int64)
        prev_a = np.zeros(L, dtype=np.int64)

        def summer(level):
            return sum(q for _, q in level)

        for i in range(L):
            bl = ob._canon(closest_bid - i * tick)
            al = ob._canon(closest_ask + i * tick)
            if bl in ob.openBids:
                prev_b[i] = summer(ob.openBids[bl])
            if al in ob.openAsks:
                prev_a[i] = summer(ob.openAsks[al])

        best_bid = max(ob.openBids.keys()) if ob.openBids else ob.marketPrice
        best_ask = min(ob.openAsks.keys()) if ob.openAsks else ob.marketPrice
        return prev_b, prev_a, best_bid, best_ask

    def _log_event_snapshot(self, t: float, event_type: str) -> None:
        """
        Record a full snapshot of the market and per-MM wealth at time t.
        Used for continuous-time plotting in the Ogata setting.
        """
        self.event_times.append(float(t))
        self.event_types.append(str(event_type))
        psi = float(getattr(self, "_regime_current_psi", self.traders_args.get("psi", self.proportion_informed)))
        sig = float(getattr(self, "_regime_current_sigma", self.traders_args.get("sigma", getattr(self, "sigma", 0.0))))
        self.event_regime_psi.append(psi)
        self.event_regime_sigma.append(sig)

        # Prices
        mprice = float(self.orderBook.marketPrice)
        mid = self.orderBook.marketMid
        if mid is None:
            mid = mprice
        self.event_market_prices.append(mprice)
        self.event_market_mids.append(float(mid))

        # Fundamental price at this time
        fprice = float(self.fundamental_price_history[-1])
        self.event_fundamental_prices.append(fprice)

        # Best bid / ask
        if self.orderBook.openBids:
            best_bid = max(self.orderBook.openBids.keys())
        else:
            best_bid = mprice
        if self.orderBook.openAsks:
            best_ask = min(self.orderBook.openAsks.keys())
        else:
            best_ask = mprice

        self.event_best_bids.append(float(best_bid))
        self.event_best_asks.append(float(best_ask))

        # Depth vectors around top-of-book (same logic as snapshot_book_depth)
        L = self.max_prev_levels
        tick = self.orderBook.tick_size
        ob_mid = self.orderBook.marketMid if self.orderBook.marketMid is not None else self.orderBook.marketPrice

        prev_b = np.zeros(L, dtype=np.float64)
        prev_a = np.zeros(L, dtype=np.float64)

        if tick > 0:
            dec = int(np.rint(-np.log10(tick)))
            closest_ask = float(np.round(np.ceil(ob_mid / tick) * tick, dec))
            closest_bid = float(np.round(np.floor(ob_mid / tick) * tick, dec))

            def summer(x):  # x: list[[mm_id, qty], ...]
                return sum(q for _, q in x)

            for i in range(L):
                bl = float(np.round(closest_bid - i * tick, dec))
                al = float(np.round(closest_ask + i * tick, dec))
                if bl in self.orderBook.openBids:
                    prev_b[i] = summer(self.orderBook.openBids[bl])
                if al in self.orderBook.openAsks:
                    prev_a[i] = summer(self.orderBook.openAsks[al])

        self.event_depth_bid.append(prev_b)
        self.event_depth_ask.append(prev_a)

        # Intensities (Hawkes lambdas) at this time:
        # recompute from current Hawkes state + microstructure at time t
        lambda_ask_t, lambda_bid_t, _, _ = self._compute_microstructure_and_lambdas(t)
        self.lambda_ask = lambda_ask_t
        self.lambda_bid = lambda_bid_t
        self.event_lambda_ask.append(lambda_ask_t.copy())
        self.event_lambda_bid.append(lambda_bid_t.copy())

        # Wealth per MM (cash + inventory * market price)
        for name, mm in self.mms.items():
            if name == "mm_background":
                continue

            best_bid, best_ask = self._best_bid_ask_excluding(name)
            if mm.inventory > 0:
                liq_price = best_bid
            elif mm.inventory < 0:
                liq_price = best_ask
            else:
                liq_price = mprice

            w = float(mm.cash + mm.inventory * liq_price)
            self.event_wealth[name].append(w)
    
    def pnl_by_informed_ratio_from_events(self, psi_round: int = 3, eps: float = 1e-12):
        if len(self.event_times) < 2:
            return ({aid: {} for aid in self.mms_names if aid != "mm_background"}, {})

        times = np.asarray(self.event_times, dtype=np.float64)

        applied = list(getattr(self, "_regime_applied_events", []))
        if not applied:
            applied = [(0.0,
                        float(getattr(self, "_regime_current_psi", self.proportion_informed)),
                        float(getattr(self, "_regime_current_sigma", getattr(self, "sigma", 0.0))),
                        "fallback", int(getattr(self, "current_step", 0)))]
        applied = sorted(applied, key=lambda x: float(x[0]))

        j = 0
        cur_psi = float(applied[0][1])

        aids = [aid for aid in self.mms_names if aid != "mm_background"]
        pnl_by_psi = {aid: {} for aid in aids}
        time_by_psi: dict[float, float] = {}

        for i in range(len(times) - 1):
            t0 = float(times[i])
            t1 = float(times[i + 1])
            dt = t1 - t0
            if dt < 0:
                continue

            while (j + 1) < len(applied) and float(applied[j + 1][0]) <= t0 + eps:
                j += 1
                cur_psi = float(applied[j][1])

            key = round(float(cur_psi), int(psi_round))
            time_by_psi[key] = time_by_psi.get(key, 0.0) + float(dt)

            for aid in aids:
                w = self.event_wealth[aid]
                dw = float(w[i + 1] - w[i])
                d = pnl_by_psi[aid]
                d[key] = d.get(key, 0.0) + dw

        return pnl_by_psi, time_by_psi

    def _restore_baseline_regime(self):
        """Restore psi/sigma to construction-time baseline (prevents regime persistence across episodes)."""
        psi0 = float(self._baseline_psi)
        sig0 = float(self._baseline_sigma)

        # Used by microstructure mixture
        self.traders_args["psi"] = psi0

        # Used by reward liquidation mix
        self.proportion_informed = psi0
        self.proportion_uninformed = 1.0 - psi0

        # Used by fundamental evolution
        self.sigma = sig0
        self.traders_args["sigma"] = sig0


    @staticmethod
    def sort_based_on_first_element(tuples_list):
        return sorted(tuples_list, key=lambda x: x[0])

    #below are the methods required by the ParallelEnv class
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        # seeding
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        self._restore_baseline_regime()

        # If you have regime scheduling structures in your modified version, clear them here.
        if hasattr(self, "_regime_step_events"):
            self._regime_step_events = {}
        if hasattr(self, "_regime_time_events"):
            self._regime_time_events = []
            if hasattr(self, "_regime_time_event_idx"):
                self._regime_time_event_idx = 0


        # episode counters and histories
        self.current_step = 0
        self.current_time = 0.0
        self.dt = self.timestep_function(0)
        self.agents = self.possible_agents[:]
        psi0 = float(getattr(self, "_base_regime_psi", self.proportion_informed))
        sig0 = float(getattr(self, "_base_regime_sigma", getattr(self, "sigma", 0.0)))

        # These are the three places your regime affects dynamics/reward:
        self.traders_args["psi"] = psi0
        self.proportion_informed = psi0
        self.proportion_uninformed = 1.0 - psi0

        # Fundamental volatility used by GBM/BM paths
        if hasattr(self, "sigma"):
            self.sigma = sig0
        self.traders_args["sigma"] = sig0

        # If you have regime scheduling structures, force them to be rebuilt every episode
        if hasattr(self, "_regime_step_events"):
            self._regime_step_events.clear()
        if hasattr(self, "_regime_time_events"):
            self._regime_time_events.clear()
            if hasattr(self, "_regime_time_event_idx"):
                self._regime_time_event_idx = 0

        # If your regime manager exists in your branch, rebuild schedule now (per episode)
        if hasattr(self, "_regime_reset_schedule") and callable(getattr(self, "_regime_reset_schedule")):
            self._regime_reset_schedule()

        if self.fundamental_model == "event_info":
            pi0 = float(self.event_prior_pi)

            pi0 = float(np.clip(pi0, self.clip_eps, 1.0 - self.clip_eps))

            # Starting fundamental/price in the [0, event_payout] range
            start_price = pi0 * self.event_payout
        elif self.fundamental_model == "gbm":
            start_price = float(self.initial_price)

        elif self.fundamental_model == "bm":
            start_price = float(self.initial_price)

        elif self.fundamental_model == "gbm_option_bs":
            if "underlying_initial_price" not in self.traders_args:
                raise ValueError("gbm_option_bs requires traders_args['underlying_initial_price']")
            self.event_X = float(self.traders_args["underlying_initial_price"])

            K        = float(self.traders_args.get("option_strike", self.event_X))
            opt_type = str(self.traders_args.get("option_type", "call")).lower()
            opt_sig  = float(self.traders_args.get("option_sigma", self.sigma))
            min_tau  = float(self.traders_args.get("bs_min_tau", 1e-8))

            start_price = float(black_scholes_price(
                float(self.event_X), K, float(self.rate), opt_sig, max(float(self.T), 0.0),
                option_type=opt_type, q=0.0, min_tau=min_tau
            ))

        self.fundamental_price_history = [start_price]
        self.fundamental_time = 0.0
        self.transactions = [start_price]

        # Order book to the same start
        self.orderBook.openBids.clear()
        self.orderBook.openAsks.clear()
        self.orderBook.marketPrice = start_price
        self.orderBook.marketMid = start_price

        self.event_times = []
        self.event_market_prices = []
        self.event_market_mids = []
        self.event_fundamental_prices = []
        self.event_best_bids = []
        self.event_best_asks = []
        self.event_depth_bid = []
        self.event_depth_ask = []
        self.event_lambda_ask = []
        self.event_lambda_bid = []
        self.event_types = []
        self.event_wealth = {name: [] for name in self.mms_names}

        self.event_regime_psi = []
        self.event_regime_sigma = []

        # Clear Ogata specifics
        self.ogata_event_times = []
        self.ogata_trade_prices = []
        self.ogata_event_size_bins = []
        
        # agents
        for name in self.mms_names:
            mm = self.mms[name]
            mm.bids = {}
            mm.asks = {}
            mm.spread = 0
            mm.cash = 0.0
            mm.inventory = 0
            mm.inventory_history = [0]
            mm.realized_pnl = 0.0
            mm.updateSpread()
            mm.wealth = 0.0
            mm.wealth_history = [mm.wealth]
            mm.cash_history = [mm.cash]
            mm.last_reward_components = {}

        # hawkes state
        K = self.K_bins
        use_warm = getattr(self, "_use_hawkes_warm_start", False)

        C = 2 * K


        self.hawkes_Z = np.zeros_like(self.hawkes_alpha, dtype=np.float64)  # (C, C, R)
        self.hawkes_last_time = 0.0

        if use_warm:
            alpha_all = self.hawkes_alpha      # (C, C, R)
            beta_all  = self.hawkes_beta       # (C, C, R)
            mu = self.hawkes_mu                # (C,)

            # Integrated kernel A_ij 
            A = (alpha_all / beta_all).sum(axis=2)   # shape (C, C)

            I = np.eye(C, dtype=np.float64)
            # Solve (I - A) lambda* = mu
            lambda_star = np.linalg.solve(I - A, mu)  # (C,)

            # Set raw intensity to stationary value
            self.hawkes_lambda_raw = lambda_star.copy()

            # Put all extra over baseline on the diagonal components of Z
            # so that lambda_star = mu + sum_{j,r} Z_{:,j,r}
            extra = lambda_star - mu                  # (C,)
            R = self.hawkes_Z.shape[2]
            self.hawkes_Z[:] = 0.0
            for i in range(C):
                val = extra[i] / max(R, 1)
                for r in range(R):
                    self.hawkes_Z[i, i, r] = val
        else:
            # cold start
            self.hawkes_Z[:] = 0.0
            self.hawkes_lambda_raw = self.hawkes_mu.copy()
            self.hawkes_last_time = 0.0

        dtype = np.float64

        z = np.zeros(K, dtype=dtype)
        self.lambda_I_ask = z.copy()
        self.lambda_U_ask = z.copy()
        self.lambda_ask   = z.copy()
        self.lambda_I_bid = z.copy()
        self.lambda_U_bid = z.copy()
        self.lambda_bid   = z.copy()


        self.lambda_I_ask_list = []
        self.lambda_U_ask_list = []
        self.lambda_ask_list   = []
        self.lambda_I_bid_list = []
        self.lambda_U_bid_list = []
        self.lambda_bid_list   = []
        self.period_offers = []

        self.area_remaining_to_next_event = float(np.random.exponential(1.0))

        # initial observations
        L = self.max_prev_levels
        M = self.max_open_levels
        S = self.n_order_slots

        def zero_obs(global_state, name):
            one_hot = np.zeros(self.n_agents, dtype=np.int64)
            one_hot[self.mms_names.index(name)] = 1.0
            priv, has = self._draw_priv_signal(name)
            best_bid = max(self.orderBook.openBids.keys()) if self.orderBook.openBids else self.orderBook.marketPrice
            best_ask = min(self.orderBook.openAsks.keys()) if self.orderBook.openAsks else self.orderBook.marketPrice
            hist_row = np.array([best_bid, best_ask, float(self.orderBook.marketPrice), float(priv), 0.0, 0.0], dtype=np.float64)
            dq = self._obs_hist[name]
            dq.clear()
            known = 1.0 if self._regime_is_known() else 0.0
            psi_obs = self._regime_current_psi if known > 0.5 else 0.0
            sig_obs = self._regime_current_sigma if known > 0.5 else 0.0

            # return "no past" at reset (past-only history)
            zero_row = np.zeros((self._hist_feat_dim,), dtype=np.float64)
            dq.extend([zero_row.copy() for _ in range(self.obs_history_len)])
            hist = np.stack(list(dq), axis=0)

            # after preparing hist for the returned obs, push current row into memory for t=1
            dq.append(hist_row)

            return {
                "inv":  np.array([0.0], dtype=np.float64),
                "cash": np.array([0.0], dtype=np.float64),

                "priv_signal": np.array([priv], dtype=np.float64),
                "has_signal":  np.array([has],  dtype=np.float64),

                "time":         np.array([0.0],                        dtype=np.float64),
                "market_mid":   np.array([self.orderBook.marketMid],   dtype=np.float64),
                "market_price": np.array([self.orderBook.marketPrice], dtype=np.float64),

                "own_bid_volumes":      np.zeros((L, S), dtype=np.int64),
                "other_bid_liquidity":  np.zeros((L, S+1), dtype=np.int64),
                "own_ask_volumes":      np.zeros((L, S), dtype=np.int64),
                "other_ask_liquidity":  np.zeros((L, S+1), dtype=np.int64),

                "history": hist,

                "state":    global_state,
                "agent_id": one_hot,

                "regime_known": np.array([known], dtype=np.float64),
                "regime_informed_ratio":   np.array([psi_obs], dtype=np.float64),
                "regime_sigma": np.array([sig_obs], dtype=np.float64),


            }
        self.agents = self.mms_names[:]
        self._regime_reset_schedule()
        global_state = self._build_global_state()

        # Build initial observations 
        observations = {name: zero_obs(global_state, name) for name in self.mms_names}

        self.current_time = 0.0
        self.update_lambdas(include_effective=self.include_effective)

        # Top-of-book and depth immediately after reset
        post_depth_bid, post_depth_ask, best_bid_0, best_ask_0 = self._snapshot_book_depth()
        lob_snapshot_0 = {
            "bids": copy.deepcopy(self.orderBook.openBids),
            "asks": copy.deepcopy(self.orderBook.openAsks),
            "marketMid": self.orderBook.marketMid,
            "marketPrice": self.orderBook.marketPrice,
        }

        infos = {}
        for name in self.mms_names:
            mm = self.mms[name]
            best_bid, best_ask = self._best_bid_ask_excluding(name)
            if mm.inventory > 0:
                liq_price = best_bid
            elif mm.inventory < 0:
                liq_price = best_ask
            else:
                liq_price = float(self.orderBook.marketPrice)
            mm.wealth = mm.cash + mm.inventory * liq_price

            infos[name] = {
                "step": 0,
                "time": self.current_time,
                "dt": self.dt,

                "inventory": mm.inventory,
                "cash": mm.cash,
                "wealth": mm.wealth,

                "fundamental_price": self.fundamental_price_history[-1],
                "market_price": self.orderBook.marketPrice,
                "market_mid": self.orderBook.marketMid,

                # At reset, before and after trades are the same snapshot
                "lob_before_trades": lob_snapshot_0,
                "lob_after_trades":  lob_snapshot_0,

                "best_bid_before": best_bid_0,
                "best_ask_before": best_ask_0,
                "best_bid_after":  best_bid_0,
                "best_ask_after":  best_ask_0,

                "post_depth_bid": post_depth_bid,
                "post_depth_ask": post_depth_ask,

                # Intensities to be used for the first step
                "lambda_ask": self.lambda_ask.copy(),
                "lambda_bid": self.lambda_bid.copy(),

                "regime_mode": self.regime_mode,
                "regime_known": float(1.0 if self._regime_is_known() else 0.0),
                "regime_informed_ratio": float(self._regime_current_psi),
                "regime_sigma": float(self._regime_current_sigma),
                
                "regime_last_change_step": int(getattr(self, "_regime_last_change_step", 0)),
                "regime_last_change_time": float(getattr(self, "_regime_last_change_time", 0.0)),
                "regime_last_change_reason": str(getattr(self, "_regime_last_change_reason", "reset")),

            }
        self._log_event_snapshot(self.current_time, event_type="decision")

        return observations, infos



    def step(self, actions): #below to be analysed and possibly changed

        self.current_step += 1
        self.dt = self.timestep_function(self.current_step)
        t_start = self.current_time
        t_end   = min(t_start + self.dt, self.T)

        assert self.current_step <= self.n_periods, "Episode has already ended. Please reset the environment."
        self._regime_maybe_apply_step_boundary()
        self._increment_order_ages()
        self._cancel_expired_orders_keep_top_k()

        # Market makers place their bids and asks in a random order since queue order matters for trade competitiveness

        keys = list(actions.keys())
        random.shuffle(keys)
        actions_shuffled = {k: actions[k] for k in keys}

        for name, action in actions_shuffled.items():
            mm = self.mms[name]
            tick_from_mid_ask = int(action['ask_spread'])
            tick_from_mid_bid = int(action['bid_spread'])
            ask_level = int(action["ask_size"])
            bid_level = int(action["bid_size"])

            size_ask = self._volume_from_level(ask_level)
            size_bid = self._volume_from_level(bid_level)

            self.post_offer(name, tick_from_mid_ask, tick_from_mid_bid, size_ask, size_bid)


        # if there are bids and asks overlapping, that means that market makers make trades among themselves

        for price in set(self.orderBook.openBids.keys()).intersection(set(self.orderBook.openAsks.keys())):

            total_bid_quantity = sum([self.orderBook.openBids[price][i][1] for i in range(len(self.orderBook.openBids[price]))])
            total_ask_quantity = sum([self.orderBook.openAsks[price][i][1] for i in range(len(self.orderBook.openAsks[price]))])
            transaction_quantity = min(total_bid_quantity, total_ask_quantity)

            self.orderBook.removeAsks(price, transaction_quantity, self.mms)
            self.orderBook.removeBids(price, transaction_quantity, self.mms)
            self.orderBook.marketPrice = price
            self.transactions.append(price)

        if self.post_background_liq:
            self.post_background_liquidity()

        # after initial matching of overlapping bids and asks, update the market mid

        self.orderBook.updateMarketMid()

        # This is the end of actions at time t_start - now the environment takes over until t_end

        # IMPORTANT: fundamental between last event and t_start:
        # It should already have been evolved to t_start at the end of previous step,
        # so here we do NOT evolve it again.
        self.current_time = t_start

        self._hawkes_decay_to(t_start)

        self.update_lambdas(include_effective=self.include_effective)  # log lambdas at t_start

        # Intensities used during this step (pre-trade)
        lambda_ask_step = self.lambda_ask.copy()
        lambda_bid_step = self.lambda_bid.copy()

        # Full book snapshot before taker trades in (t_start, t_end]
        pre_trade_snapshot = {
            "bids": copy.deepcopy(self.orderBook.openBids),
            "asks": copy.deepcopy(self.orderBook.openAsks),
            "marketMid": self.orderBook.marketMid,
            "marketPrice": self.orderBook.marketPrice,
        }

        # Best quotes before trades
        bids_pre = pre_trade_snapshot["bids"]
        asks_pre = pre_trade_snapshot["asks"]
        if bids_pre:
            best_bid_before = max(bids_pre.keys())
        else:
            best_bid_before = self.orderBook.marketPrice
        if asks_pre:
            best_ask_before = min(asks_pre.keys())
        else:
            best_ask_before = self.orderBook.marketPrice

        # Environment matches orders 

        self._simulate_takers_with_time_regimes(t_start, t_end)

        # we update market mid after matching the orders

        self.orderBook.updateMarketMid()

        # we return orders that are too far from mid price
        self.return_order()
        
        # Log a snapshot at the decision time t_end (after trades and order returns)
        self._log_event_snapshot(t_end, event_type="decision")

        for mm in self.mms.values():
            mm.updateInventoryHistory()
            mm.updateSpread()

        self._assert_book_consistency()

        # Post-trade snapshot and depth at the end of [t_start, t_end]
        post_depth_bid, post_depth_ask, best_bid_after, best_ask_after = self._snapshot_book_depth()
        post_trade_snapshot = {
            "bids": copy.deepcopy(self.orderBook.openBids),
            "asks": copy.deepcopy(self.orderBook.openAsks),
            "marketMid": self.orderBook.marketMid,
            "marketPrice": self.orderBook.marketPrice,
        }

        # Collect observations, rewards, dones, infos
        observations = {}
        rewards = {name: 0.0 for name in self.mms_names}
        dones = {}
        infos = {}
        priv_draw = {}
        has_draw = {}
        for name in self.mms_names:
            s, h = self._draw_priv_signal(name)
            priv_draw[name] = s
            has_draw[name]  = h

        gstate = self._build_global_state()

        summer = lambda x: sum([i[1] for i in x])
        weight = self.training_gamma ** (self.n_periods - self.current_step)
        
        mid = self.orderBook.marketMid if self.orderBook.marketMid is not None else self.orderBook.marketPrice
        micro_end = self._microprice_from_book()
        tick = self.tick_size
        closest_ask = self._canon(np.ceil(mid / tick) * tick)
        closest_bid = self._canon(np.floor(mid / tick) * tick)
        S = self.n_order_slots
        L = self.max_prev_levels
        known = 1.0 if self._regime_is_known() else 0.0
        psi_obs = self._regime_current_psi if known > 0.5 else 0.0
        sig_obs = self._regime_current_sigma if known > 0.5 else 0.0

        for name in self.mms_names:
            mm = self.mms[name]
            priv = priv_draw[name]
            has  = has_draw[name]
            best_bid, best_ask = self._best_bid_ask_excluding(name)
            if mm.inventory > 0:
                liq_price = best_bid
            elif mm.inventory < 0:
                liq_price = best_ask
            else:
                liq_price = float(self.orderBook.marketPrice)
            mm.wealth = mm.cash + mm.inventory * liq_price


            own_bid_volumes     = np.zeros((L, S), dtype=np.int64)
            other_bid_liquidity = np.zeros((L, S+1), dtype=np.int64)
            own_ask_volumes     = np.zeros((L, S), dtype=np.int64)
            other_ask_liquidity = np.zeros((L, S+1), dtype=np.int64)

            for level_idx in range(L):
                bid_price = self._canon(closest_bid - level_idx * tick) if mid is not None else None
                ask_price = self._canon(closest_ask + level_idx * tick) if mid is not None else None

                if bid_price is not None and bid_price in self.orderBook.openBids:
                    queue = self.orderBook.openBids[bid_price]  # list of [mm_id, qty]
                    own_row, other_row = self.encode_level(queue, name, S)
                    own_bid_volumes[level_idx, :]     = own_row
                    other_bid_liquidity[level_idx, :] = other_row

                if ask_price is not None and ask_price in self.orderBook.openAsks:
                    queue = self.orderBook.openAsks[ask_price]
                    own_row, other_row = self.encode_level(queue, name, S)
                    own_ask_volumes[level_idx, :]     = own_row
                    other_ask_liquidity[level_idx, :] = other_row

            one_hot = np.zeros(self.n_agents, dtype=np.int64)
            one_hot[self.mms_names.index(name)] = 1.0

            # update fixed-length history window for this agent
            hist_row = np.array([
                float(best_bid_after),
                float(best_ask_after),
                float(self.orderBook.marketPrice),
                float(priv),
                float(mm.inventory),
                float(mm.cash),
            ], dtype=np.float64)
            dq = self._obs_hist[name]

            # history returned to agent must be past-only (exclude current row)
            if len(dq) < self.obs_history_len:
                first = dq[0].copy() if len(dq) > 0 else np.zeros((self._hist_feat_dim,), dtype=np.float64)
                while len(dq) < self.obs_history_len:
                    dq.appendleft(first)
            hist = np.stack(list(dq), axis=0)

            # now store current row for the next step
            dq.append(hist_row)

            observations[name] = {
                "inv":  np.array([mm.inventory], dtype=np.float64),
                "cash": np.array([mm.cash],      dtype=np.float64),

                "priv_signal": np.array([priv], dtype=np.float64),
                "has_signal":  np.array([has],  dtype=np.float64),

                "time":         np.array([self.current_step / self.n_periods], dtype=np.float64),
                "market_mid":   np.array([mid],                          dtype=np.float64),
                "market_price": np.array([self.orderBook.marketPrice],   dtype=np.float64),

                "own_bid_volumes":     own_bid_volumes,
                "other_bid_liquidity": other_bid_liquidity,
                "own_ask_volumes":     own_ask_volumes,
                "other_ask_liquidity": other_ask_liquidity,

                "history": hist,

                "state":    gstate,       # unchanged global state
                "agent_id": one_hot,

                "regime_known": np.array([known], dtype=np.float64),
                "regime_informed_ratio":   np.array([psi_obs], dtype=np.float64),
                "regime_sigma": np.array([sig_obs], dtype=np.float64),
            }
            
            if self.current_step >= self.n_periods:
                if self.fundamental_model == "gbm" or self.fundamental_model == "bm":
                    final_fundamental = self.fundamental_price_history[-1]
                elif self.fundamental_model == "event_info":
                    final_fundamental = self.fundamental_price_history[-1] 
                elif self.fundamental_model == "gbm_option_bs":
                    K        = float(self.traders_args.get("option_strike", 0.0))
                    opt_type = str(self.traders_args.get("option_type", "call")).lower()
                    final_fundamental = float(option_payoff(float(self.event_X), K, opt_type))
                best_bid, best_ask = self._best_bid_ask_excluding(name)
                r = mm.reward_function(
                    mm.cash, mm.inventory, best_bid, best_ask, mm.inventory_history, self.dt,
                    final=True, proportion_informed=self.proportion_informed, n_episodes=self.n_periods
                )
                rewards[name] += weight * r
                weighted_r = weight * r
                dones[name] = True

            else: 
                best_bid, best_ask = self._best_bid_ask_excluding(name)
                r = mm.reward_function(
                    mm.cash, mm.inventory, best_bid, best_ask, mm.inventory_history, self.dt,
                    final=False, proportion_informed=self.proportion_informed, n_episodes=self.n_periods
                )
                rewards[name] += weight * r
                weighted_r = weight * r

                dones[name] = False

            infos[name] = {
                "step": self.current_step,
                "time": self.current_time,   # this is t_end after _simulate_takers_in_interval
                "dt": self.dt,

                "inventory": mm.inventory,
                "cash": mm.cash,
                "wealth": mm.wealth,

                "fundamental_price": self.fundamental_price_history[-1],
                "market_price": self.orderBook.marketPrice,
                "market_mid": self.orderBook.marketMid,

                # LOB snapshots
                "lob_before_trades": pre_trade_snapshot,
                "lob_after_trades":  post_trade_snapshot,

                # Top-of-book
                "best_bid_before": best_bid_before,
                "best_ask_before": best_ask_before,
                "best_bid_after":  best_bid_after,
                "best_ask_after":  best_ask_after,

                # Depth after trades (used for heatmaps)
                "post_depth_bid": post_depth_bid,
                "post_depth_ask": post_depth_ask,

                # Intensities for this decision interval (pre-trade at t_start)
                "lambda_ask": lambda_ask_step,
                "lambda_bid": lambda_bid_step,

                "reward_weight": float(weight),
                "reward_weighted": float(weighted_r),
                **{f"reward_{k}": v for k, v in mm.last_reward_components.items()},

                "regime_mode": self.regime_mode,
                "regime_known": float(1.0 if self._regime_is_known() else 0.0),
                "regime_informed_ratio": float(self._regime_current_psi),
                "regime_sigma": float(self._regime_current_sigma),
                "regime_last_change_step": int(getattr(self, "_regime_last_change_step", 0)),
                "regime_last_change_time": float(getattr(self, "_regime_last_change_time", 0.0)),
                "regime_last_change_reason": str(getattr(self, "_regime_last_change_reason", "reset")),

            }
            mm.wealth_history.append(mm.wealth)
        


        terminations = {name: dones[name] for name in self.mms_names}
        truncations  = {name: False for name in self.mms_names}

        terminations["__all__"] = all(terminations.values())
        truncations["__all__"]  = False  # no time-based truncation in setup

        return observations, rewards, terminations, truncations, infos
    
    def render(self):
        pass


class PettingZooMarketMakerEnv(ParallelEnv):
    """Wrapper to make MarketMakerEnv fully PettingZoo compatible"""
    
    def __init__(self, **env_kwargs):
        super().__init__()
        self.env = MarketMakerEnv(**env_kwargs)
        self.possible_agents = self.env.possible_agents[:]
        self.agents = self.env.agents[:]
        
        # Store spaces
        self._obs_space = self.env.observation_space
        
        # Convert MultiBinary to MultiDiscrete for RLlib compatibility
        orig_act_space = self.env.action_space
        M = self.env.max_open_levels
        
        self._act_space = spaces.Dict({
            "ask_spread": orig_act_space["ask_spread"],
            "bid_spread": orig_act_space["bid_spread"],
            "ask_size": orig_act_space["ask_size"],
            "bid_size": orig_act_space["bid_size"],
        })
    
    @property
    def unwrapped(self):
        return self.env
    
    def observation_space(self, agent):
        """PettingZoo expects this to be a method"""
        return self._obs_space
    
    def action_space(self, agent):
        """PettingZoo expects this to be a method"""
        return self._act_space
    
    
    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ):
        
        """Reset the environment - properly implements ParallelEnv.reset()"""
        obs, infos = self.env.reset(seed=seed, options=options)
        self.agents = self.env.agents[:]
        return obs, infos
    
    def step(self, actions):
        """Step the environment with actions from all agents"""
        # Validate that we have actions for all active agents
        if set(actions.keys()) != set(self.agents):
            raise ValueError(
                f"Actions must be provided for all active agents. "
                f"Expected: {set(self.agents)}, got: {set(actions.keys())}"
            )
        
        # Convert MultiDiscrete actions back to MultiBinary for the base env
        converted_actions = {}
        for agent, action in actions.items():
            converted_actions[agent] = {
                "ask_spread": action["ask_spread"],
                "bid_spread": action["bid_spread"],
                "ask_size": action["ask_size"],
                "bid_size": action["bid_size"],
            }
        
        try:
            observations, rewards, terminations, truncations, infos = self.env.step(converted_actions)
            self.agents = self.env.agents[:]
            return observations, rewards, terminations, truncations, infos
        except Exception as e:
            print(f"Error in step: {e}")
            print(f"Current agents: {self.agents}")
            print(f"Actions provided for: {list(actions.keys())}")
            raise
    
    def render(self):
        return self.env.render()
    
    def close(self):
        pass
    
    def state(self):
        """Return global state - optional for PettingZoo"""
        return self.env._build_global_state()
