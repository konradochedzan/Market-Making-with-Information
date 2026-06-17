import copy
import gc
import json
import os
import re
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ray
import torch
from ray.rllib.algorithms.ppo import PPO

from running import evaluate_policies_many_paths
from setupOgata import CONFIG, global_rllib_setup


FORMAL_LABELS = {
    "market_price": "Market price",
    "fundamental_price": "Fundamental price",
    "market_mid": "Market mid",
    "market_mid_before_trades": "Market mid before trades",
    "market_mid_after_trades": "Market mid after trades",
    "weighted_mid_before_trades": "Weighted mid before trades",
    "weighted_mid_after_trades": "Weighted mid after trades",
    "best_bid": "Best bid",
    "best_ask": "Best ask",
    "best_bid_before_trades": "Best bid before trades",
    "best_ask_before_trades": "Best ask before trades",
    "regime_known": "Regime known indicator",
    "regime_informed_ratio": "Informed ratio (psi)",
    "regime_volatility": "Fundamental volatility (sigma)",
    "time": "Time",
    "step": "Step",
    "steps": "Step",
    "price": "Price",
    "wealth": "Wealth",
    "inventory": "Inventory",
    "cash": "Cash",
    "qty": "Displayed quantity",
}

POLICY_LABELS = {
    "agg": "Aggressive policy",
    "cons": "Conservative policy",
    "quasi-inf-agg": "Quasi-informed aggressive policy",
    "quasi-inf-cons": "Quasi-informed conservative policy",
    "Unknown policy": "Unknown policy",
}

POLICY_SHADE_PALETTE_COLOR = {
    "cons": ["#1B5E20", "#2E7D32", "#43A047", "#66BB6A"],
    "agg": ["#B71C1C", "#C62828", "#D84315", "#E53935"],
    "quasi-inf-cons": ["#4A148C", "#6A1B9A", "#7B1FA2", "#8E24AA"],
    "quasi-inf-agg": ["#E65100", "#EF6C00", "#F57C00", "#FB8C00"],
    "Unknown policy": ["#424242", "#616161", "#757575", "#9E9E9E"],
}

POLICY_SHADE_PALETTE_GRAYSCALE = {
    "agg": ["#000000", "#262626", "#404040", "#595959"],
    "cons": ["#555555", "#6E6E6E", "#878787", "#A0A0A0"],
    "quasi-inf-agg": ["#8A8A8A", "#9E9E9E", "#B2B2B2", "#C6C6C6"],
    "quasi-inf-cons": ["#C4C4C4", "#ADADAD", "#969696", "#7F7F7F"],
    "Unknown policy": ["#1A1A1A", "#666666", "#A6A6A6", "#D0D0D0"],
}

POLICY_SHADE_PALETTE_VAR_LINES = {
    "agg": ["#111111", "#3A3A3A", "#5C5C5C", "#777777"],
    "cons": ["#4A4A4A", "#686868", "#808080", "#969696"],
    "quasi-inf-agg": ["#252525", "#555555", "#737373", "#8C8C8C"],
    "quasi-inf-cons": ["#6B6B6B", "#858585", "#9B9B9B", "#B0B0B0"],
    "Unknown policy": ["#000000", "#4D4D4D", "#7A7A7A", "#A6A6A6"],
}

POLICY_SHADE_PALETTE = POLICY_SHADE_PALETTE_COLOR
POLICY_ORDER = ["agg", "cons", "quasi-inf-agg", "quasi-inf-cons", "Unknown policy"]
PLOT_STYLES = {"grayscale", "var_lines", "color"}

SERIES_STYLES_COLOR = {
    "market_price": {"color": "#2A9D8F", "linestyle": "-"},
    "fundamental_price": {"color": "#7F3C8D", "linestyle": "-"},
    "market_mid": {"color": "#1F4E79", "linestyle": "-"},
    "market_mid_before_trades": {"color": "#1F4E79", "linestyle": "-"},
    "market_mid_after_trades": {"color": "#1F4E79", "linestyle": "-"},
    "weighted_mid_before_trades": {"color": "#1F4E79", "linestyle": "-"},
    "weighted_mid_after_trades": {"color": "#1F4E79", "linestyle": "-"},
    "best_bid": {"color": "#1F4E79", "linestyle": "--"},
    "best_ask": {"color": "#D1495B", "linestyle": "--"},
    "best_bid_before_trades": {"color": "#1F4E79", "linestyle": "--"},
    "best_ask_before_trades": {"color": "#D1495B", "linestyle": "--"},
    "regime_informed_ratio": {"color": "#1F4E79", "linestyle": "-"},
    "regime_volatility": {"color": "#7F3C8D", "linestyle": "-"},
    "regime_known": {"color": "#2A9D8F", "linestyle": "-"},
    "ogata_arrivals": {"color": "#616161", "linestyle": "None"},
    "decision_times": {"color": "red", "linestyle": "None"},
}

SERIES_STYLES_GRAYSCALE = {
    "market_price": {"color": "#000000", "linestyle": "-"},
    "fundamental_price": {"color": "#8A8A8A", "linestyle": "-"},
    "market_mid": {"color": "#4A4A4A", "linestyle": "-"},
    "market_mid_before_trades": {"color": "#4A4A4A", "linestyle": "-"},
    "market_mid_after_trades": {"color": "#4A4A4A", "linestyle": "-"},
    "weighted_mid_before_trades": {"color": "#4A4A4A", "linestyle": "-"},
    "weighted_mid_after_trades": {"color": "#4A4A4A", "linestyle": "-"},
    "best_bid": {"color": "#5F5F5F", "linestyle": "-"},
    "best_ask": {"color": "#B0B0B0", "linestyle": "-"},
    "best_bid_before_trades": {"color": "#5F5F5F", "linestyle": "-"},
    "best_ask_before_trades": {"color": "#B0B0B0", "linestyle": "-"},
    "regime_informed_ratio": {"color": "#000000", "linestyle": "-"},
    "regime_volatility": {"color": "#737373", "linestyle": "-"},
    "regime_known": {"color": "#B0B0B0", "linestyle": "-"},
    "ogata_arrivals": {"color": "#333333", "linestyle": "None"},
    "decision_times": {"color": "#000000", "linestyle": "None"},
}

SERIES_STYLES_VAR_LINES = {
    "market_price": {"color": "#111111", "linestyle": "-"},
    "fundamental_price": {"color": "#555555", "linestyle": "--"},
    "market_mid": {"color": "#222222", "linestyle": "-."},
    "market_mid_before_trades": {"color": "#222222", "linestyle": "-."},
    "market_mid_after_trades": {"color": "#222222", "linestyle": "-."},
    "weighted_mid_before_trades": {"color": "#222222", "linestyle": "-."},
    "weighted_mid_after_trades": {"color": "#222222", "linestyle": "-."},
    "best_bid": {"color": "#333333", "linestyle": ":"},
    "best_ask": {"color": "#777777", "linestyle": "--"},
    "best_bid_before_trades": {"color": "#333333", "linestyle": ":"},
    "best_ask_before_trades": {"color": "#777777", "linestyle": "--"},
    "regime_informed_ratio": {"color": "#111111", "linestyle": "-"},
    "regime_volatility": {"color": "#555555", "linestyle": "--"},
    "regime_known": {"color": "#777777", "linestyle": "-."},
    "ogata_arrivals": {"color": "#444444", "linestyle": "None"},
    "decision_times": {"color": "#000000", "linestyle": "None"},
}

POLICY_LINESTYLES = {
    "agg": "-",
    "cons": "--",
    "quasi-inf-agg": "-.",
    "quasi-inf-cons": ":",
    "Unknown policy": (0, (5, 2, 1, 2)),
}
BIN_LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]

ACADEMIC_STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times"],
    "font.stretch": "normal",
    "axes.titlesize": 12,
    "axes.titleweight": "normal",
    "axes.titlepad": 8.0,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.fancybox": False,
    "figure.titlesize": 14,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.6,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "axes.grid": False,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
}

_ACADEMIC_STYLE_APPLIED = False
FIGSIZE_STANDARD = (7.2, 4.4)


def _bin_display_names(k_count: int):
    if int(k_count) == 3:
        return ["Small", "Average", "Big"]
    return [f"Bin {k + 1}" for k in range(int(k_count))]


def _apply_academic_style() -> None:
    global _ACADEMIC_STYLE_APPLIED
    if _ACADEMIC_STYLE_APPLIED:
        return
    plt.rcParams.update(ACADEMIC_STYLE)
    _ACADEMIC_STYLE_APPLIED = True

def _make_export_path(export_dir: str | None, stem: str, export_format: str) -> str | None:
    if export_dir is None:
        return None
    os.makedirs(export_dir, exist_ok=True)
    return os.path.join(export_dir, f"{stem}.{export_format}")


def _vector_heatmap(ax, data, *, x0, x1, y0, y1, cmap="cividis", vmin=None, vmax=None):
    data = np.asarray(data, dtype=float)
    ny, nx = data.shape

    x_edges = np.linspace(x0, x1, nx + 1)
    y_edges = np.linspace(y0, y1, ny + 1)

    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        data,
        shading="flat",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        rasterized=False,
    )
    return mesh

def _formal_label(label: str) -> str:
    if label is None:
        return ""
    key = str(label).strip()
    if key in FORMAL_LABELS:
        return FORMAL_LABELS[key]
    if key in POLICY_LABELS:
        return POLICY_LABELS[key]
    if "_" in key:
        pretty = key.replace("_", " ").strip()
        return pretty[:1].upper() + pretty[1:]
    return key[:1].upper() + key[1:]


def _validate_plot_style(plot_style: str) -> str:
    style = "grayscale" if plot_style is None else str(plot_style).strip().lower()
    if style in {"grey", "gray", "greyscale"}:
        style = "grayscale"
    if style in {"lines", "varlines", "variable_lines", "variable-lines"}:
        style = "var_lines"
    if style not in PLOT_STYLES:
        raise ValueError("plot_style must be 'grayscale', 'var_lines', or 'color'.")
    return style


def _policy_palette(plot_style: str):
    style = _validate_plot_style(plot_style)
    if style == "grayscale":
        return POLICY_SHADE_PALETTE_GRAYSCALE
    if style == "var_lines":
        return POLICY_SHADE_PALETTE_VAR_LINES
    return POLICY_SHADE_PALETTE_COLOR


def _policy_color(policy: str, idx: int = 0, plot_style: str = "color") -> str:
    palette = _policy_palette(plot_style)
    shades = palette.get(policy, palette["Unknown policy"])
    return shades[idx % len(shades)]


def _policy_linestyle(policy: str, plot_style: str = "color"):
    if _validate_plot_style(plot_style) == "var_lines":
        return POLICY_LINESTYLES.get(policy, POLICY_LINESTYLES["Unknown policy"])
    return "-"


def _series_style(series_key: str, plot_style: str = "color") -> dict:
    style = _validate_plot_style(plot_style)
    if style == "grayscale":
        styles = SERIES_STYLES_GRAYSCALE
    elif style == "var_lines":
        styles = SERIES_STYLES_VAR_LINES
    else:
        styles = SERIES_STYLES_COLOR
    return dict(styles.get(series_key, {"color": "#212121", "linestyle": "-"}))


def _line_cycle(count: int, plot_style: str = "color"):
    n = max(1, int(count))
    style = _validate_plot_style(plot_style)
    if style in {"grayscale", "var_lines"}:
        if style == "grayscale":
            colors = plt.cm.Greys(np.linspace(0.95, 0.30, n))
        else:
            colors = list(reversed(plt.cm.Greys(np.linspace(0.18, 0.82, n))))
        if style == "var_lines":
            linestyles = [BIN_LINESTYLES[i % len(BIN_LINESTYLES)] for i in range(n)]
        else:
            linestyles = ["-"] * n
    else:
        colors = plt.cm.viridis(np.linspace(0.15, 0.9, n))
        linestyles = ["-"] * n
    return [
        {
            "color": colors[i],
            "linestyle": linestyles[i],
        }
        for i in range(n)
    ]


def _heatmap_cmap(plot_style: str = "color") -> str:
    return "cividis" if _validate_plot_style(plot_style) == "color" else "Greys"


def _style_axes(ax, xlabel: str, ylabel: str, title: str, *, legend: bool = True, grid: bool = True, legend_ncol: int = 1):
    ax.set_xlabel(_formal_label(xlabel))
    ax.set_ylabel(_formal_label(ylabel))
    ax.set_title(title)
    if grid:
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.6)
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(ncol=max(1, int(legend_ncol)))

def _vector_heatmap(ax, data, *, x0, x1, y0, y1, cmap="cividis", vmin=None, vmax=None):
    data = np.asarray(data, dtype=float)
    ny, nx = data.shape

    x_edges = np.linspace(x0, x1, nx + 1)
    y_edges = np.linspace(y0, y1, ny + 1)

    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        data,
        shading="flat",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        rasterized=False,
    )
    return mesh

class Plotter:
    def __init__(self, market_prices, fundamental_prices, mm_ids,
                 inventory_history, cash_history, wealth_history,
                 times, pre_trade_lob_snapshots,
                 book_bid_depth, book_ask_depth,
                 lambda_bid_hist, lambda_ask_hist,
                 best_bid_series, best_ask_series,
                 if_ogata=False,
                 ogata_event_times=None,
                 ogata_event_prices=None,
                 ogata_event_size_bins=None,
                 mark_decision_time=False,
                 # continuous-time event logs
                 event_times=None,
                 event_market_prices=None,
                 event_fundamental_prices=None,
                 event_market_mids=None,
                 event_best_bids=None,
                 event_best_asks=None,
                 event_depth_bid=None,
                 event_depth_ask=None,
                 event_wealth=None,
                 regime_known=None,
                 regime_informed_ratio=None,
                 regime_volatility=None,
                 regime_sigma=None,
                 event_lambda_ask=None,
                 event_lambda_bid=None,
                 policy_by_agent=None,
                 export_dir=None,
                 export_format="pdf",
                 show_plots=True,
                 plot_style="grayscale",):

        _apply_academic_style()

        self.market_prices = np.asarray(market_prices, dtype=float)
        self.fundamental_prices = np.asarray(fundamental_prices, dtype=float)
        self.mm_ids = list(mm_ids)
        self.inventory_history = inventory_history
        self.cash_history = cash_history
        self.wealth_history = wealth_history

        # decision times (len T+1) and step indices 0..T
        self.times = np.asarray(times, dtype=float)
        self.t = np.arange(len(self.market_prices))

        self.pre_trade_lob_snapshots = pre_trade_lob_snapshots
        self.book_bid_depth = [np.asarray(x, dtype=float) for x in book_bid_depth]
        self.book_ask_depth = [np.asarray(x, dtype=float) for x in book_ask_depth]

        self.lambda_bid_hist = [np.asarray(x, dtype=float) for x in lambda_bid_hist]
        self.lambda_ask_hist = [np.asarray(x, dtype=float) for x in lambda_ask_hist]

        self.best_bid_series = np.asarray(best_bid_series, dtype=float)
        self.best_ask_series = np.asarray(best_ask_series, dtype=float)

        self.mark_decision_time = bool(mark_decision_time)

        self.export_dir = export_dir
        self.export_format = str(export_format).lower()
        if self.export_format not in {"pdf", "svg"}:
            raise ValueError("export_format must be 'pdf' or 'svg'.")
        self.show_plots = bool(show_plots)
        self.plot_style = _validate_plot_style(plot_style)

        configured_map = CONFIG.get("mm_types", {}) if isinstance(CONFIG, dict) else {}
        configured_map = configured_map if isinstance(configured_map, dict) else {}
        user_map = policy_by_agent if isinstance(policy_by_agent, dict) else {}
        self.policy_by_agent = {}
        for aid in self.mm_ids:
            if aid in user_map and user_map[aid] is not None:
                self.policy_by_agent[aid] = str(user_map[aid])
            elif aid in configured_map and configured_map[aid] is not None:
                self.policy_by_agent[aid] = str(configured_map[aid])
            else:
                self.policy_by_agent[aid] = "Unknown policy"
        self.policy_groups = self._resolve_policy_groups()

        self.regime_known = None if regime_known is None else np.asarray(regime_known, dtype=float)
        self.regime_informed_ratio = None if regime_informed_ratio is None else np.asarray(regime_informed_ratio, dtype=float)
        if regime_volatility is None and regime_sigma is not None:
            regime_volatility = regime_sigma
        self.regime_volatility = None if regime_volatility is None else np.asarray(regime_volatility, dtype=float)

        # ---- Ogata arrivals at best level (legacy markers) ----
        self.if_ogata = bool(if_ogata)
        if self.if_ogata and ogata_event_times is not None and ogata_event_prices is not None:
            self.ogata_event_times = np.asarray(ogata_event_times, dtype=float)
            self.ogata_event_prices = np.asarray(ogata_event_prices, dtype=float)
            if ogata_event_size_bins is not None:
                self.ogata_event_size_bins = np.asarray(ogata_event_size_bins, dtype=int)
            else:
                self.ogata_event_size_bins = None
        else:
            self.ogata_event_times = None
            self.ogata_event_prices = None
            self.ogata_event_size_bins = None
            self.if_ogata = False

        # ---- Continuous-time event logs (Ogata + decision events) ----
        if event_times is not None and event_market_prices is not None and event_fundamental_prices is not None:
            self.event_times = np.asarray(event_times, dtype=float)
            self.event_market_prices = np.asarray(event_market_prices, dtype=float)
            self.event_fundamental_prices = np.asarray(event_fundamental_prices, dtype=float)
            self.has_event_prices = True
        else:
            self.event_times = None
            self.event_market_prices = None
            self.event_fundamental_prices = None
            self.has_event_prices = False

        if event_market_mids is not None:
            self.event_market_mids = np.asarray(event_market_mids, dtype=float)
            self.has_event_mid = True
        else:
            self.event_market_mids = None
            self.has_event_mid = False

        if event_best_bids is not None and event_best_asks is not None:
            self.event_best_bids = np.asarray(event_best_bids, dtype=float)
            self.event_best_asks = np.asarray(event_best_asks, dtype=float)
            self.has_event_tob = True
        else:
            self.event_best_bids = None
            self.event_best_asks = None
            self.has_event_tob = False

        if event_depth_bid is not None and event_depth_ask is not None:
            self.event_depth_bid = [np.asarray(x, dtype=float) for x in event_depth_bid]
            self.event_depth_ask = [np.asarray(x, dtype=float) for x in event_depth_ask]
            self.has_event_depth = True
        else:
            self.event_depth_bid = None
            self.event_depth_ask = None
            self.has_event_depth = False

        if event_lambda_ask is not None and event_lambda_bid is not None and self.event_times is not None:
            self.event_LA = np.asarray(event_lambda_ask, dtype=float)
            self.event_LB = np.asarray(event_lambda_bid, dtype=float)

            if self.event_LA.ndim == 1:
                self.event_LA = self.event_LA.reshape(1, -1)
            if self.event_LB.ndim == 1:
                self.event_LB = self.event_LB.reshape(1, -1)

            if len(self.event_times) != self.event_LA.shape[0] or len(self.event_times) != self.event_LB.shape[0]:
                raise ValueError(
                    "event_times, event_lambda_ask, and event_lambda_bid must have the same length. "
                    f"Got len(event_times)={len(self.event_times)}, "
                    f"event_LA.shape[0]={self.event_LA.shape[0]}, event_LB.shape[0]={self.event_LB.shape[0]}."
                )

            self.has_event_lambda = True
        else:
            self.event_LA = None
            self.event_LB = None
            self.has_event_lambda = False

        if event_wealth is not None:
            self.event_wealth = {
                aid: np.asarray(event_wealth[aid], dtype=float)
                for aid in self.mm_ids
                if aid in event_wealth
            }
            if self.event_times is not None:
                L = len(self.event_times)
                for aid in self.mm_ids:
                    if aid in self.event_wealth and len(self.event_wealth[aid]) != L:
                        raise ValueError(
                            f"Event wealth series for {aid} has length "
                            f"{len(self.event_wealth[aid])}, expected {L}."
                        )
            self.has_event_wealth = True
        else:
            self.event_wealth = None
            self.has_event_wealth = False

        # ---------- Pre-trade best bid/ask + mid from snapshots ----------
        pre_best_bid_series = []
        pre_best_ask_series = []
        pre_mid_series = []

        for snap in pre_trade_lob_snapshots:
            bids = snap.get("bids", {}) or {}
            asks = snap.get("asks", {}) or {}
            mprice = snap.get("marketPrice", np.nan)

            if bids:
                bb = max(bids.keys())
            else:
                bb = mprice
            if asks:
                ba = min(asks.keys())
            else:
                ba = mprice

            pre_best_bid_series.append(bb)
            pre_best_ask_series.append(ba)

            mid = snap.get("marketMid", None)
            if mid is None:
                if bids and asks:
                    mid = 0.5 * (bb + ba)
                else:
                    mid = mprice
            pre_mid_series.append(mid)

        self.pre_best_bid_series = np.asarray(pre_best_bid_series, dtype=float)
        self.pre_best_ask_series = np.asarray(pre_best_ask_series, dtype=float)
        self.pre_mid_series = np.asarray(pre_mid_series, dtype=float)

        # Pre-trade x index (one per step from 1..T)
        self.x_pre = np.arange(1, len(self.market_prices))

        # Post-trade depth matrices at decision times
        self.depth_t = np.arange(len(self.book_bid_depth))
        if len(self.book_bid_depth) > 0:
            self.bid_mat = np.vstack(self.book_bid_depth)  # (T+1, L)
            self.ask_mat = np.vstack(self.book_ask_depth)  # (T+1, L)
        else:
            self.bid_mat = np.zeros((0, 0), dtype=float)
            self.ask_mat = np.zeros((0, 0), dtype=float)

        # Intensities at decision times
        if len(self.lambda_ask_hist) > 0:
            self.lam_t = np.arange(len(self.lambda_ask_hist))
            self.LA = np.vstack(self.lambda_ask_hist)  # (T+1, K)
            self.LB = np.vstack(self.lambda_bid_hist)  # (T+1, K)
        else:
            self.lam_t = np.zeros((0,), dtype=int)
            self.LA = np.zeros((0, 0), dtype=float)
            self.LB = np.zeros((0, 0), dtype=float)

    # =========================
    # Helpers
    # =========================
    def _has_ogata_data(self):
        return self.if_ogata and self.event_times is not None

    def _resolve_mode(self, mode: str, has_time: bool) -> str:
        """
        Decide whether to use 'steps' or 'time' representation.

        mode: 'steps', 'time' or 'auto'.
        has_time: True if a continuous-time representation is actually available.
        """
        if mode is None:
            mode = "auto"
        mode = str(mode).lower()

        if mode == "time":
            return "time" if has_time else "steps"
        if mode == "steps":
            return "steps"
        # auto
        return "time" if (has_time and self._has_ogata_data()) else "steps"

    def _mark_decision_times_on_axis(self):
        """
        Mark decision times on the current axis (only valid when x-axis is time).
        """
        if not self.mark_decision_time or self.times is None:
            return

        ax = plt.gca()
        ymin, ymax = ax.get_ylim()
        if not np.isfinite(ymin) or not np.isfinite(ymax):
            return
        y = ymin + 0.02 * (ymax - ymin)
        x = np.asarray(self.times, dtype=float)

        ax.scatter(
            x,
            np.full_like(x, y, dtype=float),
            s=8,
            c=_series_style("decision_times", self.plot_style)["color"],
            marker="o",
            zorder=3,
            label="_decision_times",
        )

    def _resolve_policy_groups(self):
        groups = {k: [] for k in POLICY_ORDER}
        for aid in self.mm_ids:
            pol = self.policy_by_agent.get(aid, "Unknown policy")
            if pol not in groups:
                groups[pol] = []
            groups[pol].append(aid)
        # preserve deterministic order with known policies first
        ordered = {}
        for pol in POLICY_ORDER:
            if pol in groups and groups[pol]:
                ordered[pol] = sorted(groups[pol])
        for pol in sorted(groups.keys()):
            if pol not in ordered and groups[pol]:
                ordered[pol] = sorted(groups[pol])
        return ordered

    def _policy_display_name(self, policy_id: str) -> str:
        return _formal_label(POLICY_LABELS.get(policy_id, policy_id))

    def _finalize_figure(self, fig, stem: str, *, tight_rect=None):
        if tight_rect is None:
            fig.tight_layout()
        else:
            fig.tight_layout(rect=tight_rect)

        out_path = _make_export_path(self.export_dir, stem, self.export_format)
        if out_path is not None:
            fig.savefig(
                out_path,
                format=self.export_format,
                bbox_inches="tight",
                pad_inches=0.02,
            )

        if self.show_plots:
            plt.show()
        else:
            plt.close(fig)

    def _plot_grouped_series(
        self,
        x,
        series_by_agent,
        *,
        xlabel: str,
        ylabel: str,
        title: str,
        mark_decision_times: bool = False,
        mode: str = "steps",
    ):
        fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)

        for policy_id, agent_ids in self.policy_groups.items():
            collected = []
            for idx, aid in enumerate(agent_ids):
                if aid not in series_by_agent:
                    continue
                y = np.asarray(series_by_agent[aid], dtype=float)
                if len(y) != len(x):
                    continue
                collected.append(y)
                ax.plot(
                    x,
                    y,
                    color=_policy_color(policy_id, idx + 1, self.plot_style),
                    linestyle=_policy_linestyle(policy_id, self.plot_style),
                    linewidth=0.8,
                    alpha=0.25,
                )

            if not collected:
                continue
            mean_series = np.mean(np.vstack(collected), axis=0)
            ax.plot(
                x,
                mean_series,
                color=_policy_color(policy_id, 0, self.plot_style),
                linestyle=_policy_linestyle(policy_id, self.plot_style),
                linewidth=2.0,
                label=self._policy_display_name(policy_id),
            )

        if mark_decision_times and mode == "time":
            self._mark_decision_times_on_axis()

        _style_axes(
            ax,
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
            legend=True,
            grid=True,
            legend_ncol=2,
        )
        fig.text(
            0.5,
            0.01,
            "Thick line = policy mean. Thin transparent lines = individual agent trajectories.",
            ha="center",
            va="bottom",
            fontsize=8,
        )
        stem = re.sub(r"[^a-zA-Z0-9]+", "_", title.strip().lower()).strip("_")
        self._finalize_figure(fig, stem, tight_rect=[0, 0.08, 1, 1])

    # =========================
    # Price-level plots
    # =========================
    def plot_fundamental_market_in_time(self, mode: str = "auto"):
        """
        Prices vs either agent step index ('steps') or continuous time ('time').

        mode:
            'steps' -> x = decision step index, y = step-level prices
            'time'  -> x = event_times,         y = event-level prices
            'auto'  -> 'time' if event logs are available, else 'steps'
        """
        has_time = self.has_event_prices
        m = self._resolve_mode(mode, has_time)

        if m == "time":
            x = self.event_times
            mp = self.event_market_prices
            fp = self.event_fundamental_prices
            xlabel = "time"
            title = "Market and fundamental prices over continuous time"
        else:
            x = self.t
            mp = self.market_prices
            fp = self.fundamental_prices
            xlabel = "step"
            title = "Market and fundamental prices by decision step"

        fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
        ax.plot(x, mp, label=_formal_label("market_price"), **_series_style("market_price", self.plot_style))
        ax.plot(x, fp, label=_formal_label("fundamental_price"), **_series_style("fundamental_price", self.plot_style))

        if m == "time" and self.ogata_event_times is not None and self.ogata_event_prices is not None:
            # optional overlay of raw Ogata arrivals
            ax.scatter(
                self.ogata_event_times,
                self.ogata_event_prices,
                marker="x",
                s=15,
                label="Ogata arrivals",
                color=_series_style("ogata_arrivals", self.plot_style)["color"],
            )
            self._mark_decision_times_on_axis()

        _style_axes(
            ax,
            xlabel=xlabel,
            ylabel="price",
            title=title,
            legend=True,
            grid=True,
            legend_ncol=1,
        )
        stem = "fundamental_market_time" if m == "time" else "fundamental_market_steps"
        self._finalize_figure(fig, stem)

    def plot_fundamental_market_in_steps(self, mode: str = "steps"):
        """
        Backwards-compatible wrapper. By default forces 'steps' view, but
        you can explicitly pass mode='time' if desired.
        """
        self.plot_fundamental_market_in_time(mode=mode)

    # =========================
    # Inventory / cash / wealth
    # =========================
    def plot_inventory_cash_wealth(self, mode: str = "auto"):
        """
        Inventory and cash are always shown per decision step.
        Wealth can be shown either per step or in continuous time
        (if event-level wealth was logged).
        """
        self._plot_grouped_series(
            self.t,
            self.inventory_history,
            xlabel="step",
            ylabel="inventory",
            title="Inventory trajectories by policy (decision steps)",
            mark_decision_times=False,
            mode="steps",
        )
        self._plot_grouped_series(
            self.t,
            self.cash_history,
            xlabel="step",
            ylabel="cash",
            title="Cash trajectories by policy (decision steps)",
            mark_decision_times=False,
            mode="steps",
        )

        # Wealth
        has_time = self.has_event_wealth and self.event_times is not None
        m = self._resolve_mode(mode, has_time)

        if m == "time" and has_time:
            x = self.event_times
            xlabel = "time"
            title = "Wealth trajectories by policy over continuous time"
            series_by_agent = {}
            for aid in self.mm_ids:
                w_ev = self.event_wealth.get(aid, None)
                if w_ev is not None:
                    series_by_agent[aid] = w_ev
            self._plot_grouped_series(
                x,
                series_by_agent,
                xlabel=xlabel,
                ylabel="wealth",
                title=title,
                mark_decision_times=self._has_ogata_data(),
                mode="time",
            )
        else:
            x = self.t
            xlabel = "step"
            title = "Wealth trajectories by policy (decision steps)"
            self._plot_grouped_series(
                x,
                self.wealth_history,
                xlabel=xlabel,
                ylabel="wealth",
                title=title,
                mark_decision_times=False,
                mode="steps",
            )

    # =========================
    # LOB heatmaps
    # =========================
    def plot_lob_post_trade(self, mode: str = "auto"):
        """
        Heatmaps of bid/ask depth AFTER trades.

        mode:
            'steps' -> decision-step snapshots (original behaviour)
            'time'  -> event-level snapshots if event_depth_* is available
        """
        has_time = self.has_event_depth and self.event_times is not None
        m = self._resolve_mode(mode, has_time)

        if m == "time" and has_time:
            depth_bid = np.vstack(self.event_depth_bid)  # (N_events, L)
            depth_ask = np.vstack(self.event_depth_ask)
            x_min, x_max = float(self.event_times[0]), float(self.event_times[-1])
            xlabel = "time"
        else:
            depth_bid = self.bid_mat  # (T+1, L)
            depth_ask = self.ask_mat
            x_min, x_max = 0, depth_bid.shape[0] - 1 if depth_bid.shape[0] > 0 else 0
            xlabel = "step"

        if depth_bid.size == 0 or depth_ask.size == 0:
            return

        _, L = depth_bid.shape

        fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
        n_x = depth_bid.shape[0]
        if xlabel == "step":
            x0, x1 = -0.5, n_x - 0.5
        else:
            x0, x1 = x_min, x_max

        mesh = _vector_heatmap(
            ax,
            depth_bid.T,
            x0=x0,
            x1=x1,
            y0=-0.5,
            y1=L - 0.5,
            cmap=_heatmap_cmap(self.plot_style),
        )
        cbar = fig.colorbar(mesh, ax=ax)
        cbar.set_label(_formal_label("qty"))
        _style_axes(
            ax,
            xlabel=xlabel,
            ylabel="Bid depth levels from mid",
            title="Bid-side depth after trades",
            legend=False,
            grid=False,
        )
        stem = "lob_post_trade_bid_time" if xlabel == "time" else "lob_post_trade_bid_steps"
        self._finalize_figure(fig, stem)

        fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
        n_x = depth_ask.shape[0]
        if xlabel == "step":
            x0, x1 = -0.5, n_x - 0.5
        else:
            x0, x1 = x_min, x_max

        mesh = _vector_heatmap(
            ax,
            depth_ask.T,
            x0=x0,
            x1=x1,
            y0=-0.5,
            y1=L - 0.5,
            cmap=_heatmap_cmap(self.plot_style),
        )
        cbar = fig.colorbar(mesh, ax=ax)
        cbar.set_label(_formal_label("qty"))
        _style_axes(
            ax,
            xlabel=xlabel,
            ylabel="Ask depth levels from mid",
            title="Ask-side depth after trades",
            legend=False,
            grid=False,
        )
        stem = "lob_post_trade_ask_time" if xlabel == "time" else "lob_post_trade_ask_steps"
        self._finalize_figure(fig, stem)

    def plot_lob_pre_trade(self, mode: str = "auto"):
        """
        Heatmaps of bid/ask depth BEFORE trades, built from pre_trade_lob_snapshots.

        For now, 'mode' only affects the x-axis label (step vs time), as
        we only have one snapshot per decision interval.
        """
        T_pre = len(self.pre_trade_lob_snapshots)

        if self.book_bid_depth and len(self.book_bid_depth) > 0:
            L = len(self.book_bid_depth[0])
        else:
            L = 0
            for snap in self.pre_trade_lob_snapshots:
                bids = snap.get("bids", {}) or {}
                asks = snap.get("asks", {}) or {}
                L = max(L, len(bids), len(asks))

        if L == 0 or T_pre == 0:
            return

        pre_bid_mat = np.zeros((T_pre, L), dtype=float)
        pre_ask_mat = np.zeros((T_pre, L), dtype=float)

        for t_idx, snap in enumerate(self.pre_trade_lob_snapshots):
            bids = snap.get("bids", {}) or {}
            asks = snap.get("asks", {}) or {}
            tick = snap.get("tick_size", None)

            def summer(order_list):
                return sum(q for _, q in order_list)

            if bids:
                if tick is not None:
                    best_bid_price = max(bids.keys())
                    for lvl in range(L):
                        price = best_bid_price - lvl * tick
                        if price in bids:
                            pre_bid_mat[t_idx, lvl] = summer(bids[price])
                else:
                    bid_prices = sorted(bids.keys(), reverse=True)
                    for lvl, price in enumerate(bid_prices[:L]):
                        pre_bid_mat[t_idx, lvl] = summer(bids[price])

            if asks:
                if tick is not None:
                    best_ask_price = min(asks.keys())
                    for lvl in range(L):
                        price = best_ask_price + lvl * tick
                        if price in asks:
                            pre_ask_mat[t_idx, lvl] = summer(asks[price])
                else:
                    ask_prices = sorted(asks.keys())
                    for lvl, price in enumerate(ask_prices[:L]):
                        pre_ask_mat[t_idx, lvl] = summer(asks[price])

        has_time = self._has_ogata_data()
        m = self._resolve_mode(mode, has_time)
        if m == "time" and has_time and len(self.times) > 1:
            x_min, x_max = float(self.times[1]), float(self.times[-1])
            xlabel = "time"
        else:
            x_min, x_max = 0, T_pre - 1
            xlabel = "step"

        fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
        n_x = pre_bid_mat.shape[0]
        if xlabel == "step":
            x0, x1 = -0.5, n_x - 0.5
        else:
            x0, x1 = x_min, x_max

        mesh = _vector_heatmap(
            ax,
            pre_bid_mat.T,
            x0=x0,
            x1=x1,
            y0=-0.5,
            y1=L - 0.5,
            cmap=_heatmap_cmap(self.plot_style),
        )
        cbar = fig.colorbar(mesh, ax=ax)
        cbar.set_label(_formal_label("qty"))
        _style_axes(
            ax,
            xlabel=xlabel,
            ylabel="Bid depth levels from best bid",
            title="Bid-side depth before trades (top levels)",
            legend=False,
            grid=False,
        )
        stem = "lob_pre_trade_bid_time" if xlabel == "time" else "lob_pre_trade_bid_steps"
        self._finalize_figure(fig, stem)

        fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
        n_x = pre_ask_mat.shape[0]
        if xlabel == "step":
            x0, x1 = -0.5, n_x - 0.5
        else:
            x0, x1 = x_min, x_max

        mesh = _vector_heatmap(
            ax,
            pre_ask_mat.T,
            x0=x0,
            x1=x1,
            y0=-0.5,
            y1=L - 0.5,
            cmap=_heatmap_cmap(self.plot_style),
        )
        cbar = fig.colorbar(mesh, ax=ax)
        cbar.set_label(_formal_label("qty"))
        _style_axes(
            ax,
            xlabel=xlabel,
            ylabel="Ask depth levels from best ask",
            title="Ask-side depth before trades (top levels)",
            legend=False,
            grid=False,
        )
        stem = "lob_pre_trade_ask_time" if xlabel == "time" else "lob_pre_trade_ask_steps"
        self._finalize_figure(fig, stem)

    # =========================
    # Mid / top-of-book plots
    # =========================
    def plot_market_mid_pre_trades(self, mode: str = "auto"):
        """
        Mid just before taker trades in each interval.

        mode:
            'steps' -> x = step index (1..T)
            'time'  -> x = decision times[1:] (end of interval)
        """
        has_time = self._has_ogata_data() and len(self.times) > 1
        m = self._resolve_mode(mode, has_time)

        if m == "time" and has_time:
            x = self.times[1:]
            xlabel = "time"
        else:
            x = self.x_pre
            xlabel = "step"

        fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
        ax.plot(x, self.pre_mid_series, label=_formal_label("market_mid_before_trades"), **_series_style("market_mid_before_trades", self.plot_style))
        ax.plot(x, self.fundamental_prices[1:], label=_formal_label("fundamental_price"), **_series_style("fundamental_price", self.plot_style))

        if m == "time" and self._has_ogata_data():
            self._mark_decision_times_on_axis()

        _style_axes(
            ax,
            xlabel=xlabel,
            ylabel="price",
            title="Market mid and fundamental price before trades",
            legend=True,
            grid=True,
        )
        stem = "market_mid_pre_trades_time" if m == "time" else "market_mid_pre_trades_steps"
        self._finalize_figure(fig, stem)

    def plot_market_mid_post_trades(self, mode: str = "auto"):
        """
        Mid after trades at each decision time (steps) or at every event
        (continuous time), depending on mode and available data.
        """
        mid_post_steps = 0.5 * (self.best_bid_series + self.best_ask_series)

        has_time = self.has_event_mid and self.has_event_prices
        m = self._resolve_mode(mode, has_time)

        if m == "time" and has_time:
            x = self.event_times
            mid_post = self.event_market_mids
            mp = self.event_market_prices
            fp = self.event_fundamental_prices
            xlabel = "time"
            title = "Mid, market and fundamental (continuous time)"
        else:
            x = self.t
            mid_post = mid_post_steps
            mp = self.market_prices
            fp = self.fundamental_prices
            xlabel = "step"
            title = "Mid, market and fundamental (decision steps)"

        fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
        ax.plot(x, mid_post, label=_formal_label("market_mid"), **_series_style("market_mid", self.plot_style))
        ax.plot(x, mp, label=_formal_label("market_price"), **_series_style("market_price", self.plot_style))
        ax.plot(x, fp, label=_formal_label("fundamental_price"), **_series_style("fundamental_price", self.plot_style))

        if m == "time" and self._has_ogata_data():
            self._mark_decision_times_on_axis()

        _style_axes(
            ax,
            xlabel=xlabel,
            ylabel="price",
            title="Market mid, market price and fundamental price",
            legend=True,
            grid=True,
        )
        stem = "market_mid_post_trades_time" if m == "time" else "market_mid_post_trades_steps"
        self._finalize_figure(fig, stem)

    def plot_market_fundamental_post_trades(self, mode: str = "auto"):
        """
        Prices after trades as a function of either step or continuous time.
        """
        has_time = self.has_event_prices
        m = self._resolve_mode(mode, has_time)

        if m == "time" and has_time:
            x = self.event_times
            mp = self.event_market_prices
            fp = self.event_fundamental_prices
            xlabel = "time"
            title = "Prices vs time (events)"
        else:
            x = self.t
            mp = self.market_prices
            fp = self.fundamental_prices
            xlabel = "step"
            title = "Prices vs time steps (after trades)"

        fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
        ax.plot(x, mp, label=_formal_label("market_price"), **_series_style("market_price", self.plot_style))
        ax.plot(x, fp, label=_formal_label("fundamental_price"), **_series_style("fundamental_price", self.plot_style))

        if m == "time" and self._has_ogata_data():
            self._mark_decision_times_on_axis()

        _style_axes(
            ax,
            xlabel=xlabel,
            ylabel="price",
            title="Market and fundamental prices after trades",
            legend=True,
            grid=True,
        )
        stem = "market_fundamental_post_trades_time" if m == "time" else "market_fundamental_post_trades_steps"
        self._finalize_figure(fig, stem)

    def plot_market_top_of_book_post_trades(self, mode: str = "auto"):
        """
        Top-of-book AFTER trades: best bid/ask and market price.

        mode:
            'steps' -> decision-step snapshots
            'time'  -> event-level snapshots, if logged
        """
        has_time = self.has_event_tob and self.has_event_prices
        m = self._resolve_mode(mode, has_time)

        if m == "time" and has_time:
            x = self.event_times
            bb = self.event_best_bids
            ba = self.event_best_asks
            mp = self.event_market_prices
            xlabel = "time"
            title = "Top-of-book (continuous time)"
        else:
            x = self.t
            bb = self.best_bid_series
            ba = self.best_ask_series
            mp = self.market_prices
            xlabel = "step"
            title = "Top-of-book (decision steps)"

        fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
        ax.plot(x, mp, label=_formal_label("market_price"), **_series_style("market_price", self.plot_style))
        ax.plot(x, bb, label=_formal_label("best_bid"), **_series_style("best_bid", self.plot_style))
        ax.plot(x, ba, label=_formal_label("best_ask"), **_series_style("best_ask", self.plot_style))

        if m == "time" and self._has_ogata_data():
            self._mark_decision_times_on_axis()

        _style_axes(
            ax,
            xlabel=xlabel,
            ylabel="price",
            title="Top-of-book dynamics after trades",
            legend=True,
            grid=True,
        )
        stem = "top_of_book_post_trades_time" if m == "time" else "top_of_book_post_trades_steps"
        self._finalize_figure(fig, stem)

    def plot_market_top_of_book_pre_trades(self, mode: str = "auto"):
        """
        Top-of-book just before taker trades in (t_start, t_end] at each decision.

        For now, 'time' mode only changes the x-axis to decision times[1:].
        """
        has_time = self._has_ogata_data() and len(self.times) > 1
        m = self._resolve_mode(mode, has_time)

        if m == "time" and has_time:
            x = self.times[1:]
            xlabel = "time"
        else:
            x = self.x_pre
            xlabel = "step"

        fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
        ax.plot(x, self.market_prices[1:], label=_formal_label("market_price"), **_series_style("market_price", self.plot_style))
        ax.plot(x, self.pre_best_bid_series, label=_formal_label("best_bid_before_trades"), **_series_style("best_bid_before_trades", self.plot_style))
        ax.plot(x, self.pre_best_ask_series, label=_formal_label("best_ask_before_trades"), **_series_style("best_ask_before_trades", self.plot_style))

        if m == "time" and self._has_ogata_data():
            self._mark_decision_times_on_axis()

        _style_axes(
            ax,
            xlabel=xlabel,
            ylabel="price",
            title="Top-of-book dynamics before trades",
            legend=True,
            grid=True,
        )
        stem = "top_of_book_pre_trades_time" if m == "time" else "top_of_book_pre_trades_steps"
        self._finalize_figure(fig, stem)

    # =========================
    # Intensities
    # =========================

    def plot_event_intensities(
        self,
        side: str = "both",
        bins=None,
        plot_delta: bool = False,
        use_step: bool = True,
        mark_decision_times: bool = True,
    ):
        """
        Plot intensities in continuous time using event_times (Ogata events + decision snapshots + regime events).

        side: "ask", "bid", or "both"
        bins: None (all), int (single bin), or list/tuple of bin indices
        plot_delta: if True, plot changes between consecutive event timestamps
        use_step: if True, use step plot (piecewise-constant look)
        mark_decision_times: overlays decision times when available
        """
        if not getattr(self, "has_event_lambda", False) or self.event_times is None:
            raise RuntimeError("No event-time lambdas available. Initialize Plotter with event_lambda_ask and event_lambda_bid.")

        x = np.asarray(self.event_times, dtype=float)
        side = str(side).lower()

        # Resolve bins
        K = self.event_LA.shape[1]
        if bins is None:
            idx = list(range(K))
        elif isinstance(bins, int):
            idx = [bins]
        else:
            idx = list(bins)

        for k in idx:
            if k < 0 or k >= K:
                raise ValueError(f"Bin index {k} out of range [0, {K-1}].")

        def _plot_one(L, title_prefix: str):
            if plot_delta:
                y = np.diff(L[:, idx], axis=0)
                xx = x[1:]
                ylabel = "Intensity change"
                title = f"{title_prefix}-side intensity changes by size bin (event time)"
            else:
                y = L[:, idx]
                xx = x
                ylabel = "intensity"
                title = f"{title_prefix}-side intensities by size bin (event time)"

            fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
            line_styles = _line_cycle(len(idx), self.plot_style)
            display_names = _bin_display_names(K)
            for j, k in enumerate(idx):
                if use_step and not plot_delta:
                    ax.step(xx, y[:, j], where="post", label=display_names[k], **line_styles[j])
                else:
                    ax.plot(xx, y[:, j], label=display_names[k], **line_styles[j])

            if mark_decision_times and self._has_ogata_data():
                self._mark_decision_times_on_axis()

            _style_axes(
                ax,
                xlabel="time",
                ylabel=ylabel,
                title=title,
                legend=True,
                grid=True,
                legend_ncol=min(3, len(idx)),
            )
            side_name = title_prefix.lower()
            suffix = "delta" if plot_delta else "level"
            self._finalize_figure(fig, f"event_intensities_{side_name}_{suffix}")

        if side in ("ask", "both"):
            _plot_one(self.event_LA, "Ask")
        if side in ("bid", "both"):
            _plot_one(self.event_LB, "Bid")

    def plot_intensities(self, mode: str = "auto"):
        """
        Intensities per size bin at decision times.

        mode:
            'steps' -> x = step index
            'time'  -> x = decision times
        """
        has_time = self._has_ogata_data()
        m = self._resolve_mode(mode, has_time)

        if m == "time" and has_time and len(self.times) == len(self.LA):
            x = self.times
            xlabel = "time"
        else:
            x = self.lam_t
            xlabel = "step"

        K = self.LA.shape[1] if self.LA.size > 0 else (self.LB.shape[1] if self.LB.size > 0 else 0)
        bin_names = _bin_display_names(K)

        if self.LA.size > 0:
            fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
            line_styles = _line_cycle(self.LA.shape[1], self.plot_style)
            for k in range(self.LA.shape[1]):
                ax.plot(x[1:], self.LA[1:, k], label=bin_names[k], **line_styles[k])
            if m == "time" and has_time:
                self._mark_decision_times_on_axis()
            _style_axes(
                ax,
                xlabel=xlabel,
                ylabel="intensity",
                title="Ask-side intensities by size bin",
                legend=True,
                grid=True,
                legend_ncol=min(3, self.LA.shape[1]),
            )
            stem = "decision_intensities_ask_time" if m == "time" else "decision_intensities_ask_steps"
            self._finalize_figure(fig, stem)

        if self.LB.size > 0:
            fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
            line_styles = _line_cycle(self.LB.shape[1], self.plot_style)
            for k in range(self.LB.shape[1]):
                ax.plot(x[1:], self.LB[1:, k], label=bin_names[k], **line_styles[k])
            if m == "time" and has_time:
                self._mark_decision_times_on_axis()
            _style_axes(
                ax,
                xlabel=xlabel,
                ylabel="intensity",
                title="Bid-side intensities by size bin",
                legend=True,
                grid=True,
                legend_ncol=min(3, self.LB.shape[1]),
            )
            stem = "decision_intensities_bid_time" if m == "time" else "decision_intensities_bid_steps"
            self._finalize_figure(fig, stem)

    # =========================
    # Cancel masks (always per step)
    # =========================
    def plot_cancel_masks(self, action_hist):
        for aid in self.mm_ids:
            ah = action_hist[aid]
            if not ah["cancel_ask_mask_seq"]:
                continue
            M = len(ah["cancel_ask_mask_seq"][0])

            def stack_masks(seq):
                return np.vstack([np.asarray(m, dtype=np.int8) for m in seq])

            ask_mask_mat = stack_masks(ah["cancel_ask_mask_seq"]).T
            bid_mask_mat = stack_masks(ah["cancel_bid_mask_seq"]).T

            fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
            mesh = _vector_heatmap(
                ax,
                ask_mask_mat,
                x0=-0.5,
                x1=ask_mask_mat.shape[1] - 0.5,
                y0=-0.5,
                y1=M - 0.5,
                cmap=_heatmap_cmap(self.plot_style),
                vmin=0,
                vmax=1,
            )
            cbar = fig.colorbar(mesh, ax=ax)
            cbar.set_label("Cancel indicator (1 = yes)")
            ax.set_yticks(range(M))
            _style_axes(
                ax,
                xlabel="step",
                ylabel="Ask levels from best quote (0 = best)",
                title=f"Ask-side cancellation mask over time ({aid})",
                legend=False,
                grid=False,
            )
            fig.tight_layout()
            plt.show()

            fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
            mesh = _vector_heatmap(
                ax,
                bid_mask_mat,
                x0=-0.5,
                x1=bid_mask_mat.shape[1] - 0.5,
                y0=-0.5,
                y1=M - 0.5,
                cmap=_heatmap_cmap(self.plot_style),
                vmin=0,
                vmax=1,
            )
            cbar = fig.colorbar(mesh, ax=ax)
            cbar.set_label("Cancel indicator (1 = yes)")
            ax.set_yticks(range(M))
            _style_axes(
                ax,
                xlabel="step",
                ylabel="Bid levels from best quote (0 = best)",
                title=f"Bid-side cancellation mask over time ({aid})",
                legend=False,
                grid=False,
            )
            fig.tight_layout()
            plt.show()

    # =========================
    # Weighted mid
    # =========================
    def plot_weighted_mid_post_trades(self, mode: str = "auto"):
        """
        Volume-weighted mid after trades.

        In 'steps' mode uses decision-step snapshots.
        In 'time' mode keeps the same values but places them on decision-time axis.
        """
        best_bid_vol = np.asarray(
            [levels[0] if len(levels) > 0 else 0.0 for levels in self.book_bid_depth],
            dtype=float,
        )
        best_ask_vol = np.asarray(
            [levels[0] if len(levels) > 0 else 0.0 for levels in self.book_ask_depth],
            dtype=float,
        )
        denom = best_bid_vol + best_ask_vol
        with np.errstate(divide="ignore", invalid="ignore"):
            weighted_mid = np.where(
                denom > 0.0,
                (self.best_bid_series * best_ask_vol +
                 self.best_ask_series * best_bid_vol) / denom,
                0.5 * (self.best_bid_series + self.best_ask_series),
            )

        has_time = self._has_ogata_data()
        m = self._resolve_mode(mode, has_time)

        if m == "time" and has_time and len(self.times) == len(weighted_mid):
            x = self.times
            xlabel = "time"
        else:
            x = self.t
            xlabel = "step"

        fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
        ax.plot(x, weighted_mid, label=_formal_label("weighted_mid_after_trades"), **_series_style("weighted_mid_after_trades", self.plot_style))
        ax.plot(x, self.fundamental_prices, label=_formal_label("fundamental_price"), **_series_style("fundamental_price", self.plot_style))

        if m == "time" and has_time:
            self._mark_decision_times_on_axis()

        _style_axes(
            ax,
            xlabel=xlabel,
            ylabel="price",
            title="Weighted mid and fundamental price after trades",
            legend=True,
            grid=True,
        )
        stem = "weighted_mid_post_trades_time" if m == "time" else "weighted_mid_post_trades_steps"
        self._finalize_figure(fig, stem)

    def plot_weighted_mid_pre_trades(self, mode: str = "auto"):
        """
        Volume-weighted mid before trades.

        'time' mode only affects x-axis (decision times[1:]).
        """
        best_bid_vol = []
        best_ask_vol = []

        for snap in self.pre_trade_lob_snapshots:
            bids = snap.get("bids", {}) or {}
            asks = snap.get("asks", {}) or {}

            def summer(order_list):
                return sum(q for _, q in order_list)

            if bids:
                bb = max(bids.keys())
                vb = summer(bids[bb])
            else:
                vb = 0.0

            if asks:
                ba = min(asks.keys())
                va = summer(asks[ba])
            else:
                va = 0.0

            best_bid_vol.append(vb)
            best_ask_vol.append(va)

        best_bid_vol = np.asarray(best_bid_vol, dtype=float)
        best_ask_vol = np.asarray(best_ask_vol, dtype=float)
        denom = best_bid_vol + best_ask_vol
        with np.errstate(divide="ignore", invalid="ignore"):
            weighted_mid_pre = np.where(
                denom > 0.0,
                (self.pre_best_bid_series * best_ask_vol +
                 self.pre_best_ask_series * best_bid_vol) / denom,
                0.5 * (self.pre_best_bid_series + self.pre_best_ask_series),
            )

        has_time = self._has_ogata_data() and len(self.times) > 1
        m = self._resolve_mode(mode, has_time)

        if m == "time" and has_time and len(self.times) - 1 == len(weighted_mid_pre):
            x = self.times[1:]
            xlabel = "time"
        else:
            x = self.x_pre
            xlabel = "step"

        fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
        ax.plot(x, weighted_mid_pre, label=_formal_label("weighted_mid_before_trades"), **_series_style("weighted_mid_before_trades", self.plot_style))
        ax.plot(x, self.fundamental_prices[1:], label=_formal_label("fundamental_price"), **_series_style("fundamental_price", self.plot_style))

        if m == "time" and has_time:
            self._mark_decision_times_on_axis()

        _style_axes(
            ax,
            xlabel=xlabel,
            ylabel="price",
            title="Weighted mid and fundamental price before trades",
            legend=True,
            grid=True,
        )
        stem = "weighted_mid_pre_trades_time" if m == "time" else "weighted_mid_pre_trades_steps"
        self._finalize_figure(fig, stem)

    # =========================
    # Ogata arrivals timeline
    # =========================
    def plot_ogata_arrivals_timeline(self):
        """
        Timeline of Ogata (taker) trade arrivals, always in continuous time.
        """
        if self.ogata_event_times is None or self.ogata_event_prices is None:
            raise RuntimeError("No Ogata trades recorded.")

        times = np.asarray(self.ogata_event_times, dtype=float)

        if self.ogata_event_size_bins is not None:
            bins = np.asarray(self.ogata_event_size_bins, dtype=int)
            if bins.shape != times.shape:
                raise ValueError("ogata_event_times and ogata_event_size_bins must have the same shape.")
            y = bins
            use_bins = True
        else:
            y = np.zeros_like(times)
            use_bins = False

        fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)

        if use_bins:
            sc = ax.scatter(times, y, c=y, s=35, marker="o", cmap=_heatmap_cmap(self.plot_style), edgecolors="none")
            ax.set_yticks(sorted(np.unique(y)))
            cbar = fig.colorbar(sc, ax=ax)
            cbar.set_label("Size-bin index")
            ylabel = "Size-bin index"
        else:
            ax.scatter(times, y, marker="|", s=50, label="Ogata trades", color=_series_style("ogata_arrivals", self.plot_style)["color"])
            ax.set_yticks([])
            ylabel = "Event"

        self._mark_decision_times_on_axis()
        _style_axes(
            ax,
            xlabel="time",
            ylabel=ylabel,
            title="Ogata taker arrivals by size bin",
            legend=not use_bins,
            grid=True,
        )
        ax.grid(True, axis="x", alpha=0.3, linestyle="--", linewidth=0.6)
        self._finalize_figure(fig, "ogata_arrivals_timeline")

    def plot_regime_series(self, mode: str = "auto"):
        """Plot regime observables at decision times.

        Expects (optionally) the series:
          - regime_known            in [0,1]
          - regime_informed_ratio   in [0,1]
          - regime_volatility       >= 0

        mode:
            'steps' -> x = step index
            'time'  -> x = decision times
            'auto'  -> time if Ogata time axis available, else steps
        """
        if self.regime_known is None and self.regime_informed_ratio is None and self.regime_volatility is None:
            raise ValueError("Plotter was not initialized with regime series.")

        has_time = self._has_ogata_data()
        m = self._resolve_mode(mode, has_time)

        def _x_and_y(series):
            if series is None:
                return None, None
            y = np.asarray(series, dtype=float)
            if m == "time" and self.times is not None and len(self.times) == len(y):
                return self.times, y
            return np.arange(len(y)), y

        def _mark_changes(ax, x, y):
            if x is None or y is None or len(y) < 2:
                return
            jumps = np.where(np.abs(np.diff(y)) > 0)[0] + 1
            for j in jumps:
                line_kwargs = {"linestyle": "--", "alpha": 0.25}
                if self.plot_style != "color":
                    line_kwargs["color"] = "#777777"
                ax.axvline(x[j], **line_kwargs)

        # --- informed ratio (psi) ---
        x, y = _x_and_y(self.regime_informed_ratio)
        if y is not None:
            fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
            ax.step(x, y, where="post", **_series_style("regime_informed_ratio", self.plot_style))
            _mark_changes(ax, x, y)
            if m == "time" and has_time:
                self._mark_decision_times_on_axis()
            _style_axes(
                ax,
                xlabel=("time" if (m == "time" and x is self.times) else "step"),
                ylabel="regime_informed_ratio",
                title="Regime path: informed ratio",
                legend=False,
                grid=True,
            )
            stem = "regime_informed_ratio_time" if (m == "time" and x is self.times) else "regime_informed_ratio_steps"
            self._finalize_figure(fig, stem)

        # --- volatility (sigma) ---
        x, y = _x_and_y(self.regime_volatility)
        if y is not None:
            fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
            ax.step(x, y, where="post", **_series_style("regime_volatility", self.plot_style))
            _mark_changes(ax, x, y)
            if m == "time" and has_time:
                self._mark_decision_times_on_axis()
            _style_axes(
                ax,
                xlabel=("time" if (m == "time" and x is self.times) else "step"),
                ylabel="regime_volatility",
                title="Regime path: fundamental volatility",
                legend=False,
                grid=True,
            )
            stem = "regime_volatility_time" if (m == "time" and x is self.times) else "regime_volatility_steps"
            self._finalize_figure(fig, stem)

        # --- known flag (optional) ---
        x, y = _x_and_y(self.regime_known)
        if y is not None:
            fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
            ax.step(x, y, where="post", **_series_style("regime_known", self.plot_style))
            _mark_changes(ax, x, y)
            if m == "time" and has_time:
                self._mark_decision_times_on_axis()
            _style_axes(
                ax,
                xlabel=("time" if (m == "time" and x is self.times) else "step"),
                ylabel="regime_known",
                title="Regime path: known indicator",
                legend=False,
                grid=True,
            )
            stem = "regime_known_time" if (m == "time" and x is self.times) else "regime_known_steps"
            self._finalize_figure(fig, stem)

        
def plot_training_results(rewards, entropy, vf_losses, policy_losses, training_vf_exaplained_vars, 
                          training_total_losses, training_dw_sums, training_run_pen_sums, training_term_pen_sums,
                          training_adv_mean = None, training_adv_std = None, training_adv_abs_means=None,
                          training_kl = None, global_rewards=None,
                          save_dir=None, export_format="svg", show_plots=True):
    """
    Plots training metrics over iterations.

    Parameters
    ----------
    rewards:
        Usually per-policy reward means from training_history.json. In older runs these may
        all be identical because the global episode reward was logged under every policy key.
    global_rewards:
        Optional true global episode reward series. If provided, it is plotted in black on the
        reward panel alongside any per-policy reward curves.
    """
    def _clean_series_dict(d):
        return {
            pid: list(vals)
            for pid, vals in (d or {}).items()
            if vals is not None and len(vals) > 0
        }

    def _all_series_equal(d):
        series = list(d.values())
        if len(series) <= 1:
            return True
        first = series[0]
        return all(s == first for s in series[1:])

    def _sum_series_dict(d):
        arrs = [np.asarray(v, dtype=float) for v in d.values() if v is not None and len(v) > 0]
        if not arrs:
            return None
        min_len = min(len(a) for a in arrs)
        if min_len <= 0:
            return None
        return np.sum(np.vstack([a[:min_len] for a in arrs]), axis=0)

    rewards = _clean_series_dict(rewards)
    entropy = _clean_series_dict(entropy)
    vf_losses = _clean_series_dict(vf_losses)
    policy_losses = _clean_series_dict(policy_losses)
    training_vf_exaplained_vars = _clean_series_dict(training_vf_exaplained_vars)
    training_total_losses = _clean_series_dict(training_total_losses)
    training_dw_sums = _clean_series_dict(training_dw_sums)
    training_run_pen_sums = _clean_series_dict(training_run_pen_sums)
    training_term_pen_sums = _clean_series_dict(training_term_pen_sums)
    training_adv_mean = _clean_series_dict(training_adv_mean)
    training_adv_std = _clean_series_dict(training_adv_std)
    training_adv_abs_means = _clean_series_dict(training_adv_abs_means)
    training_kl = _clean_series_dict(training_kl)
    global_rewards = list(global_rewards) if global_rewards is not None and len(global_rewards) > 0 else None

    _apply_academic_style()
    export_format = str(export_format).lower()
    if export_format not in {"pdf", "svg"}:
        raise ValueError("export_format must be 'pdf' or 'svg'.")

    def _finalize_training_figure(fig, stem, *, tight_rect=None):
        if tight_rect is None:
            fig.tight_layout()
        else:
            fig.tight_layout(rect=tight_rect)

        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            fig.savefig(
                os.path.join(save_dir, f"{stem}.{export_format}"),
                format=export_format,
                bbox_inches="tight",
                pad_inches=0.02,
            )

        if show_plots:
            plt.show()
        else:
            plt.close(fig)
    fig, axes = plt.subplots(4, 3, figsize=(16, 18))
    fig.suptitle("Training metrics by policy", fontsize=15, fontweight="semibold")

    def _pretty_pid(pid):
        return _formal_label(POLICY_LABELS.get(str(pid), str(pid)))

    def _series_color(pid, idx):
        pid_s = str(pid)
        if pid_s in POLICY_SHADE_PALETTE:
            return _policy_color(pid_s, 0)
        return plt.cm.tab10(idx % 10)

    def _plot_dict(ax, data, title, ylabel):
        items = sorted(data.items(), key=lambda kv: str(kv[0]))
        for idx, (pid, vals) in enumerate(items):
            if vals:
                ax.plot(vals, label=_pretty_pid(pid), color=_series_color(pid, idx))
        _style_axes(
            ax,
            xlabel="Iteration",
            ylabel=ylabel,
            title=title,
            legend=bool(items),
            grid=True,
            legend_ncol=1,
        )

    # 1. Reward panel: supports both old global-only histories and new per-policy rewards.
    rewards_are_global = rewards and _all_series_equal(rewards)
    if global_rewards is not None:
        axes[0, 0].plot(global_rewards, label="Global reward", color="#212121", linewidth=2.2)
    if rewards:
        if rewards_are_global:
            first_pid = next(iter(rewards))
            label = "Stored reward history"
            color = "#1F4E79" if global_rewards is not None else "#212121"
            axes[0, 0].plot(rewards[first_pid], label=label, color=color, linewidth=2.0)
        else:
            for idx, (pid, vals) in enumerate(sorted(rewards.items(), key=lambda kv: str(kv[0]))):
                axes[0, 0].plot(vals, label=_pretty_pid(pid), color=_series_color(pid, idx))
    if rewards_are_global and len(rewards) > 1:
        axes[0, 0].text(
            0.02,
            0.98,
            "Stored reward series are identical across policies.",
            transform=axes[0, 0].transAxes,
            ha="left",
            va="top",
            fontsize=8,
        )
    _style_axes(
        axes[0, 0],
        xlabel="Iteration",
        ylabel="Reward",
        title="Reward mean",
        legend=(bool(rewards) or global_rewards is not None),
        grid=True,
        legend_ncol=1,
    )

    _plot_dict(axes[0, 2], vf_losses, "Value function loss (critic)", "Loss")
    _plot_dict(axes[1, 0], policy_losses, "Policy loss (actor)", "Loss")
    _plot_dict(axes[1, 1], entropy, "Policy entropy", "Entropy")
    _plot_dict(axes[1, 2], training_vf_exaplained_vars, "Value function explained variance", "Explained variance")
    _plot_dict(axes[0, 1], training_total_losses, "Total loss", "Loss")

    # 7. Training DW Sum
    for idx, (pid, dw_sums) in enumerate(sorted(training_dw_sums.items(), key=lambda kv: str(kv[0]))):
        if dw_sums:
            axes[2, 1].plot(dw_sums, label=_pretty_pid(pid), color=_series_color(pid, idx))
    total_dw = _sum_series_dict(training_dw_sums)
    if total_dw is not None:
        axes[2, 1].plot(total_dw, label="Total", color="#212121", linewidth=2.1)
    _style_axes(
        axes[2, 1],
        xlabel="Iteration",
        ylabel="DW sum",
        title="Training DW sum",
        legend=(bool(training_dw_sums) or total_dw is not None),
        grid=True,
        legend_ncol=1,
    )

    _plot_dict(axes[2, 2], training_run_pen_sums, "Run penalty sum", "Run penalty sum")
    _plot_dict(axes[2, 0], training_term_pen_sums, "Termination penalty sum", "Termination penalty sum")
    _plot_dict(axes[3, 0], training_adv_mean, "Advantage mean", "Advantage mean")
    _plot_dict(axes[3, 1], training_adv_std, "Advantage standard deviation", "Advantage standard deviation")
    _plot_dict(axes[3, 2], training_adv_abs_means, "Advantage absolute mean", "Advantage absolute mean")

    _finalize_training_figure(fig, "training_metrics_grid", tight_rect=[0, 0.03, 1, 0.96])

    # =========================
    # KL Divergence Plot
    if training_kl:
        fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
        for idx, (pid, kl_values) in enumerate(sorted(training_kl.items(), key=lambda kv: str(kv[0]))):
            if kl_values:
                ax.plot(kl_values, label=_pretty_pid(pid), color=_series_color(pid, idx))
        _style_axes(
            ax,
            xlabel="Iteration",
            ylabel="KL divergence",
            title="Training KL divergence",
            legend=True,
            grid=True,
            legend_ncol=1,
        )
        _finalize_training_figure(fig, "training_kl")




# =========================
# Batch evaluation utilities
# =========================


def _parse_informed_ratio_from_name(folder_name: str):
    """
    Accepts names like: inf0.1, inf0.10, inf_0.25, inf=0.3
    Returns float or None.
    """
    m = re.search(r"inf[^0-9]*([0-9]*\.?[0-9]+)", folder_name)
    if not m:
        return None
    try:
        return float(m.group(1))
    except Exception:
        return None


def _iter_key_from_name(name: str):
    """
    Extract numeric iteration from names like iter_0196, iter_144, etc.
    Returns int or None.
    """
    m = re.search(r"iter_(\d+)", name)
    return int(m.group(1)) if m else None

# ---------- Regime folder name parsing ----------
# Supported regime modes are the ones used by _regime_get_setup in Ogata_fixedTimeGrid.py
_MODE_TO_SETUP_KEY = {
    "step0": "step0_setup",
    "fixed_step_fixed_regime": "fixed_step_fixed_regime_setup",
    "fixed_step_different_regimes": "fixed_step_different_regimes_setup",
    "random_step_fixed_regime": "random_step_fixed_regime_setup",
    "random_step_different_regimes": "random_step_different_regimes_setup",
    "fixed_multi_step_different_regimes": "fixed_multi_step_different_regimes_setup",
    "random_multi_step_different_regimes": "random_multi_step_different_regimes_setup",
    "all": "all_setup",
}

def _parse_regime_mode_and_known_from_folder(folder_name: str):
    """
    Expect folder names like:
      <mode>_known
      <mode>_unknown
    where <mode> is one of keys in _MODE_TO_SETUP_KEY.

    Returns: (mode: str, known: bool)
    Raises: ValueError if naming is invalid.
    """
    base = os.path.basename(str(folder_name).rstrip(os.sep))

    m = re.match(r"^(.*)_(known|unknown)$", base)
    if not m:
        raise ValueError(
            f"Folder name must end with '_known' or '_unknown': got '{base}'"
        )

    mode = m.group(1)
    mode = mode.replace("fixed_step_random_regime", "fixed_step_different_regimes")
    known = (m.group(2) == "known")

    if mode not in _MODE_TO_SETUP_KEY:
        raise ValueError(
            f"Unrecognized regime mode in folder name '{base}'. "
            f"Got mode='{mode}'. Allowed: {sorted(_MODE_TO_SETUP_KEY.keys())}"
        )

    return mode, known

def _looks_like_rllib_checkpoint_dir(path: str) -> bool:
    """
    Heuristic: RLlib Algorithm checkpoints usually contain algorithm_state.pkl.
    """
    return (
        os.path.isdir(path)
        and (
            os.path.isfile(os.path.join(path, "algorithm_state.pkl"))
            or os.path.isfile(os.path.join(path, "rllib_checkpoint.json"))
            or os.path.isfile(os.path.join(path, "checkpoint.json"))
        )
    )


def _resolve_checkpoint_path(run_or_iter_dir: str) -> str:
    """
    Supports both:
      - custom iter_XXXX directory being the checkpoint itself, OR
      - iter_XXXX containing a nested checkpoint_* directory.
    Returns the directory path that can be passed to PPO.from_checkpoint().
    """
    run_or_iter_dir = os.path.abspath(run_or_iter_dir)

    # Case 1: iter_XXXX is already the checkpoint dir
    if _looks_like_rllib_checkpoint_dir(run_or_iter_dir):
        return run_or_iter_dir

    # Case 2: iter_XXXX contains nested checkpoint_* dirs
    nested = []
    if os.path.isdir(run_or_iter_dir):
        for nm in os.listdir(run_or_iter_dir):
            p = os.path.join(run_or_iter_dir, nm)
            if os.path.isdir(p) and ("checkpoint" in nm.lower()):
                if _looks_like_rllib_checkpoint_dir(p) or os.path.isfile(os.path.join(p, "algorithm_state.pkl")):
                    nested.append(p)

    if nested:
        # choose lexicographically last as fallback; often includes increasing index
        nested = sorted(nested)
        return nested[-1]

    # Last resort: accept the directory and let PPO.from_checkpoint raise a clear error
    return run_or_iter_dir


def _make_env_factory_with_overrides(base_env_factory, overrides: dict, base_traders_args: dict = None):
    """
    evaluate_policies_many_paths creates envs via env_factory({"seed": seed}).
    We inject constant overrides (e.g. proportion_informed) AND ensure traders_args["psi"]
    matches, because MarketMakerEnv.reset() restores baseline psi from traders_args["psi"].
    """
    overrides = dict(overrides or {})

    def _wrapped(env_config: dict):
        cfg = dict(env_config or {})
        cfg.update(overrides)

        # Critical: keep informed ratio consistent with reset() baseline restoration.
        if "proportion_informed" in cfg:
            psi = float(cfg["proportion_informed"])

            ta = cfg.get("traders_args", None)
            if ta is None:
                ta = copy.deepcopy(base_traders_args) if base_traders_args is not None else {}
            else:
                ta = copy.deepcopy(ta)

            ta["psi"] = psi
            cfg["traders_args"] = ta

        return base_env_factory(cfg)

    return _wrapped


def _jsonify(obj):
    """
    Convert numpy types / arrays to python scalars/lists so json.dumps works.
    """
    if obj is None:
        return None
    if isinstance(obj, (float, int, str, bool)):
        return obj
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(x) for x in obj]
    return obj


def batch_evaluate_informed_ratio_folder(
    volatility_dir: str,
    *,
    n_paths: int,
    base_seed: int,
    out_basename: str = "batch_eval_all_informed",
    choose_iter: str = "latest",   # "latest" (default) or e.g. "iter_0196"
    extra_env_overrides: dict = None,  # e.g. {"sigma": 0.02} if you want to force it
    eval_regime_modes=None,
    run_folders=None,

):
    """
    Scans volatility_dir for subfolders like inf0.1, inf0.2, ...
    For each infX folder: picks an iter checkpoint (latest by default), restores PPO, runs
    evaluate_policies_many_paths, and writes ONE combined file for all informed ratios.

    If eval_regime_modes is not None:
      - for EACH (infX checkpoint), evaluate it under EACH regime mode in eval_regime_modes
      - forces regime_cfg["enabled"]=True and sets regime_cfg["mode"]=<mode> (also sets "modes" for backward-compat)
      - does NOT modify CONFIG; only the evaluation envs are overridden

    Writes into volatility_dir:
      - {out_basename}.csv           (flat table; nested objects are JSON strings)
      - {out_basename}.json          (full structured dump; includes regime stats, arrays)
      - {out_basename}_pivot_mean.csv (policy x informed_ratio pivot of wealth mean)
      - {out_basename}_pivot_std.csv  (policy x informed_ratio pivot of wealth std)

    Returns:
      df_long (pandas.DataFrame)
    """
    volatility_dir = os.path.abspath(volatility_dir)
    if not os.path.isdir(volatility_dir):
        raise FileNotFoundError(f"Not a directory: {volatility_dir}")

    # One-time setup (assumes you already imported global_rllib_setup, CONFIG, MAPPOCentralized earlier in the notebook)
    # We do NOT rely on CONFIG['simulation']['proportion_informed'] here; we override it per inf-folder.
    cfg, env_kwargs, raw_env, OBS_SPACE, ACT_SPACE, N_AGENTS, L_LEVELS, M_LEVELS, policies, map_fn, base_env_factory = global_rllib_setup()
    mm_types = CONFIG["mm_types"]

    # Make runs deterministic-ish for evaluation
    np.random.seed(base_seed)
    torch.manual_seed(base_seed)

    # Ensure ray is up (global_rllib_setup already calls ray.init(ignore_reinit_error=True))
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False)

    # Find run folders.
    # Old layout: volatility_dir contains inf* subfolders.
    # New layout: volatility_dir (or its subfolders) contains iter_XXXX directly (e.g. fixed_step_fixed_regime_unknown/iter_0007).
    def _has_iter_children(d: str) -> bool:
        if not os.path.isdir(d):
            return False
        for x in os.listdir(d):
            px = os.path.join(d, x)
            if os.path.isdir(px) and (_iter_key_from_name(x) is not None):
                return True
        return False

    inf_dirs = []  # (inf_ratio_or_None, run_dir, run_name)

    if run_folders is None:
        # Old behavior: scan for inf* subfolders
        for nm in sorted(os.listdir(volatility_dir)):
            p = os.path.join(volatility_dir, nm)
            if not os.path.isdir(p):
                continue
            inf = _parse_informed_ratio_from_name(nm)
            if inf is None:
                continue
            inf_dirs.append((inf, p, nm))

        # New layout fallback A: volatility_dir itself is a run folder (contains iter_XXXX)
        if not inf_dirs and _has_iter_children(volatility_dir):
            base_nm = os.path.basename(volatility_dir.rstrip(os.sep))
            inf_dirs.append((_parse_informed_ratio_from_name(base_nm), volatility_dir, base_nm))

        # New layout fallback B: volatility_dir contains multiple run folders, each with iter_XXXX
        if not inf_dirs:
            for nm in sorted(os.listdir(volatility_dir)):
                p = os.path.join(volatility_dir, nm)
                if not os.path.isdir(p):
                    continue
                if _has_iter_children(p):
                    inf_dirs.append((_parse_informed_ratio_from_name(nm), p, nm))

    else:
        # Explicit selection of run folders
        if isinstance(run_folders, str) and run_folders.lower() == "auto":
            for nm in sorted(os.listdir(volatility_dir)):
                p = os.path.join(volatility_dir, nm)
                if os.path.isdir(p) and _has_iter_children(p):
                    inf_dirs.append((_parse_informed_ratio_from_name(nm), p, nm))
        else:
            for nm in list(run_folders):
                p = nm if os.path.isabs(nm) else os.path.join(volatility_dir, nm)
                if not os.path.isdir(p):
                    raise FileNotFoundError(f"run_folders entry not found: {p}")
                base_nm = os.path.basename(p.rstrip(os.sep))
                inf_dirs.append((_parse_informed_ratio_from_name(base_nm), p, base_nm))

    if not inf_dirs:
        raise RuntimeError(f"No run folders found under: {volatility_dir} (run_folders={run_folders})")

    records_flat = []
    records_full = []


    if eval_regime_modes is not None:
        raise ValueError(
            "eval_regime_modes must be None. Regime is inferred per-folder from names like "
            "'<mode>_known' / '<mode>_unknown' and each folder is evaluated only under that implied mode."
        )

    for inf_ratio, inf_dir, inf_name in inf_dirs:
        # Choose checkpoint iteration directory
        if choose_iter != "latest":
            iter_dir = os.path.join(inf_dir, choose_iter)
            if not os.path.isdir(iter_dir):
                raise FileNotFoundError(f"Requested choose_iter={choose_iter} not found: {iter_dir}")
            chosen_iter_dir = iter_dir
        else:
            # pick latest iter_XXXX by numeric max
            iters = []
            for nm in os.listdir(inf_dir):
                p = os.path.join(inf_dir, nm)
                if os.path.isdir(p):
                    k = _iter_key_from_name(nm)
                    if k is not None:
                        iters.append((k, p, nm))
            if not iters:
                raise RuntimeError(f"No iter_XXXX folders found under: {inf_dir}")
            iters.sort(key=lambda x: x[0])
            chosen_iter_dir = iters[-1][1]

        checkpoint_path = _resolve_checkpoint_path(chosen_iter_dir)

        # Restore algo
        algo = PPO.from_checkpoint(checkpoint_path)

                # --- Folder-implied regime (mode + known/unknown) ---
        # For regime folders, inf_ratio is typically None and the folder name must encode regime + knownness.
        if inf_ratio is None:
            folder_mode, folder_known = _parse_regime_mode_and_known_from_folder(inf_name)

            # Mutate CONFIG as requested (so future builders see the change)
            if "regime" not in CONFIG or not isinstance(CONFIG["regime"], dict):
                raise ValueError("CONFIG['regime'] is missing or not a dict.")

            setup_key = _MODE_TO_SETUP_KEY[folder_mode]
            if setup_key not in CONFIG["regime"] or not isinstance(CONFIG["regime"][setup_key], dict):
                raise ValueError(
                    f"CONFIG['regime'] missing setup dict '{setup_key}' for mode '{folder_mode}'."
                )

            CONFIG["regime"]["enabled"] = True
            CONFIG["regime"]["modes"] = str(folder_mode)  # existing key in CONFIG
            CONFIG["regime"]["mode"] = str(folder_mode)   # backward-compat if env reads 'mode'
            CONFIG["regime"][setup_key]["known"] = bool(folder_known)

        else:
            # Old inf* layout: do not force regime from folder name
            folder_mode, folder_known = None, None

        # --- Build env overrides for evaluation ---
        overrides = {}

        # Override env proportion_informed ONLY if the folder name encodes it (inf* folders)
        if inf_ratio is not None:
            overrides["proportion_informed"] = float(inf_ratio)

        # If folder encodes regime, inject regime_cfg built from (mutated) CONFIG
        if folder_mode is not None:
            setup_key = _MODE_TO_SETUP_KEY[folder_mode]
            base_regime_cfg = copy.deepcopy(CONFIG["regime"])
            base_regime_cfg["enabled"] = True
            base_regime_cfg["mode"] = str(folder_mode)
            base_regime_cfg["modes"] = str(folder_mode)

            # Ensure the per-mode setup dict exists and has the correct known flag
            base_regime_cfg[setup_key] = copy.deepcopy(base_regime_cfg.get(setup_key, {}))
            base_regime_cfg[setup_key]["known"] = bool(folder_known)

            overrides["regime_cfg"] = base_regime_cfg

        if extra_env_overrides:
            overrides.update(dict(extra_env_overrides))

        wrapped_env_factory = _make_env_factory_with_overrides(
            base_env_factory,
            overrides,
            base_traders_args=env_kwargs.get("traders_args", None),
        )

        # --- Sanity check env wiring ---
        _tmp = wrapped_env_factory({"seed": 0})
        _base = _tmp
        for attr in ("par_env", "env"):
            if hasattr(_base, attr):
                _base = getattr(_base, attr)
        if hasattr(_base, "unwrapped"):
            _base = _base.unwrapped

        got_pi = float(getattr(_base, "proportion_informed"))
        got_psi = float(getattr(_base, "traders_args")["psi"])

        if inf_ratio is not None:
            assert abs(got_pi - float(inf_ratio)) < 1e-12 and abs(got_psi - float(inf_ratio)) < 1e-12, (
                f"Informed ratio mismatch: proportion_informed={got_pi}, traders_args['psi']={got_psi}, expected={inf_ratio}"
            )

        eval_mode_used = str(getattr(_base, "regime_mode", ""))
        got_enabled = bool(getattr(_base, "regime_enabled", False))

        if folder_mode is not None:
            assert got_enabled is True, f"Regime not enabled in eval env for folder '{inf_name}'"
            assert eval_mode_used == str(folder_mode), (
                f"Regime mode mismatch for folder '{inf_name}': got '{eval_mode_used}', expected '{folder_mode}'"
            )
            if hasattr(_base, "_regime_is_known"):
                assert bool(_base._regime_is_known()) == bool(folder_known), (
                    f"Regime known mismatch for folder '{inf_name}': got {_base._regime_is_known()}, expected {folder_known}"
                )

        try:
            _tmp.close()
        except Exception:
            pass

        # --- Evaluate (exactly once per folder, under folder-implied regime) ---
        stats, policy_episode_wealth, extras = evaluate_policies_many_paths(
            algo=algo,
            env_factory=wrapped_env_factory,
            mm_types=mm_types,
            n_paths=int(n_paths),
            base_seed=int(base_seed),
        )

        # Global per-run metadata
        avg_switches = float(np.mean(extras.get("episode_regime_switch_count", []))) if extras.get("episode_regime_switch_count") else 0.0
        example_psi_set = None
        if extras.get("episode_regime_unique_psi"):
            example_psi_set = extras["episode_regime_unique_psi"][0]

        # Per-policy rows
        for pid in sorted(stats.keys()):
            s = dict(stats[pid])

            ask_avg_vol = None
            bid_avg_vol = None
            if "ask_avg_vol_given_post_by_level" in s and isinstance(s["ask_avg_vol_given_post_by_level"], dict):
                ask_avg_vol = s["ask_avg_vol_given_post_by_level"].get(pid, None)
            if "bid_avg_vol_given_post_by_level" in s and isinstance(s["bid_avg_vol_given_post_by_level"], dict):
                bid_avg_vol = s["bid_avg_vol_given_post_by_level"].get(pid, None)

            regime_pnl_stats = extras.get("policy_regime_pnl_stats", {}).get(pid, {})
            regime_pnlrate_stats = extras.get("policy_regime_pnlrate_stats", {}).get(pid, {})
            info_scalar_stats = extras.get("policy_info_scalar_stats", {}).get(pid, {})
            info_vector_stats = extras.get("policy_info_vector_stats", {}).get(pid, {})
            info_categorical_counts = extras.get("policy_info_categorical_counts", {}).get(pid, {})
            info_object_examples = extras.get("policy_info_object_examples", {}).get(pid, {})
            info_object_counts = extras.get("policy_info_object_counts", {}).get(pid, {})
            info_field_counts = extras.get("policy_info_field_counts", {}).get(pid, {})
            regime_step_wealth_change_stats = extras.get("policy_regime_step_wealth_change_stats", {}).get(pid, {})
            regime_spread_stats = extras.get("policy_regime_spread_stats", {}).get(pid, {})
            psi_ask_avg_vol_by_level = extras.get("policy_psi_ask_avg_vol_by_level", {}).get(pid, {})
            psi_bid_avg_vol_by_level = extras.get("policy_psi_bid_avg_vol_by_level", {}).get(pid, {})
            inv_mispricing_behavior_stats = extras.get("policy_inv_mispricing_behavior_stats", {}).get(pid, {})
            inv_mispricing_state_change_stats = extras.get("policy_inv_mispricing_state_change_stats", {}).get(pid, {})
            inv_mispricing_ask_avg_vol_by_level = extras.get("policy_inv_mispricing_ask_avg_vol_by_level", {}).get(pid, {})
            inv_mispricing_bid_avg_vol_by_level = extras.get("policy_inv_mispricing_bid_avg_vol_by_level", {}).get(pid, {})
            policy_episode_cumulative_reward_weighted = extras.get("policy_episode_cumulative_reward_weighted", {}).get(pid, [])
            policy_episode_cumulative_reward_scaled = extras.get("policy_episode_cumulative_reward_scaled", {}).get(pid, [])
            policy_episode_cumulative_reward_unscaled = extras.get("policy_episode_cumulative_reward_unscaled", {}).get(pid, [])
            policy_episode_cumulative_delta_wealth = extras.get("policy_episode_cumulative_delta_wealth", {}).get(pid, [])
            policy_episode_cumulative_running_inv_pen = extras.get("policy_episode_cumulative_running_inv_pen", {}).get(pid, [])
            policy_episode_cumulative_terminal_inv_pen = extras.get("policy_episode_cumulative_terminal_inv_pen", {}).get(pid, [])

            rec = {
                "volatility_dir": volatility_dir,
                "informed_ratio": (float(inf_ratio) if inf_ratio is not None else np.nan),
                "inf_folder": inf_name,
                "run_folder": inf_name,
                "checkpoint_dir": os.path.abspath(chosen_iter_dir),
                "checkpoint_path_used": os.path.abspath(checkpoint_path),

                # Folder-implied regime identity (always filled for regime folders)
                "folder_regime_mode": (str(folder_mode) if folder_mode is not None else ""),
                "folder_regime_known": (bool(folder_known) if folder_mode is not None else np.nan),

                # What env actually used
                "eval_regime_mode": str(eval_mode_used),

                "policy_id": pid,
                "n_paths": int(s.get("n_paths", n_paths)),
                "avg_regime_switches_per_episode": avg_switches,
                "example_episode_psi_set_json": json.dumps(_jsonify(example_psi_set)) if example_psi_set is not None else "",

                "ask_avg_vol_given_post_by_level_json": json.dumps(_jsonify(ask_avg_vol)) if ask_avg_vol is not None else "",
                "bid_avg_vol_given_post_by_level_json": json.dumps(_jsonify(bid_avg_vol)) if bid_avg_vol is not None else "",
                "regime_pnl_stats_json": json.dumps(_jsonify(regime_pnl_stats)) if regime_pnl_stats is not None else "",
                "regime_pnlrate_stats_json": json.dumps(_jsonify(regime_pnlrate_stats)) if regime_pnlrate_stats is not None else "",
                "info_scalar_stats_json": json.dumps(_jsonify(info_scalar_stats)) if info_scalar_stats is not None else "",
                "info_vector_stats_json": json.dumps(_jsonify(info_vector_stats)) if info_vector_stats is not None else "",
                "info_categorical_counts_json": json.dumps(_jsonify(info_categorical_counts)) if info_categorical_counts is not None else "",
                "info_object_examples_json": json.dumps(_jsonify(info_object_examples)) if info_object_examples is not None else "",
                "info_object_counts_json": json.dumps(_jsonify(info_object_counts)) if info_object_counts is not None else "",
                "info_field_counts_json": json.dumps(_jsonify(info_field_counts)) if info_field_counts is not None else "",
                "regime_step_wealth_change_stats_json": json.dumps(_jsonify(regime_step_wealth_change_stats)) if regime_step_wealth_change_stats is not None else "",
                "regime_spread_stats_json": json.dumps(_jsonify(regime_spread_stats)) if regime_spread_stats is not None else "",
                "psi_ask_avg_vol_by_level_json": json.dumps(_jsonify(psi_ask_avg_vol_by_level)) if psi_ask_avg_vol_by_level is not None else "",
                "psi_bid_avg_vol_by_level_json": json.dumps(_jsonify(psi_bid_avg_vol_by_level)) if psi_bid_avg_vol_by_level is not None else "",
                "inv_mispricing_behavior_stats_json": json.dumps(_jsonify(inv_mispricing_behavior_stats)) if inv_mispricing_behavior_stats is not None else "",
                "inv_mispricing_state_change_stats_json": json.dumps(_jsonify(inv_mispricing_state_change_stats)) if inv_mispricing_state_change_stats is not None else "",
                "inv_mispricing_ask_avg_vol_by_level_json": json.dumps(_jsonify(inv_mispricing_ask_avg_vol_by_level)) if inv_mispricing_ask_avg_vol_by_level is not None else "",
                "inv_mispricing_bid_avg_vol_by_level_json": json.dumps(_jsonify(inv_mispricing_bid_avg_vol_by_level)) if inv_mispricing_bid_avg_vol_by_level is not None else "",
                "policy_episode_cumulative_reward_weighted_json": json.dumps(_jsonify(policy_episode_cumulative_reward_weighted)),
                "policy_episode_cumulative_reward_scaled_json": json.dumps(_jsonify(policy_episode_cumulative_reward_scaled)),
                "policy_episode_cumulative_reward_unscaled_json": json.dumps(_jsonify(policy_episode_cumulative_reward_unscaled)),
                "policy_episode_cumulative_delta_wealth_json": json.dumps(_jsonify(policy_episode_cumulative_delta_wealth)),
                "policy_episode_cumulative_running_inv_pen_json": json.dumps(_jsonify(policy_episode_cumulative_running_inv_pen)),
                "policy_episode_cumulative_terminal_inv_pen_json": json.dumps(_jsonify(policy_episode_cumulative_terminal_inv_pen)),
            }

            for k, v in s.items():
                if isinstance(v, (dict, list, tuple, np.ndarray)):
                    rec[k + "_json"] = json.dumps(_jsonify(v))
                else:
                    rec[k] = _jsonify(v)

            records_flat.append(rec)

            records_full.append(
                {
                    "volatility_dir": volatility_dir,
                    "informed_ratio": (float(inf_ratio) if inf_ratio is not None else None),
                    "inf_folder": inf_name,
                    "run_folder": inf_name,
                    "checkpoint_dir": os.path.abspath(chosen_iter_dir),
                    "checkpoint_path_used": os.path.abspath(checkpoint_path),

                    "folder_regime_mode": (str(folder_mode) if folder_mode is not None else ""),
                    "folder_regime_known": (bool(folder_known) if folder_mode is not None else None),

                    "eval_regime_mode": str(eval_mode_used),
                    "policy_id": pid,
                    "stats": _jsonify(stats[pid]),
                    "regime_pnl_stats": _jsonify(regime_pnl_stats),
                    "regime_pnlrate_stats": _jsonify(regime_pnlrate_stats),
                    "info_scalar_stats": _jsonify(info_scalar_stats),
                    "info_vector_stats": _jsonify(info_vector_stats),
                    "info_categorical_counts": _jsonify(info_categorical_counts),
                    "info_object_examples": _jsonify(info_object_examples),
                    "info_object_counts": _jsonify(info_object_counts),
                    "info_field_counts": _jsonify(info_field_counts),
                    "regime_step_wealth_change_stats": _jsonify(regime_step_wealth_change_stats),
                    "regime_spread_stats": _jsonify(regime_spread_stats),
                    "psi_ask_avg_vol_by_level": _jsonify(psi_ask_avg_vol_by_level),
                    "psi_bid_avg_vol_by_level": _jsonify(psi_bid_avg_vol_by_level),
                    "inv_mispricing_behavior_stats": _jsonify(inv_mispricing_behavior_stats),
                    "inv_mispricing_state_change_stats": _jsonify(inv_mispricing_state_change_stats),
                    "inv_mispricing_ask_avg_vol_by_level": _jsonify(inv_mispricing_ask_avg_vol_by_level),
                    "inv_mispricing_bid_avg_vol_by_level": _jsonify(inv_mispricing_bid_avg_vol_by_level),
                    "policy_episode_cumulative_reward_weighted": _jsonify(policy_episode_cumulative_reward_weighted),
                    "policy_episode_cumulative_reward_scaled": _jsonify(policy_episode_cumulative_reward_scaled),
                    "policy_episode_cumulative_reward_unscaled": _jsonify(policy_episode_cumulative_reward_unscaled),
                    "policy_episode_cumulative_delta_wealth": _jsonify(policy_episode_cumulative_delta_wealth),
                    "policy_episode_cumulative_running_inv_pen": _jsonify(policy_episode_cumulative_running_inv_pen),
                    "policy_episode_cumulative_terminal_inv_pen": _jsonify(policy_episode_cumulative_terminal_inv_pen),
                    "avg_regime_switches_per_episode": avg_switches,
                    "example_episode_psi_set": _jsonify(example_psi_set),
                }
            )
        # cleanup per checkpoint
        try:
            algo.stop()
        except Exception:
            pass
        del algo
        gc.collect()

    # Build dataframe
    df = pd.DataFrame.from_records(records_flat)

    # Write outputs (ONE combined file for all informed ratios in this volatility_dir)
    out_csv = os.path.join(volatility_dir, f"{out_basename}.csv")
    out_json = os.path.join(volatility_dir, f"{out_basename}.json")

    df.to_csv(out_csv, index=False)

    with open(out_json, "w") as f:
        json.dump(records_full, f, indent=2)
    pivot_mean_path = None
    pivot_std_path = None
    # Convenience pivots (wealth mean/std vs informed ratio), good for quick LaTeX tables
    # (These are optional files; the main "everything" output is df + json above.)
    if ("mean" in df.columns) and ("informed_ratio" in df.columns) and df["informed_ratio"].notna().any():
        if eval_regime_modes is None or "eval_regime_mode" not in df.columns:
            pivot_mean = df.pivot_table(index="policy_id", columns="informed_ratio", values="mean", aggfunc="first")
            pivot_std = df.pivot_table(index="policy_id", columns="informed_ratio", values="std", aggfunc="first")

            pivot_mean_path = os.path.join(volatility_dir, f"{out_basename}_pivot_mean.csv")
            pivot_std_path = os.path.join(volatility_dir, f"{out_basename}_pivot_std.csv")
        else:
            pivot_mean = df.pivot_table(index=["eval_regime_mode", "policy_id"], columns="informed_ratio", values="mean", aggfunc="first")
            pivot_std = df.pivot_table(index=["eval_regime_mode", "policy_id"], columns="informed_ratio", values="std", aggfunc="first")

            pivot_mean_path = os.path.join(volatility_dir, f"{out_basename}_pivot_mean_by_regime.csv")
            pivot_std_path = os.path.join(volatility_dir, f"{out_basename}_pivot_std_by_regime.csv")

        pivot_mean.to_csv(pivot_mean_path)
        pivot_std.to_csv(pivot_std_path)

    # Print a small preview for sanity (first rows, key profitability fields)
    preview_cols = [c for c in ["eval_regime_mode", "informed_ratio", "policy_id", "mean", "std", "return_mean", "return_std", "sharpe"] if c in df.columns]
    if preview_cols:
        sort_cols = ["informed_ratio", "policy_id"]
        if "eval_regime_mode" in df.columns:
            sort_cols = ["eval_regime_mode"] + sort_cols
        print(df.sort_values(sort_cols)[preview_cols].head(30).to_string(index=False))

    print(f"\nWROTE:\n  {out_csv}\n  {out_json}")
    if pivot_mean_path is not None and pivot_std_path is not None:
        print(f"  {pivot_mean_path}")
        print(f"  {pivot_std_path}")

    return df
