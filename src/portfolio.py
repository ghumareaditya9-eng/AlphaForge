"""Systematic portfolio construction module for AlphaForge.

Converts causal alpha signals into constrained, long-only portfolio
weights with explicit execution lag (preventing look-ahead bias),
unavailable-stock handling, periodic rebalancing, daily portfolio
return calculation, and turnover tracking.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(f"alphaforge.{__name__}")

TRADING_DAYS_PER_YEAR: int = 252


class PortfolioConstructionError(Exception):
    """Raised when portfolio construction inputs or constraints are invalid."""


@dataclass(frozen=True)
class PortfolioConfig:
    """Configuration for long-only top-ranked portfolio construction."""

    top_n: int = 2
    max_weight: float = 0.60
    rebalance_freq: str = "W"
    execution_lag: int = 1

    def validate(self) -> None:
        """Validate portfolio construction constraints."""
        if self.top_n <= 0:
            raise ValueError("top_n must be strictly positive.")
        if not 0.0 < self.max_weight <= 1.0:
            raise ValueError("max_weight must be in (0.0, 1.0].")
        if self.execution_lag < 1:
            raise ValueError(
                "execution_lag must be >= 1 to prevent look-ahead bias."
            )
        if self.rebalance_freq not in ("D", "W", "ME"):
            raise ValueError("rebalance_freq must be one of 'D', 'W', or 'ME'.")


@dataclass
class PortfolioResult:
    """Container for constructed portfolio weights, returns, and turnover."""

    strategy_name: str
    weights: pd.DataFrame
    daily_returns: pd.Series
    turnover: pd.Series
    holdings_count: pd.Series


def load_alpha_signals(
    signals_path: Path,
    signal_columns: Optional[Tuple[str, ...]] = None,
) -> Dict[str, pd.DataFrame]:
    """Load generated alpha signals CSV and pivot into wide Date x Symbol panels."""
    if not signals_path.exists():
        raise FileNotFoundError(f"Alpha signals file not found: '{signals_path}'")

    df = pd.read_csv(signals_path, parse_dates=["Date"])
    if df.empty:
        raise PortfolioConstructionError(f"Alpha signals file '{signals_path}' is empty.")

    if "Date" not in df.columns or "Symbol" not in df.columns:
        raise PortfolioConstructionError(
            "Alpha signals CSV must contain 'Date' and 'Symbol' columns."
        )

    cols = signal_columns or (
        "momentum_signal",
        "mean_reversion_signal",
        "low_volatility_signal",
    )
    panels: Dict[str, pd.DataFrame] = {}
    for col in cols:
        if col not in df.columns:
            raise PortfolioConstructionError(
                f"Requested signal column '{col}' not found in '{signals_path}'."
            )
        panel = df.pivot(index="Date", columns="Symbol", values=col).sort_index()
        panel.index.name = "Date"
        panels[col] = panel

    return panels


def combine_alpha_signals(
    signal_panels: Mapping[str, pd.DataFrame],
    weights: Optional[Mapping[str, float]] = None,
) -> pd.DataFrame:
    """Combine multiple normalized alpha signals using fixed configurable weights.

    Args:
        signal_panels: Mapping of signal name to Date x Symbol wide DataFrame.
        weights: Optional fixed weights per signal. Defaults to equal weights.
            Weights should be set a priori (never optimized on the test period).

    Returns:
        Combined Date x Symbol alpha score panel.
    """
    if not signal_panels:
        raise PortfolioConstructionError("signal_panels must not be empty.")

    names = list(signal_panels.keys())
    if weights is None:
        w_map = {name: 1.0 / len(names) for name in names}
    else:
        total_abs = sum(abs(weights.get(name, 0.0)) for name in names)
        if total_abs <= 0:
            raise ValueError("Combined alpha weights must have positive total weight.")
        w_map = {name: weights.get(name, 0.0) / total_abs for name in names}

    combined: Optional[pd.DataFrame] = None
    weight_sum: Optional[pd.DataFrame] = None

    for name, panel in signal_panels.items():
        w = w_map[name]
        valid = panel.notna().astype(float) * abs(w)
        weighted_panel = panel.fillna(0.0) * w
        if combined is None:
            combined = weighted_panel
            weight_sum = valid
        else:
            combined = combined.add(weighted_panel, fill_value=0.0)
            weight_sum = weight_sum.add(valid, fill_value=0.0)

    assert combined is not None and weight_sum is not None
    return combined.div(weight_sum.replace(0.0, np.nan))


def rank_stocks_by_alpha(signal_wide: pd.DataFrame) -> pd.DataFrame:
    """Rank stocks cross-sectionally on each date (1 = highest alpha score)."""
    if signal_wide is None or signal_wide.empty:
        raise PortfolioConstructionError("signal_wide must not be empty.")
    return signal_wide.rank(axis=1, ascending=False, method="first")


def _get_rebalance_mask(dates: pd.DatetimeIndex, freq: str) -> pd.Series:
    """Identify rebalance dates for 'D' (daily), 'W' (weekly), or 'ME' (monthly)."""
    if freq == "D":
        return pd.Series(True, index=dates)
    if freq == "W":
        periods = dates.to_period("W")
    elif freq == "ME":
        periods = dates.to_period("M")
    else:
        raise ValueError(f"Unsupported rebalance frequency: '{freq}'.")

    # Rebalance on the first trading day of each new period.
    is_new_period = pd.Series(periods != periods.shift(1), index=dates)
    is_new_period.iloc[0] = True
    return is_new_period


def _allocate_equal_capped_weights(
    available_scores: pd.Series,
    top_n: int,
    max_weight: float,
) -> pd.Series:
    """Select top_n stocks and allocate equal weights subject to max_weight cap.

    Prevents unintended leverage: total weight is always <= 1.0, and each
    individual weight is in [0.0, max_weight].
    """
    out = pd.Series(0.0, index=available_scores.index, dtype=float)
    valid = available_scores.dropna()
    if valid.empty:
        return out

    selected = valid.sort_values(ascending=False).iloc[:top_n].index
    k = len(selected)
    raw_weight = min(1.0 / k, max_weight)
    out.loc[selected] = raw_weight
    return out


def construct_portfolio_weights(
    signal_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
    config: Optional[PortfolioConfig] = None,
) -> pd.DataFrame:
    """Construct daily long-only portfolio weights from lagged alpha signals.

    Execution rules:
        1. Signals are lagged by ``config.execution_lag`` (>= 1) trading days so
           trades on date t only use information available by date t - lag.
        2. Unavailable/suspended stocks (NaN return on date t) are excluded from
           allocation on rebalance dates and receive 0 weight.
        3. Between rebalance dates, weights drift naturally with realized daily
           returns (so non-rebalance days incur zero trading turnover).

    Args:
        signal_wide: Date x Symbol alpha scores observed at market close.
        returns_wide: Date x Symbol realized daily returns.
        config: ``PortfolioConfig`` specifying ``top_n``, ``max_weight``,
            ``rebalance_freq``, and ``execution_lag``.

    Returns:
        Date x Symbol DataFrame of start-of-day portfolio weights.
    """
    cfg = config or PortfolioConfig()
    cfg.validate()

    if signal_wide is None or signal_wide.empty:
        raise PortfolioConstructionError("signal_wide must not be empty.")
    if returns_wide is None or returns_wide.empty:
        raise PortfolioConstructionError("returns_wide must not be empty.")

    common_dates = signal_wide.index.intersection(returns_wide.index).sort_values()
    common_symbols = signal_wide.columns.intersection(returns_wide.columns)
    if common_dates.empty or common_symbols.empty:
        raise PortfolioConstructionError(
            "No overlapping dates or symbols between signal_wide and returns_wide."
        )

    # Apply strict execution lag so date t allocation uses signal from t - lag.
    lagged_signals = (
        signal_wide.loc[common_dates, common_symbols]
        .shift(cfg.execution_lag)
    )
    aligned_returns = returns_wide.loc[common_dates, common_symbols]
    rebalance_mask = _get_rebalance_mask(common_dates, cfg.rebalance_freq)

    weights_df = pd.DataFrame(0.0, index=common_dates, columns=common_symbols, dtype=float)
    prev_eod_weights = pd.Series(0.0, index=common_symbols, dtype=float)

    for dt in common_dates:
        day_signals = lagged_signals.loc[dt]
        day_returns = aligned_returns.loc[dt]
        tradable_mask = day_returns.notna()

        # Rebalance on scheduled rebalance dates if at least one lagged signal is valid,
        # or if portfolio currently holds no positions yet after warm-up.
        has_valid_signal = (day_signals.where(tradable_mask)).notna().any()
        should_rebalance = bool(rebalance_mask.loc[dt]) and has_valid_signal

        if should_rebalance:
            tradable_signals = day_signals.where(tradable_mask)
            target_w = _allocate_equal_capped_weights(
                tradable_signals, top_n=cfg.top_n, max_weight=cfg.max_weight
            )
        else:
            # Hold drifted weights; zero out any suspended/unavailable stock.
            target_w = prev_eod_weights.where(tradable_mask, 0.0)
            total_w = float(target_w.sum())
            if total_w > 1.0 + 1e-12:
                target_w = target_w / total_w

        weights_df.loc[dt] = target_w

        # Compute end-of-day drifted weights for the next trading day.
        gross_growth = target_w * (1.0 + day_returns.fillna(0.0))
        portfolio_growth = float(gross_growth.sum())
        if portfolio_growth > 0:
            prev_eod_weights = gross_growth / portfolio_growth
        else:
            prev_eod_weights = pd.Series(0.0, index=common_symbols, dtype=float)

    return weights_df


def compute_portfolio_returns(
    weights_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
) -> pd.Series:
    """Compute daily gross portfolio returns: ``R_{p,t} = sum_i w_{i,t} * r_{i,t}``."""
    if weights_wide is None or weights_wide.empty:
        raise PortfolioConstructionError("weights_wide must not be empty.")
    if returns_wide is None or returns_wide.empty:
        raise PortfolioConstructionError("returns_wide must not be empty.")

    aligned_ret = returns_wide.reindex(
        index=weights_wide.index, columns=weights_wide.columns
    ).fillna(0.0)
    port_ret = (weights_wide * aligned_ret).sum(axis=1)
    port_ret.name = "portfolio_return"
    return port_ret


def compute_portfolio_turnover(
    weights_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
) -> pd.Series:
    """Compute daily one-way portfolio turnover: ``0.5 * sum_i |w_{i,t} - w_{i,t-1}^{eod}|``."""
    if weights_wide is None or weights_wide.empty:
        raise PortfolioConstructionError("weights_wide must not be empty.")

    aligned_ret = returns_wide.reindex(
        index=weights_wide.index, columns=weights_wide.columns
    ).fillna(0.0)

    eod_prev = pd.DataFrame(0.0, index=weights_wide.index, columns=weights_wide.columns)
    for i in range(1, len(weights_wide)):
        prev_w = weights_wide.iloc[i - 1]
        prev_r = aligned_ret.iloc[i - 1]
        grown = prev_w * (1.0 + prev_r)
        total = float(grown.sum())
        if total > 0:
            eod_prev.iloc[i] = grown / total

    turnover = 0.5 * (weights_wide - eod_prev).abs().sum(axis=1)
    turnover.name = "turnover"
    return turnover


def build_alpha_portfolio(
    strategy_name: str,
    signal_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
    config: Optional[PortfolioConfig] = None,
) -> PortfolioResult:
    """Construct weights, daily returns, turnover, and holdings count for one alpha."""
    weights = construct_portfolio_weights(signal_wide, returns_wide, config=config)
    daily_ret = compute_portfolio_returns(weights, returns_wide)
    turnover = compute_portfolio_turnover(weights, returns_wide)
    holdings_count = (weights > 0).sum(axis=1)
    holdings_count.name = "holdings_count"

    logger.info(
        "Built '%s' portfolio: %d dates, avg holdings=%.2f, avg daily turnover=%.4f.",
        strategy_name,
        len(weights),
        float(holdings_count.mean()),
        float(turnover.mean()),
    )
    return PortfolioResult(
        strategy_name=strategy_name,
        weights=weights,
        daily_returns=daily_ret,
        turnover=turnover,
        holdings_count=holdings_count,
    )


def compare_alpha_portfolios(
    signal_panels: Mapping[str, pd.DataFrame],
    returns_wide: pd.DataFrame,
    config: Optional[PortfolioConfig] = None,
    include_combined: bool = True,
    combined_weights: Optional[Mapping[str, float]] = None,
) -> Tuple[pd.DataFrame, Dict[str, PortfolioResult]]:
    """Build and compare gross portfolio statistics across individual alpha strategies."""
    if not signal_panels:
        raise PortfolioConstructionError("signal_panels must not be empty.")

    panels = dict(signal_panels)
    if include_combined and len(panels) > 1:
        panels["combined_alpha"] = combine_alpha_signals(
            signal_panels, weights=combined_weights
        )

    results: Dict[str, PortfolioResult] = {}
    summary_rows = []
    sqrt_td = float(np.sqrt(TRADING_DAYS_PER_YEAR))

    for name, panel in panels.items():
        res = build_alpha_portfolio(name, panel, returns_wide, config=config)
        results[name] = res

        # Evaluate over active invested days (after initial signal warm-up).
        active_mask = res.holdings_count > 0
        active_ret = res.daily_returns.loc[active_mask]
        active_to = res.turnover.loc[active_mask]

        if active_ret.empty:
            continue

        cum_return = float((1.0 + active_ret).prod() - 1.0)
        ann_return = float(active_ret.mean() * TRADING_DAYS_PER_YEAR)
        ann_vol = float(active_ret.std(ddof=1) * sqrt_td)
        sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan
        avg_daily_to = float(active_to.mean())

        summary_rows.append(
            {
                "strategy": name,
                "active_days": int(len(active_ret)),
                "cumulative_return": cum_return,
                "annualized_return": ann_return,
                "annualized_volatility": ann_vol,
                "gross_sharpe": float(sharpe) if pd.notna(sharpe) else np.nan,
                "avg_daily_turnover": avg_daily_to,
                "annualized_turnover": avg_daily_to * TRADING_DAYS_PER_YEAR,
                "avg_holdings": float(res.holdings_count.loc[active_mask].mean()),
                "max_weight_observed": float(res.weights.max().max()),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    return summary_df, results


def save_portfolio_results(
    results: Mapping[str, PortfolioResult],
    summary_df: pd.DataFrame,
    output_dir: Path,
) -> Dict[str, Path]:
    """Save per-strategy holdings/weights, daily returns, and comparison summary."""
    if not results:
        raise PortfolioConstructionError("results mapping must not be empty.")

    output_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}

    for name, res in results.items():
        w_path = output_dir / f"portfolio_weights_{name}.csv"
        res.weights.to_csv(w_path)
        saved[f"weights_{name}"] = w_path

        perf_df = pd.DataFrame(
            {
                "daily_return": res.daily_returns,
                "turnover": res.turnover,
                "holdings_count": res.holdings_count,
            }
        )
        p_path = output_dir / f"portfolio_returns_{name}.csv"
        perf_df.to_csv(p_path)
        saved[f"returns_{name}"] = p_path

    summary_path = output_dir / "portfolio_comparison_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    saved["summary"] = summary_path

    logger.info("Saved %d portfolio artifact(s) to '%s'.", len(saved), output_dir)
    return saved
