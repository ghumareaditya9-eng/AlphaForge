"""Historical portfolio backtesting engine for AlphaForge.

Simulates historical execution of systematic equity portfolios with:
    - Explicit execution lag / causal weight alignment
    - Configurable transaction costs and slippage (in basis points)
      applied to actual traded weight changes
    - Daily gross and net returns, cumulative returns, equity curves,
      and drawdown curves
    - Benchmark comparison (e.g., equal-weight universe or Nifty 50)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.portfolio import PortfolioConfig, construct_portfolio_weights

logger = logging.getLogger(f"alphaforge.{__name__}")

TRADING_DAYS_PER_YEAR: int = 252
BPS_TO_DECIMAL: float = 1e-4


class BacktestError(Exception):
    """Raised when backtest inputs or simulation parameters are invalid."""


@dataclass(frozen=True)
class BacktestSimulationConfig:
    """Configuration for historical backtest cost and capital assumptions."""

    initial_capital: float = 1_000_000.0
    transaction_cost_bps: float = 10.0
    slippage_bps: float = 5.0
    risk_free_rate_annual: float = 0.065

    def validate(self) -> None:
        """Validate simulation parameters."""
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be strictly positive.")
        if self.transaction_cost_bps < 0 or self.slippage_bps < 0:
            raise ValueError(
                "transaction_cost_bps and slippage_bps must be non-negative."
            )
        if not 0.0 <= self.risk_free_rate_annual < 1.0:
            raise ValueError("risk_free_rate_annual must be in [0.0, 1.0).")

    @property
    def total_cost_rate(self) -> float:
        """Combined one-way transaction cost + slippage in decimal."""
        return (self.transaction_cost_bps + self.slippage_bps) * BPS_TO_DECIMAL


@dataclass
class BacktestResult:
    """Complete record of a simulated historical portfolio backtest."""

    strategy_name: str
    initial_capital: float
    daily_gross_returns: pd.Series
    daily_net_returns: pd.Series
    benchmark_returns: pd.Series
    cumulative_returns: pd.Series
    benchmark_cumulative_returns: pd.Series
    equity_curve: pd.Series
    benchmark_equity_curve: pd.Series
    drawdown: pd.Series
    benchmark_drawdown: pd.Series
    weights: pd.DataFrame
    holdings_count: pd.Series
    turnover: pd.Series
    transaction_costs: pd.Series
    summary: Dict[str, float]


def compute_drawdown_series(equity_curve: pd.Series) -> pd.Series:
    """Compute percentage drawdown from running peak equity: ``E_t / max_{s<=t} E_s - 1``."""
    if equity_curve is None or equity_curve.empty:
        raise BacktestError("equity_curve must not be empty.")
    running_peak = equity_curve.cummax()
    dd = (equity_curve / running_peak) - 1.0
    dd.name = "drawdown"
    return dd


def compute_equal_weight_benchmark(returns_wide: pd.DataFrame) -> pd.Series:
    """Compute daily equal-weight universe benchmark return across available stocks."""
    if returns_wide is None or returns_wide.empty:
        raise BacktestError("returns_wide must not be empty.")
    bench = returns_wide.mean(axis=1, skipna=True).fillna(0.0)
    bench.name = "benchmark_return"
    return bench


def _summarize_backtest(
    strategy_name: str,
    gross_ret: pd.Series,
    net_ret: pd.Series,
    bench_ret: pd.Series,
    equity: pd.Series,
    drawdown: pd.Series,
    turnover: pd.Series,
    costs: pd.Series,
    risk_free_annual: float,
) -> Dict[str, float]:
    """Compute core backtest performance metrics from realized net returns."""
    n_days = len(net_ret)
    if n_days == 0:
        raise BacktestError(f"No trading days in backtest for '{strategy_name}'.")

    sqrt_td = float(np.sqrt(TRADING_DAYS_PER_YEAR))
    rf_daily = risk_free_annual / TRADING_DAYS_PER_YEAR

    total_gross = float((1.0 + gross_ret).prod() - 1.0)
    total_net = float((1.0 + net_ret).prod() - 1.0)
    total_bench = float((1.0 + bench_ret).prod() - 1.0)

    ann_net_ret = float(net_ret.mean() * TRADING_DAYS_PER_YEAR)
    ann_vol = float(net_ret.std(ddof=1) * sqrt_td) if n_days > 1 else np.nan
    excess_daily = net_ret - rf_daily
    sharpe = (
        float((excess_daily.mean() / net_ret.std(ddof=1)) * sqrt_td)
        if n_days > 1 and net_ret.std(ddof=1) > 0
        else np.nan
    )
    max_dd = float(drawdown.min())
    avg_daily_to = float(turnover.mean())
    total_cost = float(costs.sum())

    return {
        "n_days": float(n_days),
        "total_gross_return": total_gross,
        "total_net_return": total_net,
        "benchmark_total_return": total_bench,
        "excess_return_vs_benchmark": total_net - total_bench,
        "annualized_net_return": ann_net_ret,
        "annualized_volatility": ann_vol,
        "net_sharpe": sharpe,
        "max_drawdown": max_dd,
        "avg_daily_turnover": avg_daily_to,
        "annualized_turnover": avg_daily_to * TRADING_DAYS_PER_YEAR,
        "total_transaction_cost": total_cost,
        "final_equity": float(equity.iloc[-1]),
    }


def run_backtest(
    weights_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
    benchmark_returns: Optional[pd.Series] = None,
    config: Optional[BacktestSimulationConfig] = None,
    strategy_name: str = "strategy",
) -> BacktestResult:
    """Simulate historical portfolio performance with transaction costs & slippage.

    Execution & Cost Accounting:
        - Start-of-day weights ``w_{i,t}`` are held during day ``t`` to earn
          realized return ``r_{i,t}`` (missing stock returns contribute ``0.0``).
        - End-of-day drifted weights from ``t - 1`` are compared against ``w_{i,t}``
          to measure traded notional ``sum_i |w_{i,t} - w_{i,t-1}^{eod}|``.
        - Transaction cost + slippage is deducted on date ``t`` proportional to
          traded notional: ``cost_t = cost_rate * sum_i |w_{i,t} - w_{i,t-1}^{eod}|``.

    Args:
        weights_wide: Date x Symbol start-of-day portfolio weights.
        returns_wide: Date x Symbol realized daily stock returns.
        benchmark_returns: Optional Date-indexed benchmark daily returns.
            If omitted, uses equal-weight universe average return.
        config: ``BacktestSimulationConfig`` with capital, cost, and slippage.
        strategy_name: Label for reporting.

    Returns:
        ``BacktestResult`` with full time series and summary metrics.
    """
    cfg = config or BacktestSimulationConfig()
    cfg.validate()

    if weights_wide is None or weights_wide.empty:
        raise BacktestError("weights_wide must not be empty.")
    if returns_wide is None or returns_wide.empty:
        raise BacktestError("returns_wide must not be empty.")

    common_dates = weights_wide.index.intersection(returns_wide.index).sort_values()
    common_symbols = weights_wide.columns.intersection(returns_wide.columns)
    if common_dates.empty or common_symbols.empty:
        raise BacktestError(
            "No overlapping dates or symbols between weights_wide and returns_wide."
        )

    w = weights_wide.loc[common_dates, common_symbols].fillna(0.0).copy()
    r_raw = returns_wide.loc[common_dates, common_symbols]
    # Unavailable stock returns contribute 0.0; weights on NaN returns are zeroed.
    w = w.where(r_raw.notna(), 0.0)
    r = r_raw.fillna(0.0)

    if benchmark_returns is None:
        bench_ret = compute_equal_weight_benchmark(r_raw)
    else:
        bench_ret = benchmark_returns.reindex(common_dates).fillna(0.0)
        bench_ret.name = "benchmark_return"

    n_dates = len(common_dates)
    gross_arr = np.zeros(n_dates, dtype=float)
    net_arr = np.zeros(n_dates, dtype=float)
    turnover_arr = np.zeros(n_dates, dtype=float)
    cost_arr = np.zeros(n_dates, dtype=float)

    prev_eod_w = np.zeros(len(common_symbols), dtype=float)
    cost_rate = cfg.total_cost_rate

    for idx in range(n_dates):
        w_t = w.iloc[idx].to_numpy(dtype=float)
        r_t = r.iloc[idx].to_numpy(dtype=float)

        traded_notional = float(np.abs(w_t - prev_eod_w).sum())
        one_way_turnover = 0.5 * traded_notional
        day_cost = cost_rate * traded_notional
        day_gross = float(np.dot(w_t, r_t))
        day_net = day_gross - day_cost

        gross_arr[idx] = day_gross
        net_arr[idx] = day_net
        turnover_arr[idx] = one_way_turnover
        cost_arr[idx] = day_cost

        grown = w_t * (1.0 + r_t)
        total_grown = float(grown.sum())
        prev_eod_w = grown / total_grown if total_grown > 0 else np.zeros_like(w_t)

    gross_series = pd.Series(gross_arr, index=common_dates, name="daily_gross_return")
    net_series = pd.Series(net_arr, index=common_dates, name="daily_net_return")
    turnover_series = pd.Series(turnover_arr, index=common_dates, name="turnover")
    cost_series = pd.Series(cost_arr, index=common_dates, name="transaction_cost")
    holdings_series = (w > 0).sum(axis=1)
    holdings_series.name = "holdings_count"

    cum_ret = (1.0 + net_series).cumprod() - 1.0
    cum_ret.name = "cumulative_return"
    equity_curve = cfg.initial_capital * (1.0 + cum_ret)
    equity_curve.name = "equity_curve"
    drawdown = compute_drawdown_series(equity_curve)

    bench_cum = (1.0 + bench_ret).cumprod() - 1.0
    bench_cum.name = "benchmark_cumulative_return"
    bench_equity = cfg.initial_capital * (1.0 + bench_cum)
    bench_equity.name = "benchmark_equity_curve"
    bench_dd = compute_drawdown_series(bench_equity)

    summary = _summarize_backtest(
        strategy_name=strategy_name,
        gross_ret=gross_series,
        net_ret=net_series,
        bench_ret=bench_ret,
        equity=equity_curve,
        drawdown=drawdown,
        turnover=turnover_series,
        costs=cost_series,
        risk_free_annual=cfg.risk_free_rate_annual,
    )

    logger.info(
        "Backtest '%s' complete: net_return=%.2f%%, sharpe=%.2f, max_dd=%.2f%%.",
        strategy_name,
        summary["total_net_return"] * 100.0,
        summary["net_sharpe"] if pd.notna(summary["net_sharpe"]) else 0.0,
        summary["max_drawdown"] * 100.0,
    )

    return BacktestResult(
        strategy_name=strategy_name,
        initial_capital=cfg.initial_capital,
        daily_gross_returns=gross_series,
        daily_net_returns=net_series,
        benchmark_returns=bench_ret,
        cumulative_returns=cum_ret,
        benchmark_cumulative_returns=bench_cum,
        equity_curve=equity_curve,
        benchmark_equity_curve=bench_equity,
        drawdown=drawdown,
        benchmark_drawdown=bench_dd,
        weights=w,
        holdings_count=holdings_series,
        turnover=turnover_series,
        transaction_costs=cost_series,
        summary=summary,
    )


def backtest_alpha_strategy(
    strategy_name: str,
    signal_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
    portfolio_config: Optional[PortfolioConfig] = None,
    backtest_config: Optional[BacktestSimulationConfig] = None,
    benchmark_returns: Optional[pd.Series] = None,
) -> BacktestResult:
    """Construct causal lagged weights from signals and run a historical backtest."""
    weights = construct_portfolio_weights(
        signal_wide=signal_wide,
        returns_wide=returns_wide,
        config=portfolio_config,
    )
    return run_backtest(
        weights_wide=weights,
        returns_wide=returns_wide,
        benchmark_returns=benchmark_returns,
        config=backtest_config,
        strategy_name=strategy_name,
    )


def compare_backtests(
    results: Mapping[str, BacktestResult],
) -> pd.DataFrame:
    """Compile a comparison table across multiple ``BacktestResult`` objects."""
    if not results:
        raise BacktestError("results mapping must not be empty.")
    rows = [{"strategy": name, **res.summary} for name, res in results.items()]
    return pd.DataFrame(rows)


def plot_equity_and_drawdown(
    results: Mapping[str, BacktestResult],
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot net equity curves and underwater drawdown curves vs. benchmark."""
    if not results:
        raise BacktestError("results mapping must not be empty.")
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    first_res = next(iter(results.values()))

    for name, res in results.items():
        axes[0].plot(res.equity_curve.index, res.equity_curve.values, label=name, linewidth=1.4)
        axes[1].plot(res.drawdown.index, res.drawdown.values * 100.0, label=name, linewidth=1.2)

    axes[0].plot(
        first_res.benchmark_equity_curve.index,
        first_res.benchmark_equity_curve.values,
        label="Benchmark (Equal-Weight Universe)",
        linestyle="--",
        color="black",
        linewidth=1.3,
    )
    axes[1].plot(
        first_res.benchmark_drawdown.index,
        first_res.benchmark_drawdown.values * 100.0,
        label="Benchmark Drawdown",
        linestyle="--",
        color="black",
        linewidth=1.1,
    )

    axes[0].set_title("Net Equity Curve (After Transaction Costs & Slippage)")
    axes[0].set_ylabel("Portfolio Value (INR)")
    axes[0].legend(loc="upper left")

    axes[1].set_title("Drawdown Curve (%)")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_xlabel("Date")
    axes[1].legend(loc="lower left")

    fig.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("Saved backtest equity & drawdown chart to '%s'.", output_path)
    return fig
