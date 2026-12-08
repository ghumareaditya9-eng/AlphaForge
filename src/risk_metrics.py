"""Quantitative risk and performance analytics module for AlphaForge.

Computes return, volatility, risk-adjusted ratios (Sharpe, Sortino, Calmar),
drawdown, win/loss statistics, turnover, and benchmark-relative metrics from
realized after-cost daily portfolio returns.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Mapping, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.backtest import BacktestResult

logger = logging.getLogger(f"alphaforge.{__name__}")

TRADING_DAYS_PER_YEAR: int = 252


class RiskMetricsError(Exception):
    """Raised when risk metric inputs are empty or invalid."""


def _validate_returns(returns: pd.Series, name: str = "returns") -> pd.Series:
    """Validate and clean a daily return series."""
    if returns is None or returns.empty:
        raise RiskMetricsError(f"{name} must not be empty.")
    cleaned = pd.to_numeric(returns, errors="coerce").dropna()
    if cleaned.empty:
        raise RiskMetricsError(f"{name} contains no valid numeric observations.")
    return cleaned


def compute_total_return(returns: pd.Series) -> float:
    """Compute geometric total return: ``prod(1 + r_t) - 1``."""
    r = _validate_returns(returns)
    return float((1.0 + r).prod() - 1.0)


def compute_annualized_return(
    returns: pd.Series,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Compute compounded annualized return (CAGR): ``(1 + R_total)^(252 / T) - 1``."""
    r = _validate_returns(returns)
    if trading_days_per_year <= 0:
        raise ValueError("trading_days_per_year must be positive.")
    total = (1.0 + r).prod()
    if total <= 0:
        return -1.0
    return float(total ** (trading_days_per_year / len(r)) - 1.0)


def compute_annualized_volatility(
    returns: pd.Series,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Compute annualized sample volatility: ``std(r_t, ddof=1) * sqrt(252)``."""
    r = _validate_returns(returns)
    if len(r) < 2:
        return float("nan")
    return float(r.std(ddof=1) * np.sqrt(trading_days_per_year))


def compute_sharpe_ratio(
    returns: pd.Series,
    risk_free_rate_annual: float = 0.065,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Compute annualized Sharpe ratio using daily excess returns over risk-free rate."""
    r = _validate_returns(returns)
    if len(r) < 2:
        return float("nan")
    rf_daily = risk_free_rate_annual / trading_days_per_year
    excess = r - rf_daily
    std = float(excess.std(ddof=1))
    if std <= 0.0 or np.isnan(std):
        return float("nan")
    return float((excess.mean() / std) * np.sqrt(trading_days_per_year))


def compute_sortino_ratio(
    returns: pd.Series,
    risk_free_rate_annual: float = 0.065,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Compute annualized Sortino ratio using downside semi-deviation below ``rf_daily``."""
    r = _validate_returns(returns)
    if len(r) < 2:
        return float("nan")
    rf_daily = risk_free_rate_annual / trading_days_per_year
    excess = r - rf_daily
    downside = np.minimum(0.0, excess.to_numpy(dtype=float))
    downside_dev = float(np.sqrt(np.mean(downside ** 2)))
    if downside_dev <= 0.0 or np.isnan(downside_dev):
        return float("nan")
    return float((excess.mean() / downside_dev) * np.sqrt(trading_days_per_year))


def compute_maximum_drawdown(returns: pd.Series) -> float:
    """Compute maximum drawdown from cumulative portfolio values ``prod(1 + r_t)``."""
    r = _validate_returns(returns)
    cum_values = (1.0 + r).cumprod()
    running_peak = cum_values.cummax()
    drawdowns = (cum_values / running_peak) - 1.0
    return float(drawdowns.min())


def compute_calmar_ratio(
    returns: pd.Series,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Compute Calmar ratio: ``annualized_return / |maximum_drawdown|``."""
    ann_ret = compute_annualized_return(returns, trading_days_per_year)
    max_dd = compute_maximum_drawdown(returns)
    if max_dd >= 0.0 or np.isnan(max_dd):
        return float("nan")
    return float(ann_ret / abs(max_dd))


def compute_win_loss_stats(returns: pd.Series) -> Dict[str, float]:
    """Compute win rate, average gain on positive days, and average loss on negative days."""
    r = _validate_returns(returns)
    gains = r[r > 0.0]
    losses = r[r < 0.0]
    return {
        "win_rate": float((r > 0.0).mean()),
        "avg_gain": float(gains.mean()) if not gains.empty else float("nan"),
        "avg_loss": float(losses.mean()) if not losses.empty else float("nan"),
    }


def compute_benchmark_relative_metrics(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> Dict[str, float]:
    """Compute excess return, tracking error, and Information Ratio vs. benchmark."""
    r = _validate_returns(returns, "returns")
    b = _validate_returns(benchmark_returns, "benchmark_returns")

    aligned = pd.concat([r, b], axis=1, join="inner").dropna()
    if len(aligned) < 2:
        return {
            "excess_total_return": float("nan"),
            "excess_annualized_return": float("nan"),
            "tracking_error": float("nan"),
            "information_ratio": float("nan"),
        }

    p_ret = aligned.iloc[:, 0]
    b_ret = aligned.iloc[:, 1]
    active = p_ret - b_ret

    excess_total = compute_total_return(p_ret) - compute_total_return(b_ret)
    excess_ann = compute_annualized_return(
        p_ret, trading_days_per_year
    ) - compute_annualized_return(b_ret, trading_days_per_year)

    active_std = float(active.std(ddof=1))
    te = (
        float(active_std * np.sqrt(trading_days_per_year))
        if active_std > 0
        else 0.0
    )
    ir = (
        float((active.mean() / active_std) * np.sqrt(trading_days_per_year))
        if active_std > 0
        else float("nan")
    )

    return {
        "excess_total_return": float(excess_total),
        "excess_annualized_return": float(excess_ann),
        "tracking_error": float(te),
        "information_ratio": float(ir),
    }


def evaluate_strategy_risk(
    strategy_name: str,
    returns: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
    turnover: Optional[pd.Series] = None,
    risk_free_rate_annual: float = 0.065,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> Dict[str, float | str]:
    """Compute the full suite of risk & performance metrics for a single strategy."""
    r = _validate_returns(returns, strategy_name)
    win_loss = compute_win_loss_stats(r)

    avg_daily_to = (
        float(turnover.reindex(r.index).dropna().mean())
        if turnover is not None and not turnover.empty
        else 0.0
    )

    metrics: Dict[str, float | str] = {
        "strategy": strategy_name,
        "observations": int(len(r)),
        "total_return": compute_total_return(r),
        "annualized_return": compute_annualized_return(r, trading_days_per_year),
        "annualized_volatility": compute_annualized_volatility(
            r, trading_days_per_year
        ),
        "sharpe_ratio": compute_sharpe_ratio(
            r, risk_free_rate_annual, trading_days_per_year
        ),
        "sortino_ratio": compute_sortino_ratio(
            r, risk_free_rate_annual, trading_days_per_year
        ),
        "max_drawdown": compute_maximum_drawdown(r),
        "calmar_ratio": compute_calmar_ratio(r, trading_days_per_year),
        "win_rate": win_loss["win_rate"],
        "avg_gain": win_loss["avg_gain"],
        "avg_loss": win_loss["avg_loss"],
        "avg_daily_turnover": avg_daily_to,
        "annualized_turnover": avg_daily_to * trading_days_per_year,
    }

    if benchmark_returns is not None:
        rel = compute_benchmark_relative_metrics(
            r, benchmark_returns, trading_days_per_year
        )
        metrics.update(rel)

    return metrics


def build_strategy_comparison_table(
    backtest_results: Mapping[str, BacktestResult],
    risk_free_rate_annual: float = 0.065,
    include_benchmark: bool = True,
) -> pd.DataFrame:
    """Build a unified risk and performance comparison table across backtests."""
    if not backtest_results:
        raise RiskMetricsError("backtest_results must not be empty.")

    rows = []
    first_res = next(iter(backtest_results.values()))

    for name, res in backtest_results.items():
        rows.append(
            evaluate_strategy_risk(
                strategy_name=name,
                returns=res.daily_net_returns,
                benchmark_returns=res.benchmark_returns,
                turnover=res.turnover,
                risk_free_rate_annual=risk_free_rate_annual,
            )
        )

    if include_benchmark:
        rows.append(
            evaluate_strategy_risk(
                strategy_name="Benchmark (Equal-Weight)",
                returns=first_res.benchmark_returns,
                benchmark_returns=first_res.benchmark_returns,
                turnover=None,
                risk_free_rate_annual=risk_free_rate_annual,
            )
        )

    return pd.DataFrame(rows)


def compute_rolling_sharpe(
    returns: pd.Series,
    window: int = 60,
    risk_free_rate_annual: float = 0.065,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """Compute backward-looking rolling annualized Sharpe ratio."""
    r = _validate_returns(returns)
    if window <= 1:
        raise ValueError("Rolling Sharpe window must be > 1.")
    rf_daily = risk_free_rate_annual / trading_days_per_year
    excess = r - rf_daily
    roll_mean = excess.rolling(window=window, min_periods=window).mean()
    roll_std = excess.rolling(window=window, min_periods=window).std(ddof=1).replace(
        0.0, np.nan
    )
    return (roll_mean / roll_std) * np.sqrt(trading_days_per_year)


def _save_plot(fig: plt.Figure, output_path: Optional[Path]) -> None:
    """Save Matplotlib figure if output_path is provided."""
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("Saved risk analytics figure to '%s'.", output_path)


def plot_equity_curves(
    results: Mapping[str, BacktestResult],
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot net equity curves for all strategies alongside the benchmark."""
    if not results:
        raise RiskMetricsError("results must not be empty.")
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(12, 5))
    first_res = next(iter(results.values()))
    for name, res in results.items():
        ax.plot(res.equity_curve.index, res.equity_curve.values, label=name, linewidth=1.4)
    ax.plot(
        first_res.benchmark_equity_curve.index,
        first_res.benchmark_equity_curve.values,
        label="Benchmark (Equal-Weight)",
        linestyle="--",
        color="black",
        linewidth=1.3,
    )
    ax.set_title("Strategy Net Equity Curves (INR)")
    ax.set_ylabel("Portfolio Value (INR)")
    ax.set_xlabel("Date")
    ax.legend(loc="upper left")
    fig.tight_layout()
    _save_plot(fig, output_path)
    return fig


def plot_drawdown_chart(
    results: Mapping[str, BacktestResult],
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot underwater drawdown curves (%) across strategies and benchmark."""
    if not results:
        raise RiskMetricsError("results must not be empty.")
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    first_res = next(iter(results.values()))
    for name, res in results.items():
        ax.plot(res.drawdown.index, res.drawdown.values * 100.0, label=name, linewidth=1.2)
    ax.plot(
        first_res.benchmark_drawdown.index,
        first_res.benchmark_drawdown.values * 100.0,
        label="Benchmark",
        linestyle="--",
        color="black",
        linewidth=1.1,
    )
    ax.set_title("Historical Drawdown (%)")
    ax.set_ylabel("Drawdown (%)")
    ax.set_xlabel("Date")
    ax.legend(loc="lower left")
    fig.tight_layout()
    _save_plot(fig, output_path)
    return fig


def plot_rolling_sharpe(
    results: Mapping[str, BacktestResult],
    window: int = 126,
    risk_free_rate_annual: float = 0.065,
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot rolling annualized Sharpe ratio across strategies."""
    if not results:
        raise RiskMetricsError("results must not be empty.")
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    for name, res in results.items():
        rs = compute_rolling_sharpe(
            res.daily_net_returns,
            window=window,
            risk_free_rate_annual=risk_free_rate_annual,
        )
        ax.plot(rs.index, rs.values, label=name, linewidth=1.2)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax.set_title(f"{window}-Day Rolling Annualized Sharpe Ratio")
    ax.set_ylabel("Rolling Sharpe")
    ax.set_xlabel("Date")
    ax.legend(loc="upper right")
    fig.tight_layout()
    _save_plot(fig, output_path)
    return fig


def plot_volatility_comparison(
    comparison_df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot annualized volatility comparison bar chart across strategies."""
    if comparison_df is None or comparison_df.empty:
        raise RiskMetricsError("comparison_df must not be empty.")
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    plot_df = comparison_df.copy()
    plot_df["ann_vol_pct"] = plot_df["annualized_volatility"] * 100.0
    sns.barplot(data=plot_df, x="strategy", y="ann_vol_pct", hue="strategy", legend=False, ax=ax)
    ax.set_title("Annualized Volatility Comparison (%)")
    ax.set_ylabel("Annualized Volatility (%)")
    ax.set_xlabel("Strategy")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    _save_plot(fig, output_path)
    return fig


def plot_risk_return_scatter(
    comparison_df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot annualized risk (volatility) vs. annualized net return scatter plot."""
    if comparison_df is None or comparison_df.empty:
        raise RiskMetricsError("comparison_df must not be empty.")
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    x = comparison_df["annualized_volatility"] * 100.0
    y = comparison_df["annualized_return"] * 100.0
    ax.scatter(x, y, s=110, color="#2b6cb0", edgecolors="black", zorder=3)

    for idx, row in comparison_df.iterrows():
        ax.annotate(
            str(row["strategy"]),
            (x.loc[idx], y.loc[idx]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=9,
        )

    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    ax.set_title("Risk-Return Profile (Annualized Net Return vs. Volatility)")
    ax.set_xlabel("Annualized Volatility (%)")
    ax.set_ylabel("Annualized Net Return (%)")
    fig.tight_layout()
    _save_plot(fig, output_path)
    return fig
