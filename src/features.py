"""Quantitative feature and exploratory data analysis (EDA) module for AlphaForge.

Provides reusable, look-ahead-free statistical computations and
visualization utilities for analyzing cleaned equity price, return,
volatility, volume, correlation, and tail-event behavior.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

# Ensure headless rendering works cleanly in scripts and tests.
if matplotlib.get_backend().lower() == "agg":
    pass

logger = logging.getLogger(f"alphaforge.{__name__}")


class FeatureAnalysisError(Exception):
    """Raised when EDA or feature computation inputs are invalid or empty."""


def _validate_non_empty_df(df: pd.DataFrame, name: str = "DataFrame") -> None:
    """Validate that a DataFrame is neither None nor empty."""
    if df is None or df.empty:
        raise FeatureAnalysisError(f"{name} must not be empty.")


def build_wide_panel(
    datasets: Mapping[str, pd.DataFrame],
    value_col: str,
) -> pd.DataFrame:
    """Build a Date-indexed wide DataFrame for a given column across stocks.

    Args:
        datasets: Mapping of stock symbol to preprocessed DataFrame containing
            ``Date`` and ``value_col``.
        value_col: Column to extract (e.g., ``"Close"``, ``"daily_return"``, ``"Volume"``).

    Returns:
        Sorted ``DatetimeIndex`` DataFrame with one column per symbol.
    """
    if not datasets:
        raise FeatureAnalysisError("datasets mapping must not be empty.")

    series_map: Dict[str, pd.Series] = {}
    for symbol, df in datasets.items():
        if df is None or df.empty:
            continue
        if "Date" not in df.columns or value_col not in df.columns:
            raise FeatureAnalysisError(
                f"Dataset for '{symbol}' must contain 'Date' and '{value_col}'."
            )
        s = df.set_index(pd.to_datetime(df["Date"]))[value_col].sort_index()
        series_map[symbol] = pd.to_numeric(s, errors="coerce")

    if not series_map:
        raise FeatureAnalysisError(
            f"No non-empty datasets available to build panel for '{value_col}'."
        )

    panel = pd.DataFrame(series_map).sort_index()
    panel.index.name = "Date"
    return panel


def compute_volatility_summary(
    returns_wide: pd.DataFrame,
    trading_days_per_year: int = 252,
) -> pd.DataFrame:
    """Compute daily and annualized return/volatility statistics per stock.

    Uses sample standard deviation (``ddof=1``) and scales daily volatility by
    ``sqrt(trading_days_per_year)``.
    """
    _validate_non_empty_df(returns_wide, "returns_wide")
    if trading_days_per_year <= 0:
        raise ValueError("trading_days_per_year must be positive.")

    rows = []
    sqrt_td = float(np.sqrt(trading_days_per_year))
    for symbol in returns_wide.columns:
        s = returns_wide[symbol].dropna()
        if s.empty:
            continue
        daily_mean = float(s.mean())
        daily_vol = float(s.std(ddof=1))
        rows.append(
            {
                "Symbol": symbol,
                "observations": int(len(s)),
                "mean_daily_return": daily_mean,
                "daily_volatility": daily_vol,
                "annualized_return": daily_mean * trading_days_per_year,
                "annualized_volatility": daily_vol * sqrt_td,
                "skewness": float(s.skew()),
                "excess_kurtosis": float(s.kurt()),
                "min_daily_return": float(s.min()),
                "max_daily_return": float(s.max()),
            }
        )

    if not rows:
        raise FeatureAnalysisError("No valid return observations to summarize.")

    return pd.DataFrame(rows).set_index("Symbol")


def compute_rolling_volatility(
    returns_wide: pd.DataFrame,
    windows: Sequence[int] = (20, 50),
    annualize: bool = True,
    trading_days_per_year: int = 252,
) -> Dict[int, pd.DataFrame]:
    """Compute backward-looking rolling volatility for each window."""
    _validate_non_empty_df(returns_wide, "returns_wide")
    scale = float(np.sqrt(trading_days_per_year)) if annualize else 1.0

    results: Dict[int, pd.DataFrame] = {}
    for window in windows:
        if window <= 1:
            raise ValueError(f"Rolling volatility window must be > 1, got {window}.")
        results[window] = returns_wide.rolling(window=window, min_periods=window).std(
            ddof=1
        ) * scale
    return results


def compute_rolling_average_returns(
    returns_wide: pd.DataFrame,
    windows: Sequence[int] = (20, 50),
) -> Dict[int, pd.DataFrame]:
    """Compute backward-looking rolling mean daily returns for each window."""
    _validate_non_empty_df(returns_wide, "returns_wide")
    results: Dict[int, pd.DataFrame] = {}
    for window in windows:
        if window <= 0:
            raise ValueError(f"Rolling return window must be positive, got {window}.")
        results[window] = returns_wide.rolling(window=window, min_periods=window).mean()
    return results


def compute_periodic_returns(
    returns_wide: pd.DataFrame,
    freq: str = "ME",
) -> pd.DataFrame:
    """Compute compounded periodic returns ``prod(1 + r_t) - 1`` (e.g. 'ME', 'YE')."""
    _validate_non_empty_df(returns_wide, "returns_wide")
    if not isinstance(returns_wide.index, pd.DatetimeIndex):
        raise FeatureAnalysisError("returns_wide must have a DatetimeIndex.")

    def _compound(series: pd.Series) -> float:
        valid = series.dropna()
        if valid.empty:
            return float("nan")
        return float((1.0 + valid).prod() - 1.0)

    return returns_wide.resample(freq).apply(_compound)


def compute_volume_summary(volume_wide: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive trading volume statistics per stock."""
    _validate_non_empty_df(volume_wide, "volume_wide")
    rows = []
    for symbol in volume_wide.columns:
        s = volume_wide[symbol].dropna()
        if s.empty:
            continue
        rows.append(
            {
                "Symbol": symbol,
                "mean_volume": float(s.mean()),
                "median_volume": float(s.median()),
                "std_volume": float(s.std(ddof=1)),
                "max_volume": float(s.max()),
                "zero_volume_days": int((s == 0).sum()),
            }
        )
    if not rows:
        raise FeatureAnalysisError("No valid volume observations to summarize.")
    return pd.DataFrame(rows).set_index("Symbol")


def compute_return_correlation(
    returns_wide: pd.DataFrame,
    method: str = "pearson",
) -> pd.DataFrame:
    """Compute pairwise correlation matrix of stock daily returns."""
    _validate_non_empty_df(returns_wide, "returns_wide")
    return returns_wide.corr(method=method)


def detect_unusual_returns(
    returns_wide: pd.DataFrame,
    z_threshold: float = 3.5,
) -> pd.DataFrame:
    """Flag unusual daily return observations using sample z-scores without removing them.

    Args:
        returns_wide: Date-indexed wide DataFrame of daily returns.
        z_threshold: Absolute z-score threshold to flag tail observations.

    Returns:
        DataFrame with ``Date``, ``Symbol``, ``daily_return``, ``z_score``, and
        ``direction`` sorted by ``|z_score|`` descending.
    """
    _validate_non_empty_df(returns_wide, "returns_wide")
    if z_threshold <= 0:
        raise ValueError("z_threshold must be strictly positive.")

    records = []
    for symbol in returns_wide.columns:
        s = returns_wide[symbol].dropna()
        if len(s) < 2:
            continue
        std = float(s.std(ddof=1))
        if std == 0.0 or np.isnan(std):
            continue
        mean = float(s.mean())
        z_scores = (s - mean) / std
        outliers = z_scores[z_scores.abs() >= z_threshold]
        for dt, z_val in outliers.items():
            ret_val = float(s.loc[dt])
            records.append(
                {
                    "Date": dt,
                    "Symbol": symbol,
                    "daily_return": ret_val,
                    "z_score": float(z_val),
                    "direction": "positive_shock" if ret_val >= 0 else "negative_shock",
                }
            )

    columns = ["Date", "Symbol", "daily_return", "z_score", "direction"]
    if not records:
        return pd.DataFrame(columns=columns)

    out_df = pd.DataFrame(records)
    out_df["abs_z"] = out_df["z_score"].abs()
    out_df = (
        out_df.sort_values("abs_z", ascending=False)
        .drop(columns=["abs_z"])
        .reset_index(drop=True)
    )
    return out_df


def _save_figure(fig: plt.Figure, output_path: Optional[Path]) -> None:
    """Save a Matplotlib figure if output_path is provided."""
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("Saved figure to '%s'.", output_path)


def plot_closing_prices(
    close_wide: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot raw INR closing prices and base-100 normalized price trajectories."""
    _validate_non_empty_df(close_wide, "close_wide")
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for col in close_wide.columns:
        axes[0].plot(close_wide.index, close_wide[col], label=col, linewidth=1.4)
    axes[0].set_title("Historical Closing Prices (INR)")
    axes[0].set_ylabel("Close Price (INR)")
    axes[0].legend(loc="upper left", ncol=3)

    normalized = close_wide.apply(
        lambda s: (s / s.dropna().iloc[0]) * 100.0 if not s.dropna().empty else s
    )
    for col in normalized.columns:
        axes[1].plot(normalized.index, normalized[col], label=col, linewidth=1.4)
    axes[1].set_title("Normalized Price Performance (Base = 100)")
    axes[1].set_ylabel("Index Level (Base 100)")
    axes[1].set_xlabel("Date")
    axes[1].legend(loc="upper left", ncol=3)

    fig.tight_layout()
    _save_figure(fig, output_path)
    return fig


def plot_daily_return_distributions(
    returns_wide: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot histogram and KDE of daily returns for each stock."""
    _validate_non_empty_df(returns_wide, "returns_wide")
    sns.set_theme(style="whitegrid")

    symbols = list(returns_wide.columns)
    n = len(symbols)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.8 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, symbol in enumerate(symbols):
        ax = axes_flat[idx]
        s = returns_wide[symbol].dropna() * 100.0
        sns.histplot(s, bins=50, kde=True, ax=ax, color="#2b6cb0", alpha=0.65)
        ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax.set_title(f"{symbol} Daily Returns (%)")
        ax.set_xlabel("Daily Return (%)")
        ax.set_ylabel("Frequency")

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle("Daily Return Distributions", y=1.02, fontsize=13)
    fig.tight_layout()
    _save_figure(fig, output_path)
    return fig


def plot_rolling_volatility(
    rolling_vol_20: pd.DataFrame,
    rolling_vol_50: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot 20-day vs 50-day annualized rolling volatility across stocks."""
    _validate_non_empty_df(rolling_vol_20, "rolling_vol_20")
    _validate_non_empty_df(rolling_vol_50, "rolling_vol_50")
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, sharey=True)
    for col in rolling_vol_20.columns:
        axes[0].plot(
            rolling_vol_20.index, rolling_vol_20[col] * 100.0, label=col, linewidth=1.2
        )
    axes[0].set_title("20-Day Rolling Annualized Volatility (%)")
    axes[0].set_ylabel("Volatility (%)")
    axes[0].legend(loc="upper right", ncol=3)

    for col in rolling_vol_50.columns:
        axes[1].plot(
            rolling_vol_50.index, rolling_vol_50[col] * 100.0, label=col, linewidth=1.2
        )
    axes[1].set_title("50-Day Rolling Annualized Volatility (%)")
    axes[1].set_ylabel("Volatility (%)")
    axes[1].set_xlabel("Date")
    axes[1].legend(loc="upper right", ncol=3)

    fig.tight_layout()
    _save_figure(fig, output_path)
    return fig


def plot_rolling_average_returns(
    rolling_mean_20: pd.DataFrame,
    rolling_mean_50: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot 20-day and 50-day rolling average daily returns."""
    _validate_non_empty_df(rolling_mean_20, "rolling_mean_20")
    _validate_non_empty_df(rolling_mean_50, "rolling_mean_50")
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for col in rolling_mean_20.columns:
        axes[0].plot(
            rolling_mean_20.index, rolling_mean_20[col] * 100.0, label=col, linewidth=1.2
        )
    axes[0].axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    axes[0].set_title("20-Day Rolling Average Daily Return (%)")
    axes[0].set_ylabel("Mean Return (%)")
    axes[0].legend(loc="upper right", ncol=3)

    for col in rolling_mean_50.columns:
        axes[1].plot(
            rolling_mean_50.index, rolling_mean_50[col] * 100.0, label=col, linewidth=1.2
        )
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    axes[1].set_title("50-Day Rolling Average Daily Return (%)")
    axes[1].set_ylabel("Mean Return (%)")
    axes[1].set_xlabel("Date")
    axes[1].legend(loc="upper right", ncol=3)

    fig.tight_layout()
    _save_figure(fig, output_path)
    return fig


def plot_periodic_returns(
    monthly_returns: pd.DataFrame,
    yearly_returns: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot yearly compounded returns (bar chart) and monthly return distributions."""
    _validate_non_empty_df(monthly_returns, "monthly_returns")
    _validate_non_empty_df(yearly_returns, "yearly_returns")
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    yearly_pct = yearly_returns.copy() * 100.0
    yearly_pct.index = yearly_pct.index.year
    yearly_pct.plot(kind="bar", ax=axes[0], width=0.75)
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_title("Annual Compounded Returns (%)")
    axes[0].set_ylabel("Return (%)")
    axes[0].set_xlabel("Year")
    axes[0].legend(loc="upper left", ncol=3)

    monthly_pct = monthly_returns * 100.0
    sns.boxplot(data=monthly_pct, ax=axes[1])
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    axes[1].set_title("Monthly Compounded Return Distribution (%)")
    axes[1].set_ylabel("Monthly Return (%)")

    fig.tight_layout()
    _save_figure(fig, output_path)
    return fig


def plot_volume_analysis(
    volume_wide: pd.DataFrame,
    rolling_window: int = 20,
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot 20-day rolling average trading volume across stocks."""
    _validate_non_empty_df(volume_wide, "volume_wide")
    sns.set_theme(style="whitegrid")

    rolling_vol = volume_wide.rolling(
        window=rolling_window, min_periods=rolling_window
    ).mean()

    fig, ax = plt.subplots(figsize=(12, 5))
    for col in rolling_vol.columns:
        ax.plot(rolling_vol.index, rolling_vol[col] / 1e6, label=col, linewidth=1.3)
    ax.set_title(f"{rolling_window}-Day Rolling Average Trading Volume (Millions)")
    ax.set_ylabel("Volume (Millions of Shares)")
    ax.set_xlabel("Date")
    ax.legend(loc="upper right", ncol=3)

    fig.tight_layout()
    _save_figure(fig, output_path)
    return fig


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot an annotated Seaborn correlation heatmap of daily stock returns."""
    _validate_non_empty_df(corr_matrix, "corr_matrix")
    sns.set_theme(style="white")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Pairwise Daily Return Correlation Matrix")
    fig.tight_layout()
    _save_figure(fig, output_path)
    return fig


def plot_interactive_closing_prices(close_wide: pd.DataFrame) -> go.Figure:
    """Create an interactive Plotly closing price chart for notebook exploration."""
    _validate_non_empty_df(close_wide, "close_wide")
    fig = px.line(
        close_wide,
        x=close_wide.index,
        y=list(close_wide.columns),
        title="Interactive Historical Closing Prices (INR)",
        labels={"value": "Close Price (INR)", "variable": "Symbol", "Date": "Date"},
    )
    fig.update_layout(hovermode="x unified")
    return fig


def plot_interactive_correlation_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    """Create an interactive Plotly correlation heatmap."""
    _validate_non_empty_df(corr_matrix, "corr_matrix")
    fig = px.imshow(
        corr_matrix.round(3),
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1.0,
        zmax=1.0,
        title="Interactive Daily Return Correlation Heatmap",
    )
    return fig
