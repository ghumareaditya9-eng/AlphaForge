"""Quantitative alpha signal generation module for AlphaForge.

Implements three independent, strictly causal (look-ahead-free) equity
alpha signals for systematic cross-sectional research:
    1. Momentum Signal (5d, 20d, 60d price momentum)
    2. Mean Reversion Signal (20d moving average, rolling std, price Z-score)
    3. Low Volatility Signal (20d & 60d rolling volatility, cross-sectional rank)

Signal generation is strictly decoupled from portfolio construction and
backtest execution.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(f"alphaforge.{__name__}")

TRADING_DAYS_PER_YEAR: int = 252
DEFAULT_MOMENTUM_WINDOWS: Tuple[int, ...] = (5, 20, 60)
DEFAULT_MEAN_REVERSION_WINDOW: int = 20
DEFAULT_VOL_WINDOWS: Tuple[int, int] = (20, 60)


class AlphaSignalError(Exception):
    """Raised when alpha signal inputs are empty, malformed, or invalid."""


@dataclass(frozen=True)
class SignalSpec:
    """Metadata documenting the economic hypothesis and properties of an alpha."""

    name: str
    hypothesis: str
    formula: str
    inputs: str
    interpretation: str
    limitations: str


SIGNAL_SPECS: Dict[str, SignalSpec] = {
    "momentum": SignalSpec(
        name="Momentum Signal",
        hypothesis=(
            "Stocks with relatively strong recent returns may continue to outperform "
            "in the following period due to behavioral underreaction and institutional "
            "flow persistence."
        ),
        formula="M_{i,t}^{(k)} = P_{i,t} / P_{i,t-k} - 1 for k in {5, 20, 60}",
        inputs="Adjusted/clean daily Close prices P_{i,t} up to date t.",
        interpretation="Higher cross-sectional score indicates stronger relative recent return.",
        limitations=(
            "Vulnerable to sharp momentum crashes during market reversals; 5d horizon "
            "can suffer from short-term bid-ask bounce / reversal."
        ),
    ),
    "mean_reversion": SignalSpec(
        name="Mean Reversion Signal",
        hypothesis=(
            "Stocks that move significantly away from their recent average price may "
            "subsequently move towards their historical average as temporary liquidity "
            "or sentiment imbalances normalize."
        ),
        formula=(
            "Z_{i,t} = (P_{i,t} - MA_{20}(P_{i,t})) / SD_{20}(P_{i,t}); "
            "MR_{i,t} = -Z_{i,t}"
        ),
        inputs="Clean daily Close prices P_{i,t} over a 20-day causal window.",
        interpretation=(
            "Positive MR_{i,t} indicates price is below its 20-day mean (oversold); "
            "negative indicates price is above its 20-day mean (overbought)."
        ),
        limitations=(
            "Fails during structural trend breaks, earnings regime shifts, or "
            "distressed selloffs where prices do not revert."
        ),
    ),
    "low_volatility": SignalSpec(
        name="Low Volatility Signal",
        hypothesis=(
            "Stocks with lower historical volatility may exhibit different "
            "risk-adjusted performance characteristics (empirical low-volatility "
            "effect / defensive equity premium)."
        ),
        formula=(
            "sigma_{i,t}^{(k)} = sqrt(252) * std(r_{i,t-k+1:t}); "
            "LowVol_{i,t} = Rank_cs(-sigma_{i,t}^{(60)})"
        ),
        inputs="Clean daily percentage returns r_{i,t} over 20d and 60d causal windows.",
        interpretation=(
            "Higher rank score corresponds to lower realized historical volatility "
            "relative to peers on date t."
        ),
        limitations=(
            "Backward-looking volatility lags sudden regime spikes and can induce "
            "sector concentration in defensive industries."
        ),
    ),
}


def _validate_price_panel(close_wide: pd.DataFrame) -> None:
    """Validate that a wide price DataFrame is non-empty and DatetimeIndexed."""
    if close_wide is None or close_wide.empty:
        raise AlphaSignalError("close_wide DataFrame must not be empty.")
    if not isinstance(close_wide.index, pd.DatetimeIndex):
        raise AlphaSignalError("close_wide must have a DatetimeIndex.")


def _validate_returns_panel(returns_wide: pd.DataFrame) -> None:
    """Validate that a wide returns DataFrame is non-empty and DatetimeIndexed."""
    if returns_wide is None or returns_wide.empty:
        raise AlphaSignalError("returns_wide DataFrame must not be empty.")
    if not isinstance(returns_wide.index, pd.DatetimeIndex):
        raise AlphaSignalError("returns_wide must have a DatetimeIndex.")


def cross_sectional_zscore(signal_wide: pd.DataFrame) -> pd.DataFrame:
    """Standardize a wide signal matrix cross-sectionally at each date t.

    Computes ``(x_{i,t} - mean_t) / std_t`` across symbols for each row ``t``
    using sample std (``ddof=1``). Dates with fewer than 2 valid observations or
    zero cross-sectional dispersion produce ``NaN`` rather than ``inf``.
    """
    if signal_wide is None or signal_wide.empty:
        raise AlphaSignalError("Cannot normalize an empty signal DataFrame.")

    cs_mean = signal_wide.mean(axis=1)
    cs_std = signal_wide.std(axis=1, ddof=1).replace(0.0, np.nan)
    return signal_wide.sub(cs_mean, axis=0).div(cs_std, axis=0)


def cross_sectional_rank(
    signal_wide: pd.DataFrame,
    ascending: bool = True,
    center: bool = True,
) -> pd.DataFrame:
    """Compute cross-sectional percentile ranks at each date t.

    Args:
        signal_wide: Date x Symbol signal matrix.
        ascending: If True, larger raw values get higher ranks.
        center: If True, shifts ranks from ``(0, 1]`` to ``[-0.5, 0.5]`` by
            subtracting the per-date mean rank.
    """
    if signal_wide is None or signal_wide.empty:
        raise AlphaSignalError("Cannot rank an empty signal DataFrame.")

    ranked = signal_wide.rank(axis=1, ascending=ascending, pct=True)
    # Require at least 2 valid cross-sectional assets on a date for meaningful rank.
    valid_counts = signal_wide.notna().sum(axis=1)
    ranked = ranked.where(valid_counts >= 2, other=np.nan)
    if center:
        ranked = ranked.sub(ranked.mean(axis=1), axis=0)
    return ranked


def compute_momentum_features(
    close_wide: pd.DataFrame,
    windows: Sequence[int] = DEFAULT_MOMENTUM_WINDOWS,
) -> Dict[str, pd.DataFrame]:
    """Compute causal k-day price momentum and composite cross-sectional signal.

    Formula:
        ``M_{i,t}^{(k)} = P_{i,t} / P_{i,t-k} - 1``

    Returns:
        Dictionary with keys ``momentum_{k}d`` for each window plus
        ``momentum_signal`` (cross-sectional z-score of 20d momentum, or mean
        of standardized horizons if multiple windows are present).
    """
    _validate_price_panel(close_wide)
    if not windows:
        raise ValueError("windows must not be empty.")

    features: Dict[str, pd.DataFrame] = {}
    z_panels = []
    for window in windows:
        if window <= 0:
            raise ValueError(f"Momentum window must be positive, got {window}.")
        shifted = close_wide.shift(window)
        mom = pd.DataFrame(
            np.where(shifted > 0, (close_wide / shifted) - 1.0, np.nan),
            index=close_wide.index,
            columns=close_wide.columns,
        )
        key = f"momentum_{window}d"
        features[key] = mom
        z_panels.append(cross_sectional_zscore(mom))

    # Composite momentum signal: average of available cross-sectional z-scores.
    stacked = pd.concat(z_panels, keys=range(len(z_panels)))
    composite = stacked.groupby(level=1).mean()
    features["momentum_signal"] = cross_sectional_zscore(composite)
    return features


def compute_mean_reversion_features(
    close_wide: pd.DataFrame,
    window: int = DEFAULT_MEAN_REVERSION_WINDOW,
) -> Dict[str, pd.DataFrame]:
    """Compute 20-day moving average, rolling std, price Z-score, and mean reversion signal.

    Formula:
        ``Z_{i,t} = (P_{i,t} - MA_{w}(P_{i,t})) / SD_{w}(P_{i,t})``
        ``MR_{i,t} = -Z_{i,t}``

    Returns:
        Dictionary with ``ma_{window}d``, ``rolling_std_{window}d``,
        ``price_zscore_{window}d``, ``mean_reversion_raw``, and
        ``mean_reversion_signal`` (cross-sectionally z-scored).
    """
    _validate_price_panel(close_wide)
    if window <= 1:
        raise ValueError(f"Mean reversion window must be > 1, got {window}.")

    ma = close_wide.rolling(window=window, min_periods=window).mean()
    rolling_std = close_wide.rolling(window=window, min_periods=window).std(ddof=1)
    safe_std = rolling_std.replace(0.0, np.nan)

    price_z = (close_wide - ma) / safe_std
    mr_raw = -price_z

    return {
        f"ma_{window}d": ma,
        f"rolling_std_{window}d": rolling_std,
        f"price_zscore_{window}d": price_z,
        "mean_reversion_raw": mr_raw,
        "mean_reversion_signal": cross_sectional_zscore(mr_raw),
    }


def compute_low_volatility_features(
    returns_wide: pd.DataFrame,
    short_window: int = DEFAULT_VOL_WINDOWS[0],
    long_window: int = DEFAULT_VOL_WINDOWS[1],
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> Dict[str, pd.DataFrame]:
    """Compute 20d & 60d rolling annualized volatility and low-volatility rank signal.

    Formula:
        ``sigma_{i,t}^{(k)} = sqrt(252) * std(r_{i,t-k+1:t})``
        ``low_vol_signal = Rank_cs(-sigma_{i,t}^{(60)})`` (centered in [-0.5, 0.5])

    Lower historical volatility receives a higher positive signal score.
    """
    _validate_returns_panel(returns_wide)
    if short_window <= 1 or long_window <= 1:
        raise ValueError("Volatility windows must be > 1.")
    if trading_days_per_year <= 0:
        raise ValueError("trading_days_per_year must be positive.")

    sqrt_td = float(np.sqrt(trading_days_per_year))
    vol_short = (
        returns_wide.rolling(window=short_window, min_periods=short_window).std(ddof=1)
        * sqrt_td
    )
    vol_long = (
        returns_wide.rolling(window=long_window, min_periods=long_window).std(ddof=1)
        * sqrt_td
    )

    # Negate volatility so lower volatility ranks highest.
    low_vol_rank = cross_sectional_rank(-vol_long, ascending=True, center=True)

    return {
        f"volatility_{short_window}d": vol_short,
        f"volatility_{long_window}d": vol_long,
        "low_volatility_signal": low_vol_rank,
    }


def generate_all_alpha_signals(
    close_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
) -> pd.DataFrame:
    """Generate all three alpha signals and supporting features in tidy long format.

    Args:
        close_wide: Date-indexed wide DataFrame of clean Close prices.
        returns_wide: Date-indexed wide DataFrame of daily percentage returns.

    Returns:
        Long-format DataFrame indexed by ``["Date", "Symbol"]`` (as columns)
        containing all intermediate alpha metrics and normalized signals.
    """
    _validate_price_panel(close_wide)
    _validate_returns_panel(returns_wide)

    mom = compute_momentum_features(close_wide)
    mr = compute_mean_reversion_features(close_wide)
    lv = compute_low_volatility_features(returns_wide)

    all_panels: Dict[str, pd.DataFrame] = {**mom, **mr, **lv}

    long_series = []
    for name, panel in all_panels.items():
        stacked = panel.stack(future_stack=True)
        stacked.name = name
        long_series.append(stacked)

    combined = pd.concat(long_series, axis=1).reset_index()
    cols = list(combined.columns)
    cols[0] = "Date"
    cols[1] = "Symbol"
    combined.columns = cols

    combined = combined.sort_values(["Date", "Symbol"]).reset_index(drop=True)
    logger.info(
        "Generated alpha signals panel: %d rows, %d columns.",
        len(combined),
        len(combined.columns),
    )
    return combined


def save_alpha_signals(
    signals_df: pd.DataFrame,
    output_dir: Path,
    filename: str = "alpha_signals.csv",
) -> Path:
    """Persist generated alpha signals DataFrame to ``data/processed/``."""
    if signals_df is None or signals_df.empty:
        raise AlphaSignalError("Cannot save empty alpha signals DataFrame.")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / filename
    signals_df.to_csv(out_path, index=False)
    logger.info("Saved %d alpha signal rows to '%s'.", len(signals_df), out_path)
    return out_path
