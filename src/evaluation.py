"""Alpha signal evaluation and statistical testing module for AlphaForge.

Evaluates predictive power, temporal stability, and cross-signal
independence of alpha signals using forward returns strictly as
evaluation targets (never as signal inputs).

Supports:
    - Spearman Rank IC and Pearson IC
    - Average IC, IC standard deviation, and ICIR
    - Rolling IC time-series analysis
    - Pairwise signal correlation matrix
    - In-sample vs. out-of-sample evaluation splits
    - One-sample t-tests and Benjamini-Hochberg / Bonferroni multiple-testing
      adjustments
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests

logger = logging.getLogger(f"alphaforge.{__name__}")


class EvaluationError(Exception):
    """Raised when alpha evaluation inputs are invalid or insufficient."""


def _validate_wide_panel(df: pd.DataFrame, name: str) -> None:
    """Validate that a wide panel DataFrame is non-empty and DatetimeIndexed."""
    if df is None or df.empty:
        raise EvaluationError(f"{name} must not be empty.")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise EvaluationError(f"{name} must have a DatetimeIndex.")


def compute_forward_returns(
    close_wide: pd.DataFrame,
    horizon: int = 5,
) -> pd.DataFrame:
    """Compute h-day forward returns aligned at signal date t: ``P_{t+h} / P_t - 1``.

    IMPORTANT:
        Forward returns are strictly evaluation targets (labels) and must
        NEVER be used as inputs to signal generation or portfolio decisions.
    """
    _validate_wide_panel(close_wide, "close_wide")
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}.")

    future_prices = close_wide.shift(-horizon)
    fwd = pd.DataFrame(
        np.where(close_wide > 0, (future_prices / close_wide) - 1.0, np.nan),
        index=close_wide.index,
        columns=close_wide.columns,
    )
    return fwd


def compute_ic_series(
    signal_wide: pd.DataFrame,
    forward_returns_wide: pd.DataFrame,
    method: str = "spearman",
    min_assets: int = 3,
) -> pd.Series:
    """Compute the daily cross-sectional Information Coefficient (IC) time series.

    Args:
        signal_wide: Date x Symbol matrix of alpha scores observed at date t.
        forward_returns_wide: Date x Symbol matrix of forward returns from t to t+h.
        method: ``"spearman"`` (rank correlation) or ``"pearson"`` (linear correlation).
        min_assets: Minimum number of valid (signal, forward_return) pairs
            required on a date to compute correlation.

    Returns:
        Datetime-indexed ``pd.Series`` of cross-sectional IC values.
    """
    _validate_wide_panel(signal_wide, "signal_wide")
    _validate_wide_panel(forward_returns_wide, "forward_returns_wide")
    if method not in ("spearman", "pearson"):
        raise ValueError("method must be 'spearman' or 'pearson'.")
    if min_assets < 2:
        raise ValueError("min_assets must be >= 2.")

    common_dates = signal_wide.index.intersection(forward_returns_wide.index)
    common_symbols = signal_wide.columns.intersection(forward_returns_wide.columns)
    if common_dates.empty or len(common_symbols) < min_assets:
        raise EvaluationError(
            "Insufficient overlapping dates or symbols between signal and forward returns."
        )

    sig = signal_wide.loc[common_dates, common_symbols]
    fwd = forward_returns_wide.loc[common_dates, common_symbols]

    ic_values = []
    for dt in common_dates:
        pair = pd.DataFrame({"sig": sig.loc[dt], "fwd": fwd.loc[dt]}).dropna()
        if len(pair) < min_assets:
            ic_values.append(np.nan)
            continue
        if pair["sig"].nunique() < 2 or pair["fwd"].nunique() < 2:
            ic_values.append(np.nan)
            continue
        corr = pair["sig"].corr(pair["fwd"], method=method)
        ic_values.append(float(corr) if pd.notna(corr) else np.nan)

    return pd.Series(ic_values, index=common_dates, name=f"ic_{method}")


def summarize_ic_series(
    ic_series: pd.Series,
    horizon: int = 5,
    trading_days_per_year: int = 252,
) -> Dict[str, float]:
    """Compute summary statistics and one-sample t-test on an IC time series.

    Computes:
        - ``n_periods``: Valid IC observation count
        - ``mean_ic``: Average IC
        - ``ic_std``: Sample standard deviation of IC (``ddof=1``)
        - ``icir``: Information Coefficient Information Ratio (``mean_ic / ic_std``)
        - ``annualized_icir``: ``icir * sqrt(trading_days_per_year / horizon)``
        - ``positive_ic_pct``: Fraction of dates with ``IC > 0``
        - ``t_stat`` & ``p_value``: Two-sided t-test for ``H0: E[IC] = 0``
    """
    valid = ic_series.dropna()
    if len(valid) < 2:
        raise EvaluationError(
            "At least 2 valid IC observations are required for statistical summary."
        )

    mean_ic = float(valid.mean())
    ic_std = float(valid.std(ddof=1))
    icir = mean_ic / ic_std if ic_std > 0 else np.nan
    ann_factor = float(np.sqrt(trading_days_per_year / horizon))
    annualized_icir = icir * ann_factor if pd.notna(icir) else np.nan
    pos_pct = float((valid > 0).mean())

    if ic_std > 0:
        t_stat, p_value = stats.ttest_1samp(valid.to_numpy(dtype=float), popmean=0.0)
        t_stat_val = float(t_stat)
        p_val = float(p_value)
    else:
        t_stat_val = np.nan
        p_val = np.nan

    return {
        "n_periods": int(len(valid)),
        "mean_ic": mean_ic,
        "ic_std": ic_std,
        "icir": float(icir) if pd.notna(icir) else np.nan,
        "annualized_icir": float(annualized_icir) if pd.notna(annualized_icir) else np.nan,
        "positive_ic_pct": pos_pct,
        "t_stat": t_stat_val,
        "p_value": p_val,
    }


def apply_multiple_testing_correction(
    summary_df: pd.DataFrame,
    p_value_col: str = "p_value",
    method: str = "fdr_bh",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Adjust p-values for multiple hypothesis testing across alpha candidates.

    Args:
        summary_df: DataFrame containing raw p-values.
        p_value_col: Name of the raw p-value column.
        method: Correction method supported by ``statsmodels.stats.multitest.multipletests``
            (e.g., ``"fdr_bh"`` for Benjamini-Hochberg or ``"bonferroni"``).
        alpha: Family-wise error rate or false discovery rate threshold.

    Returns:
        Copy of ``summary_df`` with ``p_value_adjusted`` and ``is_significant`` columns.
    """
    if summary_df is None or summary_df.empty:
        raise EvaluationError("summary_df must not be empty.")
    if p_value_col not in summary_df.columns:
        raise EvaluationError(f"Column '{p_value_col}' not found in summary_df.")

    out = summary_df.copy()
    valid_mask = out[p_value_col].notna()
    out["p_value_adjusted"] = np.nan
    out["is_significant"] = False

    if valid_mask.any():
        raw_p = out.loc[valid_mask, p_value_col].to_numpy(dtype=float)
        rejected, p_adj, _, _ = multipletests(raw_p, alpha=alpha, method=method)
        out.loc[valid_mask, "p_value_adjusted"] = p_adj
        out.loc[valid_mask, "is_significant"] = rejected

    return out


def compute_rolling_ic(
    ic_series: pd.Series,
    window: int = 60,
) -> pd.Series:
    """Compute backward-looking rolling average IC over ``window`` periods."""
    if ic_series is None or ic_series.empty:
        raise EvaluationError("ic_series must not be empty.")
    if window <= 1:
        raise ValueError(f"Rolling IC window must be > 1, got {window}.")
    return ic_series.rolling(window=window, min_periods=max(5, window // 3)).mean()


def compute_signal_correlation_matrix(
    signal_panels: Mapping[str, pd.DataFrame],
    method: str = "spearman",
) -> pd.DataFrame:
    """Compute pairwise correlation matrix across alpha signals.

    Stacks each Date x Symbol panel into a unified MultiIndex Series so
    correlations are evaluated on matched ``(Date, Symbol)`` observations.
    """
    if not signal_panels:
        raise EvaluationError("signal_panels must not be empty.")

    stacked_cols = {}
    for name, panel in signal_panels.items():
        _validate_wide_panel(panel, name)
        stacked_cols[name] = panel.stack(future_stack=True)

    combined = pd.DataFrame(stacked_cols)
    return combined.corr(method=method)


def evaluate_alpha_signals(
    signal_panels: Mapping[str, pd.DataFrame],
    close_wide: pd.DataFrame,
    horizon: int = 5,
    split_date: Optional[str] = None,
    min_assets: int = 3,
    correction_method: str = "fdr_bh",
    alpha: float = 0.05,
) -> Tuple[pd.DataFrame, Dict[str, pd.Series]]:
    """Evaluate multiple alpha signals using Spearman & Pearson IC, ICIR, and t-tests.

    When ``split_date`` is provided, evaluates Full Sample, In-Sample (``< split_date``),
    and Out-of-Sample (``>= split_date``) separately to detect overfitting.

    Returns:
        Tuple of ``(evaluation_table_df, spearman_ic_series_dict)``.
    """
    if not signal_panels:
        raise EvaluationError("signal_panels must not be empty.")
    _validate_wide_panel(close_wide, "close_wide")

    fwd_returns = compute_forward_returns(close_wide, horizon=horizon)

    splits: Dict[str, pd.DataFrame] = {"full_sample": fwd_returns}
    if split_date is not None:
        cutoff = pd.Timestamp(split_date)
        splits = {
            "in_sample": fwd_returns.loc[fwd_returns.index < cutoff],
            "out_of_sample": fwd_returns.loc[fwd_returns.index >= cutoff],
        }

    records = []
    full_spearman_series: Dict[str, pd.Series] = {}

    for signal_name, sig_panel in signal_panels.items():
        _validate_wide_panel(sig_panel, signal_name)
        full_spearman = compute_ic_series(
            sig_panel, fwd_returns, method="spearman", min_assets=min_assets
        )
        full_spearman_series[signal_name] = full_spearman

        for sample_name, target_fwd in splits.items():
            if target_fwd.empty:
                logger.warning(
                    "Empty '%s' split for '%s'; skipping.", sample_name, signal_name
                )
                continue

            sp_ic = compute_ic_series(
                sig_panel, target_fwd, method="spearman", min_assets=min_assets
            )
            pe_ic = compute_ic_series(
                sig_panel, target_fwd, method="pearson", min_assets=min_assets
            )

            try:
                sp_stats = summarize_ic_series(sp_ic, horizon=horizon)
                pe_stats = summarize_ic_series(pe_ic, horizon=horizon)
            except EvaluationError as exc:
                logger.warning(
                    "Skipping '%s' (%s): %s", signal_name, sample_name, exc
                )
                continue

            records.append(
                {
                    "signal": signal_name,
                    "sample": sample_name,
                    "horizon_days": horizon,
                    "n_periods": sp_stats["n_periods"],
                    "spearman_mean_ic": sp_stats["mean_ic"],
                    "spearman_ic_std": sp_stats["ic_std"],
                    "spearman_icir": sp_stats["icir"],
                    "annualized_icir": sp_stats["annualized_icir"],
                    "positive_ic_pct": sp_stats["positive_ic_pct"],
                    "pearson_mean_ic": pe_stats["mean_ic"],
                    "t_stat": sp_stats["t_stat"],
                    "p_value": sp_stats["p_value"],
                }
            )

    if not records:
        raise EvaluationError("No signals had sufficient valid IC observations.")

    summary_df = pd.DataFrame(records)
    # Apply multiple-testing correction within each sample split.
    corrected_parts = []
    for _, grp in summary_df.groupby("sample", sort=False):
        corrected_parts.append(
            apply_multiple_testing_correction(
                grp, p_value_col="p_value", method=correction_method, alpha=alpha
            )
        )
    result_df = pd.concat(corrected_parts, ignore_index=True)
    return result_df, full_spearman_series


def rank_alphas(
    evaluation_df: pd.DataFrame,
    sample: str = "out_of_sample",
    sort_by: str = "spearman_icir",
) -> pd.DataFrame:
    """Rank evaluated alpha signals by absolute ICIR or mean IC within a sample."""
    if evaluation_df is None or evaluation_df.empty:
        raise EvaluationError("evaluation_df must not be empty.")

    subset = evaluation_df[evaluation_df["sample"] == sample].copy()
    if subset.empty:
        subset = evaluation_df.copy()

    subset["abs_score"] = subset[sort_by].abs()
    ranked = (
        subset.sort_values("abs_score", ascending=False)
        .drop(columns=["abs_score"])
        .reset_index(drop=True)
    )
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    return ranked


def _save_fig(fig: plt.Figure, output_path: Optional[Path]) -> None:
    """Save figure if output_path is provided."""
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("Saved evaluation figure to '%s'.", output_path)


def plot_ic_comparison(
    evaluation_df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot Mean Spearman IC and ICIR comparison across signals and samples."""
    if evaluation_df is None or evaluation_df.empty:
        raise EvaluationError("evaluation_df must not be empty.")
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.barplot(
        data=evaluation_df, x="signal", y="spearman_mean_ic", hue="sample", ax=axes[0]
    )
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_title("Mean Spearman Rank IC")
    axes[0].set_ylabel("Mean IC")
    axes[0].set_xlabel("Alpha Signal")

    sns.barplot(
        data=evaluation_df, x="signal", y="spearman_icir", hue="sample", ax=axes[1]
    )
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_title("Spearman ICIR (Mean IC / Std IC)")
    axes[1].set_ylabel("ICIR")
    axes[1].set_xlabel("Alpha Signal")

    fig.tight_layout()
    _save_fig(fig, output_path)
    return fig


def plot_rolling_ic(
    ic_series_dict: Mapping[str, pd.Series],
    window: int = 60,
    split_date: Optional[str] = None,
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot rolling average Spearman IC across signals over time."""
    if not ic_series_dict:
        raise EvaluationError("ic_series_dict must not be empty.")
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(12, 5))
    for name, series in ic_series_dict.items():
        rolling = compute_rolling_ic(series, window=window)
        ax.plot(rolling.index, rolling.values, label=name, linewidth=1.3)

    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    if split_date is not None:
        ax.axvline(
            pd.Timestamp(split_date),
            color="crimson",
            linestyle=":",
            linewidth=1.4,
            label=f"IS/OOS Split ({split_date})",
        )
    ax.set_title(f"{window}-Day Rolling Mean Spearman IC")
    ax.set_ylabel("Rolling IC")
    ax.set_xlabel("Date")
    ax.legend(loc="upper right")
    fig.tight_layout()
    _save_fig(fig, output_path)
    return fig


def plot_signal_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot annotated heatmap of pairwise correlations across alpha signals."""
    if corr_matrix is None or corr_matrix.empty:
        raise EvaluationError("corr_matrix must not be empty.")
    sns.set_theme(style="white")

    fig, ax = plt.subplots(figsize=(6.5, 5))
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
    ax.set_title("Cross-Signal Spearman Correlation Matrix")
    fig.tight_layout()
    _save_fig(fig, output_path)
    return fig
