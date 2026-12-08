"""Statistical validation, robustness testing, and bias auditing for AlphaForge.

Provides:
    - Strict chronological Train / Validation / Test splitting
    - Walk-forward & rolling out-of-sample validation (with transaction costs)
    - Moving-block bootstrap confidence intervals for Sharpe & mean return
    - Parameter sensitivity and transaction cost sensitivity sweeps
    - Market-period regime comparison
    - Statistical significance testing with Benjamini-Hochberg FDR correction
    - Overfitting detection (IS vs. OOS Sharpe decay)
    - Programmatic look-ahead bias check and documented bias audit
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.backtest import BacktestSimulationConfig, backtest_alpha_strategy
from src.portfolio import PortfolioConfig
from src.risk_metrics import (
    compute_annualized_return,
    compute_maximum_drawdown,
    compute_sharpe_ratio,
    compute_total_return,
)

logger = logging.getLogger(f"alphaforge.{__name__}")

TRADING_DAYS_PER_YEAR: int = 252


class ValidationError(Exception):
    """Raised when validation splits, inputs, or bias checks fail."""


BIAS_DOCUMENTATION: Dict[str, str] = {
    "look_ahead_bias": (
        "Using future prices/returns in signal calculation or trade execution. "
        "Mitigated via causal rolling windows and execution_lag >= 1, and "
        "verified programmatically by perturbing future data."
    ),
    "survivorship_bias": (
        "Using a fixed universe of 5 currently surviving NSE mega-caps "
        "(RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK) back to 2020 excludes "
        "delisted or underperforming firms, which can overstate historical returns."
    ),
    "data_leakage": (
        "Normalizing, tuning, or selecting features using full-sample statistics "
        "across train and test boundaries. Mitigated by cross-sectional-only "
        "normalization per date and strict chronological splitting."
    ),
    "selection_bias": (
        "Choosing the best-performing strategy on the final test set and "
        "reporting those same test metrics as independent validation. Mitigated "
        "by keeping final test data untouched during parameter exploration."
    ),
    "overfitting": (
        "Fitting noise in the training window that fails out-of-sample. "
        "Monitored via IS-to-OOS Sharpe decay and walk-forward fold consistency."
    ),
    "excessive_parameter_tuning": (
        "Searching large parameter grids until a backtest looks good by chance. "
        "Mitigated by testing sensitivity across coarse grids on validation "
        "data only and applying multiple-testing FDR adjustments."
    ),
}


@dataclass(frozen=True)
class WalkForwardConfig:
    """Configuration for chronological walk-forward validation."""

    train_window: int = 504
    test_window: int = 126
    step_size: int = 126
    anchored: bool = False

    def validate(self) -> None:
        """Validate walk-forward window sizes."""
        if self.train_window < 20 or self.test_window < 10 or self.step_size < 1:
            raise ValueError(
                "train_window >= 20, test_window >= 10, and step_size >= 1 are required."
            )


def split_chronological(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    test_frac: float = 0.20,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a DatetimeIndexed DataFrame into strict chronological Train/Val/Test sets.

    Never shuffles time-series observations. Guarantees:
    ``train.index.max() < val.index.min()`` and ``val.index.max() < test.index.min()``.
    """
    if df is None or df.empty:
        raise ValidationError("Cannot split an empty DataFrame.")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValidationError("DataFrame must have a DatetimeIndex.")
    if not np.isclose(train_frac + val_frac + test_frac, 1.0):
        raise ValueError("train_frac + val_frac + test_frac must equal 1.0.")
    if min(train_frac, val_frac, test_frac) <= 0.0:
        raise ValueError("All split fractions must be strictly positive.")

    ordered = df.sort_index()
    n = len(ordered)
    if n < 10:
        raise ValidationError("At least 10 observations are required for a 3-way split.")

    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))

    train_df = ordered.iloc[:i_train]
    val_df = ordered.iloc[i_train:i_val]
    test_df = ordered.iloc[i_val:]

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValidationError("One or more chronological splits are empty.")
    if not (
        train_df.index.max() < val_df.index.min()
        and val_df.index.max() < test_df.index.min()
    ):
        raise ValidationError("Chronological ordering violated across splits.")

    return train_df, val_df, test_df


def check_no_lookahead_leakage(
    signal_fn: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame],
    close_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
    cutoff_idx: int,
    perturbation_factor: float = 3.0,
) -> bool:
    """Verify programmatically that perturbing future prices/returns after ``cutoff_idx``
    does not alter signals computed on or before ``cutoff_idx``.

    Raises:
        ValidationError: If any signal value on or before ``cutoff_idx`` changes.
    """
    if cutoff_idx < 1 or cutoff_idx >= len(close_wide) - 1:
        raise ValueError("cutoff_idx must leave at least 1 future observation.")

    base_sig = signal_fn(close_wide, returns_wide).iloc[: cutoff_idx + 1]

    perturbed_close = close_wide.copy()
    perturbed_close.iloc[cutoff_idx + 1 :] = (
        perturbed_close.iloc[cutoff_idx + 1 :] * perturbation_factor
    )
    perturbed_returns = returns_wide.copy()
    perturbed_returns.iloc[cutoff_idx + 1 :] = (
        perturbed_close.pct_change(fill_method=None).iloc[cutoff_idx + 1 :]
    )

    test_sig = signal_fn(perturbed_close, perturbed_returns).iloc[: cutoff_idx + 1]

    try:
        pd.testing.assert_frame_equal(base_sig, test_sig, check_exact=False, rtol=1e-12)
    except AssertionError as exc:
        raise ValidationError(
            f"Look-ahead bias detected at cutoff_idx={cutoff_idx}: {exc}"
        ) from exc

    return True


def run_walk_forward_validation(
    strategy_name: str,
    signal_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
    wf_config: Optional[WalkForwardConfig] = None,
    portfolio_config: Optional[PortfolioConfig] = None,
    backtest_config: Optional[BacktestSimulationConfig] = None,
) -> pd.DataFrame:
    """Run chronological walk-forward validation with transaction costs.

    In each fold, evaluates the training window (IS) and subsequent unseen
    test window (OOS) separately without using future test data.
    """
    wf = wf_config or WalkForwardConfig()
    wf.validate()
    p_cfg = portfolio_config or PortfolioConfig()
    b_cfg = backtest_config or BacktestSimulationConfig()

    common_dates = signal_wide.index.intersection(returns_wide.index).sort_values()
    n = len(common_dates)
    if n < wf.train_window + wf.test_window:
        raise ValidationError(
            f"Insufficient dates ({n}) for train_window={wf.train_window} + "
            f"test_window={wf.test_window}."
        )

    folds = []
    fold_id = 1
    start_test = wf.train_window
    while start_test + wf.test_window <= n:
        train_start = 0 if wf.anchored else start_test - wf.train_window
        train_dates = common_dates[train_start:start_test]
        test_dates = common_dates[start_test : start_test + wf.test_window]

        bt_train = backtest_alpha_strategy(
            f"{strategy_name}_fold{fold_id}_is",
            signal_wide.loc[train_dates],
            returns_wide.loc[train_dates],
            portfolio_config=p_cfg,
            backtest_config=b_cfg,
        )
        bt_test = backtest_alpha_strategy(
            f"{strategy_name}_fold{fold_id}_oos",
            signal_wide.loc[test_dates],
            returns_wide.loc[test_dates],
            portfolio_config=p_cfg,
            backtest_config=b_cfg,
        )

        is_sharpe = compute_sharpe_ratio(
            bt_train.daily_net_returns, b_cfg.risk_free_rate_annual
        )
        oos_sharpe = compute_sharpe_ratio(
            bt_test.daily_net_returns, b_cfg.risk_free_rate_annual
        )
        oos_cagr = compute_annualized_return(bt_test.daily_net_returns)
        oos_mdd = compute_maximum_drawdown(bt_test.daily_net_returns)

        folds.append(
            {
                "strategy": strategy_name,
                "fold": fold_id,
                "train_start": train_dates.min(),
                "train_end": train_dates.max(),
                "test_start": test_dates.min(),
                "test_end": test_dates.max(),
                "is_sharpe": is_sharpe,
                "oos_sharpe": oos_sharpe,
                "oos_cagr": oos_cagr,
                "oos_max_drawdown": oos_mdd,
                "oos_total_return": compute_total_return(bt_test.daily_net_returns),
            }
        )
        fold_id += 1
        start_test += wf.step_size

    return pd.DataFrame(folds)


def bootstrap_confidence_interval(
    returns: pd.Series,
    n_bootstrap: int = 1000,
    block_size: int = 5,
    confidence_level: float = 0.95,
    risk_free_rate_annual: float = 0.065,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute moving-block bootstrap confidence intervals for annualized Sharpe and mean return."""
    cleaned = pd.to_numeric(returns, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(cleaned)
    if n < max(10, block_size):
        raise ValidationError("Insufficient observations for block bootstrap.")
    if n_bootstrap < 50:
        raise ValueError("n_bootstrap must be >= 50.")

    rng = np.random.default_rng(seed)
    rf_daily = risk_free_rate_annual / TRADING_DAYS_PER_YEAR
    sqrt_td = float(np.sqrt(TRADING_DAYS_PER_YEAR))

    n_blocks = int(np.ceil(n / block_size))
    max_start = n - block_size

    boot_sharpes = []
    boot_ann_means = []

    for _ in range(n_bootstrap):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        sample = np.concatenate([cleaned[s : s + block_size] for s in starts])[:n]
        excess = sample - rf_daily
        std = float(np.std(excess, ddof=1))
        boot_ann_means.append(float(np.mean(sample) * TRADING_DAYS_PER_YEAR))
        if std > 0:
            boot_sharpes.append(float((np.mean(excess) / std) * sqrt_td))

    alpha = 1.0 - confidence_level
    low_q = (alpha / 2.0) * 100.0
    high_q = (1.0 - alpha / 2.0) * 100.0

    return {
        "sharpe_ci_low": float(np.percentile(boot_sharpes, low_q)) if boot_sharpes else np.nan,
        "sharpe_ci_high": float(np.percentile(boot_sharpes, high_q)) if boot_sharpes else np.nan,
        "ann_mean_ci_low": float(np.percentile(boot_ann_means, low_q)),
        "ann_mean_ci_high": float(np.percentile(boot_ann_means, high_q)),
    }


def run_parameter_sensitivity(
    strategy_name: str,
    signal_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
    top_n_grid: Sequence[int] = (1, 2, 3),
    rebalance_grid: Sequence[str] = ("D", "W", "ME"),
    max_weight: float = 0.50,
    backtest_config: Optional[BacktestSimulationConfig] = None,
) -> pd.DataFrame:
    """Evaluate parameter sensitivity on training/validation data (never final test)."""
    b_cfg = backtest_config or BacktestSimulationConfig()
    rows = []
    for top_n in top_n_grid:
        for freq in rebalance_grid:
            p_cfg = PortfolioConfig(
                top_n=top_n,
                max_weight=max_weight,
                rebalance_freq=freq,
                execution_lag=1,
            )
            bt = backtest_alpha_strategy(
                f"{strategy_name}_n{top_n}_{freq}",
                signal_wide,
                returns_wide,
                portfolio_config=p_cfg,
                backtest_config=b_cfg,
            )
            rows.append(
                {
                    "strategy": strategy_name,
                    "top_n": top_n,
                    "rebalance_freq": freq,
                    "net_sharpe": bt.summary["net_sharpe"],
                    "total_net_return": bt.summary["total_net_return"],
                    "max_drawdown": bt.summary["max_drawdown"],
                    "annualized_turnover": bt.summary["annualized_turnover"],
                }
            )
    return pd.DataFrame(rows)


def run_transaction_cost_sensitivity(
    strategy_name: str,
    signal_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
    cost_bps_grid: Sequence[float] = (0.0, 5.0, 10.0, 15.0, 25.0, 40.0),
    portfolio_config: Optional[PortfolioConfig] = None,
    initial_capital: float = 1_000_000.0,
    risk_free_rate_annual: float = 0.065,
) -> pd.DataFrame:
    """Evaluate how strategy net performance degrades across transaction cost levels."""
    p_cfg = portfolio_config or PortfolioConfig()
    rows = []
    for total_bps in cost_bps_grid:
        b_cfg = BacktestSimulationConfig(
            initial_capital=initial_capital,
            transaction_cost_bps=float(total_bps),
            slippage_bps=0.0,
            risk_free_rate_annual=risk_free_rate_annual,
        )
        bt = backtest_alpha_strategy(
            f"{strategy_name}_{total_bps}bps",
            signal_wide,
            returns_wide,
            portfolio_config=p_cfg,
            backtest_config=b_cfg,
        )
        rows.append(
            {
                "strategy": strategy_name,
                "total_cost_bps": float(total_bps),
                "total_net_return": bt.summary["total_net_return"],
                "annualized_net_return": bt.summary["annualized_net_return"],
                "net_sharpe": bt.summary["net_sharpe"],
                "max_drawdown": bt.summary["max_drawdown"],
            }
        )
    return pd.DataFrame(rows)


def evaluate_market_periods(
    strategy_name: str,
    signal_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
    periods: Mapping[str, Tuple[str, str]],
    portfolio_config: Optional[PortfolioConfig] = None,
    backtest_config: Optional[BacktestSimulationConfig] = None,
) -> pd.DataFrame:
    """Compare after-cost strategy performance across distinct historical regimes."""
    p_cfg = portfolio_config or PortfolioConfig()
    b_cfg = backtest_config or BacktestSimulationConfig()
    rows = []
    for label, (start_dt, end_dt) in periods.items():
        sig_slice = signal_wide.loc[start_dt:end_dt]
        ret_slice = returns_wide.loc[start_dt:end_dt]
        if sig_slice.empty or ret_slice.empty:
            continue
        bt = backtest_alpha_strategy(
            f"{strategy_name}_{label}",
            sig_slice,
            ret_slice,
            portfolio_config=p_cfg,
            backtest_config=b_cfg,
        )
        rows.append(
            {
                "strategy": strategy_name,
                "period": label,
                "start_date": sig_slice.index.min().strftime("%Y-%m-%d"),
                "end_date": sig_slice.index.max().strftime("%Y-%m-%d"),
                "total_net_return": bt.summary["total_net_return"],
                "annualized_net_return": bt.summary["annualized_net_return"],
                "net_sharpe": bt.summary["net_sharpe"],
                "max_drawdown": bt.summary["max_drawdown"],
            }
        )
    return pd.DataFrame(rows)


def detect_overfitting_metrics(
    is_sharpe: float,
    oos_sharpe: float,
) -> Dict[str, float | bool]:
    """Quantify IS-to-OOS Sharpe decay and flag potential overfitting."""
    if pd.isna(is_sharpe) or pd.isna(oos_sharpe):
        return {"sharpe_gap": np.nan, "sharpe_decay_ratio": np.nan, "overfit_flag": False}

    gap = float(is_sharpe - oos_sharpe)
    decay = float(gap / abs(is_sharpe)) if abs(is_sharpe) > 1e-8 else np.nan
    overfit_flag = bool((is_sharpe > 0.3 and oos_sharpe < 0.0) or (pd.notna(decay) and decay > 0.5))
    return {
        "sharpe_gap": gap,
        "sharpe_decay_ratio": decay,
        "overfit_flag": overfit_flag,
    }


def generate_validation_report(
    signal_panels: Mapping[str, pd.DataFrame],
    returns_wide: pd.DataFrame,
    portfolio_config: Optional[PortfolioConfig] = None,
    backtest_config: Optional[BacktestSimulationConfig] = None,
    wf_config: Optional[WalkForwardConfig] = None,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Generate a comprehensive statistical validation report for every alpha strategy."""
    p_cfg = portfolio_config or PortfolioConfig()
    b_cfg = backtest_config or BacktestSimulationConfig()
    wf_cfg = wf_config or WalkForwardConfig()

    train_ret, val_ret, test_ret = split_chronological(returns_wide)
    is_end = val_ret.index.max()
    oos_start = test_ret.index.min()

    rows = []
    raw_pvals = []

    for name, sig in signal_panels.items():
        sig_is = sig.loc[:is_end]
        ret_is = returns_wide.loc[:is_end]
        sig_oos = sig.loc[oos_start:]
        ret_oos = returns_wide.loc[oos_start:]

        bt_is = backtest_alpha_strategy(f"{name}_is", sig_is, ret_is, p_cfg, b_cfg)
        bt_oos = backtest_alpha_strategy(f"{name}_oos", sig_oos, ret_oos, p_cfg, b_cfg)

        is_sharpe = bt_is.summary["net_sharpe"]
        oos_sharpe = bt_oos.summary["net_sharpe"]
        overfit = detect_overfitting_metrics(is_sharpe, oos_sharpe)

        wf_df = run_walk_forward_validation(
            name, sig, returns_wide, wf_config=wf_cfg, portfolio_config=p_cfg, backtest_config=b_cfg
        )
        wf_oos_sharpe_mean = float(wf_df["oos_sharpe"].mean())
        wf_positive_folds_pct = float((wf_df["oos_sharpe"] > 0).mean())

        boot = bootstrap_confidence_interval(
            bt_oos.daily_net_returns,
            risk_free_rate_annual=b_cfg.risk_free_rate_annual,
        )

        rf_daily = b_cfg.risk_free_rate_annual / TRADING_DAYS_PER_YEAR
        excess_oos = bt_oos.daily_net_returns - rf_daily
        _, p_val = stats.ttest_1samp(excess_oos.to_numpy(dtype=float), popmean=0.0)
        raw_pvals.append(float(p_val))

        rows.append(
            {
                "strategy": name,
                "is_net_sharpe": is_sharpe,
                "oos_net_sharpe": oos_sharpe,
                "oos_total_net_return": bt_oos.summary["total_net_return"],
                "oos_max_drawdown": bt_oos.summary["max_drawdown"],
                "sharpe_decay_ratio": overfit["sharpe_decay_ratio"],
                "overfit_flag": overfit["overfit_flag"],
                "wf_mean_oos_sharpe": wf_oos_sharpe_mean,
                "wf_positive_folds_pct": wf_positive_folds_pct,
                "oos_sharpe_ci95_low": boot["sharpe_ci_low"],
                "oos_sharpe_ci95_high": boot["sharpe_ci_high"],
                "oos_p_value": float(p_val),
            }
        )

    report_df = pd.DataFrame(rows)
    if raw_pvals:
        rejected, adj_p, _, _ = multipletests(raw_pvals, alpha=0.05, method="fdr_bh")
        report_df["oos_p_value_fdr"] = adj_p
        report_df["oos_significant_fdr"] = rejected

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report_df.to_csv(output_path, index=False)
        logger.info("Saved statistical validation report to '%s'.", output_path)

    return report_df
