"""Unit tests for src.validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.alpha_signals import (
    compute_low_volatility_features,
    compute_mean_reversion_features,
    compute_momentum_features,
)
from src.backtest import BacktestSimulationConfig
from src.portfolio import PortfolioConfig
from src.validation import (
    BIAS_DOCUMENTATION,
    ValidationError,
    WalkForwardConfig,
    bootstrap_confidence_interval,
    check_no_lookahead_leakage,
    detect_overfitting_metrics,
    evaluate_market_periods,
    run_parameter_sensitivity,
    run_transaction_cost_sensitivity,
    run_walk_forward_validation,
    split_chronological,
)


def _make_market_panels(n_days: int = 120) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create deterministic price and return panels for 4 synthetic stocks."""
    dates = pd.bdate_range("2023-01-01", periods=n_days)
    rng = np.random.default_rng(7)
    rets = pd.DataFrame(
        rng.normal(0.0005, 0.015, size=(n_days, 4)),
        index=dates,
        columns=["A", "B", "C", "D"],
    )
    prices = 100.0 * (1.0 + rets).cumprod()
    return prices, rets


def test_chronological_split_ordering_and_validation() -> None:
    """Verify strict chronological train < val < test separation without shuffling."""
    _, rets = _make_market_panels(100)
    train_df, val_df, test_df = split_chronological(rets, 0.60, 0.20, 0.20)

    assert len(train_df) == 60
    assert len(val_df) == 20
    assert len(test_df) == 20
    assert train_df.index.max() < val_df.index.min()
    assert val_df.index.max() < test_df.index.min()

    with pytest.raises(ValueError, match="must equal 1.0"):
        split_chronological(rets, 0.5, 0.2, 0.2)


def test_no_lookahead_bias_in_alpha_signals() -> None:
    """Verify causal alpha signals have zero future leakage and leaky signals are caught."""
    prices, rets = _make_market_panels(100)

    assert check_no_lookahead_leakage(
        lambda p, r: compute_momentum_features(p)["momentum_signal"],
        prices,
        rets,
        cutoff_idx=70,
    )
    assert check_no_lookahead_leakage(
        lambda p, r: compute_mean_reversion_features(p)["mean_reversion_signal"],
        prices,
        rets,
        cutoff_idx=70,
    )
    assert check_no_lookahead_leakage(
        lambda p, r: compute_low_volatility_features(r)["low_volatility_signal"],
        prices,
        rets,
        cutoff_idx=70,
    )

    # A deliberately leaky signal using shift(-1) must be flagged.
    with pytest.raises(ValidationError, match="Look-ahead bias detected"):
        check_no_lookahead_leakage(
            lambda p, r: p.shift(-1),
            prices,
            rets,
            cutoff_idx=70,
        )


def test_walk_forward_bootstrap_and_sensitivities() -> None:
    """Verify walk-forward chronological folds, bootstrap CI, and sensitivity sweeps."""
    prices, rets = _make_market_panels(140)
    sig = compute_momentum_features(prices)["momentum_signal"]

    wf_cfg = WalkForwardConfig(train_window=60, test_window=30, step_size=30)
    p_cfg = PortfolioConfig(top_n=2, max_weight=0.50, rebalance_freq="W", execution_lag=1)
    b_cfg = BacktestSimulationConfig(transaction_cost_bps=10.0, slippage_bps=5.0)

    wf_df = run_walk_forward_validation(
        "momentum", sig, rets, wf_config=wf_cfg, portfolio_config=p_cfg, backtest_config=b_cfg
    )
    assert len(wf_df) >= 2
    assert (wf_df["train_end"] < wf_df["test_start"]).all()

    ci = bootstrap_confidence_interval(rets["A"], n_bootstrap=100, block_size=5)
    assert ci["sharpe_ci_low"] <= ci["sharpe_ci_high"]
    assert ci["ann_mean_ci_low"] <= ci["ann_mean_ci_high"]

    cost_df = run_transaction_cost_sensitivity(
        "momentum", sig, rets, cost_bps_grid=(0.0, 20.0), portfolio_config=p_cfg
    )
    assert cost_df.iloc[0]["total_net_return"] >= cost_df.iloc[1]["total_net_return"]

    param_df = run_parameter_sensitivity(
        "momentum", sig, rets, top_n_grid=(1, 2), rebalance_grid=("W",)
    )
    assert len(param_df) == 2

    periods_df = evaluate_market_periods(
        "momentum",
        sig,
        rets,
        periods={"H1": ("2023-01-01", "2023-04-01")},
        portfolio_config=p_cfg,
        backtest_config=b_cfg,
    )
    assert len(periods_df) == 1


def test_overfitting_detection_and_bias_docs() -> None:
    """Verify Sharpe decay flagging and bias documentation completeness."""
    overfit = detect_overfitting_metrics(is_sharpe=1.5, oos_sharpe=-0.2)
    assert overfit["overfit_flag"] is True

    stable = detect_overfitting_metrics(is_sharpe=1.0, oos_sharpe=0.9)
    assert stable["overfit_flag"] is False

    expected_biases = {
        "look_ahead_bias",
        "survivorship_bias",
        "data_leakage",
        "selection_bias",
        "overfitting",
        "excessive_parameter_tuning",
    }
    assert expected_biases.issubset(set(BIAS_DOCUMENTATION.keys()))
