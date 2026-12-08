"""Unit tests for src.backtest."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from src.backtest import (
    BacktestError,
    BacktestSimulationConfig,
    backtest_alpha_strategy,
    compare_backtests,
    compute_drawdown_series,
    plot_equity_and_drawdown,
    run_backtest,
)
from src.portfolio import PortfolioConfig


def test_transaction_costs_slippage_and_net_returns() -> None:
    """Verify exact traded-notional cost, slippage, and net return accounting."""
    dates = pd.bdate_range("2024-01-01", periods=3)
    weights = pd.DataFrame(
        {"A": [1.0, 1.0, 0.0], "B": [0.0, 0.0, 1.0]},
        index=dates,
    )
    returns = pd.DataFrame(
        {"A": [0.02, 0.01, 0.00], "B": [0.00, 0.00, 0.03]},
        index=dates,
    )
    cfg = BacktestSimulationConfig(
        initial_capital=1_000_000.0,
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
    )

    res = run_backtest(weights, returns, config=cfg, strategy_name="exact_cost")

    # Day 0: enter 1.0 in A from 0.0 -> traded_notional = 1.0, cost = 0.0015.
    assert res.turnover.iloc[0] == pytest.approx(0.5)
    assert res.transaction_costs.iloc[0] == pytest.approx(0.0015)
    assert res.daily_gross_returns.iloc[0] == pytest.approx(0.02)
    assert res.daily_net_returns.iloc[0] == pytest.approx(0.02 - 0.0015)

    # Day 1: still 100% A, drifted weight is still 1.0 -> zero turnover, zero cost.
    assert res.turnover.iloc[1] == pytest.approx(0.0)
    assert res.transaction_costs.iloc[1] == pytest.approx(0.0)
    assert res.daily_net_returns.iloc[1] == pytest.approx(0.01)

    # Day 2: switch 100% A -> 100% B -> traded_notional = 2.0, cost = 0.0030.
    assert res.turnover.iloc[2] == pytest.approx(1.0)
    assert res.transaction_costs.iloc[2] == pytest.approx(0.0030)
    assert res.daily_net_returns.iloc[2] == pytest.approx(0.03 - 0.0030)


def test_timing_alignment_and_rebalancing_no_lookahead() -> None:
    """Verify signal at t only executes at t + execution_lag in backtest_alpha_strategy."""
    dates = pd.bdate_range("2024-01-01", periods=5)
    signals = pd.DataFrame(
        {"A": [10.0, 10.0, 1.0, 1.0, 1.0], "B": [1.0, 1.0, 10.0, 10.0, 10.0]},
        index=dates,
    )
    returns = pd.DataFrame(
        {"A": [0.01, 0.01, 0.01, 0.01, 0.01], "B": [0.05, 0.05, 0.05, 0.05, 0.05]},
        index=dates,
    )
    p_cfg = PortfolioConfig(top_n=1, max_weight=1.0, rebalance_freq="D", execution_lag=1)
    b_cfg = BacktestSimulationConfig(
        initial_capital=100_000.0, transaction_cost_bps=0.0, slippage_bps=0.0
    )

    res = backtest_alpha_strategy(
        "lag_test", signals, returns, portfolio_config=p_cfg, backtest_config=b_cfg
    )
    # Day 2 still holds A (signal flipped on day 2, executes on day 3).
    assert res.weights.iloc[2]["A"] == pytest.approx(1.0)
    assert res.daily_net_returns.iloc[2] == pytest.approx(0.01)
    # Day 3 switches to B and earns 0.05.
    assert res.weights.iloc[3]["B"] == pytest.approx(1.0)
    assert res.daily_net_returns.iloc[3] == pytest.approx(0.05)


def test_drawdown_benchmark_and_missing_returns(tmp_path: Path) -> None:
    """Verify drawdown curve, NaN return safety, comparison table, and plots."""
    equity = pd.Series(
        [100.0, 120.0, 90.0, 108.0, 125.0],
        index=pd.bdate_range("2024-01-01", periods=5),
    )
    dd = compute_drawdown_series(equity)
    assert dd.iloc[0] == pytest.approx(0.0)
    assert dd.iloc[2] == pytest.approx((90.0 / 120.0) - 1.0)
    assert dd.iloc[4] == pytest.approx(0.0)

    dates = pd.bdate_range("2024-01-01", periods=4)
    weights = pd.DataFrame({"A": [0.5] * 4, "B": [0.5] * 4}, index=dates)
    returns = pd.DataFrame(
        {"A": [0.01, np.nan, 0.02, 0.01], "B": [0.02, 0.01, -0.01, 0.02]},
        index=dates,
    )
    res = run_backtest(weights, returns, strategy_name="missing_safe")
    assert res.equity_curve.notna().all()

    comp = compare_backtests({"missing_safe": res})
    assert len(comp) == 1
    assert "total_net_return" in comp.columns

    fig_path = tmp_path / "eq_dd.png"
    plot_equity_and_drawdown({"missing_safe": res}, output_path=fig_path)
    assert fig_path.exists()


def test_invalid_backtest_configs_and_empty_inputs() -> None:
    """Verify invalid config parameters and empty DataFrames raise errors."""
    with pytest.raises(ValueError, match="initial_capital"):
        BacktestSimulationConfig(initial_capital=-100.0).validate()
    with pytest.raises(ValueError, match="transaction_cost_bps"):
        BacktestSimulationConfig(transaction_cost_bps=-1.0).validate()
    with pytest.raises(BacktestError):
        run_backtest(pd.DataFrame(), pd.DataFrame())
