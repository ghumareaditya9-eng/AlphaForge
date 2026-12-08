"""Unit tests for src.risk_metrics using manually verifiable sample data."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from src.backtest import BacktestSimulationConfig, run_backtest
from src.risk_metrics import (
    RiskMetricsError,
    build_strategy_comparison_table,
    compute_annualized_return,
    compute_annualized_volatility,
    compute_benchmark_relative_metrics,
    compute_calmar_ratio,
    compute_maximum_drawdown,
    compute_rolling_sharpe,
    compute_sharpe_ratio,
    compute_sortino_ratio,
    compute_total_return,
    compute_win_loss_stats,
    evaluate_strategy_risk,
    plot_drawdown_chart,
    plot_equity_curves,
    plot_risk_return_scatter,
    plot_rolling_sharpe,
    plot_volatility_comparison,
)


def test_core_return_and_risk_metrics_manual_values() -> None:
    """Verify total return, CAGR, volatility, Sharpe, Sortino, MaxDD, Calmar, Win/Loss."""
    # Manually verifiable 4-day return series: +10%, -10%, +20%, -5%
    dates = pd.bdate_range("2024-01-01", periods=4)
    r = pd.Series([0.10, -0.10, 0.20, -0.05], index=dates)

    # Total return: 1.10 * 0.90 * 1.20 * 0.95 - 1 = 1.1286 - 1 = 0.1286
    expected_total = (1.10 * 0.90 * 1.20 * 0.95) - 1.0
    assert compute_total_return(r) == pytest.approx(expected_total)

    # Annualized return (CAGR): (1 + expected_total)^(252/4) - 1
    expected_cagr = (1.0 + expected_total) ** (252 / 4) - 1.0
    assert compute_annualized_return(r, 252) == pytest.approx(expected_cagr)

    # Annualized volatility: sample std (ddof=1) * sqrt(252)
    expected_vol = r.std(ddof=1) * math.sqrt(252)
    assert compute_annualized_volatility(r, 252) == pytest.approx(expected_vol)

    # Sharpe with rf=0.0: mean(r) / std(r, ddof=1) * sqrt(252)
    expected_sharpe = (r.mean() / r.std(ddof=1)) * math.sqrt(252)
    assert compute_sharpe_ratio(r, risk_free_rate_annual=0.0) == pytest.approx(
        expected_sharpe
    )

    # Sortino with rf=0.0: downside squared deviations = (0 + 0.01 + 0 + 0.0025)/4
    downside_dev = math.sqrt((0.0 + (-0.10) ** 2 + 0.0 + (-0.05) ** 2) / 4.0)
    expected_sortino = (r.mean() / downside_dev) * math.sqrt(252)
    assert compute_sortino_ratio(r, risk_free_rate_annual=0.0) == pytest.approx(
        expected_sortino
    )

    # Max drawdown: peaks at 1.10 (day 0), drops to 0.99 (day 1) -> -10%
    assert compute_maximum_drawdown(r) == pytest.approx(-0.10)
    assert compute_calmar_ratio(r, 252) == pytest.approx(expected_cagr / 0.10)

    # Win rate & avg gain/loss: 2 wins (+0.10, +0.20), 2 losses (-0.10, -0.05)
    wl = compute_win_loss_stats(r)
    assert wl["win_rate"] == pytest.approx(0.50)
    assert wl["avg_gain"] == pytest.approx(0.15)
    assert wl["avg_loss"] == pytest.approx(-0.075)


def test_benchmark_relative_and_edge_cases() -> None:
    """Verify tracking error, Information Ratio, zero-vol, and single-obs handling."""
    dates = pd.bdate_range("2024-01-01", periods=4)
    p = pd.Series([0.02, 0.01, 0.03, 0.00], index=dates)
    b = pd.Series([0.01, 0.01, 0.01, 0.01], index=dates)

    rel = compute_benchmark_relative_metrics(p, b, trading_days_per_year=252)
    active = p - b
    expected_te = active.std(ddof=1) * math.sqrt(252)
    expected_ir = (active.mean() / active.std(ddof=1)) * math.sqrt(252)
    assert rel["tracking_error"] == pytest.approx(expected_te)
    assert rel["information_ratio"] == pytest.approx(expected_ir)

    # Zero volatility & zero drawdown -> NaN for Sharpe, Sortino, Calmar.
    flat = pd.Series([0.001, 0.001, 0.001, 0.001], index=dates)
    assert math.isnan(compute_sharpe_ratio(flat, risk_free_rate_annual=0.0))
    assert math.isnan(compute_sortino_ratio(flat, risk_free_rate_annual=0.0))
    assert math.isnan(compute_calmar_ratio(flat))

    # Single observation -> NaN for std-based metrics, no crash.
    one = pd.Series([0.01], index=dates[:1])
    assert math.isnan(compute_annualized_volatility(one))
    assert math.isnan(compute_sharpe_ratio(one))

    with pytest.raises(RiskMetricsError):
        compute_total_return(pd.Series(dtype=float))


def test_comparison_table_and_all_plots(tmp_path: Path) -> None:
    """Verify comparison table, rolling Sharpe, and all 5 saved risk plots."""
    dates = pd.bdate_range("2024-01-01", periods=80)
    w = pd.DataFrame({"A": [0.5] * 80, "B": [0.5] * 80}, index=dates)
    r = pd.DataFrame(
        {
            "A": np.linspace(-0.01, 0.015, 80),
            "B": np.sin(np.arange(80) * 0.2) * 0.01,
        },
        index=dates,
    )
    bt = run_backtest(
        w,
        r,
        config=BacktestSimulationConfig(transaction_cost_bps=5.0, slippage_bps=0.0),
        strategy_name="test_strat",
    )

    comp = build_strategy_comparison_table({"test_strat": bt}, risk_free_rate_annual=0.065)
    assert len(comp) == 2  # Strategy + Benchmark
    assert "sharpe_ratio" in comp.columns and "calmar_ratio" in comp.columns

    rs = compute_rolling_sharpe(bt.daily_net_returns, window=20)
    assert pd.notna(rs.iloc[-1])

    paths = [
        tmp_path / "eq.png",
        tmp_path / "dd.png",
        tmp_path / "rsharpe.png",
        tmp_path / "vol.png",
        tmp_path / "scatter.png",
    ]
    plot_equity_curves({"test_strat": bt}, output_path=paths[0])
    plot_drawdown_chart({"test_strat": bt}, output_path=paths[1])
    plot_rolling_sharpe({"test_strat": bt}, window=20, output_path=paths[2])
    plot_volatility_comparison(comp, output_path=paths[3])
    plot_risk_return_scatter(comp, output_path=paths[4])
    for p in paths:
        assert p.exists()
