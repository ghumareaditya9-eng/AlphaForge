"""Unit tests for src.portfolio."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.portfolio import (
    PortfolioConfig,
    PortfolioConstructionError,
    build_alpha_portfolio,
    combine_alpha_signals,
    compare_alpha_portfolios,
    compute_portfolio_returns,
    compute_portfolio_turnover,
    construct_portfolio_weights,
    rank_stocks_by_alpha,
    save_portfolio_results,
)


def _make_signal_and_returns(
    n_days: int = 15,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create deterministic Date x Symbol signal and return panels."""
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    signals = pd.DataFrame(
        {
            "A": np.full(n_days, 3.0),
            "B": np.full(n_days, 2.0),
            "C": np.full(n_days, 1.0),
            "D": np.full(n_days, -1.0),
        },
        index=dates,
    )
    returns = pd.DataFrame(
        {
            "A": np.full(n_days, 0.01),
            "B": np.full(n_days, 0.02),
            "C": np.full(n_days, -0.01),
            "D": np.full(n_days, 0.00),
        },
        index=dates,
    )
    return signals, returns


def test_stock_selection_equal_weights_and_max_cap() -> None:
    """Verify top_n selection, equal weighting, max_weight cap, and no leverage."""
    signals, returns = _make_signal_and_returns(10)
    cfg = PortfolioConfig(top_n=2, max_weight=0.50, rebalance_freq="D", execution_lag=1)

    weights = construct_portfolio_weights(signals, returns, config=cfg)

    # Day 0 has no lagged signal -> 0 weights.
    assert (weights.iloc[0] == 0.0).all()
    # From day 1 onward, top 2 are A and B with 0.50 each.
    assert weights.iloc[1]["A"] == pytest.approx(0.50)
    assert weights.iloc[1]["B"] == pytest.approx(0.50)
    assert weights.iloc[1]["C"] == pytest.approx(0.0)
    assert (weights.sum(axis=1) <= 1.0 + 1e-12).all()

    # With max_weight=0.35 and top_n=2, total invested weight is 0.70 (no leverage).
    capped_cfg = PortfolioConfig(
        top_n=2, max_weight=0.35, rebalance_freq="D", execution_lag=1
    )
    capped_w = construct_portfolio_weights(signals, returns, config=capped_cfg)
    assert capped_w.iloc[1]["A"] == pytest.approx(0.35)
    assert capped_w.iloc[1]["B"] == pytest.approx(0.35)
    assert capped_w.iloc[1].sum() == pytest.approx(0.70)


def test_execution_lag_prevents_lookahead_bias() -> None:
    """Verify signal at date t only affects weights starting at date t + lag."""
    dates = pd.bdate_range("2024-01-01", periods=5)
    signals = pd.DataFrame(
        {
            "A": [10.0, 10.0, 1.0, 1.0, 1.0],
            "B": [1.0, 1.0, 10.0, 10.0, 10.0],
        },
        index=dates,
    )
    returns = pd.DataFrame(
        {"A": [0.01] * 5, "B": [0.02] * 5},
        index=dates,
    )
    cfg = PortfolioConfig(top_n=1, max_weight=1.0, rebalance_freq="D", execution_lag=1)
    weights = construct_portfolio_weights(signals, returns, config=cfg)

    # On day 2, signal flips to B=10, but lagged signal from day 1 still picks A.
    assert weights.iloc[2]["A"] == pytest.approx(1.0)
    assert weights.iloc[2]["B"] == pytest.approx(0.0)
    # On day 3, lagged signal from day 2 picks B.
    assert weights.iloc[3]["B"] == pytest.approx(1.0)


def test_unavailable_suspended_stock_excluded() -> None:
    """Verify stocks with NaN returns on rebalance date receive 0 weight."""
    signals, returns = _make_signal_and_returns(6)
    # Stock A is suspended/unavailable on day 1.
    returns.iloc[1, returns.columns.get_loc("A")] = np.nan

    cfg = PortfolioConfig(top_n=2, max_weight=0.50, rebalance_freq="D", execution_lag=1)
    weights = construct_portfolio_weights(signals, returns, config=cfg)

    assert weights.iloc[1]["A"] == pytest.approx(0.0)
    assert weights.iloc[1]["B"] == pytest.approx(0.50)
    assert weights.iloc[1]["C"] == pytest.approx(0.50)


def test_periodic_rebalancing_and_zero_nonrebalance_turnover() -> None:
    """Verify weekly rebalancing holds drifted weights with zero turnover mid-week."""
    signals, returns = _make_signal_and_returns(20)
    cfg = PortfolioConfig(top_n=2, max_weight=0.50, rebalance_freq="W", execution_lag=1)
    res = build_alpha_portfolio("test_weekly", signals, returns, config=cfg)

    # Days with zero turnover must exist between weekly rebalances.
    assert (res.turnover == 0.0).sum() > 0
    # Verify daily return calculation matches w * r on an active day.
    idx = 10
    expected_ret = float((res.weights.iloc[idx] * returns.iloc[idx]).sum())
    assert res.daily_returns.iloc[idx] == pytest.approx(expected_ret)


def test_combined_alpha_comparison_and_save(tmp_path: Path) -> None:
    """Verify combined alpha, strategy comparison, ranking, and CSV persistence."""
    sig1, returns = _make_signal_and_returns(25)
    sig2 = -sig1
    panels = {"momentum": sig1, "mean_reversion": sig2}

    ranked = rank_stocks_by_alpha(sig1)
    assert ranked.iloc[0]["A"] == 1.0

    combined = combine_alpha_signals(panels, weights={"momentum": 0.7, "mean_reversion": 0.3})
    assert combined.shape == sig1.shape

    cfg = PortfolioConfig(top_n=2, max_weight=0.50, rebalance_freq="W", execution_lag=1)
    summary_df, results = compare_alpha_portfolios(
        panels, returns, config=cfg, include_combined=True
    )
    assert set(results.keys()) == {"momentum", "mean_reversion", "combined_alpha"}
    assert len(summary_df) == 3

    saved = save_portfolio_results(results, summary_df, tmp_path)
    assert saved["summary"].exists()
    assert saved["weights_momentum"].exists()


def test_invalid_configs_and_empty_inputs() -> None:
    """Verify invalid constraints and empty inputs raise clear errors."""
    with pytest.raises(ValueError, match="execution_lag"):
        PortfolioConfig(execution_lag=0).validate()
    with pytest.raises(ValueError, match="max_weight"):
        PortfolioConfig(max_weight=1.5).validate()
    with pytest.raises(PortfolioConstructionError):
        compute_portfolio_returns(pd.DataFrame(), pd.DataFrame())
    with pytest.raises(PortfolioConstructionError):
        compute_portfolio_turnover(pd.DataFrame(), pd.DataFrame())
