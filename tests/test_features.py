"""Unit tests for src.features EDA and statistical utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from src.features import (
    FeatureAnalysisError,
    build_wide_panel,
    compute_periodic_returns,
    compute_return_correlation,
    compute_rolling_average_returns,
    compute_rolling_volatility,
    compute_volatility_summary,
    compute_volume_summary,
    detect_unusual_returns,
    plot_closing_prices,
    plot_correlation_heatmap,
)


def _make_sample_wide_returns(n_days: int = 80) -> pd.DataFrame:
    """Create a deterministic Date-indexed wide daily return DataFrame."""
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    base = np.linspace(-0.02, 0.02, n_days)
    return pd.DataFrame(
        {
            "RELIANCE.NS": base,
            "TCS.NS": base * 0.8 + 0.001,
        },
        index=dates,
    )


def test_build_wide_panel_and_empty_error() -> None:
    """Verify building a wide panel from per-stock DataFrames and empty guards."""
    df_a = pd.DataFrame(
        {"Date": ["2024-01-01", "2024-01-02"], "Close": [100.0, 102.0]}
    )
    df_b = pd.DataFrame(
        {"Date": ["2024-01-01", "2024-01-02"], "Close": [200.0, 198.0]}
    )
    panel = build_wide_panel({"RELIANCE.NS": df_a, "TCS.NS": df_b}, value_col="Close")
    assert list(panel.columns) == ["RELIANCE.NS", "TCS.NS"]
    assert len(panel) == 2

    with pytest.raises(FeatureAnalysisError):
        build_wide_panel({}, value_col="Close")


def test_volatility_and_rolling_metrics() -> None:
    """Verify daily/annualized volatility and 20/50-day rolling windows."""
    returns = _make_sample_wide_returns(80)
    summary = compute_volatility_summary(returns, trading_days_per_year=252)

    expected_daily_vol = returns["RELIANCE.NS"].std(ddof=1)
    assert summary.loc["RELIANCE.NS", "daily_volatility"] == pytest.approx(
        expected_daily_vol
    )
    assert summary.loc["RELIANCE.NS", "annualized_volatility"] == pytest.approx(
        expected_daily_vol * np.sqrt(252)
    )

    rolling_vol = compute_rolling_volatility(returns, windows=(20, 50))
    assert 20 in rolling_vol and 50 in rolling_vol
    assert rolling_vol[20]["RELIANCE.NS"].iloc[:19].isna().all()
    assert pd.notna(rolling_vol[20]["RELIANCE.NS"].iloc[19])
    assert rolling_vol[50]["RELIANCE.NS"].iloc[:49].isna().all()
    assert pd.notna(rolling_vol[50]["RELIANCE.NS"].iloc[49])

    rolling_mean = compute_rolling_average_returns(returns, windows=(20, 50))
    assert pd.notna(rolling_mean[20]["TCS.NS"].iloc[19])


def test_periodic_returns_and_correlation() -> None:
    """Verify compounded periodic returns and correlation matrix properties."""
    returns = _make_sample_wide_returns(65)
    monthly = compute_periodic_returns(returns, freq="ME")
    assert not monthly.empty

    # Verify first month matches manual compounding.
    jan_slice = returns.loc["2024-01", "RELIANCE.NS"]
    expected_jan = (1.0 + jan_slice).prod() - 1.0
    assert monthly.iloc[0]["RELIANCE.NS"] == pytest.approx(expected_jan)

    corr = compute_return_correlation(returns)
    assert corr.loc["RELIANCE.NS", "RELIANCE.NS"] == pytest.approx(1.0)
    assert corr.loc["RELIANCE.NS", "TCS.NS"] == pytest.approx(
        corr.loc["TCS.NS", "RELIANCE.NS"]
    )


def test_volume_summary_and_unusual_returns_non_destructive() -> None:
    """Verify volume summary and unusual return detection without data removal."""
    dates = pd.bdate_range("2024-01-01", periods=50)
    vol_df = pd.DataFrame({"RELIANCE.NS": [1_000_000.0] * 49 + [0.0]}, index=dates)
    vol_summary = compute_volume_summary(vol_df)
    assert vol_summary.loc["RELIANCE.NS", "zero_volume_days"] == 1

    ret_vals = [0.001 if i % 2 == 0 else -0.001 for i in range(49)] + [0.15]
    ret_df = pd.DataFrame({"RELIANCE.NS": ret_vals}, index=dates)
    original_len = len(ret_df)

    outliers = detect_unusual_returns(ret_df, z_threshold=3.5)
    assert len(outliers) == 1
    assert outliers.iloc[0]["Symbol"] == "RELIANCE.NS"
    assert outliers.iloc[0]["direction"] == "positive_shock"
    # Input DataFrame must remain untouched.
    assert len(ret_df) == original_len


def test_plot_saving_and_invalid_inputs(tmp_path: Path) -> None:
    """Verify figures save to disk and empty inputs raise FeatureAnalysisError."""
    dates = pd.bdate_range("2024-01-01", periods=10)
    close_wide = pd.DataFrame(
        {"RELIANCE.NS": np.linspace(100, 110, 10), "TCS.NS": np.linspace(200, 210, 10)},
        index=dates,
    )
    price_fig_path = tmp_path / "prices.png"
    plot_closing_prices(close_wide, output_path=price_fig_path)
    assert price_fig_path.exists()

    corr = pd.DataFrame(
        [[1.0, 0.5], [0.5, 1.0]],
        index=["RELIANCE.NS", "TCS.NS"],
        columns=["RELIANCE.NS", "TCS.NS"],
    )
    corr_fig_path = tmp_path / "corr.png"
    plot_correlation_heatmap(corr, output_path=corr_fig_path)
    assert corr_fig_path.exists()

    with pytest.raises(FeatureAnalysisError):
        compute_volatility_summary(pd.DataFrame())
