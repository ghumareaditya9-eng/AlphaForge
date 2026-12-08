"""Unit tests for src.alpha_signals."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.alpha_signals import (
    SIGNAL_SPECS,
    AlphaSignalError,
    compute_low_volatility_features,
    compute_mean_reversion_features,
    compute_momentum_features,
    cross_sectional_rank,
    cross_sectional_zscore,
    generate_all_alpha_signals,
    save_alpha_signals,
)


def _make_price_and_return_panels(n_days: int = 80) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create deterministic price and daily return panels for 3 synthetic stocks."""
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    close_wide = pd.DataFrame(
        {
            "STOCK_A": 100.0 + np.arange(n_days) * 1.0,
            "STOCK_B": 200.0 + np.sin(np.arange(n_days) * 0.3) * 10.0,
            "STOCK_C": 150.0 + np.arange(n_days) * 0.2 + np.cos(np.arange(n_days) * 0.5) * 2.0,
        },
        index=dates,
    )
    returns_wide = close_wide.pct_change(fill_method=None)
    return close_wide, returns_wide


def test_signal_specs_documented() -> None:
    """Verify all three alpha hypotheses and metadata are documented."""
    assert set(SIGNAL_SPECS.keys()) == {"momentum", "mean_reversion", "low_volatility"}
    for spec in SIGNAL_SPECS.values():
        assert spec.hypothesis and spec.formula and spec.limitations


def test_cross_sectional_zscore_and_rank() -> None:
    """Verify cross-sectional z-score and rank normalization edge cases."""
    dates = pd.bdate_range("2024-01-01", periods=3)
    df = pd.DataFrame(
        {
            "A": [10.0, 5.0, 1.0],
            "B": [20.0, 5.0, np.nan],
            "C": [30.0, 5.0, np.nan],
        },
        index=dates,
    )
    z = cross_sectional_zscore(df)
    assert z.iloc[0].mean() == pytest.approx(0.0)
    assert z.iloc[0].std(ddof=1) == pytest.approx(1.0)
    # Zero cross-sectional dispersion on row 1 -> NaN, not inf.
    assert z.iloc[1].isna().all()
    # Single valid observation on row 2 -> NaN.
    assert z.iloc[2].isna().all()

    r = cross_sectional_rank(df, ascending=True, center=True)
    assert r.iloc[0]["C"] > r.iloc[0]["B"] > r.iloc[0]["A"]
    assert r.iloc[2].isna().all()


def test_momentum_features_and_causality() -> None:
    """Verify 5d, 20d, 60d momentum calculations and strict causality."""
    close_wide, _ = _make_price_and_return_panels(80)
    mom = compute_momentum_features(close_wide, windows=(5, 20, 60))

    assert set(mom.keys()) == {
        "momentum_5d",
        "momentum_20d",
        "momentum_60d",
        "momentum_signal",
    }
    # Warm-up NaNs
    assert mom["momentum_5d"].iloc[:5].isna().all().all()
    assert mom["momentum_20d"].iloc[:20].isna().all().all()
    assert mom["momentum_60d"].iloc[:60].isna().all().all()

    # Exact formula check on day 5 for STOCK_A: 105 / 100 - 1 = 0.05
    assert mom["momentum_5d"].iloc[5]["STOCK_A"] == pytest.approx(0.05)

    # Causality check: changing future prices after t=30 must not alter t=30 signal.
    perturbed = close_wide.copy()
    perturbed.iloc[31:] = perturbed.iloc[31:] * 5.0
    mom_perturbed = compute_momentum_features(perturbed, windows=(5, 20, 60))
    pd.testing.assert_series_equal(
        mom["momentum_20d"].iloc[30], mom_perturbed["momentum_20d"].iloc[30]
    )


def test_mean_reversion_features() -> None:
    """Verify 20d moving average, rolling std, price Z-score, and MR signal."""
    close_wide, _ = _make_price_and_return_panels(50)
    mr = compute_mean_reversion_features(close_wide, window=20)

    assert set(mr.keys()) == {
        "ma_20d",
        "rolling_std_20d",
        "price_zscore_20d",
        "mean_reversion_raw",
        "mean_reversion_signal",
    }
    assert mr["ma_20d"].iloc[:19].isna().all().all()
    assert pd.notna(mr["price_zscore_20d"].iloc[19]).all()

    # MR raw must be exact negative of price Z-score.
    pd.testing.assert_frame_equal(mr["mean_reversion_raw"], -mr["price_zscore_20d"])


def test_low_volatility_features() -> None:
    """Verify 20d/60d rolling volatility and inverse volatility ranking."""
    _, returns_wide = _make_price_and_return_panels(80)
    lv = compute_low_volatility_features(returns_wide, short_window=20, long_window=60)

    assert set(lv.keys()) == {
        "volatility_20d",
        "volatility_60d",
        "low_volatility_signal",
    }
    assert lv["volatility_20d"].iloc[:20].isna().all().all()
    assert lv["volatility_60d"].iloc[:60].isna().all().all()

    # Lowest volatility stock on the last date must have the highest low_volatility_signal.
    last_vols = lv["volatility_60d"].iloc[-1]
    lowest_vol_stock = last_vols.idxmin()
    highest_sig_stock = lv["low_volatility_signal"].iloc[-1].idxmax()
    assert lowest_vol_stock == highest_sig_stock


def test_generate_all_and_save_signals(tmp_path: Path) -> None:
    """Verify end-to-end signal generation, saving, and empty input guards."""
    close_wide, returns_wide = _make_price_and_return_panels(80)
    signals_df = generate_all_alpha_signals(close_wide, returns_wide)

    assert "Date" in signals_df.columns and "Symbol" in signals_df.columns
    for col in ("momentum_signal", "mean_reversion_signal", "low_volatility_signal"):
        assert col in signals_df.columns

    saved_path = save_alpha_signals(signals_df, tmp_path)
    assert saved_path.exists()
    loaded = pd.read_csv(saved_path)
    assert len(loaded) == len(signals_df)

    with pytest.raises(AlphaSignalError):
        compute_momentum_features(pd.DataFrame())
    with pytest.raises(AlphaSignalError):
        compute_low_volatility_features(pd.DataFrame())
    with pytest.raises(AlphaSignalError):
        save_alpha_signals(pd.DataFrame(), tmp_path)
