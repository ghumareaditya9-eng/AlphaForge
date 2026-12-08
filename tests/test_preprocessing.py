"""Unit and integration tests for src.preprocessing."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    EmptyDatasetError,
    PreprocessingError,
    align_date_index,
    compute_daily_returns,
    compute_log_returns,
    compute_rolling_returns,
    handle_missing_values,
    load_raw_csv,
    preprocess_stock_data,
    save_processed_data,
)


def _make_raw_df(
    dates: list[str],
    closes: list[float],
    symbol: str = "RELIANCE.NS",
) -> pd.DataFrame:
    """Create a valid OHLCV DataFrame for testing."""
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": [c - 1.0 if pd.notna(c) else np.nan for c in closes],
            "High": [c + 2.0 if pd.notna(c) else np.nan for c in closes],
            "Low": [c - 2.0 if pd.notna(c) else np.nan for c in closes],
            "Close": closes,
            "Volume": [100_000.0 for _ in closes],
            "Symbol": [symbol for _ in closes],
        }
    )


def test_missing_data_no_lookahead_and_bounded_ffill() -> None:
    """Ensure missing values are never backfilled and long gaps are not filled."""
    # Leading NaN must NOT be backfilled; 4-day gap must only fill up to max_ffill_gap=1.
    df = _make_raw_df(
        dates=[
            "2024-01-01",
            "2024-01-02",
            "2024-01-03",
            "2024-01-04",
            "2024-01-05",
            "2024-01-08",
        ],
        closes=[np.nan, 100.0, np.nan, np.nan, np.nan, 110.0],
    )

    cleaned = handle_missing_values(df, max_ffill_gap=1, drop_missing_close=False)

    # Leading NaN stays NaN (no backward-fill / no look-ahead bias).
    assert pd.isna(cleaned.loc[0, "Close"])
    # 2024-01-03 is filled (1 day after 100.0), but 2024-01-04 & 2024-01-05 remain NaN.
    assert cleaned.loc[2, "Close"] == 100.0
    assert pd.isna(cleaned.loc[3, "Close"])
    assert pd.isna(cleaned.loc[4, "Close"])
    assert cleaned.loc[5, "Close"] == 110.0


def test_duplicate_dates_and_chronological_sorting() -> None:
    """Verify unsorted dates are sorted chronologically and duplicates removed."""
    raw = _make_raw_df(
        dates=["2024-01-03", "2024-01-01", "2024-01-02", "2024-01-02"],
        closes=[105.0, 100.0, 101.0, 102.0],
    )

    processed, report = preprocess_stock_data(raw, rolling_windows=(2,))

    assert report.duplicate_rows_removed == 1
    assert report.final_rows == 3
    assert processed["Date"].is_monotonic_increasing
    # Keep last duplicate (102.0 on 2024-01-02).
    assert processed.loc[1, "Close"] == 102.0


def test_invalid_ohlc_and_nonpositive_prices() -> None:
    """Verify invalid OHLC bounds and negative prices/volumes are caught."""
    raw = _make_raw_df(
        dates=["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
        closes=[100.0, 102.0, 104.0, 106.0],
    )
    # Row 1: High < Low (OHLC inconsistency)
    raw.loc[1, "High"] = 90.0
    raw.loc[1, "Low"] = 105.0
    # Row 2: Negative Close price and negative Volume
    raw.loc[2, "Close"] = -50.0
    raw.loc[2, "Volume"] = -10.0

    processed, report = preprocess_stock_data(
        raw, max_ffill_gap=0, rolling_windows=(2,)
    )

    assert report.ohlc_inconsistent_rows == 1
    assert report.invalid_price_cells == 1
    assert report.invalid_volume_cells == 1
    # Rows 1 and 2 had Close set to NaN and dropped with max_ffill_gap=0.
    assert report.final_rows == 2
    assert processed["Close"].tolist() == [100.0, 106.0]


def test_return_calculations() -> None:
    """Verify daily percentage returns, log returns, and rolling returns."""
    df = _make_raw_df(
        dates=["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
        closes=[100.0, 110.0, 99.0, 121.0],
    )

    daily = compute_daily_returns(df)
    log_ret = compute_log_returns(df)
    rolling = compute_rolling_returns(df, windows=(2,))

    assert pd.isna(daily.iloc[0])
    assert daily.iloc[1] == pytest.approx(0.10)
    assert daily.iloc[2] == pytest.approx(-0.10)

    assert pd.isna(log_ret.iloc[0])
    assert log_ret.iloc[1] == pytest.approx(math.log(1.10))
    assert log_ret.iloc[2] == pytest.approx(math.log(99.0 / 110.0))

    assert pd.isna(rolling["rolling_return_2d"].iloc[0])
    assert pd.isna(rolling["rolling_return_2d"].iloc[1])
    assert rolling["rolling_return_2d"].iloc[2] == pytest.approx((99.0 / 100.0) - 1.0)
    assert rolling["rolling_return_2d"].iloc[3] == pytest.approx((121.0 / 110.0) - 1.0)


def test_empty_datasets_and_missing_columns(tmp_path: Path) -> None:
    """Verify empty DataFrames, empty CSVs, and missing columns raise errors."""
    empty_df = pd.DataFrame()
    with pytest.raises(EmptyDatasetError):
        preprocess_stock_data(empty_df)
    with pytest.raises(EmptyDatasetError):
        compute_daily_returns(empty_df)
    with pytest.raises(EmptyDatasetError):
        align_date_index({})

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(EmptyDatasetError):
        load_raw_csv(empty_csv)

    bad_df = pd.DataFrame({"Date": ["2024-01-01"], "Close": [100.0]})
    with pytest.raises(PreprocessingError, match="missing required columns"):
        preprocess_stock_data(bad_df)


def test_align_date_index_and_save_processed(tmp_path: Path) -> None:
    """Verify date index alignment across stocks and saving processed CSVs."""
    df_a, _ = preprocess_stock_data(
        _make_raw_df(["2024-01-01", "2024-01-02"], [100.0, 102.0], "RELIANCE.NS"),
        rolling_windows=(1,),
    )
    df_b, _ = preprocess_stock_data(
        _make_raw_df(["2024-01-02", "2024-01-03"], [200.0, 204.0], "TCS.NS"),
        rolling_windows=(1,),
    )

    aligned_union, combined_union = align_date_index(
        {"RELIANCE.NS": df_a, "TCS.NS": df_b}, method="union"
    )
    assert len(aligned_union["RELIANCE.NS"]) == 3
    assert len(aligned_union["TCS.NS"]) == 3
    # Non-trading date for RELIANCE.NS remains NaN (not artificially filled).
    assert pd.isna(aligned_union["RELIANCE.NS"].loc[2, "Close"])

    aligned_inter, combined_inter = align_date_index(
        {"RELIANCE.NS": df_a, "TCS.NS": df_b}, method="intersection"
    )
    assert len(aligned_inter["RELIANCE.NS"]) == 1
    assert len(combined_inter) == 2

    saved = save_processed_data(aligned_union, tmp_path, combined_df=combined_union)
    assert saved["RELIANCE.NS"].exists()
    assert saved["TCS.NS"].exists()
    assert saved["combined"].exists()
