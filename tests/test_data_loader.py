"""Unit and integration tests for src.data_loader."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.data_loader import (
    REQUIRED_COLUMNS,
    DataLoaderError,
    DataValidationError,
    download_multiple_stocks,
    download_stock_data,
)


def _make_sample_ohlcv(dates: list[str], close_start: float = 100.0) -> pd.DataFrame:
    """Create a deterministic OHLCV DataFrame mimicking yfinance output."""
    index = pd.to_datetime(dates)
    n = len(dates)
    return pd.DataFrame(
        {
            "Open": [close_start + i for i in range(n)],
            "High": [close_start + i + 2.0 for i in range(n)],
            "Low": [close_start + i - 2.0 for i in range(n)],
            "Close": [close_start + i + 0.5 for i in range(n)],
            "Volume": [100_000 + i * 1_000 for i in range(n)],
        },
        index=pd.Index(index, name="Date"),
    )


def test_download_single_stock_sorts_and_deduplicates() -> None:
    """Test downloading one stock, sorting by Date, and removing duplicates."""
    # Unsorted dates with a duplicate date entry.
    raw = _make_sample_ohlcv(["2024-01-03", "2024-01-01", "2024-01-02", "2024-01-02"])
    mock_yf = SimpleNamespace(download=lambda **kwargs: raw)

    df = download_stock_data(
        symbol="RELIANCE.NS",
        start_date="2024-01-01",
        end_date="2024-01-05",
        yf_module=mock_yf,
    )

    assert list(df.columns) == list(REQUIRED_COLUMNS)
    assert len(df) == 3
    assert df["Symbol"].unique().tolist() == ["RELIANCE.NS"]
    assert df["Date"].is_monotonic_increasing


def test_download_single_stock_handles_multiindex_columns() -> None:
    """Test flattening of MultiIndex columns returned by newer yfinance versions."""
    raw = _make_sample_ohlcv(["2024-01-01", "2024-01-02"])
    raw.columns = pd.MultiIndex.from_product([raw.columns, ["TCS.NS"]])
    mock_yf = SimpleNamespace(download=lambda **kwargs: raw)

    df = download_stock_data(
        symbol="TCS.NS",
        start_date="2024-01-01",
        end_date="2024-01-05",
        yf_module=mock_yf,
    )

    assert list(df.columns) == list(REQUIRED_COLUMNS)
    assert len(df) == 2
    assert df["Symbol"].iloc[0] == "TCS.NS"


def test_download_multiple_stocks_and_combine(tmp_path: Path) -> None:
    """Test downloading multiple stocks, saving CSVs, and combining datasets."""
    data_map = {
        "RELIANCE.NS": _make_sample_ohlcv(["2024-01-01", "2024-01-02"], 2500.0),
        "INFY.NS": _make_sample_ohlcv(["2024-01-01", "2024-01-02"], 1500.0),
    }

    def fake_download(tickers: str, **kwargs: object) -> pd.DataFrame:
        return data_map[tickers]

    mock_yf = SimpleNamespace(download=fake_download)

    result = download_multiple_stocks(
        symbols=["RELIANCE.NS", "INFY.NS"],
        start_date="2024-01-01",
        end_date="2024-01-05",
        output_dir=tmp_path,
        save_individual=True,
        yf_module=mock_yf,
    )

    assert len(result.datasets) == 2
    assert not result.failed_symbols
    assert len(result.combined_df) == 4
    assert set(result.combined_df["Symbol"].unique()) == {"RELIANCE.NS", "INFY.NS"}
    assert list(result.combined_df.columns) == list(REQUIRED_COLUMNS)


def test_missing_or_unavailable_symbols(tmp_path: Path) -> None:
    """Test that unavailable or failing symbols are recorded without aborting batch."""
    valid_df = _make_sample_ohlcv(["2024-01-01", "2024-01-02"], 1600.0)

    def fake_download(tickers: str, **kwargs: object) -> pd.DataFrame:
        if tickers == "HDFCBANK.NS":
            return valid_df
        if tickers == "INVALID.NS":
            return pd.DataFrame()
        raise ConnectionError("Simulated network failure")

    mock_yf = SimpleNamespace(download=fake_download)

    result = download_multiple_stocks(
        symbols=["HDFCBANK.NS", "INVALID.NS", "BROKEN.NS"],
        start_date="2024-01-01",
        end_date="2024-01-05",
        output_dir=tmp_path,
        save_individual=True,
        yf_module=mock_yf,
    )

    assert list(result.datasets.keys()) == ["HDFCBANK.NS"]
    assert set(result.failed_symbols.keys()) == {"INVALID.NS", "BROKEN.NS"}
    assert len(result.combined_df) == 2


def test_empty_dataset_and_missing_columns() -> None:
    """Test empty datasets and missing required columns raise DataValidationError."""
    empty_yf = SimpleNamespace(download=lambda **kwargs: pd.DataFrame())
    with pytest.raises(DataValidationError, match="Empty dataset"):
        download_stock_data("TCS.NS", "2024-01-01", yf_module=empty_yf)

    incomplete = pd.DataFrame(
        {"Open": [100.0], "Close": [101.0]},
        index=pd.Index(pd.to_datetime(["2024-01-01"]), name="Date"),
    )
    incomplete_yf = SimpleNamespace(download=lambda **kwargs: incomplete)
    with pytest.raises(DataValidationError, match="missing required columns"):
        download_stock_data("TCS.NS", "2024-01-01", yf_module=incomplete_yf)

    failing_yf = SimpleNamespace(
        download=lambda **kwargs: (_ for _ in ()).throw(RuntimeError("API down"))
    )
    with pytest.raises(DataLoaderError, match="yfinance download failed"):
        download_stock_data("TCS.NS", "2024-01-01", yf_module=failing_yf)


def test_saved_csv_files_verified(tmp_path: Path) -> None:
    """Verify saved CSV files exist, are non-empty, and preserve schema & order."""
    raw = _make_sample_ohlcv(["2024-01-02", "2024-01-01"], 1100.0)
    mock_yf = SimpleNamespace(download=lambda **kwargs: raw)

    result = download_multiple_stocks(
        symbols=["ICICIBANK.NS"],
        start_date="2024-01-01",
        end_date="2024-01-05",
        output_dir=tmp_path,
        save_individual=True,
        yf_module=mock_yf,
    )

    csv_path = result.saved_files["ICICIBANK.NS"]
    assert csv_path.exists()
    assert csv_path.name == "ICICIBANK.NS.csv"

    loaded = pd.read_csv(csv_path)
    assert list(loaded.columns) == list(REQUIRED_COLUMNS)
    assert len(loaded) == 2
    assert loaded["Date"].tolist() == ["2024-01-01", "2024-01-02"]
    assert loaded["Symbol"].unique().tolist() == ["ICICIBANK.NS"]
