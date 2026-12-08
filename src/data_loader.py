"""Historical market data ingestion module for AlphaForge.

Responsible for downloading, validating, deduplicating, and persisting
historical OHLCV data for Indian equities (NSE) via ``yfinance``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

logger = logging.getLogger(f"alphaforge.{__name__}")

REQUIRED_COLUMNS: Tuple[str, ...] = (
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Symbol",
)
OHLCV_COLUMNS: Tuple[str, ...] = ("Open", "High", "Low", "Close", "Volume")


class DataLoaderError(Exception):
    """Base exception for market data ingestion failures."""


class DataValidationError(DataLoaderError):
    """Raised when downloaded market data fails schema or content checks."""


@dataclass
class DownloadResult:
    """Structured outcome of a multi-symbol market data download batch."""

    datasets: Dict[str, pd.DataFrame] = field(default_factory=dict)
    saved_files: Dict[str, Path] = field(default_factory=dict)
    failed_symbols: Dict[str, str] = field(default_factory=dict)
    combined_df: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=list(REQUIRED_COLUMNS))
    )


def _validate_symbol(symbol: str) -> str:
    """Validate and normalize a ticker symbol string."""
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("Stock symbol must be a non-empty string.")
    return symbol.strip()


def _validate_date_range(
    start_date: str, end_date: Optional[str] = None
) -> Tuple[pd.Timestamp, Optional[pd.Timestamp]]:
    """Parse and validate start and end date strings.

    Args:
        start_date: Inclusive start date (e.g., ``"2020-01-01"``).
        end_date: Optional exclusive end date.

    Returns:
        Tuple of parsed ``(start_ts, end_ts)``.

    Raises:
        ValueError: If dates are invalid or ``start_date >= end_date``.
    """
    try:
        start_ts = pd.Timestamp(start_date)
    except Exception as exc:
        raise ValueError(f"Invalid start_date '{start_date}': {exc}") from exc

    if pd.isna(start_ts):
        raise ValueError(f"Invalid start_date '{start_date}'.")

    end_ts: Optional[pd.Timestamp] = None
    if end_date is not None:
        try:
            end_ts = pd.Timestamp(end_date)
        except Exception as exc:
            raise ValueError(f"Invalid end_date '{end_date}': {exc}") from exc

        if pd.isna(end_ts):
            raise ValueError(f"Invalid end_date '{end_date}'.")
        if start_ts >= end_ts:
            raise ValueError(
                f"start_date ({start_date}) must be earlier than end_date ({end_date})."
            )

    return start_ts, end_ts


def _flatten_columns(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Handle MultiIndex columns returned by newer versions of yfinance."""
    if not isinstance(df.columns, pd.MultiIndex):
        return df

    flattened = df.copy()
    if symbol in flattened.columns.get_level_values(-1):
        flattened = flattened.xs(symbol, axis=1, level=-1)
    else:
        flattened.columns = flattened.columns.get_level_values(0)
    return flattened


def _normalize_ohlcv_dataframe(raw_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Normalize, validate, deduplicate, and sort an OHLCV DataFrame.

    Args:
        raw_df: Raw DataFrame returned by ``yfinance``.
        symbol: Stock ticker symbol associated with the data.

    Returns:
        Cleaned DataFrame with columns ``REQUIRED_COLUMNS``, sorted by ``Date``.

    Raises:
        DataValidationError: If the dataset is empty or missing required columns.
    """
    if raw_df is None or raw_df.empty:
        raise DataValidationError(f"Empty dataset returned for symbol '{symbol}'.")

    df = _flatten_columns(raw_df, symbol).copy()

    # Move DatetimeIndex into a regular column when Date is in the index.
    if "Date" not in df.columns:
        df = df.reset_index()
        if "Datetime" in df.columns and "Date" not in df.columns:
            df = df.rename(columns={"Datetime": "Date"})
        elif "index" in df.columns and "Date" not in df.columns:
            df = df.rename(columns={"index": "Date"})

    expected_raw = ("Date",) + OHLCV_COLUMNS
    missing_cols = [col for col in expected_raw if col not in df.columns]
    if missing_cols:
        raise DataValidationError(
            f"Symbol '{symbol}' is missing required columns: {missing_cols}"
        )

    df = df[list(expected_raw)].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if df["Date"].dt.tz is not None:
        df["Date"] = df["Date"].dt.tz_localize(None)

    df = df.dropna(subset=["Date"])
    for col in OHLCV_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows where all OHLCV fields are missing (e.g., non-trading placeholders).
    df = df.dropna(subset=list(OHLCV_COLUMNS), how="all")
    if df.empty:
        raise DataValidationError(
            f"No valid OHLCV rows remaining for symbol '{symbol}' after cleaning."
        )

    missing_values_count = int(df[list(OHLCV_COLUMNS)].isna().sum().sum())
    if missing_values_count > 0:
        logger.warning(
            "Symbol '%s' contains %d missing OHLCV cell(s); preserving NaNs for preprocessing.",
            symbol,
            missing_values_count,
        )

    df["Symbol"] = symbol
    df = df[list(REQUIRED_COLUMNS)]

    before_dedup = len(df)
    df = df.sort_values("Date", ascending=True)
    df = df.drop_duplicates(subset=["Date", "Symbol"], keep="last")
    removed_dups = before_dedup - len(df)
    if removed_dups > 0:
        logger.warning(
            "Removed %d duplicate record(s) for symbol '%s'.", removed_dups, symbol
        )

    return df.reset_index(drop=True)


def _get_yfinance_module(yf_module: Optional[Any] = None) -> Any:
    """Return the injected yfinance module or import it lazily."""
    if yf_module is not None:
        return yf_module
    try:
        import yfinance as yf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise DataLoaderError(
            "yfinance is not installed. Install dependencies via 'pip install -r requirements.txt'."
        ) from exc
    return yf


def download_stock_data(
    symbol: str,
    start_date: str,
    end_date: Optional[str] = None,
    yf_module: Optional[Any] = None,
) -> pd.DataFrame:
    """Download and validate historical OHLCV data for a single stock symbol.

    Args:
        symbol: Ticker symbol (e.g., ``"RELIANCE.NS"``).
        start_date: Inclusive start date in ``YYYY-MM-DD`` format.
        end_date: Optional exclusive end date in ``YYYY-MM-DD`` format.
        yf_module: Optional ``yfinance``-compatible module for dependency injection.

    Returns:
        Validated DataFrame containing ``REQUIRED_COLUMNS`` sorted by ``Date``.

    Raises:
        ValueError: If ``symbol`` or date arguments are invalid.
        DataLoaderError: If download fails or returned data is empty/invalid.
    """
    clean_symbol = _validate_symbol(symbol)
    _validate_date_range(start_date, end_date)
    yf = _get_yfinance_module(yf_module)

    logger.info(
        "Downloading '%s' from %s to %s...",
        clean_symbol,
        start_date,
        end_date or "latest",
    )

    try:
        raw_df = yf.download(
            tickers=clean_symbol,
            start=start_date,
            end=end_date,
            auto_adjust=False,
            progress=False,
        )
    except Exception as exc:
        raise DataLoaderError(
            f"yfinance download failed for '{clean_symbol}': {exc}"
        ) from exc

    cleaned_df = _normalize_ohlcv_dataframe(raw_df, clean_symbol)
    logger.info(
        "Downloaded %d rows for '%s' (%s to %s).",
        len(cleaned_df),
        clean_symbol,
        cleaned_df["Date"].min().strftime("%Y-%m-%d"),
        cleaned_df["Date"].max().strftime("%Y-%m-%d"),
    )
    return cleaned_df


def save_stock_data(df: pd.DataFrame, symbol: str, output_dir: Path) -> Path:
    """Persist a single stock's validated OHLCV DataFrame to CSV.

    Args:
        df: Validated DataFrame containing ``REQUIRED_COLUMNS``.
        symbol: Stock ticker symbol used for naming the output file.
        output_dir: Target directory (typically ``data/raw/``).

    Returns:
        Path to the saved CSV file.

    Raises:
        DataValidationError: If ``df`` is empty or missing required columns.
        OSError: If writing the file fails.
    """
    clean_symbol = _validate_symbol(symbol)
    if df is None or df.empty:
        raise DataValidationError(
            f"Cannot save empty DataFrame for symbol '{clean_symbol}'."
        )

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise DataValidationError(
            f"Cannot save '{clean_symbol}': missing required columns {missing}."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    file_path = output_dir / f"{clean_symbol}.csv"
    df.to_csv(file_path, index=False)
    logger.info("Saved %d rows for '%s' to '%s'.", len(df), clean_symbol, file_path)
    return file_path


def combine_stock_datasets(datasets: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Combine multiple stock DataFrames into a single deduplicated DataFrame.

    Args:
        datasets: Mapping of symbol to validated OHLCV DataFrame.

    Returns:
        Combined DataFrame with ``REQUIRED_COLUMNS`` sorted by ``["Date", "Symbol"]``.
    """
    frames: List[pd.DataFrame] = []
    for symbol, df in datasets.items():
        if df is None or df.empty:
            logger.warning("Skipping empty dataset for '%s' during combine.", symbol)
            continue
        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise DataValidationError(
                f"Cannot combine '{symbol}': missing required columns {missing}."
            )
        frames.append(df[list(REQUIRED_COLUMNS)])

    if not frames:
        return pd.DataFrame(columns=list(REQUIRED_COLUMNS))

    combined = pd.concat(frames, ignore_index=True)
    combined["Date"] = pd.to_datetime(combined["Date"], errors="coerce")
    combined = combined.dropna(subset=["Date"])
    combined = combined.sort_values(["Date", "Symbol"], ascending=[True, True])
    combined = combined.drop_duplicates(subset=["Date", "Symbol"], keep="last")
    return combined.reset_index(drop=True)


def download_multiple_stocks(
    symbols: Sequence[str],
    start_date: str,
    end_date: Optional[str] = None,
    output_dir: Optional[Path] = None,
    save_individual: bool = True,
    yf_module: Optional[Any] = None,
) -> DownloadResult:
    """Download, validate, optionally save, and combine data for multiple stocks.

    Unavailable or failing symbols are logged and recorded in
    ``DownloadResult.failed_symbols`` without aborting the remaining symbols.

    Args:
        symbols: Sequence of ticker symbols to download.
        start_date: Inclusive start date in ``YYYY-MM-DD`` format.
        end_date: Optional exclusive end date in ``YYYY-MM-DD`` format.
        output_dir: Directory where individual CSVs are saved when
            ``save_individual=True``.
        save_individual: Whether to write per-symbol CSV files.
        yf_module: Optional ``yfinance``-compatible module for dependency injection.

    Returns:
        ``DownloadResult`` containing per-stock DataFrames, saved file paths,
        failed symbols with error reasons, and the combined multi-stock DataFrame.
    """
    if not symbols:
        raise ValueError("symbols sequence must not be empty.")
    _validate_date_range(start_date, end_date)
    if save_individual and output_dir is None:
        raise ValueError("output_dir must be provided when save_individual is True.")

    # Deduplicate requested symbols while preserving order.
    unique_symbols = list(dict.fromkeys(_validate_symbol(s) for s in symbols))
    result = DownloadResult()

    for symbol in unique_symbols:
        try:
            df = download_stock_data(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
                yf_module=yf_module,
            )
            result.datasets[symbol] = df
            if save_individual and output_dir is not None:
                result.saved_files[symbol] = save_stock_data(df, symbol, output_dir)
        except DataLoaderError as exc:
            logger.warning("Skipping symbol '%s': %s", symbol, exc)
            result.failed_symbols[symbol] = str(exc)
        except Exception as exc:  # pragma: no cover - defensive guard
            logger.error("Unexpected error for symbol '%s': %s", symbol, exc)
            result.failed_symbols[symbol] = str(exc)

    result.combined_df = combine_stock_datasets(result.datasets)
    logger.info(
        "Batch download finished: %d succeeded, %d failed, %d combined rows.",
        len(result.datasets),
        len(result.failed_symbols),
        len(result.combined_df),
    )
    return result
