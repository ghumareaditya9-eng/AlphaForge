"""Market data cleaning, validation, and preprocessing module for AlphaForge.

Transforms raw historical OHLCV datasets from ``data/raw/`` into
chronologically ordered, schema-validated, look-ahead-free datasets
with daily percentage returns, log returns, and rolling returns saved
to ``data/processed/``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(f"alphaforge.{__name__}")

REQUIRED_RAW_COLUMNS: Tuple[str, ...] = (
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Symbol",
)
PRICE_COLUMNS: Tuple[str, ...] = ("Open", "High", "Low", "Close")
DEFAULT_ROLLING_WINDOWS: Tuple[int, ...] = (5, 21, 63)


class PreprocessingError(Exception):
    """Base exception for data cleaning and preprocessing errors."""


class EmptyDatasetError(PreprocessingError):
    """Raised when an input dataset is empty or has no valid rows."""


@dataclass
class CleaningReport:
    """Audit summary of all cleaning decisions applied to a stock dataset."""

    symbol: str
    initial_rows: int = 0
    missing_counts_before: Dict[str, int] = field(default_factory=dict)
    duplicate_rows_removed: int = 0
    invalid_price_cells: int = 0
    invalid_volume_cells: int = 0
    ohlc_inconsistent_rows: int = 0
    zero_volume_rows: int = 0
    final_rows: int = 0
    missing_counts_after: Dict[str, int] = field(default_factory=dict)


def load_raw_csv(file_path: Path) -> pd.DataFrame:
    """Load a raw stock CSV file and validate required columns.

    Args:
        file_path: Path to a CSV file in ``data/raw/``.

    Returns:
        Raw DataFrame with parsed ``Date`` column.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        EmptyDatasetError: If the CSV file is empty.
        PreprocessingError: If required columns are missing.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Raw CSV file not found: '{file_path}'")

    try:
        df = pd.read_csv(file_path)
    except pd.errors.EmptyDataError as exc:
        raise EmptyDatasetError(f"Raw CSV file '{file_path}' is empty.") from exc
    except Exception as exc:
        raise PreprocessingError(
            f"Failed to read raw CSV file '{file_path}': {exc}"
        ) from exc

    if df.empty:
        raise EmptyDatasetError(f"Raw CSV file '{file_path}' contains no rows.")

    missing_cols = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing_cols:
        raise PreprocessingError(
            f"Raw CSV '{file_path}' is missing required columns: {missing_cols}"
        )

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


def load_raw_directory(raw_dir: Path) -> Dict[str, pd.DataFrame]:
    """Load all raw stock CSV files from a directory.

    Args:
        raw_dir: Directory containing per-symbol CSV files.

    Returns:
        Mapping of symbol name to raw DataFrame.

    Raises:
        FileNotFoundError: If ``raw_dir`` does not exist or contains no CSVs.
    """
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory not found: '{raw_dir}'")

    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in '{raw_dir}'.")

    datasets: Dict[str, pd.DataFrame] = {}
    for csv_path in csv_files:
        df = load_raw_csv(csv_path)
        symbol = str(df["Symbol"].dropna().iloc[0]) if not df["Symbol"].dropna().empty else csv_path.stem
        datasets[symbol] = df
    logger.info("Loaded %d raw CSV dataset(s) from '%s'.", len(datasets), raw_dir)
    return datasets


def check_missing_values(df: pd.DataFrame) -> Dict[str, int]:
    """Count missing (NaN/NaT) values per column in a DataFrame."""
    if df is None or df.empty:
        raise EmptyDatasetError("Cannot check missing values on an empty DataFrame.")
    return {col: int(df[col].isna().sum()) for col in df.columns}


def sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    """Sort market data ascending by ``Date`` (and ``Symbol`` if present).

    Ensures all downstream rolling and lag operations strictly respect
    temporal ordering without look-ahead leakage.
    """
    if df is None or df.empty:
        raise EmptyDatasetError("Cannot sort an empty DataFrame.")

    cleaned = df.copy()
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")
    invalid_dates = int(cleaned["Date"].isna().sum())
    if invalid_dates > 0:
        logger.warning("Dropping %d row(s) with unparseable Date values.", invalid_dates)
        cleaned = cleaned.dropna(subset=["Date"])

    if cleaned.empty:
        raise EmptyDatasetError("No valid dated rows remain after Date parsing.")

    sort_cols = ["Date", "Symbol"] if "Symbol" in cleaned.columns else ["Date"]
    return cleaned.sort_values(sort_cols, ascending=True).reset_index(drop=True)


def remove_duplicate_records(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Detect and remove duplicate records by ``(Date, Symbol)`` or ``Date``.

    Args:
        df: Chronologically ordered DataFrame.

    Returns:
        Tuple of ``(deduplicated_df, removed_count)``.
    """
    if df is None or df.empty:
        raise EmptyDatasetError("Cannot deduplicate an empty DataFrame.")

    subset = ["Date", "Symbol"] if "Symbol" in df.columns else ["Date"]
    before = len(df)
    deduped = df.drop_duplicates(subset=subset, keep="last").reset_index(drop=True)
    removed = before - len(deduped)
    if removed > 0:
        logger.warning("Removed %d duplicate record(s) on %s.", removed, subset)
    return deduped, removed


def validate_prices_and_volume(df: pd.DataFrame) -> Tuple[pd.DataFrame, int, int, int]:
    """Identify invalid non-positive prices and negative trading volumes.

    - Prices (``Open``, ``High``, ``Low``, ``Close``) <= 0 are invalid and
      replaced with ``NaN``.
    - ``Volume`` < 0 is invalid and replaced with ``NaN``.
    - ``Volume == 0`` is counted for auditability without altering prices.

    Returns:
        Tuple of ``(cleaned_df, invalid_price_cells, invalid_volume_cells, zero_volume_rows)``.
    """
    if df is None or df.empty:
        raise EmptyDatasetError("Cannot validate prices on an empty DataFrame.")

    cleaned = df.copy()
    invalid_price_cells = 0
    for col in PRICE_COLUMNS:
        if col not in cleaned.columns:
            continue
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        invalid_mask = cleaned[col] <= 0
        count = int(invalid_mask.sum())
        if count > 0:
            invalid_price_cells += count
            logger.warning(
                "Found %d non-positive price(s) in '%s'; setting to NaN.", count, col
            )
            cleaned.loc[invalid_mask, col] = np.nan

    invalid_volume_cells = 0
    zero_volume_rows = 0
    if "Volume" in cleaned.columns:
        cleaned["Volume"] = pd.to_numeric(cleaned["Volume"], errors="coerce")
        neg_vol = cleaned["Volume"] < 0
        invalid_volume_cells = int(neg_vol.sum())
        if invalid_volume_cells > 0:
            logger.warning(
                "Found %d negative Volume value(s); setting to NaN.",
                invalid_volume_cells,
            )
            cleaned.loc[neg_vol, "Volume"] = np.nan
        zero_volume_rows = int((cleaned["Volume"] == 0).sum())

    return cleaned, invalid_price_cells, invalid_volume_cells, zero_volume_rows


def validate_ohlc_consistency(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Validate OHLC structural inequalities on rows with complete OHLC values.

    Checks:
        - ``High >= Low``
        - ``High >= Open`` and ``High >= Close``
        - ``Low <= Open`` and ``Low <= Close``

    Rows violating OHLC bounds have their OHLC columns set to ``NaN`` so
    corrupted bars do not distort return or volatility estimates.

    Returns:
        Tuple of ``(validated_df, inconsistent_row_count)``.
    """
    if df is None or df.empty:
        raise EmptyDatasetError("Cannot validate OHLC consistency on an empty DataFrame.")

    cleaned = df.copy()
    has_all_ohlc = cleaned[list(PRICE_COLUMNS)].notna().all(axis=1)
    bad_ohlc = has_all_ohlc & (
        (cleaned["High"] < cleaned["Low"])
        | (cleaned["High"] < cleaned["Open"])
        | (cleaned["High"] < cleaned["Close"])
        | (cleaned["Low"] > cleaned["Open"])
        | (cleaned["Low"] > cleaned["Close"])
    )

    inconsistent_count = int(bad_ohlc.sum())
    if inconsistent_count > 0:
        logger.warning(
            "Detected %d row(s) with inconsistent OHLC bounds; setting OHLC to NaN.",
            inconsistent_count,
        )
        cleaned.loc[bad_ohlc, list(PRICE_COLUMNS)] = np.nan

    return cleaned, inconsistent_count


def handle_missing_values(
    df: pd.DataFrame,
    max_ffill_gap: int = 2,
    drop_missing_close: bool = True,
) -> pd.DataFrame:
    """Handle missing values without look-ahead bias or long artificial plateaus.

    Rules enforced:
        1. Never backward-fill (``bfill``) to prevent future information leakage.
        2. Forward-fill price columns only up to ``max_ffill_gap`` consecutive
           trading days (default 2) so long halts/missing periods are not
           converted into artificial zero-return stretches.
        3. Never forward-fill ``Volume`` across missing days.
        4. Optionally drop rows where ``Close`` remains ``NaN``.

    Args:
        df: Chronologically sorted DataFrame.
        max_ffill_gap: Maximum consecutive missing days to forward-fill for
            price columns (0 disables forward-filling).
        drop_missing_close: Whether to drop rows where ``Close`` is still ``NaN``.

    Returns:
        DataFrame with missing values handled according to research rules.
    """
    if df is None or df.empty:
        raise EmptyDatasetError("Cannot handle missing values on an empty DataFrame.")
    if max_ffill_gap < 0:
        raise ValueError("max_ffill_gap must be >= 0.")

    cleaned = df.copy()
    if max_ffill_gap > 0:
        for col in PRICE_COLUMNS:
            if col in cleaned.columns:
                cleaned[col] = cleaned[col].ffill(limit=max_ffill_gap)

    if drop_missing_close and "Close" in cleaned.columns:
        before = len(cleaned)
        cleaned = cleaned.dropna(subset=["Close"]).reset_index(drop=True)
        dropped = before - len(cleaned)
        if dropped > 0:
            logger.info(
                "Dropped %d row(s) with unfillable missing Close prices.", dropped
            )

    if cleaned.empty:
        raise EmptyDatasetError("No valid rows remain after missing value handling.")

    return cleaned


def compute_daily_returns(df: pd.DataFrame, price_col: str = "Close") -> pd.Series:
    """Compute backward-looking daily percentage returns: ``P_t / P_{t-1} - 1``."""
    if df is None or df.empty:
        raise EmptyDatasetError("Cannot compute daily returns on an empty DataFrame.")
    if price_col not in df.columns:
        raise PreprocessingError(f"Column '{price_col}' not found for return calculation.")
    return df[price_col].pct_change(fill_method=None)


def compute_log_returns(df: pd.DataFrame, price_col: str = "Close") -> pd.Series:
    """Compute backward-looking daily log returns: ``ln(P_t / P_{t-1})``."""
    if df is None or df.empty:
        raise EmptyDatasetError("Cannot compute log returns on an empty DataFrame.")
    if price_col not in df.columns:
        raise PreprocessingError(f"Column '{price_col}' not found for log return calculation.")

    prices = df[price_col]
    prev_prices = prices.shift(1)
    valid = (prices > 0) & (prev_prices > 0)
    log_ret = pd.Series(np.nan, index=df.index, dtype=float)
    log_ret.loc[valid] = np.log(prices.loc[valid] / prev_prices.loc[valid])
    return log_ret


def compute_rolling_returns(
    df: pd.DataFrame,
    windows: Sequence[int] = DEFAULT_ROLLING_WINDOWS,
    price_col: str = "Close",
) -> pd.DataFrame:
    """Compute backward-looking k-day cumulative returns: ``P_t / P_{t-k} - 1``.

    Args:
        df: Chronologically sorted DataFrame.
        windows: Positive integer lookback horizons in trading days.
        price_col: Price column used for return calculation.

    Returns:
        DataFrame with columns ``rolling_return_{k}d`` for each window ``k``.
    """
    if df is None or df.empty:
        raise EmptyDatasetError("Cannot compute rolling returns on an empty DataFrame.")
    if price_col not in df.columns:
        raise PreprocessingError(f"Column '{price_col}' not found.")

    result = pd.DataFrame(index=df.index)
    prices = df[price_col]
    for window in windows:
        if window <= 0:
            raise ValueError(f"Rolling window must be positive, got {window}.")
        shifted = prices.shift(window)
        col_name = f"rolling_return_{window}d"
        result[col_name] = np.where(shifted > 0, (prices / shifted) - 1.0, np.nan)
    return result


def preprocess_stock_data(
    df: pd.DataFrame,
    symbol: Optional[str] = None,
    max_ffill_gap: int = 2,
    rolling_windows: Sequence[int] = DEFAULT_ROLLING_WINDOWS,
) -> Tuple[pd.DataFrame, CleaningReport]:
    """Run the complete cleaning and return-computation pipeline for one stock.

    Args:
        df: Raw OHLCV DataFrame for a single stock.
        symbol: Optional ticker symbol override for logging/reporting.
        max_ffill_gap: Maximum consecutive missing days to forward-fill prices.
        rolling_windows: Lookback horizons (in trading days) for rolling returns.

    Returns:
        Tuple of ``(processed_df, CleaningReport)``.
    """
    if df is None or df.empty:
        raise EmptyDatasetError("Cannot preprocess an empty stock DataFrame.")

    missing_cols = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing_cols:
        raise PreprocessingError(
            f"Input DataFrame is missing required columns: {missing_cols}"
        )

    stock_symbol = symbol or str(df["Symbol"].dropna().iloc[0])
    report = CleaningReport(
        symbol=stock_symbol,
        initial_rows=len(df),
        missing_counts_before=check_missing_values(df),
    )

    cleaned = sort_chronologically(df)
    cleaned, removed_dups = remove_duplicate_records(cleaned)
    report.duplicate_rows_removed = removed_dups

    cleaned, bad_prices, bad_vol, zero_vol = validate_prices_and_volume(cleaned)
    report.invalid_price_cells = bad_prices
    report.invalid_volume_cells = bad_vol
    report.zero_volume_rows = zero_vol

    cleaned, ohlc_issues = validate_ohlc_consistency(cleaned)
    report.ohlc_inconsistent_rows = ohlc_issues

    cleaned = handle_missing_values(
        cleaned, max_ffill_gap=max_ffill_gap, drop_missing_close=True
    )

    cleaned["daily_return"] = compute_daily_returns(cleaned)
    cleaned["log_return"] = compute_log_returns(cleaned)
    rolling_df = compute_rolling_returns(cleaned, windows=rolling_windows)
    cleaned = pd.concat([cleaned, rolling_df], axis=1)

    report.final_rows = len(cleaned)
    report.missing_counts_after = check_missing_values(cleaned)

    logger.info(
        "Preprocessed '%s': %d -> %d rows (dups=%d, bad_ohlc=%d, bad_prices=%d).",
        stock_symbol,
        report.initial_rows,
        report.final_rows,
        report.duplicate_rows_removed,
        report.ohlc_inconsistent_rows,
        report.invalid_price_cells,
    )
    return cleaned, report


def align_date_index(
    datasets: Mapping[str, pd.DataFrame],
    method: str = "union",
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Align multiple preprocessed stock DataFrames onto a consistent date index.

    Does NOT forward-fill or backward-fill missing dates across stocks so
    non-trading days for individual stocks remain explicit ``NaN``s rather
    than fabricated observations.

    Args:
        datasets: Mapping of symbol to preprocessed DataFrame.
        method: ``"union"`` (all observed trading dates across universe) or
            ``"intersection"`` (strictly common trading dates across all stocks).

    Returns:
        Tuple of ``(aligned_per_symbol_dict, combined_aligned_df)``.
    """
    if not datasets:
        raise EmptyDatasetError("Cannot align an empty datasets mapping.")
    if method not in ("union", "intersection"):
        raise ValueError("method must be 'union' or 'intersection'.")

    date_sets = [
        set(pd.to_datetime(df["Date"]).dropna().unique())
        for df in datasets.values()
        if not df.empty
    ]
    if not date_sets:
        raise EmptyDatasetError("All datasets are empty; cannot build date index.")

    common_dates = (
        set.union(*date_sets) if method == "union" else set.intersection(*date_sets)
    )
    if not common_dates:
        raise EmptyDatasetError(
            f"No dates found when aligning datasets with method='{method}'."
        )

    master_index = pd.DatetimeIndex(sorted(common_dates), name="Date")
    aligned_dict: Dict[str, pd.DataFrame] = {}
    combined_frames = []

    for symbol, df in datasets.items():
        if df.empty:
            continue
        indexed = df.copy()
        indexed["Date"] = pd.to_datetime(indexed["Date"])
        indexed = indexed.set_index("Date").reindex(master_index)
        indexed["Symbol"] = symbol
        indexed = indexed.reset_index()
        aligned_dict[symbol] = indexed
        combined_frames.append(indexed)

    combined_df = (
        pd.concat(combined_frames, ignore_index=True)
        .sort_values(["Date", "Symbol"], ascending=[True, True])
        .reset_index(drop=True)
    )
    logger.info(
        "Aligned %d stock(s) on %d dates (method='%s').",
        len(aligned_dict),
        len(master_index),
        method,
    )
    return aligned_dict, combined_df


def save_processed_data(
    datasets: Mapping[str, pd.DataFrame],
    output_dir: Path,
    combined_df: Optional[pd.DataFrame] = None,
    combined_filename: str = "combined_processed.csv",
) -> Dict[str, Path]:
    """Save cleaned per-stock DataFrames and optional combined dataset to CSV.

    Args:
        datasets: Mapping of symbol to cleaned DataFrame.
        output_dir: Target directory (typically ``data/processed/``).
        combined_df: Optional combined multi-stock DataFrame to save.
        combined_filename: Filename for the combined CSV.

    Returns:
        Mapping of symbol (and ``"combined"`` if provided) to saved ``Path``.
    """
    if not datasets:
        raise EmptyDatasetError("Cannot save empty processed datasets.")

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: Dict[str, Path] = {}

    for symbol, df in datasets.items():
        if df.empty:
            logger.warning("Skipping empty processed DataFrame for '%s'.", symbol)
            continue
        out_path = output_dir / f"{symbol}_processed.csv"
        df.to_csv(out_path, index=False)
        saved_paths[symbol] = out_path

    if combined_df is not None and not combined_df.empty:
        combined_path = output_dir / combined_filename
        combined_df.to_csv(combined_path, index=False)
        saved_paths["combined"] = combined_path

    logger.info("Saved %d processed dataset file(s) to '%s'.", len(saved_paths), output_dir)
    return saved_paths
