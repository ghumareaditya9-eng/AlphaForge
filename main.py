"""Entry point for AlphaForge setup verification and market data collection."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from typing import List, Tuple

from config import DEFAULT_CONFIG, setup_logging
from src.data_loader import download_multiple_stocks

CORE_MODULES: Tuple[str, ...] = (
    "src",
    "src.data_loader",
    "src.preprocessing",
    "src.features",
    "src.alpha_signals",
    "src.evaluation",
    "src.portfolio",
    "src.backtest",
    "src.risk_metrics",
    "src.validation",
)


def verify_core_imports() -> List[str]:
    """Attempt to import all AlphaForge core modules.

    Returns:
        List of module names that failed to import.
    """
    failed: List[str] = []
    for module_name in CORE_MODULES:
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # pragma: no cover - defensive diagnostics
            failed.append(f"{module_name} ({exc})")
    return failed


def run_data_collection() -> int:
    """Download historical NSE equity data and report results."""
    logger = setup_logging(level=DEFAULT_CONFIG.log_level)

    if importlib.util.find_spec("yfinance") is None:
        logger.error(
            "yfinance is not installed in the active Python environment. "
            "Run 'pip install -r requirements.txt' and retry."
        )
        return 1

    symbols = DEFAULT_CONFIG.data.default_symbols
    start_date = DEFAULT_CONFIG.data.default_start_date
    end_date = DEFAULT_CONFIG.data.default_end_date
    raw_dir = DEFAULT_CONFIG.paths.raw_data_dir

    logger.info(
        "Starting market data collection for %d symbols (%s to %s)...",
        len(symbols),
        start_date,
        end_date or "latest",
    )

    result = download_multiple_stocks(
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
        output_dir=raw_dir,
        save_individual=True,
    )

    for symbol, path in result.saved_files.items():
        df = result.datasets[symbol]
        logger.info(
            "Verified saved CSV: %s (%d rows, %s to %s)",
            path,
            len(df),
            df["Date"].min().strftime("%Y-%m-%d"),
            df["Date"].max().strftime("%Y-%m-%d"),
        )

    if result.failed_symbols:
        for symbol, reason in result.failed_symbols.items():
            logger.warning("Unavailable/failed symbol '%s': %s", symbol, reason)

    logger.info(
        "Combined multi-stock DataFrame shape: %s | Columns: %s",
        result.combined_df.shape,
        list(result.combined_df.columns),
    )

    return 0 if result.datasets else 1


def main() -> int:
    """Verify project setup and execute the market data collection demo."""
    logger = setup_logging(level=DEFAULT_CONFIG.log_level)
    logger.info("Initializing AlphaForge...")

    try:
        DEFAULT_CONFIG.validate()
    except (OSError, ValueError) as exc:
        logger.error("Configuration validation failed: %s", exc)
        return 1

    failed_modules = verify_core_imports()
    if failed_modules:
        logger.error("Core module import failures: %s", ", ".join(failed_modules))
        return 1

    return run_data_collection()


if __name__ == "__main__":
    sys.exit(main())
