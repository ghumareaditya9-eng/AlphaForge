"""Project-wide configuration and logging utilities for AlphaForge.

All filesystem paths are derived relative to the project root using
``pathlib.Path`` to ensure portability across environments.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

# Base project directory resolved relative to this file.
PROJECT_ROOT: Path = Path(__file__).resolve().parent


@dataclass(frozen=True)
class PathConfig:
    """Relative directory layout for data, notebooks, and reports."""

    root: Path = PROJECT_ROOT
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    raw_data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "raw")
    processed_data_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "processed"
    )
    notebooks_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "notebooks")
    reports_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "reports")
    tests_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "tests")

    def ensure_directories(self) -> None:
        """Create required project directories if they do not already exist.

        Raises:
            OSError: If a directory cannot be created due to permissions or I/O error.
        """
        directories = (
            self.data_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.notebooks_dir,
            self.reports_dir,
            self.tests_dir,
        )
        for directory in directories:
            try:
                directory.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise OSError(
                    f"Failed to create required directory '{directory}': {exc}"
                ) from exc


@dataclass(frozen=True)
class MarketConfig:
    """Configuration for the target equity market (Indian equities / NSE)."""

    exchange_suffix: str = ".NS"
    benchmark_ticker: str = "^NSEI"
    currency: str = "INR"
    trading_days_per_year: int = 252


@dataclass(frozen=True)
class DataConfig:
    """Configuration for historical market data collection."""

    default_symbols: Tuple[str, ...] = (
        "RELIANCE.NS",
        "TCS.NS",
        "INFY.NS",
        "HDFCBANK.NS",
        "ICICIBANK.NS",
    )
    default_start_date: str = "2020-01-01"
    default_end_date: Optional[str] = None


@dataclass(frozen=True)
class BacktestConfig:
    """Default simulation assumptions for research backtests."""

    initial_capital: float = 1_000_000.0
    transaction_cost_bps: float = 10.0
    slippage_bps: float = 5.0
    risk_free_rate_annual: float = 0.065

    def validate(self) -> None:
        """Validate backtest parameters.

        Raises:
            ValueError: If any numeric assumption is invalid.
        """
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be strictly positive.")
        if self.transaction_cost_bps < 0 or self.slippage_bps < 0:
            raise ValueError("transaction_cost_bps and slippage_bps must be non-negative.")
        if not 0.0 <= self.risk_free_rate_annual < 1.0:
            raise ValueError("risk_free_rate_annual must be in [0.0, 1.0).")


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level configuration container for AlphaForge."""

    paths: PathConfig = field(default_factory=PathConfig)
    market: MarketConfig = field(default_factory=MarketConfig)
    data: DataConfig = field(default_factory=DataConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    log_level: int = logging.INFO

    def validate(self) -> None:
        """Validate configuration integrity and ensure directory structure."""
        self.paths.ensure_directories()
        self.backtest.validate()


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
    logger_name: str = "alphaforge",
) -> logging.Logger:
    """Configure and return a structured logger for AlphaForge.

    Args:
        level: Logging threshold (e.g., ``logging.INFO``, ``logging.DEBUG``).
        log_file: Optional path to a log file. If provided, parent directories
            are created automatically.
        logger_name: Name of the logger instance.

    Returns:
        Configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except OSError as exc:
            logger.warning("Could not initialize file logging at '%s': %s", log_file, exc)

    return logger


# Default shared configuration instance.
DEFAULT_CONFIG = ProjectConfig()
