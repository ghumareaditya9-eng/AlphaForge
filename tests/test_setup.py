"""Setup and structural smoke tests for AlphaForge."""

from __future__ import annotations

import importlib
from pathlib import Path

from config import DEFAULT_CONFIG, ProjectConfig, setup_logging


def test_project_directories_exist() -> None:
    """Verify all configured project directories exist."""
    DEFAULT_CONFIG.validate()
    paths = DEFAULT_CONFIG.paths
    expected_dirs = (
        paths.root,
        paths.data_dir,
        paths.raw_data_dir,
        paths.processed_data_dir,
        paths.notebooks_dir,
        paths.reports_dir,
        paths.tests_dir,
        paths.root / "src",
        paths.root / "dashboard",
    )
    for directory in expected_dirs:
        assert isinstance(directory, Path)
        assert directory.is_dir(), f"Missing expected directory: {directory}"


def test_core_modules_importable() -> None:
    """Verify all core AlphaForge modules import without error."""
    modules = (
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
    for mod in modules:
        imported = importlib.import_module(mod)
        assert imported is not None


def test_config_and_logging() -> None:
    """Verify default configuration values and logger initialization."""
    cfg = ProjectConfig()
    cfg.validate()
    assert cfg.market.exchange_suffix == ".NS"
    assert cfg.market.trading_days_per_year == 252
    logger = setup_logging(logger_name="alphaforge_test")
    assert logger.name == "alphaforge_test"
