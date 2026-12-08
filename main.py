"""Entry point for verifying AlphaForge project initialization and imports."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from typing import Dict, List, Tuple

from config import DEFAULT_CONFIG, setup_logging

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

REQUIRED_PACKAGES: Tuple[str, ...] = (
    "numpy",
    "pandas",
    "scipy",
    "statsmodels",
    "matplotlib",
    "plotly",
    "streamlit",
    "yfinance",
    "pytest",
    "jupyter",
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


def check_dependencies() -> Dict[str, bool]:
    """Check whether required third-party packages are discoverable.

    Returns:
        Mapping of package name to availability boolean.
    """
    return {
        pkg: importlib.util.find_spec(pkg) is not None for pkg in REQUIRED_PACKAGES
    }


def main() -> int:
    """Run project initialization checks and report environment status.

    Returns:
        Exit code: 0 if project structure and internal imports succeed, 1 otherwise.
    """
    logger = setup_logging(level=DEFAULT_CONFIG.log_level)
    logger.info("Initializing AlphaForge setup verification...")
    logger.info("Project root: %s", DEFAULT_CONFIG.paths.root)

    try:
        DEFAULT_CONFIG.validate()
        logger.info("Configuration and directory layout verified.")
    except (OSError, ValueError) as exc:
        logger.error("Configuration validation failed: %s", exc)
        return 1

    failed_modules = verify_core_imports()
    if failed_modules:
        logger.error("Core module import failures: %s", ", ".join(failed_modules))
        return 1
    logger.info("All %d core AlphaForge modules imported successfully.", len(CORE_MODULES))

    dep_status = check_dependencies()
    missing = [pkg for pkg, available in dep_status.items() if not available]
    if missing:
        logger.warning(
            "Missing third-party packages in current Python environment: %s. "
            "Install them via 'pip install -r requirements.txt'.",
            ", ".join(missing),
        )
    else:
        logger.info("All %d required third-party packages are installed.", len(dep_status))

    logger.info("AlphaForge setup verification complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
