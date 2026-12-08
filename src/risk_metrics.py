"""Risk and performance analytics module for AlphaForge.

Responsible for computing return, volatility, Sharpe, Sortino, Calmar,
maximum drawdown, Value-at-Risk (VaR), Expected Shortfall, and benchmark-
relative risk metrics from realized backtest return series.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)
