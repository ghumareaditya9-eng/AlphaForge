"""Backtesting engine module for AlphaForge.

Responsible for simulating historical portfolio execution with explicit
rebalancing schedules, transaction costs, slippage assumptions, and
strict prevention of look-ahead bias.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)
