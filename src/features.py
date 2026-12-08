"""Quantitative feature engineering module for AlphaForge.

Responsible for computing reusable, look-ahead-free cross-sectional and
time-series features (e.g., returns, volatility, liquidity, momentum)
from preprocessed market data.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)
