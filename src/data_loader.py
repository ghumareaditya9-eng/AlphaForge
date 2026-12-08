"""Historical market data ingestion module for AlphaForge.

Responsible for fetching, caching, and validating historical OHLCV data
for Indian equities (NSE/BSE) and benchmark indices via ``yfinance`` and
local storage in ``data/raw/``.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)
