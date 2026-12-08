"""Alpha signal evaluation module for AlphaForge.

Responsible for measuring predictive power prior to portfolio simulation,
including Information Coefficient (IC / Rank IC), IC decay across horizons,
quantile spread analysis, and signal turnover diagnostics.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)
