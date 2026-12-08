"""Portfolio construction module for AlphaForge.

Responsible for translating alpha scores into target portfolio weights
under practical constraints (long/short or long-only, position caps,
sector/beta neutralization, and turnover controls).
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)
