"""Market data preprocessing and alignment module for AlphaForge.

Responsible for calendar alignment, missing value handling, corporate
action adjustments, universe filtering, and persisting clean datasets to
``data/processed/``.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)
