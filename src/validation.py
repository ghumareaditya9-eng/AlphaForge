"""Statistical validation and robustness testing module for AlphaForge.

Responsible for out-of-sample evaluation, walk-forward analysis,
sub-period stability checks, and multiple-testing adjustments to guard
against overfitting in alpha discovery.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)
