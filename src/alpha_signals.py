"""Alpha signal definitions and transformations for AlphaForge.

Responsible for expressing candidate predictive trading signals (alphas),
cross-sectional standardization (z-scoring, rank normalization), and
signal combination interfaces.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)
