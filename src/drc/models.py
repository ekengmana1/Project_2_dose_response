"""Hill curves in log10 dose. Parameters are always ordered (top, bottom, log_ec50, h)."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

LN10 = np.log(10)


def hill4(x, top, bottom, log_ec50, h):
    """Four-parameter logistic. `x` is log10 dose; viability falls from top to bottom."""
    return bottom + (top - bottom) * expit(-LN10 * h * (np.asarray(x, float) - log_ec50))


def hill3(x, bottom, log_ec50, h):
    """Three-parameter logistic: top fixed at 1, the DMSO level."""
    return hill4(x, 1.0, bottom, log_ec50, h)


def jac4(x, top, bottom, log_ec50, h):
    """Derivatives of hill4 with respect to its four parameters, one column each."""
    d = np.asarray(x, float) - log_ec50
    s = expit(-LN10 * h * d)
    slope = (top - bottom) * s * (1 - s) * LN10
    return np.column_stack([s, 1 - s, slope * h, -slope * d])
