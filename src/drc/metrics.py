"""Summary metrics read off a fitted curve: IC50, AUC, Emax.

All doses are log10 micromolar (see DECISIONS.md). Two IC50s are reported and they are not
interchangeable:

* **Relative IC50** is the fitted `log_ec50`: the inflection point, halfway between top and
  bottom. It always exists, and it is what GDSC publishes as `LN_IC50`.
* **Absolute IC50** is the dose where the curve crosses 0.5 viability. It does not exist when the
  bottom plateau stays above 0.5, which is the common case for a flat or cytostatic curve, and it
  is censored rather than extrapolated when it falls outside the tested doses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import LN10, hill4

HALF = 0.5


@dataclass(frozen=True)
class AbsoluteIC50:
    """The absolute IC50 and whether it is a measurement.

    `status` is one of:

    * `measured` - the crossing lies inside the tested dose range.
    * `above_max` / `below_min` - the fitted curve crosses 0.5 outside the tested doses, so the
      value is an extrapolation. Report it as censored at that limit.
    * `not_reached` - the curve never falls to 0.5 (bottom >= 0.5). There is no crossing to find,
      at any dose.
    * `always_below` - the curve is already below 0.5 at its top plateau. Nothing was measured
      above the crossing either.
    """

    log_ic50: float
    status: str

    @property
    def measured(self) -> bool:
        return self.status == "measured"

    @property
    def censored(self) -> bool:
        """True when the number must not be used as a measurement."""
        return self.status != "measured"


def absolute_ic50(params, lo: float, hi: float) -> AbsoluteIC50:
    """Dose at 50% viability for a Hill curve, with censoring. `lo`/`hi` are the tested doses."""
    top, bottom, log_ec50, h = (float(v) for v in params)
    if bottom >= HALF:
        return AbsoluteIC50(np.nan, "not_reached")
    if top <= HALF:
        return AbsoluteIC50(np.nan, "always_below")
    # Invert hill4 at y = 0.5. The ratio is > 0 exactly when bottom < 0.5 < top.
    x = log_ec50 + np.log10((top - bottom) / (HALF - bottom) - 1.0) / h
    if x > hi:
        return AbsoluteIC50(x, "above_max")
    if x < lo:
        return AbsoluteIC50(x, "below_min")
    return AbsoluteIC50(x, "measured")


def auc(params, lo: float, hi: float) -> float:
    """Mean fitted viability over the log-dose range [lo, hi]: the area, divided by the range.

    Analytic, so it carries no integration error and costs nothing per curve. Lower means more
    sensitive; a curve with no response sits near 1. AUC depends on the range it is taken over,
    so it is comparable only within one dose range (see DECISIONS.md).
    """
    top, bottom, log_ec50, h = (float(v) for v in params)
    if hi <= lo:
        raise ValueError("hi must be above lo")
    a = LN10 * h
    # mean of expit(-a(x - e)) over [lo, hi]; logaddexp keeps a steep slope from overflowing.
    tail = (np.logaddexp(0.0, a * (hi - log_ec50)) - np.logaddexp(0.0, a * (lo - log_ec50))) / a
    sigmoid_mean = 1.0 - tail / (hi - lo)
    return float(bottom + (top - bottom) * sigmoid_mean)


def emax(params, hi: float) -> float:
    """Fitted viability at the highest tested dose: the largest effect actually observed."""
    return float(hill4(hi, *params))


def curve_metrics(fit) -> dict:
    """Every metric for one `Fit`, taken over that curve's own tested dose range."""
    lo, hi = fit.dose_range
    ic50 = absolute_ic50(fit.params, lo, hi)
    top, bottom, log_ec50, h = (float(v) for v in fit.params)
    return {
        "top": top,
        "bottom": bottom,
        "log_ec50": log_ec50,
        "hill": h,
        "log_ic50_abs": ic50.log_ic50,
        "ic50_status": ic50.status,
        "auc": auc(fit.params, lo, hi),
        "emax": emax(fit.params, hi),
        "rmse": fit.rmse,
        "aicc": fit.aicc,
        "model": fit.model,
        "converged": fit.success,
        "min_dose": lo,
        "max_dose": hi,
    }
