"""Fit-quality flags.

A flag says "do not read this fit as a measurement", not "this fit failed". Flags are returned
per curve and never change a fitted value: nothing is re-fitted, dropped or clipped on the basis
of a flag. Deciding what to exclude is the analysis's job, which is why the reasons travel with
the table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .fit import LOWER, UPPER

MAX_RMSE = 0.3  # GDSC's own cutoff on the same viability scale
BOUND_TOL = 0.05  # "at a bound" means within 5% of the bound's own value
MAX_CI_WIDTH = 2.0  # log10 units
MAX_REBOUND = 0.2  # viability units a curve may rise after its minimum

FLAGS = (
    "no_converge",
    "high_rmse",
    "ic50_extrapolated",
    "slope_at_bound",
    "wide_ci",
    "non_monotone",
)

H_LO, H_HI = LOWER[3], UPPER[3]


def at_bound(h) -> bool | np.ndarray:
    """Whether the Hill slope sits within 5% of its bound. Also true of the grid's end points."""
    h = np.asarray(h, float)
    return (h <= H_LO * (1 + BOUND_TOL)) | (h >= H_HI * (1 - BOUND_TOL))


def rebound(doses, means) -> float:
    """How far mean viability at the **highest** dose sits above the lowest dose mean.

    Measured from the minimum rather than from the top plateau, so a genuine sigmoid that never
    turns back up scores 0 whatever its depth. Only the last dose counts, because that is what
    "rises at high dose" means: a noise bump in the middle of a flat curve is not hormesis, and
    scoring the largest rise anywhere after the minimum flagged three times as many curves
    without picking out different biology (see DECISIONS.md).
    """
    means = np.asarray(means, float)
    if len(means) < 2:
        return 0.0
    return float(means[-1] - means.min())


def extrapolated(log_ec50, ic50_status, lo, hi) -> bool | np.ndarray:
    """Whether either IC50 of a curve falls outside the doses that were actually tested.

    Both notions count. The relative IC50 (`log_ec50`) is the number GDSC publishes and the one
    this project compares against, and it may sit outside the tested range because the bounds
    allow 2 log units of slack. The absolute IC50 is censored by `ic50_status`. A curve whose
    response was never bracketed by a tested dose is not a measurement under either reading.
    """
    log_ec50 = np.asarray(log_ec50, float)
    out_of_range = np.isfinite(log_ec50) & ((log_ec50 < lo) | (log_ec50 > hi))
    censored = np.isin(ic50_status, ["above_max", "below_min"])
    return out_of_range | censored


def flag_fit(metrics: dict, rebound_value: float = 0.0, ci_width: float = np.nan) -> dict:
    """Flags for one curve, from its metrics row. Unknown CI width leaves `wide_ci` false."""
    return {
        "no_converge": not metrics["converged"],
        "high_rmse": float(metrics["rmse"]) > MAX_RMSE,
        "ic50_extrapolated": bool(
            extrapolated(
                metrics["log_ec50"], metrics["ic50_status"],
                metrics["min_dose"], metrics["max_dose"],
            )
        ),
        "slope_at_bound": bool(at_bound(metrics["hill"])),
        "wide_ci": bool(np.isfinite(ci_width) and ci_width > MAX_CI_WIDTH),
        "non_monotone": rebound_value > MAX_REBOUND,
    }


def add_flags(fits: pd.DataFrame) -> pd.DataFrame:
    """Vectorised flags for a whole fits table, plus `n_flags` and `usable_ic50`.

    `usable_ic50` is the one derived column worth storing: a relative IC50 is usable when the fit
    converged, is not too noisy, has an identified slope and crosses 50% inside the tested doses.
    """
    out = fits.copy()
    ci = out.get("ci_width_log_ic50", pd.Series(np.nan, index=out.index))
    out["no_converge"] = ~out.converged.fillna(False).astype(bool)
    out["high_rmse"] = out.rmse.gt(MAX_RMSE).fillna(False)
    out["ic50_extrapolated"] = extrapolated(
        out.log_ec50, out.ic50_status, out.min_dose, out.max_dose
    )
    out["slope_at_bound"] = out.hill.notna() & at_bound(out.hill.fillna(1.0))
    out["wide_ci"] = (ci > MAX_CI_WIDTH).fillna(False)
    out["non_monotone"] = out.rebound.gt(MAX_REBOUND).fillna(False)
    out[list(FLAGS)] = out[list(FLAGS)].astype(bool)
    out["n_flags"] = out[list(FLAGS)].sum(axis=1)
    out["usable_ic50"] = ~out[
        ["no_converge", "high_rmse", "ic50_extrapolated", "slope_at_bound", "wide_ci"]
    ].any(axis=1)
    return out


def flag_summary(fits: pd.DataFrame) -> pd.DataFrame:
    """Share of curves carrying each flag, per drug, with the curve count."""
    g = fits.groupby("drug")
    out = g[list(FLAGS)].mean()
    out.insert(0, "n_curves", g.size())
    out["any_flag"] = g.apply(lambda d: (d.n_flags > 0).mean(), include_groups=False)
    return out


__all__ = ["FLAGS", "add_flags", "at_bound", "flag_fit", "flag_summary", "rebound"]
