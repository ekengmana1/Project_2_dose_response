"""Fit one dose-response curve."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .models import hill4, jac4

LOWER = np.array([0.5, -0.2, -np.inf, 0.1])
UPPER = np.array([1.5, 1.2, np.inf, 10.0])
EC50_MARGIN = 2.0  # log10 units allowed outside the tested range
FLAT_VIABILITY = 0.7  # curves that never fall below this get the 3PL
GRID_H = np.array([0.1, 0.3, 0.6, 1.0, 1.7, 3.0, 5.0, 10.0])
SOFT_L1_SCALE = 0.1  # residual size (viability units) where soft-L1 starts to down-weight


@dataclass
class Fit:
    params: np.ndarray  # top, bottom, log_ec50, h
    model: str  # "3pl" or "4pl"
    x: np.ndarray
    y: np.ndarray
    success: bool
    loss: str = "linear"

    @property
    def fitted(self) -> np.ndarray:
        return hill4(self.x, *self.params)

    @property
    def residuals(self) -> np.ndarray:
        return self.y - self.fitted

    @property
    def rmse(self) -> float:
        return float(np.sqrt(np.mean(self.residuals**2)))

    @property
    def n_params(self) -> int:
        return 3 if self.model == "3pl" else 4

    @property
    def aicc(self) -> float:
        """AIC with the small-sample correction; the error variance counts as a parameter."""
        n, k = len(self.y), self.n_params + 1
        if n - k - 1 <= 0:
            return np.inf
        rss = max(float(np.sum(self.residuals**2)), 1e-12)
        return n * np.log(rss / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1)

    @property
    def dose_range(self) -> tuple[float, float]:
        return float(self.x.min()), float(self.x.max())


def dose_means(x, y) -> tuple[np.ndarray, np.ndarray]:
    """Mean response at each dose, doses ascending. Rounding merges 10.0 and 9.9999 uM."""
    key = np.round(x, 2)
    doses = np.unique(key)
    return doses, np.array([y[key == d].mean() for d in doses])


def bounds(x) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = LOWER.copy(), UPPER.copy()
    lo[2], hi[2] = x.min() - EC50_MARGIN, x.max() + EC50_MARGIN
    return lo, hi


def start_values(x, y, model: str = "4pl") -> np.ndarray:
    """Best point of a coarse (log EC50, h) grid.

    Once log EC50 and h are fixed the curve is linear in top and bottom, so the best plateaus have
    a closed form and the whole grid costs one matrix product. Searching the full bounded range
    avoids the local minima that a single data-driven guess falls into.
    """
    lo, hi = bounds(x)
    ec50, h = (g.ravel() for g in np.meshgrid(np.arange(lo[2], hi[2] + 0.1, 0.2), GRID_H))
    s = hill4(x, 1.0, 0.0, ec50[:, None], h[:, None])  # one row per grid point
    r = 1 - s
    srr, ssr, sry = (r * r).sum(1) + 1e-9, (s * r).sum(1), r @ y
    top = np.ones(len(h))
    if model == "4pl":
        sss, ssy = (s * s).sum(1) + 1e-9, s @ y
        det = np.maximum(sss * srr - ssr**2, 1e-9)
        top = np.clip((ssy * srr - sry * ssr) / det, lo[0], hi[0])
    # Bottom is re-solved for the clipped top, so clipping never leaves a mismatched pair.
    bottom = np.clip((sry - top * ssr) / srr, lo[1], hi[1])
    rss = ((top[:, None] * s + bottom[:, None] * r - y) ** 2).sum(1)
    i = np.argmin(rss)
    return np.array([top[i], bottom[i], ec50[i], h[i]])


def fit_model(x, y, model: str = "4pl", loss: str = "linear", start=None) -> Fit:
    """Least-squares fit of one model within bounds, from one set of starting values."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    lo, hi = bounds(x)
    p0 = start_values(x, y, model) if start is None else np.array(start, float)
    free = slice(1, 4) if model == "3pl" else slice(0, 4)
    p0 = np.clip(p0, lo + 1e-6, hi - 1e-6)

    def full(q):
        return np.concatenate([[1.0], q]) if model == "3pl" else q

    r = least_squares(
        lambda q: hill4(x, *full(q)) - y,
        p0[free],
        jac=lambda q: jac4(x, *full(q))[:, free],
        bounds=(lo[free], hi[free]),
        method="dogbox",
        loss=loss,
        f_scale=SOFT_L1_SCALE,
        x_scale=np.array([0.5, 0.5, 1.0, 1.0])[free],
        max_nfev=500,
    )
    return Fit(full(r.x), model, x, y, bool(r.success), loss)


def fit_curve(x, y, model: str = "auto", loss: str = "linear") -> Fit:
    """Fit replicate wells of one curve. `x` is log10 uM, `y` is viability.

    model="auto": 3PL if no dose mean falls below 0.7, otherwise the lower AICc of 3PL and 4PL.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(np.unique(np.round(x, 2))) < 5:
        raise ValueError("need at least 5 distinct doses with finite viability")
    if model != "auto":
        return fit_model(x, y, model, loss)
    three = fit_model(x, y, "3pl", loss)
    if dose_means(x, y)[1].min() >= FLAT_VIABILITY:
        return three
    four = fit_model(x, y, "4pl", loss)
    return four if four.aicc < three.aicc else three
