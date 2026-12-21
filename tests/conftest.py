"""Shared simulated curves. Tests import these directly: pytest puts this directory on the path."""

import numpy as np

from drc.models import hill4

DOSES = np.linspace(-2, 1, 7)  # 7 half-log steps, the GDSC2 dose series
TRUE = np.array([1.0, 0.1, -0.5, 1.5])


def simulate(sd, params=TRUE, reps=4, seed=0):
    """Replicate wells from a known curve with Gaussian noise. Returns (x, y) in log10 uM."""
    x = np.repeat(DOSES, reps)
    return x, hill4(x, *params) + np.random.default_rng(seed).normal(0, sd, len(x))
