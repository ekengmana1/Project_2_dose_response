import numpy as np
import pytest

from drc import fit as fit_mod
from drc.fit import fit_curve
from drc.models import hill3, hill4, jac4

DOSES = np.linspace(-2, 1, 7)
TRUE = np.array([1.0, 0.1, -0.5, 1.5])


def simulate(sd, params=TRUE, reps=4, seed=0):
    x = np.repeat(DOSES, reps)
    return x, hill4(x, *params) + np.random.default_rng(seed).normal(0, sd, len(x))


def test_model_values():
    assert hill4(-0.5, *TRUE) == pytest.approx(0.55)
    assert hill3(-50, 0.2, 0, 1) == pytest.approx(1)


def test_jacobian_matches_finite_differences():
    num = np.column_stack([
        (hill4(DOSES, *(TRUE + e)) - hill4(DOSES, *(TRUE - e))) / 2e-6 for e in np.eye(4) * 1e-6
    ])
    assert jac4(DOSES, *TRUE) == pytest.approx(num, abs=1e-6)


# Tolerances are on the median over 40 simulated curves: single noisy curves can be far off.
@pytest.mark.parametrize("sd,tol", [(0.05, 0.05), (0.1, 0.1), (0.2, 0.2)])
def test_recovers_known_parameters(sd, tol):
    est = np.array([fit_curve(*simulate(sd, seed=s), model="4pl").params for s in range(40)])
    err = np.abs(np.median(est, axis=0) - TRUE)
    assert (err[:3] < tol).all()
    assert err[3] < 3 * tol


def test_auto_uses_3pl_for_flat_curves():
    assert fit_curve(*simulate(0.05, [1, 0.95, 0, 1])).model == "3pl"


def test_auto_uses_4pl_when_top_is_not_1():
    f = fit_curve(*simulate(0.03, [1.25, 0.1, -0.5, 1.5]))
    assert f.model == "4pl" and f.params[0] == pytest.approx(1.25, abs=0.1)


def test_soft_l1_resists_an_outlier():
    x, y = simulate(0.03)
    y[13] += 1.5
    err = {k: abs(fit_curve(x, y, "4pl", loss=k).params[2] - TRUE[2])
           for k in ("linear", "soft_l1")}
    assert err["soft_l1"] < err["linear"]


def test_too_few_doses_raises():
    with pytest.raises(ValueError):
        fit_curve(DOSES, np.full(7, np.nan))


def test_start_values_land_near_the_truth():
    """The grid start alone should already be close, before any optimiser step."""
    p = fit_mod.start_values(*simulate(0.05), "4pl")
    assert p == pytest.approx(TRUE, abs=0.25)


def test_grid_start_escapes_a_minimum_that_traps_a_bad_start():
    """Why the grid start exists: from a bad corner the optimiser stays stuck there.

    The bounded problem really does have local minima, so the default path must not depend on
    the optimiser rescuing a poor guess.
    """
    x, y = simulate(0.05)
    default = fit_mod.fit_model(x, y, "4pl")
    trapped = fit_mod.fit_model(x, y, "4pl", start=[0.5, 1.2, 1.0, 10.0])
    # Loose on one noisy curve: the claim here is about the optimum reached, not precision.
    assert default.params == pytest.approx(TRUE, abs=0.3)
    assert np.sum(default.residuals**2) < np.sum(trapped.residuals**2)
