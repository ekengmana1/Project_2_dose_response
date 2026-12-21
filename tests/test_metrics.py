import numpy as np
import pytest
from conftest import DOSES, simulate
from scipy.integrate import quad

from drc.fit import fit_curve
from drc.metrics import absolute_ic50, auc, curve_metrics, emax
from drc.models import hill4

RESPONSIVE = [1.0, 0.1, -0.5, 1.5]


def test_auc_matches_numeric_integration():
    for p in (RESPONSIVE, [1.0, 0.0, -3.0, 0.3], [1.2, 0.9, 0.5, 8.0]):
        numeric = quad(lambda x: hill4(x, *p), -2, 1, limit=200)[0] / 3  # noqa: B023
        assert auc(p, -2, 1) == pytest.approx(numeric, abs=1e-3)


def test_auc_is_bounded_by_the_plateaus_and_falls_with_potency():
    assert auc([1.0, 0.2, 5.0, 1.0], -2, 1) == pytest.approx(1.0, abs=1e-3)  # untouched
    assert auc([1.0, 0.2, -5.0, 1.0], -2, 1) == pytest.approx(0.2, abs=1e-3)  # fully killed
    potencies = [auc(RESPONSIVE[:2] + [e, 1.5], -2, 1) for e in (-1.5, -0.5, 0.5)]
    assert potencies == sorted(potencies)


def test_auc_needs_a_real_range():
    with pytest.raises(ValueError):
        auc(RESPONSIVE, 1.0, 1.0)


def test_auc_survives_a_steep_slope_at_an_extreme_dose():
    """logaddexp instead of exp: a slope of 10 three log units out must not overflow."""
    assert auc([1.0, 0.0, -5.0, 10.0], -2, 1) == pytest.approx(0.0, abs=1e-9)


def test_absolute_ic50_inverts_the_curve():
    ic50 = absolute_ic50(RESPONSIVE, -2, 1)
    assert ic50.measured and not ic50.censored
    assert hill4(ic50.log_ic50, *RESPONSIVE) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "params,status",
    [
        ([1.0, 0.6, -0.5, 1.5], "not_reached"),  # bottom above 0.5: no crossing at any dose
        ([0.4, 0.0, -0.5, 1.5], "always_below"),  # top plateau already below 0.5
        ([1.0, 0.1, 2.5, 1.5], "above_max"),  # crossing beyond the tested doses
        ([1.0, 0.1, -4.0, 1.5], "below_min"),
    ],
)
def test_absolute_ic50_censoring(params, status):
    ic50 = absolute_ic50(params, -2, 1)
    assert ic50.status == status and ic50.censored
    # No crossing exists at all -> no number; an extrapolated crossing is kept, but censored.
    assert np.isnan(ic50.log_ic50) == (status in ("not_reached", "always_below"))


def test_emax_is_the_curve_at_the_top_dose():
    assert emax(RESPONSIVE, 1.0) == pytest.approx(hill4(1.0, *RESPONSIVE))


def test_flat_curve_reports_no_ic50_and_auc_near_one():
    """The headline no-response case: a sensible row, not an exception and not a fake number."""
    m = curve_metrics(fit_curve(*simulate(0.05, [1.0, 1.0, 0.0, 1.0])))
    assert m["ic50_status"] == "not_reached"
    assert np.isnan(m["log_ic50_abs"])
    assert m["auc"] == pytest.approx(1.0, abs=0.05)
    assert m["emax"] == pytest.approx(1.0, abs=0.05)


def test_complete_kill_curve_reports_a_finite_ic50_inside_the_range():
    m = curve_metrics(fit_curve(*simulate(0.05, [1.0, 0.0, -0.5, 1.5]), model="4pl"))
    assert m["bottom"] == pytest.approx(0.0, abs=0.05)
    assert m["ic50_status"] == "measured"
    assert DOSES.min() < m["log_ic50_abs"] < DOSES.max()
    assert m["auc"] < 0.6
