import numpy as np
import pandas as pd
import pytest
from conftest import DOSES, TRUE, simulate

from drc.fit import fit_curve, fit_many
from drc.metrics import curve_metrics
from drc.qc import FLAGS, add_flags, at_bound, extrapolated, flag_fit, flag_summary, rebound


def metrics_for(params, sd=0.03, **kw):
    return curve_metrics(fit_curve(*simulate(sd, params, **kw), model="4pl"))


def test_at_bound_only_near_the_hill_bounds():
    assert at_bound([0.1, 0.104, 9.6, 10.0]).tolist() == [True, True, True, True]
    assert not at_bound([0.2, 1.0, 5.0]).any()


def test_rebound_measures_the_last_dose_against_the_minimum():
    assert rebound(DOSES, [1, 1, 0.5, 0.2, 0.2, 0.2, 0.2]) == 0.0
    assert rebound(DOSES, [1, 1, 0.5, 0.2, 0.3, 0.4, 0.7]) == pytest.approx(0.5)
    # A bump in the middle is not a rise at high dose.
    assert rebound(DOSES, [1, 1, 0.5, 0.2, 0.9, 0.3, 0.2]) == pytest.approx(0.0)
    assert rebound([0], [1.0]) == 0.0


def test_extrapolated_covers_both_ic50s():
    """A flat curve's relative IC50 can sit outside the tested doses with nothing censored."""
    assert extrapolated(3.0, "not_reached", -2, 1)
    assert extrapolated(0.0, "above_max", -2, 1)
    assert not extrapolated(0.0, "not_reached", -2, 1)
    assert not extrapolated(np.nan, "not_reached", -2, 1)  # a failed fit is no_converge, not this


def test_a_clean_responsive_curve_carries_no_flags():
    assert not any(flag_fit(metrics_for(TRUE)).values())


def test_flags_fire_one_at_a_time():
    assert flag_fit(metrics_for(TRUE) | {"converged": False})["no_converge"]
    assert flag_fit(metrics_for(TRUE) | {"rmse": 0.4})["high_rmse"]
    assert flag_fit(metrics_for(TRUE) | {"ic50_status": "above_max"})["ic50_extrapolated"]
    assert flag_fit(metrics_for(TRUE) | {"log_ec50": 2.5})["ic50_extrapolated"]
    assert flag_fit(metrics_for(TRUE) | {"hill": 9.9})["slope_at_bound"]
    assert flag_fit(metrics_for(TRUE), rebound_value=0.5)["non_monotone"]
    assert flag_fit(metrics_for(TRUE), ci_width=3.0)["wide_ci"]


def test_wide_ci_is_false_when_no_interval_is_known():
    """Stage 3 has no bootstrap yet: an unknown width must not read as a passed check either way."""
    assert not flag_fit(metrics_for(TRUE))["wide_ci"]
    assert not flag_fit(metrics_for(TRUE), ci_width=np.nan)["wide_ci"]


def test_a_flat_curve_is_flagged_rather_than_quietly_fitted():
    """A flat curve has no identifiable slope, and the flags are how that gets reported."""
    flags = flag_fit(metrics_for([1.0, 0.98, 0.0, 1.0], sd=0.05))
    assert flags["slope_at_bound"] or flags["ic50_extrapolated"]


def test_add_flags_matches_flag_fit_row_by_row():
    rows, rebounds = [], [0.0, 0.5, 0.0]
    for params, r in zip([TRUE, [1.0, 0.95, 0, 1], [1.0, 0.1, 2.0, 1.5]], rebounds, strict=True):
        rows.append(metrics_for(params) | {"rebound": r})
    table = add_flags(pd.DataFrame(rows))
    for i, row in enumerate(rows):
        assert table.loc[i, list(FLAGS)].to_dict() == flag_fit(row, rebounds[i])
    assert table.n_flags.tolist() == [int(table.loc[i, list(FLAGS)].sum()) for i in range(3)]
    assert table.usable_ic50.tolist() == [True, False, False]


def test_add_flags_handles_a_failed_fit_row():
    """A curve that raised has no parameters at all; the flags must still come out boolean."""
    table = add_flags(
        pd.DataFrame([{"converged": False, "rmse": np.nan, "ic50_status": None, "hill": np.nan,
                       "rebound": np.nan, "log_ec50": np.nan, "min_dose": -2.0,
                       "max_dose": 1.0}])
    )
    assert table.loc[0, list(FLAGS)].tolist() == [True, False, False, False, False, False]
    assert not table.usable_ic50[0]


# --- fit_many ---------------------------------------------------------------------------------


def wells_frame(curves):
    """A normalised well table: {(drug, cell_line): params or None for all-NaN}."""
    parts = []
    for (drug, line), params in curves.items():
        nan_wells = (np.repeat(DOSES, 4), np.full(28, np.nan))
        x, y = nan_wells if params is None else simulate(0.03, params)
        parts.append(pd.DataFrame({
            "drug": drug, "cell_line": line, "plate": 1, "drug_id": 1,
            "conc_um": 10.0**x, "viability": y,
        }))
    return pd.concat(parts, ignore_index=True)


def test_fit_many_returns_one_row_per_curve_with_identity_kept():
    wells = wells_frame({("A", "L1"): TRUE, ("A", "L2"): [1, 0.95, 0, 1], ("B", "L1"): TRUE})
    out = fit_many(wells, workers=1)
    curves = list(zip(out.drug, out.cell_line, strict=True))
    assert curves == [("A", "L1"), ("A", "L2"), ("B", "L1")]
    assert out.converged.all() and out.error.isna().all()
    assert (out.n_wells == 28).all() and (out.n_doses == 7).all() and (out.drug_id == 1).all()
    assert out.loc[0, "log_ec50"] == pytest.approx(TRUE[2], abs=0.15)


def test_fit_many_survives_an_all_nan_cell_line_and_records_why():
    wells = wells_frame({("A", "good"): TRUE, ("A", "dead"): None})
    out = fit_many(wells, workers=1).set_index("cell_line")
    assert len(out) == 2
    assert out.loc["dead", "error"].startswith("ValueError")
    assert not out.loc["dead", "converged"] and np.isnan(out.loc["dead", "auc"])
    assert out.loc["good", "converged"] and pd.isna(out.loc["good", "error"])
    assert add_flags(out.reset_index()).no_converge.tolist() == [True, False]


def test_flag_summary_reports_shares_per_drug():
    wells = wells_frame({("A", "L1"): TRUE, ("A", "L2"): TRUE, ("B", "L1"): [1, 0.95, 0, 1]})
    s = flag_summary(add_flags(fit_many(wells, workers=1)))
    assert s.n_curves.to_dict() == {"A": 2, "B": 1}
    assert s.loc["A", "any_flag"] == 0.0 and s.loc["B", "any_flag"] == 1.0


def test_fit_many_runs_in_parallel_above_the_worker_threshold():
    """The process-pool path: jobs must pickle and come back in key order, same as serial."""
    curves = {("A", f"L{i:02d}"): TRUE for i in range(40)}
    parallel = fit_many(wells_frame(curves), workers=2)
    serial = fit_many(wells_frame(curves), workers=1)
    assert parallel.cell_line.tolist() == sorted(k[1] for k in curves)
    pd.testing.assert_frame_equal(parallel, serial)
