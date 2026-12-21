"""Figures are checked for the things that silently go wrong: wrong units on an axis, a band
that claims doses a drug never saw, and a figure that cannot be drawn at all from a table that
contains failed fits."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from drc import plot  # noqa: E402


@pytest.fixture
def fits():
    rng = np.random.default_rng(0)
    rows = []
    for drug, lo, hi in [("Low-dose drug", -5.0, -2.0), ("High-dose drug", -2.0, 1.0)]:
        for i in range(30):
            ec50 = lo + rng.uniform(-1, 4)
            rows.append({
                "drug": drug, "cell_line": f"L{i:02d}", "min_dose": lo, "max_dose": hi,
                "log_ec50": ec50, "auc": rng.uniform(0.2, 1.0), "hill": 1.0, "rmse": 0.05,
                "rebound": 0.0, "converged": True,
                "ic50_status": "measured" if ec50 < hi else "above_max",
            })
    from drc.qc import add_flags

    return add_flags(pd.DataFrame(rows))


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_ic50_by_drug_bands_follow_each_drugs_own_doses(fits):
    fig = plot.ic50_by_drug(fits)
    left = fig.axes[0]
    bands = sorted(
        (p.get_x(), p.get_x() + p.get_width()) for p in left.patches if hasattr(p, "get_width")
    )
    assert bands == [(-5.0, -2.0), (-2.0, 1.0)]  # one band per drug, not one across the axis
    assert "log10" in left.get_xlabel()
    assert [t.get_text() for t in left.get_yticklabels()] == plot.drug_order(fits)


def test_ic50_by_drug_status_bars_sum_to_one_per_drug(fits):
    right = plot.ic50_by_drug(fits).axes[1]
    widths = np.array([b.get_width() for b in right.containers[0].patches])
    for container in right.containers[1:]:
        widths = widths + np.array([b.get_width() for b in container.patches])
    assert widths == pytest.approx(1.0)


def test_waterfall_plots_every_curve_once_and_names_in_range_lines(fits):
    ax = plot.ic50_waterfall(fits, "High-dose drug", n_label=2).axes[0]
    plotted = sum(len(c.get_offsets()) for c in ax.collections)
    assert plotted == 30
    named = [t.get_text() for t in ax.texts]
    inside = fits[(fits.drug == "High-dose drug") & ~fits.ic50_extrapolated]
    assert named == inside.sort_values("log_ec50").cell_line.head(2).tolist()


def test_every_figure_survives_a_table_with_a_failed_fit(fits):
    broken = pd.concat([
        fits,
        pd.DataFrame([{"drug": "Low-dose drug", "cell_line": "dead", "converged": False,
                       "min_dose": -5.0, "max_dose": -2.0}]),
    ], ignore_index=True)
    from drc.qc import add_flags

    broken = add_flags(broken.assign(rebound=np.nan, hill=np.nan))
    for build in (plot.ic50_by_drug, plot.ic50_waterfalls, plot.ic50_vs_auc, plot.qc_flags):
        assert build(broken) is not None


def test_save_writes_png_and_svg(fits, tmp_path):
    paths = plot.save(plot.qc_flags(fits), "qc", tmp_path / "figures")
    assert [p.name for p in paths] == ["qc.png", "qc.svg"]
    assert all(p.stat().st_size > 1000 for p in paths)


def test_compare_screens_pairs_shared_cell_lines_only(fits):
    """The paired panels must use the intersection, not whatever each screen happens to hold."""
    trimmed = fits[~((fits.drug == "High-dose drug") & (fits.cell_line == "L00"))]
    fig = plot.compare_screens(trimmed, "Low-dose drug", "High-dose drug")
    strip, ic50, auc = fig.axes
    assert [t.get_text() for t in strip.get_yticklabels()] == ["Low-dose drug", "High-dose drug"]
    assert sum(len(c.get_offsets()) for c in ic50.collections) == 29  # 30 lines, 1 dropped
    assert "Spearman" in ic50.texts[0].get_text()
    assert auc.get_xlim() == auc.get_ylim()  # identity line only means anything on equal axes
