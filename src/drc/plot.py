"""Figures for the fits table. Every function takes the output of `fit_many` + `qc.add_flags`.

House style in one place: one hue per meaning, a recessive grid, no chart junk. Colour never
carries identity on its own - every series is also named by a direct label or a legend entry, and
the numbers behind each figure are in `results/tables/fits.parquet`.

Doses are log10 micromolar throughout, and each drug's tested dose range is drawn as a band, so a
value plotted outside its band is visibly an extrapolation rather than a measurement.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from .qc import FLAGS

# Categorical slots in fixed order, plus text and surface inks (light surface).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK_MUTED, GRID = "#191919", "#666666", "#d8d8d8"
MEASURED, CENSORED, BAND = SERIES[0], "#9c9c9c", "#eef1f4"

STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.alpha": 0.7,
    "font.size": 9.5,
    "text.color": INK,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 2,
    "savefig.bbox": "tight",
    "savefig.dpi": 200,
}

# Absolute-IC50 status, in the order it is stacked. "not_reached" is an absence, so it takes the
# neutral grey rather than a categorical hue.
STATUS_COLORS = {
    "measured": SERIES[0],
    "above_max": SERIES[1],
    "below_min": SERIES[2],
    "not_reached": CENSORED,
}
STATUS_LABELS = {
    "measured": "measured inside tested doses",
    "above_max": "crossing above top dose",
    "below_min": "crossing below lowest dose",
    "not_reached": "never reaches 50% (no crossing)",
}


def use_style() -> None:
    mpl.rcParams.update(STYLE)


def save(fig, name: str, out_dir: Path | str) -> list[Path]:
    """Write one figure as both PNG and SVG and return the paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.{ext}" for ext in ("png", "svg")]
    for p in paths:
        fig.savefig(p)
    return paths


def drug_order(fits: pd.DataFrame) -> list[str]:
    """Drugs ordered by their tested dose range, so panels read from lowest doses to highest."""
    return list(fits.groupby("drug").max_dose.median().sort_values().index)


def _dose_band(ax, lo: float, hi: float, horizontal: bool, row: float | None = None) -> None:
    """Shade the doses a drug was actually tested at.

    `row` restricts the band to one row of a strip plot; drugs differ by up to 1,000-fold in dose
    range, so a band drawn across the whole axis would claim doses that drug never saw.
    """
    if row is None:
        (ax.axvspan if horizontal else ax.axhspan)(lo, hi, color=BAND, zorder=0, lw=0)
    else:
        ax.add_patch(
            mpl.patches.Rectangle((lo, row - 0.42), hi - lo, 0.84, color=BAND, zorder=0, lw=0)
        )


def ic50_by_drug(fits: pd.DataFrame, axes=None):
    """Relative IC50 per drug: where each curve's half-way point falls against the doses tested.

    Left: one row per drug, every curve a dot, blue inside the tested range and grey outside it,
    with the median marked. Right: whether an absolute IC50 (a crossing of 50% viability) exists
    at all. The two panels say different things - the relative IC50 always exists, the absolute
    one usually does not.
    """
    use_style()
    if axes is None:
        fig, axes = plt.subplots(
            1, 2, figsize=(13, 0.75 * fits.drug.nunique() + 2.6),
            gridspec_kw={"width_ratios": [2.4, 1], "wspace": 0.08},
        )
    else:
        fig = axes[0].figure
    left, right = axes
    drugs = drug_order(fits)
    rng = np.random.default_rng(0)

    for i, drug in enumerate(drugs):
        d = fits[fits.drug == drug].dropna(subset=["log_ec50"])
        lo, hi = d.min_dose.median(), d.max_dose.median()
        _dose_band(left, lo, hi, horizontal=True, row=i)
        if i == 0:  # the band means the same on every row; name it once
            left.text(lo, i - 0.38, " doses tested", color=INK_MUTED, fontsize=8, ha="left",
                      va="top", zorder=4)
        y = i + rng.uniform(-0.26, 0.26, len(d))
        inside = ~d.ic50_extrapolated.to_numpy()
        for mask, color in ((inside, MEASURED), (~inside, CENSORED)):
            left.scatter(d.log_ec50[mask], y[mask], s=7, c=color, alpha=0.45, lw=0, zorder=3)
        med = d.log_ec50.median()
        left.plot([med, med], [i - 0.34, i + 0.34], color=INK, lw=2, zorder=4,
                  solid_capstyle="butt")
        left.text(med, i - 0.30, f" median {med:+.2f}", color=INK, fontsize=8, ha="left",
                  va="center", zorder=5,
                  path_effects=[pe.withStroke(linewidth=3, foreground="white")])

    left.set_yticks(range(len(drugs)), drugs)
    left.set_ylim(len(drugs) - 0.5, -0.7)
    left.set_xlabel("relative IC50 (log10 µM)")
    left.set_title("Relative IC50 per curve, against the doses tested")
    left.grid(axis="y", visible=False)
    # Named, not colour-only: the two groups are labelled on the panel itself.
    left.scatter([], [], s=24, c=MEASURED, label="inside tested doses")
    left.scatter([], [], s=24, c=CENSORED, label="outside tested doses (extrapolated)")
    left.legend(loc="lower left", bbox_to_anchor=(0, 1.06), ncols=2)

    shares = (
        pd.crosstab(fits.drug, fits.ic50_status, normalize="index")
        .reindex(index=drugs, columns=list(STATUS_COLORS), fill_value=0.0)
    )
    base = np.zeros(len(drugs))
    for status in STATUS_COLORS:
        v = shares[status].to_numpy()
        right.barh(range(len(drugs)), v, left=base, height=0.62, color=STATUS_COLORS[status],
                   label=STATUS_LABELS[status], zorder=3)
        for i, (x, w) in enumerate(zip(base, v, strict=True)):
            if w > 0.08:  # selective labels: only where the segment can hold one
                right.text(x + w / 2, i, f"{w:.0%}", color="white", fontsize=8, ha="center",
                           va="center", zorder=4, fontweight="bold")
        base = base + v
    right.set_yticks(range(len(drugs)), [])
    right.set_ylim(len(drugs) - 0.5, -0.7)
    right.set_xlim(0, 1)
    right.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
    right.set_xlabel("share of curves")
    right.set_title("Absolute IC50: does the curve cross 50%?")
    right.grid(axis="y", visible=False)
    right.legend(loc="lower left", bbox_to_anchor=(0, 1.06), ncols=2)
    return fig


def ic50_waterfall(fits: pd.DataFrame, drug: str, ax=None, n_label: int = 3):
    """Cell lines ranked by relative IC50 for one drug, most sensitive first.

    The shaded band is the tested dose range: points above it are curves whose half-way point was
    never bracketed by a dose, which is why they are drawn grey and must not be read as potency.
    """
    use_style()
    ax = ax or plt.subplots(figsize=(6, 4))[1]
    d = fits[fits.drug == drug].dropna(subset=["log_ec50"]).sort_values("log_ec50")
    rank = np.arange(len(d))
    inside = ~d.ic50_extrapolated.to_numpy()
    _dose_band(ax, d.min_dose.median(), d.max_dose.median(), horizontal=False)
    for mask, color, label in (
        (inside, MEASURED, "inside tested doses"),
        (~inside, CENSORED, "extrapolated"),
    ):
        ax.scatter(rank[mask], d.log_ec50.to_numpy()[mask], s=6, c=color, lw=0, label=label,
                   zorder=3)
    # Name the most sensitive lines whose IC50 was actually bracketed by a dose. Naming the very
    # lowest points instead would name curves parked on the fitter's lower bound, which say
    # nothing about potency.
    for j, i in enumerate(np.flatnonzero(inside)[:n_label]):
        ax.annotate(d.cell_line.iloc[i], (rank[i], d.log_ec50.iloc[i]), fontsize=8,
                    color=INK_MUTED, va="center", textcoords="offset points",
                    xytext=(8, -9 * j - 2), zorder=4)
    ax.set_title(f"{drug}  ({inside.sum()} of {len(d)} inside tested doses)")
    ax.set_xlabel("cell lines, ranked by IC50")
    ax.set_ylabel("relative IC50 (log10 µM)")
    ax.margins(x=0.02)
    return ax.figure


def ic50_waterfalls(fits: pd.DataFrame, ncols: int = 3):
    """One waterfall per drug, on each drug's own dose scale."""
    use_style()
    drugs = drug_order(fits)
    nrows = int(np.ceil(len(drugs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.4 * nrows), squeeze=False)
    for ax, drug in zip(axes.ravel(), drugs, strict=False):
        ic50_waterfall(fits, drug, ax=ax)
    for ax in axes.ravel()[len(drugs):]:
        ax.set_visible(False)
    axes[0, 0].legend(loc="lower right")
    fig.suptitle("Cell lines ranked by relative IC50, per drug", x=0.005, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def ic50_vs_auc(fits: pd.DataFrame, ncols: int = 3):
    """IC50 against AUC per drug: why AUC carries the statistics.

    Where the IC50 is a measurement the two metrics track each other. Where it is extrapolated the
    points fan out along a flat AUC near 1 - the curve is saying "no response", and the IC50 is
    reporting a position on a slope that was never seen.
    """
    use_style()
    drugs = drug_order(fits)
    nrows = int(np.ceil(len(drugs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.4 * nrows), squeeze=False,
                            sharey=True)
    for ax, drug in zip(axes.ravel(), drugs, strict=False):
        d = fits[fits.drug == drug].dropna(subset=["log_ec50", "auc"])
        inside = ~d.ic50_extrapolated.to_numpy()
        _dose_band(ax, d.min_dose.median(), d.max_dose.median(), horizontal=True)
        for mask, color, label in (
            (inside, MEASURED, "inside tested doses"),
            (~inside, CENSORED, "extrapolated"),
        ):
            ax.scatter(d.log_ec50[mask], d.auc[mask], s=7, c=color, alpha=0.5, lw=0, label=label,
                       zorder=3)
        ax.set_title(drug)
        ax.set_xlabel("relative IC50 (log10 µM)")
        ax.set_ylim(0, 1.12)
    for ax in axes[:, 0]:
        ax.set_ylabel("AUC (1 = no response)")
    for ax in axes.ravel()[len(drugs):]:
        ax.set_visible(False)
    axes[0, 0].legend(loc="lower left")
    fig.suptitle("Relative IC50 against AUC", x=0.005, ha="left", fontsize=13,
                 fontweight="bold")
    fig.tight_layout()
    return fig


def qc_flags(fits: pd.DataFrame, ax=None):
    """Share of curves carrying each flag, per drug."""
    use_style()
    ax = ax or plt.subplots(figsize=(9, 5))[1]
    drugs = drug_order(fits)
    share = fits.groupby("drug")[list(FLAGS)].mean().reindex(drugs)
    n = fits.drug.value_counts().reindex(drugs)
    height = 0.8 / len(drugs)
    for i, drug in enumerate(drugs):
        y = np.arange(len(FLAGS)) + (i - (len(drugs) - 1) / 2) * height
        ax.barh(y, share.loc[drug], height=height * 0.88, color=SERIES[i % len(SERIES)],
                label=f"{drug} (n={n[drug]})", zorder=3)
    ax.set_yticks(range(len(FLAGS)), [f.replace("_", " ") for f in FLAGS])
    ax.invert_yaxis()
    ax.set_xlabel("share of curves carrying the flag")
    top = max(0.1, share.to_numpy().max() * 1.08)
    ax.set_xlim(0, top)
    ax.set_xticks(ax.get_xticks(), [f"{t:.0%}" for t in ax.get_xticks()])
    ax.set_xlim(0, top)
    if not share.get("wide_ci", pd.Series([1])).any():  # an empty row means "not measured yet"
        ax.text(0.004, list(FLAGS).index("wide_ci"), " needs bootstrap intervals (stage 4)",
                color=INK_MUTED, fontsize=8, va="center")
    ax.grid(axis="y", visible=False)
    ax.set_title("Fit-quality flags per drug")
    ax.legend(loc="lower right")
    return ax.figure


def compare_screens(fits: pd.DataFrame, a: str, b: str, metric_lims=(0, 1.1)):
    """Two screens of the same drug, side by side: dose ranges, IC50 and AUC on shared lines.

    This is the evidence behind using one screen per drug rather than pooling or reporting both.
    Each panel is a different way of asking whether the two screens measure the same quantity:
    where their doses sit, whether their IC50s agree on the cell lines they share, and whether
    AUC - the more stable metric - survives the change of dose range.
    """
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0),
                             gridspec_kw={"width_ratios": [1.25, 1, 1], "wspace": 0.3})
    fig.subplots_adjust(top=0.78, bottom=0.12)
    rng = np.random.default_rng(0)
    pair = {name: fits[fits.drug == name].set_index("cell_line") for name in (a, b)}
    shared = pair[a].index.intersection(pair[b].index)
    A, B = pair[a].loc[shared], pair[b].loc[shared]

    # 1. the tested doses, and the sliver where they overlap
    doses = axes[0]
    for i, name in enumerate((a, b)):
        d = pair[name]
        lo, hi = d.min_dose.median(), d.max_dose.median()
        _dose_band(doses, lo, hi, horizontal=True, row=i)
        y = i + rng.uniform(-0.2, 0.2, len(d))
        inside = ~d.ic50_extrapolated.to_numpy()
        for mask, color in ((inside, MEASURED), (~inside, CENSORED)):
            doses.scatter(d.log_ec50[mask], y[mask], s=7, c=color, alpha=0.45, lw=0, zorder=3)
        doses.text(lo, i - 0.3, f" {10**lo:.3g}–{10**hi:.3g} µM, n={len(d)}", color=INK_MUTED,
                   fontsize=8, va="top", zorder=4)
    overlap = (max(pair[a].min_dose.median(), pair[b].min_dose.median()),
               min(pair[a].max_dose.median(), pair[b].max_dose.median()))
    doses.axvspan(*overlap, color=SERIES[1], alpha=0.16, zorder=1, lw=0)
    doses.annotate(f"doses both screens tested\n({overlap[1] - overlap[0]:.1f} log units)",
                   (np.mean(overlap), 1.55), ha="center", va="top", fontsize=8, color=SERIES[1],
                   zorder=5)
    doses.set_yticks([0, 1], [a, b])
    doses.set_ylim(1.9, -0.6)
    doses.set_xlabel("relative IC50 (log10 µM)")
    doses.set_title("The two screens barely share a dose")
    doses.grid(axis="y", visible=False)

    # 2 and 3. the same cell lines, metric against metric
    both_usable = (A.usable_ic50 & B.usable_ic50).to_numpy()
    for ax, col, title, lims in (
        (axes[1], "log_ec50", "Relative IC50", None),
        (axes[2], "auc", "AUC", metric_lims),
    ):
        x, y = A[col].to_numpy(), B[col].to_numpy()
        finite = np.isfinite(x) & np.isfinite(y)
        lims = lims or (np.nanmin([x, y]) - 0.3, np.nanmax([x, y]) + 0.3)
        ax.plot(lims, lims, color=INK_MUTED, lw=1, ls=(0, (4, 3)), zorder=2)
        for mask, color, label in (
            (both_usable & finite, MEASURED, "usable in both screens"),
            (~both_usable & finite, CENSORED, "flagged in at least one"),
        ):
            ax.scatter(x[mask], y[mask], s=9, c=color, alpha=0.55, lw=0, label=label, zorder=3)
        rho = pd.Series(x[finite]).corr(pd.Series(y[finite]), method="spearman")
        rho_usable = pd.Series(x[both_usable]).corr(
            pd.Series(y[both_usable]), method="spearman"
        )
        ax.text(0.04, 0.96, f"Spearman r = {rho:.2f}\nusable only: {rho_usable:.2f}",
                transform=ax.transAxes, va="top", fontsize=9, color=INK)
        ax.set_xlim(*lims)
        ax.set_ylim(*lims)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{a}")
        ax.set_ylabel(f"{b}")
        ax.set_title(f"{title}, {len(shared)} shared cell lines")
    axes[1].legend(loc="lower right")
    # No tight_layout here: the two square panels fix their own aspect, which it cannot honour.
    fig.suptitle(f"{a} against {b}: the same drug, screened twice", x=0.005, y=0.99, ha="left",
                 va="top", fontsize=13, fontweight="bold")
    return fig
