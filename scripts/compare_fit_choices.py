"""Evidence for the stage-2 decisions in DECISIONS.md.

Fits a random sample of real GDSC2 curves and reports, per drug: convergence, which model the
AICc rule picks, how often a parameter lands on a bound, and how far soft-L1 moves log EC50
against ordinary least squares. Run after scripts/prepare_data.py.

    python scripts/compare_fit_choices.py [n_curves]
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from drc import io
from drc.fit import dose_means, fit_curve
from drc.normalize import normalize

ROOT = Path(__file__).resolve().parents[1]
SEED = 0
# The numbers in DECISIONS.md were measured before the second docetaxel screen was added.
DRUGS = {name: i for name, i in io.DRUGS.items() if name != "Docetaxel (1819)"}


def one(job):
    """Fit one curve both ways. Returns a flat tuple so it pickles cheaply."""
    key, x, y = job
    ls = fit_curve(x, y)
    soft = fit_curve(x, y, loss="soft_l1")
    return (*key, ls.model, ls.success, ls.rmse, *ls.params, soft.params[2],
            dose_means(x, y)[1].min(), len(y))


def main(n_curves: int = 600) -> None:
    interim = ROOT / "data" / "interim"
    wells = normalize(io.load_wells(interim, DRUGS), io.load_controls(interim))
    groups = list(wells.groupby(["drug", "cell_line"]))
    picks = np.random.default_rng(SEED).choice(len(groups), min(n_curves, len(groups)), False)
    jobs = [
        (key, np.log10(g.conc_um.to_numpy()), g.viability.to_numpy())
        for key, g in (groups[i] for i in picks)
    ]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(one, jobs, chunksize=10))

    d = pd.DataFrame(rows, columns=[
        "drug", "cell_line", "model", "converged", "rmse", "top", "bottom", "log_ec50", "h",
        "soft_log_ec50", "min_dose_mean", "n_wells",
    ])
    tested = wells.groupby("drug").conc_um.agg(["min", "max"]).apply(np.log10)
    d["flat"] = d.min_dose_mean >= 0.7
    d["h_at_bound"] = (d.h > 9.5) | (d.h < 0.105)
    d["bottom_at_bound"] = (d.bottom < -0.19) | (d.bottom > 1.19)
    d["ec50_outside"] = (d.log_ec50 < d.drug.map(tested["min"])) | (
        d.log_ec50 > d.drug.map(tested["max"]))
    d["ec50_shift"] = (d.log_ec50 - d.soft_log_ec50).abs()

    print(f"{len(d)} curves, {d.n_wells.median():.0f} wells each (median)\n")
    print("== model chosen by the AICc rule ==")
    print(pd.crosstab(d.drug, [d.flat, d.model]).to_string(), "\n")
    print(f"3PL overall: {(d.model == '3pl').sum()} of {len(d)}\n")
    print("== convergence, fit quality and parameters on a bound ==")
    print(d.groupby("drug").agg(
        n=("converged", "size"), converged=("converged", "mean"), median_rmse=("rmse", "median"),
        h_at_bound=("h_at_bound", "mean"), bottom_at_bound=("bottom_at_bound", "mean"),
        ec50_outside=("ec50_outside", "mean"),
    ).round(3).to_string(), "\n")
    print("== soft-L1 vs least squares: |change in log10 EC50| ==")
    print(d.ec50_shift.describe(percentiles=[0.5, 0.9, 0.99]).round(3).to_string())
    print(f"moved > 0.5 log unit: {(d.ec50_shift > 0.5).mean():.3f}"
          f"   > 1 log unit: {(d.ec50_shift > 1).mean():.3f}")
    moved = d[d.ec50_shift > 0.5]
    if len(moved):
        print(f"of those, share that are flat curves: {moved.flat.mean():.2f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 600)
