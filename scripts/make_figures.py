"""Draw the stage-3 figures from results/tables/fits.parquet into results/figures/.

    python scripts/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from matplotlib import pyplot as plt

from drc import plot

ROOT = Path(__file__).resolve().parents[1]

FIGURES = {
    "ic50_by_drug": plot.ic50_by_drug,
    "ic50_waterfall": plot.ic50_waterfalls,
    "ic50_vs_auc": plot.ic50_vs_auc,
    "qc_flags": plot.qc_flags,
}


def main() -> None:
    fits = pd.read_parquet(ROOT / "results" / "tables" / "fits.parquet")
    out = ROOT / "results" / "figures"
    for name, build in FIGURES.items():
        fig = build(fits)
        written = plot.save(fig, name, out)
        plt.close(fig)
        print(" ".join(str(p.relative_to(ROOT)) for p in written))


if __name__ == "__main__":
    main()
