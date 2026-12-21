"""Draw the stage-3 figures from results/tables/fits.parquet into results/figures/.

The headline figures cover one screen per drug (io.main_screens). The supplementary figure is
the evidence for that: it compares the two docetaxel screens directly.

    python scripts/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from matplotlib import pyplot as plt

from drc import io, plot

ROOT = Path(__file__).resolve().parents[1]

FIGURES = {
    "ic50_by_drug": plot.ic50_by_drug,
    "ic50_waterfall": plot.ic50_waterfalls,
    "ic50_vs_auc": plot.ic50_vs_auc,
    "qc_flags": plot.qc_flags,
}
SUPPLEMENTARY = {
    "supp_docetaxel_screens": lambda fits: plot.compare_screens(
        fits, "Docetaxel", "Docetaxel (1819)"
    ),
}


def main() -> None:
    fits = pd.read_parquet(ROOT / "results" / "tables" / "fits.parquet")
    out = ROOT / "results" / "figures"
    tables = {**dict.fromkeys(FIGURES, io.main_screens(fits)), **dict.fromkeys(SUPPLEMENTARY, fits)}
    for name, build in {**FIGURES, **SUPPLEMENTARY}.items():
        fig = build(tables[name])
        written = plot.save(fig, name, out)
        plt.close(fig)
        print(" ".join(str(p.relative_to(ROOT)) for p in written))


if __name__ == "__main__":
    main()
