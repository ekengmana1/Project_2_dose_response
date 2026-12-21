"""Fit every curve in the filtered GDSC2 data and write results/tables/fits.parquet.

One row per (drug, cell line): fitted parameters, IC50 (relative and absolute, with censoring),
AUC, Emax, fit quality and the QC flags. Run after scripts/prepare_data.py.

    python scripts/run_fits.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from drc import io
from drc.fit import fit_many
from drc.normalize import normalize
from drc.qc import FLAGS, add_flags, flag_summary

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = [
    # identity
    "drug", "drug_id", "cell_line", "model_id", "cosmic_id",
    # data behind the curve
    "n_wells", "n_doses", "n_plates", "min_dose", "max_dose", "min_dose_mean", "rebound",
    # the fit
    "model", "loss", "converged", "top", "bottom", "log_ec50", "hill", "rmse", "aicc",
    # the metrics
    "log_ic50_abs", "ic50_status", "auc", "emax",
    # quality
    *FLAGS, "n_flags", "usable_ic50", "error",
]


def main() -> None:
    interim, tables = ROOT / "data" / "interim", ROOT / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    wells = normalize(io.load_wells(interim), io.load_controls(interim))
    fits = add_flags(fit_many(wells))
    fits = fits.reindex(columns=COLUMNS)
    fits.to_parquet(tables / "fits.parquet", index=False)

    summary = flag_summary(fits)
    summary.round(3).to_csv(tables / "qc_summary.csv")

    pd.set_option("display.width", 200)
    print(f"{len(fits)} curves -> {tables / 'fits.parquet'}\n")
    print("== fit outcome per drug ==")
    print(
        fits.groupby("drug")
        .agg(
            n=("converged", "size"),
            converged=("converged", "mean"),
            errors=("error", lambda s: s.notna().sum()),
            pct_3pl=("model", lambda s: (s == "3pl").mean()),
            median_rmse=("rmse", "median"),
            median_auc=("auc", "median"),
            median_emax=("emax", "median"),
        )
        .round(3)
        .to_string(),
        "\n",
    )
    print("== absolute IC50: is there a crossing of 50% viability, and was it tested? ==")
    print(pd.crosstab(fits.drug, fits.ic50_status, normalize="index").round(3).to_string(), "\n")
    print("== share of curves carrying each flag ==")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
