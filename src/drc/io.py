"""Load GDSC2 files. This is the only module that knows GDSC's names and units.

Everything leaving this module uses log10 micromolar; GDSC's own fits are in natural log.
"""

from __future__ import annotations

import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

RAW_FILE = "GDSC2_public_raw_data_27Oct23.csv"
FITTED_FILE = "GDSC2_fitted_dose_response_27Oct23.csv"

# Curve-set name -> GDSC2 DRUG_ID. GDSC2 screened docetaxel twice, over different dose ranges, so
# the second screen (1819) is a separate entry and is never pooled with 1007; see DECISIONS.md.
DRUGS = {
    "Dabrafenib": 1373,
    "Lapatinib": 1558,
    "Nutlin-3a": 1047,
    "Docetaxel": 1007,
    "Docetaxel (1819)": 1819,
    "Cisplatin": 1005,
}

# Curve sets that are fitted and stored, but kept out of the headline figures and the drug-level
# statistics: a second screen of a drug that is already represented. Keeping the rows and leaving
# them out of the summaries are different decisions, and only the second one is made here.
SECONDARY_SCREENS = ("Docetaxel (1819)",)

WELL_COLUMNS = {
    "BARCODE": "plate",
    "CELL_LINE_NAME": "cell_line",
    "SANGER_MODEL_ID": "model_id",
    "COSMIC_ID": "cosmic_id",
    "POSITION": "position",
    "TAG": "tag",
    "DRUG_ID": "drug_id",
    "CONC": "conc_um",
    "INTENSITY": "intensity",
}


def main_screens(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the secondary screens from a wells or fits table, leaving one screen per drug."""
    return df[~df.drug.isin(SECONDARY_SCREENS)].copy()


def slug(drug: str) -> str:
    """File-name version of a drug name."""
    return re.sub(r"[^a-z0-9]+", "_", drug.lower()).strip("_")


def filter_raw(raw_csv: Path, out_dir: Path, drugs: dict[str, int] = DRUGS) -> None:
    """Stream the 2 GB raw file once and write one Parquet per drug plus one of control wells.

    Only library single-agent tags (L<n>-D<k>-S) are kept for drugs, so a well that also carries a
    DMSO back-fill tag is counted once. Controls are NC-1 (DMSO) and B (blank).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ", ".join(f"{old} AS {new}" for old, new in WELL_COLUMNS.items())
    ids = ", ".join(str(i) for i in drugs.values())
    con = duckdb.connect()
    con.execute(
        f"""
        CREATE TABLE wells AS
        SELECT {cols} FROM read_csv(
            '{raw_csv}', nullstr=['NA', ''],
            types={{'DRUG_ID': 'INTEGER', 'CONC': 'DOUBLE', 'INTENSITY': 'DOUBLE',
                    'COSMIC_ID': 'BIGINT', 'TAG': 'VARCHAR', 'CELL_LINE_NAME': 'VARCHAR'}})
        WHERE TAG IN ('NC-1', 'B')
           OR (DRUG_ID IN ({ids}) AND regexp_matches(TAG, '^L[0-9]+-D[0-9]+-S$'))
        """
    )
    for name, drug_id in drugs.items():
        con.execute(
            f"COPY (SELECT DISTINCT * FROM wells WHERE drug_id = {drug_id} "
            f"ORDER BY cell_line, plate, position) "
            f"TO '{out_dir / slug(name)}.parquet' (FORMAT parquet)"
        )
    con.execute(
        f"""
        COPY (SELECT plate, position, tag, intensity FROM wells
              WHERE tag IN ('NC-1', 'B')
                AND plate IN (SELECT plate FROM wells WHERE drug_id IN ({ids}))
              ORDER BY plate, position)
        TO '{out_dir / "controls"}.parquet' (FORMAT parquet)
        """
    )


def load_wells(interim_dir: Path, drugs: dict[str, int] = DRUGS) -> pd.DataFrame:
    """Drug wells for all requested drugs, with a `drug` name column."""
    parts = [
        pd.read_parquet(Path(interim_dir) / f"{slug(d)}.parquet").assign(drug=d) for d in drugs
    ]
    return pd.concat(parts, ignore_index=True)


def load_controls(interim_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(Path(interim_dir) / "controls.parquet")


def load_published(fitted_csv: Path, drugs: dict[str, int] = DRUGS) -> pd.DataFrame:
    """Sanger's published fits, converted from natural log to log10 uM."""
    d = pd.read_csv(fitted_csv)
    names = {v: k for k, v in drugs.items()}
    d = d[d.DRUG_ID.isin(names)]
    return pd.DataFrame(
        {
            "drug": d.DRUG_ID.map(names),
            "cell_line": d.CELL_LINE_NAME,
            "tcga": d.TCGA_DESC,
            "gdsc_log10_ic50": d.LN_IC50 / np.log(10),
            "gdsc_auc": d.AUC,
            "gdsc_rmse": d.RMSE,
            "gdsc_max_conc": d.MAX_CONC,
        }
    ).reset_index(drop=True)


def load_tissue(details_xlsx: Path) -> pd.DataFrame:
    """Tissue annotation per COSMIC id."""
    d = pd.read_excel(details_xlsx, sheet_name=0)
    d.columns = [re.sub(r"\s+", " ", str(c)).strip() for c in d.columns]
    d = d.rename(columns={"COSMIC identifier": "cosmic_id", "GDSC Tissue descriptor 1": "tissue"})
    return d.dropna(subset=["cosmic_id"]).astype({"cosmic_id": "int64"})[["cosmic_id", "tissue"]]


def match_name(name: str) -> str:
    """Cell-line name reduced to upper-case letters and digits, for joining GDSC to CCLE."""
    return re.sub(r"[^A-Z0-9]", "", str(name).upper())
