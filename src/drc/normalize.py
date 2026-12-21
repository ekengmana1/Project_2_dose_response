"""Turn raw plate intensities into viability (blank = 0, DMSO = 1)."""

from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)

MAX_DMSO_CV = 0.20
MIN_SIGNAL_RATIO = 5.0


def plate_controls(controls: pd.DataFrame) -> pd.DataFrame:
    """One row per plate: median DMSO and blank signal, DMSO CV, and whether the plate passes QC."""
    by_tag = controls.groupby(["plate", "tag"]).intensity
    med = by_tag.median().unstack().reindex(columns=["NC-1", "B"])
    cv = (by_tag.std() / by_tag.mean()).unstack().reindex(columns=["NC-1"])
    out = pd.DataFrame({"dmso": med["NC-1"], "blank": med["B"], "dmso_cv": cv["NC-1"]})
    # Written so that a plate with missing controls fails.
    out["ok"] = (out.dmso_cv <= MAX_DMSO_CV) & (out.dmso >= MIN_SIGNAL_RATIO * out.blank)
    return out


def normalize(wells: pd.DataFrame, controls: pd.DataFrame) -> pd.DataFrame:
    """Add `viability` to drug wells and drop wells on plates that fail QC.

    Values above 1 or below 0 are kept: clipping them would bias the plateaus.
    """
    stats = plate_controls(controls)
    good = stats[stats.ok]
    used = wells.plate.unique()
    dropped = len(set(used) - set(good.index))
    log.info("dropped %d of %d plates on control QC", dropped, len(used))
    out = wells[wells.plate.isin(good.index)].copy()
    dmso, blank = out.plate.map(good.dmso), out.plate.map(good.blank)
    out["viability"] = (out.intensity - blank) / (dmso - blank)
    return out
