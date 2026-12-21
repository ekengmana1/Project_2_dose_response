"""Tests for the GDSC boundary: unit conversion, tag filtering and name matching.

The fixture reproduces the awkward cases that are actually in the raw file, including a well
carrying both a `DMSO` back-fill tag and a library tag (see DECISIONS.md).
"""

import numpy as np
import pandas as pd
import pytest

from drc import io

# The real GDSC2 raw header, so a renamed upstream column breaks these tests rather than the run.
RAW_HEADER = (
    "RESEARCH_PROJECT,BARCODE,SCAN_ID,DATE_CREATED,SCAN_DATE,CELL_ID,MASTER_CELL_ID,COSMIC_ID,"
    "CELL_LINE_NAME,SANGER_MODEL_ID,SEEDING_DENSITY,DRUGSET_ID,ASSAY,DURATION,POSITION,TAG,"
    "DRUG_ID,CONC,INTENSITY"
)
DRUGS = {"Dabrafenib": 1373, "Nutlin-3a": 1047}


def raw_row(plate, position, tag, drug_id="NA", conc="NA", intensity=1000.0, line="A375"):
    return (
        f"GDSC_SA,{plate},1,2015-02-13T00:00:00Z,2015-02-17T00:00:00Z,1,1,906794,"
        f"{line},SIDM00001,250,159,Glo,3,{position},{tag},{drug_id},{conc},{intensity}"
    )


@pytest.fixture
def raw_csv(tmp_path):
    """A miniature raw file: plate 1 carries a wanted drug, plate 9 carries only another drug."""
    rows = [
        # A double-tagged well: one physical well, two rows. Only the library tag may survive.
        raw_row(1, 10, "DMSO", 4000, "NA", 5000.0),
        raw_row(1, 10, "L1-D1-S", 1373, 10.0, 5000.0),
        # Ordinary single-agent wells for a wanted drug.
        raw_row(1, 11, "L1-D2-S", 1373, 1.0, 6000.0),
        raw_row(1, 12, "L1-D3-S", 1047, 0.1, 7000.0),
        # Controls on the same plate.
        raw_row(1, 20, "NC-1", intensity=10000.0),
        raw_row(1, 21, "NC-1", intensity=10200.0),
        raw_row(1, 22, "B", intensity=100.0),
        # Must all be excluded: positive control, combination tag, unused well, unwanted drug.
        raw_row(1, 30, "PC2-D1-S", 1034, 2.0, 500.0),
        raw_row(1, 31, "L1-D1-C", 1373, 10.0, 4000.0),
        raw_row(1, 32, "UN-USED", intensity=42.0),
        raw_row(1, 33, "L9-D1-S", 9999, 10.0, 4500.0),
        # A plate with no wanted drug: its controls must not be carried along.
        raw_row(9, 40, "L9-D1-S", 9999, 10.0, 4000.0),
        raw_row(9, 41, "NC-1", intensity=9000.0),
    ]
    path = tmp_path / "raw.csv"
    path.write_text("\n".join([RAW_HEADER, *rows]) + "\n")
    return path


@pytest.fixture
def interim(raw_csv, tmp_path):
    out = tmp_path / "interim"
    io.filter_raw(raw_csv, out, DRUGS)
    return out


def test_slug():
    assert io.slug("Nutlin-3a") == "nutlin_3a"
    assert io.slug("Dabrafenib") == "dabrafenib"


def test_match_name_strips_punctuation_and_case():
    assert io.match_name("MDA-MB-231") == "MDAMB231"
    assert io.match_name("sk-mel-28") == "SKMEL28"
    # The join only works because both sides are reduced the same way.
    assert io.match_name("NCI-H23") == io.match_name("NCIH23")


def test_double_tagged_well_is_kept_once(interim):
    """The bug this guards: counting a well twice because it carries a DMSO back-fill tag."""
    wells = io.load_wells(interim, DRUGS)
    well_10 = wells[wells.position == 10]
    assert len(well_10) == 1
    assert well_10.tag.item() == "L1-D1-S"
    assert not wells.duplicated(["plate", "position", "drug"]).any()


def test_only_single_agent_library_tags_are_kept(interim):
    wells = io.load_wells(interim, DRUGS)
    assert set(wells.tag) == {"L1-D1-S", "L1-D2-S", "L1-D3-S"}
    assert set(wells.drug_id) == set(DRUGS.values())
    assert 30 not in set(wells.position)  # positive control
    assert 31 not in set(wells.position)  # combination tag
    assert 32 not in set(wells.position)  # unused well


def test_each_drug_gets_its_own_file(interim):
    assert {p.stem for p in interim.glob("*.parquet")} == {"dabrafenib", "nutlin_3a", "controls"}
    wells = io.load_wells(interim, DRUGS)
    assert wells.groupby("drug").size().to_dict() == {"Dabrafenib": 2, "Nutlin-3a": 1}


def test_controls_are_limited_to_plates_carrying_a_wanted_drug(interim):
    controls = io.load_controls(interim)
    assert set(controls.tag) == {"NC-1", "B"}
    assert set(controls.plate) == {1}, "plate 9 has no wanted drug, so its controls are irrelevant"
    assert len(controls) == 3


def test_published_fits_are_converted_from_natural_log_to_log10(tmp_path):
    """The log-base boundary. GDSC publishes LN_IC50; everything downstream is log10."""
    ln_ic50 = np.log(2.5)  # 2.5 uM expressed the way GDSC stores it
    csv = tmp_path / "fitted.csv"
    pd.DataFrame({
        "DRUG_ID": [1373, 1047, 9999],
        "CELL_LINE_NAME": ["A375", "A375", "A375"],
        "TCGA_DESC": ["SKCM", "SKCM", "SKCM"],
        "LN_IC50": [ln_ic50, -2.0, 0.0],
        "AUC": [0.5, 0.9, 0.5],
        "RMSE": [0.1, 0.2, 0.1],
        "MAX_CONC": [10.0, 10.0, 10.0],
    }).to_csv(csv, index=False)

    out = io.load_published(csv, DRUGS)
    assert set(out.drug) == {"Dabrafenib", "Nutlin-3a"}, "drugs outside the request are dropped"
    assert out.set_index("drug").gdsc_log10_ic50["Dabrafenib"] == pytest.approx(np.log10(2.5))
    # 10 ** log10 and exp ** ln must describe the same concentration in uM.
    assert (10 ** out.gdsc_log10_ic50).to_numpy() == pytest.approx(np.exp([ln_ic50, -2.0]))


def test_tissue_annotation_is_keyed_by_integer_cosmic_id(tmp_path):
    xlsx = tmp_path / "details.xlsx"
    pd.DataFrame({
        "COSMIC identifier": [906794.0, 753531.0, None],
        "GDSC\nTissue descriptor 1": ["skin", "lung_NSCLC", "skin"],
        "Whatever else": ["a", "b", "c"],
    }).to_excel(xlsx, index=False)

    out = io.load_tissue(xlsx)
    assert list(out.columns) == ["cosmic_id", "tissue"]
    assert out.cosmic_id.dtype == "int64", "a float key would never join to the wells table"
    assert out.cosmic_id.tolist() == [906794, 753531], "rows without a COSMIC id are dropped"


def test_main_screens_drops_the_secondary_screen():
    """Secondary screens stay in the fits table and out of the headline figures."""
    table = pd.DataFrame({"drug": ["Docetaxel", "Docetaxel (1819)", "Cisplatin"], "x": [1, 2, 3]})
    assert io.main_screens(table).drug.tolist() == ["Docetaxel", "Cisplatin"]
    assert "Docetaxel (1819)" in io.DRUGS  # still fitted, still in fits.parquet
