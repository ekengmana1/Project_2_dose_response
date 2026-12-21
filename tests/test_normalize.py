import numpy as np
import pandas as pd
import pytest

from drc.normalize import normalize, plate_controls


def toy_controls(plate=1, dmso=1000.0, blank=100.0):
    return pd.DataFrame({
        "plate": plate,
        "tag": ["NC-1"] * 5 + ["B"] * 5,
        "intensity": [dmso * f for f in (0.95, 1, 1, 1, 1.05)] + [blank] * 5,
    })


def test_blank_maps_to_0_and_dmso_to_1():
    wells = pd.DataFrame({"plate": 1, "intensity": [100.0, 1000.0, 550.0, 1100.0]})
    v = normalize(wells, toy_controls()).viability
    assert v.to_numpy() == pytest.approx([0, 1, 0.5, 1000 / 900])  # above 1 is not clipped


def test_bad_plates_are_dropped():
    noisy = toy_controls(2)
    noisy.loc[noisy.tag == "NC-1", "intensity"] = [100, 500, 1000, 1500, 2000]
    dim = toy_controls(3, dmso=300.0)
    no_blank = toy_controls(4).query("tag == 'NC-1'")
    controls = pd.concat([toy_controls(1), noisy, dim, no_blank])
    assert plate_controls(controls).ok.to_dict() == {1: True, 2: False, 3: False, 4: False}
    wells = pd.DataFrame({"plate": [1, 2, 3, 4, 5], "intensity": np.full(5, 500.0)})
    assert normalize(wells, controls).plate.tolist() == [1]
