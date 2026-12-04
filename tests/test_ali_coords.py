"""Tests of segmentation/ali_coords.py (numpy only): python3 tests/test_ali_coords.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "segmentation"))
import ali_coords as coords  # noqa: E402


def ali_writes(index, origin, spacing):
    """What environment.SavePredictedLandmarks writes for a voxel index (x, y, z), as in the module."""
    o_zyx = np.array(origin[::-1], float)
    s_zyx = np.array(spacing[::-1], float)
    pos = np.array(index[::-1], float)
    real = (pos - np.abs(o_zyx / s_zyx)) * s_zyx
    return real[::-1]


def test_from_ali_any_origin():
    spacing = (0.3, 0.3, 0.3)
    index = (100, 120, 80)
    for origin in ((-50.0, -60.0, -40.0), (50.0, -60.0, 40.0), (12.5, 80.0, 3.0), (0.0, 0.0, 0.0)):
        true = coords.voxel_to_lps(index, origin, spacing)
        written = ali_writes(index, origin, spacing)
        assert np.allclose(coords.from_ali(written, origin), true), (origin, written, true)
    negative = (-50.0, -60.0, -40.0)
    assert np.allclose(ali_writes(index, negative, spacing), coords.voxel_to_lps(index, negative, spacing)), \
        "ALI is right when the origin is negative"


def test_ras_flip():
    assert np.allclose(coords.ras_to_lps((1, 2, 3)), (-1, -2, 3))


def test_midpoint_and_missing():
    origin = (-10.0, -10.0, -10.0)
    got = coords.to_omfs({"UR1O": (0, 0, 0), "UL1O": (2, 0, 0), "N": (1, 1, 1)}, origin)
    assert np.allclose(got['UI'], (1, 0, 0)) and np.allclose(got['N'], (1, 1, 1))
    assert 'LI' not in got and 'PO_R' not in got





def test_every_mapping_names_a_known_landmark():
    """Every ALI label we read exists in ALI_CBCT's groups, and every id is one of the extension's landmarks."""
    import re
    ext = (Path(__file__).resolve().parents[1] / "extension" / "omfs_planner" / "landmarks.py").read_text()
    ids = set(re.findall(r"^    \('([A-Z0-9_]+)', \"", ext, re.M))
    assert set(coords.ALI_TO_OMFS) <= ids, set(coords.ALI_TO_OMFS) - ids
    assert len(coords.ALI_TO_OMFS) == 48, len(coords.ALI_TO_OMFS)
    models = Path(__file__).resolve().parents[1] / "segmentation" / "model" / "ALI"
    if models.is_dir():                       # installed: one model file per ALI label
        known = {f.name.split("_")[0].split(".")[0] for f in models.glob("*/*")}
        labels = {label for group in coords.ALI_TO_OMFS.values() for label in group}
        assert labels <= known, labels - known


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
