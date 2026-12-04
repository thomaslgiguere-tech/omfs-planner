"""anatomy_ai.py's own rules on synthetic masks (no AMASSS run).

    segmentation/.venv/bin/python -I tests/test_anatomy_ai.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "segmentation"))
import anatomy_ai  # noqa: E402

SPACING = 0.5


def test_airway_keeps_the_pharynx_not_the_mouth():
    mask = np.zeros((60, 80, 40), bool)
    mask[10:50, 55:70, 15:25] = True        # pharynx, at the back (large y), 6 cm3 at 0.5 mm
    mask[30:36, 10:40, 10:30] = True        # air in the mouth, in front, larger
    voxel = SPACING ** 3 / 1000
    kept = anatomy_ai.keep("UAW", mask, voxel, posterior=1)
    assert kept[20, 60, 20] and not kept[33, 20, 20]


def test_skin_cut_by_the_field():
    mask = np.zeros((20, 30, 20), bool)
    mask[2:18, 5:25, 2:18] = True
    assert not anatomy_ai.skin_cut(mask, posterior=1)
    mask[2:18, 0:5, 2:18] = True                       # reaches the front face (y index 0 in LPS)
    assert anatomy_ai.skin_cut(mask, posterior=1)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
