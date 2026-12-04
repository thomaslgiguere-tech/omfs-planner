"""anatomy_ai.py's own rules on synthetic masks (no AMASSS run).

    segmentation/.venv/bin/python -I tests/test_anatomy_ai.py
"""

import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "segmentation"))
import anatomy_ai  # noqa: E402

SPACING = 0.5


def image(shape):
    """An LPS image (z, y, x) array shape, 0.5 mm voxels, origin 0: index y grows backwards, z upwards."""
    img = sitk.Image(shape[2], shape[1], shape[0], sitk.sitkUInt8)
    img.SetSpacing((SPACING,) * 3)
    return img


def test_airway_keeps_the_pharynx_not_the_mouth():
    mask = np.zeros((60, 80, 40), bool)
    mask[10:50, 55:70, 15:25] = True        # pharynx, at the back (large y), 6 cm3 at 0.5 mm
    mask[30:36, 10:40, 10:30] = True        # air in the mouth, in front, larger
    voxel = SPACING ** 3 / 1000
    kept = anatomy_ai.keep("UAW", mask, voxel, posterior=1)
    assert kept[20, 60, 20] and not kept[33, 20, 20]


def test_vertebrae_drop_the_hyoid():
    mask = np.zeros((60, 80, 40), bool)
    mask[5:55, 50:75, 10:30] = True         # column
    mask[5:20, 10:25, 12:28] = True         # hyoid, in front
    kept = anatomy_ai.keep("CV", mask, SPACING ** 3 / 1000, posterior=1)
    assert kept[30, 60, 20] and not kept[10, 15, 20]


def test_dens_and_atlas_arch():
    """Column below; the anterior arch of the atlas in front (y 40-46, top at z 50); the dens behind it, higher
    (top at z 56). Od = top of the dens, its posterior side; ATL_S = top of the arch, its front."""
    mask = np.zeros((70, 90, 40), bool)
    mask[10:40, 40:80, 10:30] = True        # C2 body and below
    mask[40:51, 40:47, 12:28] = True        # anterior arch of C1, z 40-50
    mask[40:57, 52:62, 16:24] = True        # dens, z 40-56, y 52-61
    img = image(mask.shape)
    points = anatomy_ai.vertebra_points(mask, img)
    od, atl = np.array(points["OD"]) / SPACING, np.array(points["ATL_S"]) / SPACING     # back to (x, y, z) index
    assert od[2] >= 54 and od[1] >= 57, od              # near the top, on the back half of the dens
    assert atl[2] == 50 and atl[1] == 40, atl           # top of the arch, its front
    assert 16 <= od[0] <= 24 and 16 <= atl[0] <= 24     # on the midline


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
