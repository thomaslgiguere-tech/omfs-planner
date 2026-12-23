"""Tests of segmentation/mandible_hu.py (synthetic volume): segmentation/.venv/bin/python tests/test_mandible_hu.py"""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "segmentation"))
import mandible_hu as hu  # noqa: E402

VOXEL = 0.5
SOFT, BONE, MARROW, ENAMEL = 50, 1500, 900, 2500


def block(shape, low, high):
    """Boolean box, corners in mm."""
    mask = np.zeros(shape, bool)
    mask[tuple(slice(int(a / VOXEL), int(b / VOXEL)) for a, b in zip(low, high))] = True
    return mask


def scan():
    """A mandible (body along x, ramus going up at its end) under a skull, one lower tooth in the body, a canal.
    The AI: the upper half of the ramus is called maxilla, and the rest of the mandible is 1 mm too thin."""
    shape = (120, 60, 140)
    body, ramus = block(shape, (8, 10, 10), (50, 20, 22)), block(shape, (40, 10, 10), (50, 20, 50))
    mandible = body | ramus
    skull = block(shape, (5, 5, 52), (55, 25, 66))                 # 2 mm of joint space above the ramus
    tooth = block(shape, (14, 13, 17), (19, 18, 30))
    canal = block(shape, (12, 14, 12), (48, 16, 14))
    marrow = nd.binary_erosion(mandible, iterations=4)
    gray = np.full(shape, SOFT, np.float32)
    gray[mandible | skull] = BONE
    gray[marrow] = MARROW
    gray[canal] = SOFT
    gray[tooth] = ENAMEL
    gray = nd.gaussian_filter(gray, 0.7) + np.random.default_rng(0).normal(0, 20, shape)
    called_maxilla = ramus & block(shape, (0, 0, 32), (60, 30, 70))
    masks = np.zeros((5,) + shape, np.float32)
    masks[hu.MAXILLA] = skull | called_maxilla
    masks[hu.MANDIBLE] = nd.binary_erosion(mandible & ~called_maxilla, iterations=2) & ~tooth & ~canal
    masks[hu.LOWER_TEETH], masks[hu.CANAL] = tooth, canal
    maps = np.stack([np.rint(nd.gaussian_filter(m, 0.5) * 255) for m in masks]).astype(np.uint8)
    return gray, maps, mandible, skull, tooth, canal


def test_mandible_from_the_gray_values():
    gray, maps, mandible, skull, tooth, canal = scan()
    before = maps.copy()
    out, report = hu.fuse(gray, maps, np.eye(3) * VOXEL)
    assert (maps == before).all(), "the input is not modified"
    for k in (hu.UPPER_TEETH, hu.LOWER_TEETH, hu.CANAL):
        assert (out[k] == before[k]).all(), "teeth and canal untouched"
    new = out[hu.MANDIBLE] > 127
    away = nd.distance_transform_edt(~tooth) * VOXEL > 4
    around = ~nd.binary_dilation(canal, iterations=2) & away         # (within a voxel: the image is blurred)
    assert not (new & ~nd.binary_dilation(mandible) & around).any(), "nothing outside the bone"
    assert not (nd.binary_erosion(mandible) & ~new & around).any(), "whole: ramus and marrow included"
    assert not (new & skull).any(), "the joint stays open"
    maxilla = out[hu.MAXILLA] > 127
    assert not (maxilla & mandible).any(), "the ramus left the maxilla"
    assert (maxilla & skull).sum() > 0.95 * (before[hu.MAXILLA][skull] > 127).sum(), "the skull stays"
    assert 300 < report["seuil"] < 700 and report["volume"] > report["volume_ia"], report


def test_threshold_moves_the_surface():
    gray, maps, *_rest = scan()
    volumes = [hu.fuse(gray, maps, np.eye(3) * VOXEL, threshold)[1]["volume"] for threshold in (300, 700)]
    assert volumes[0] > volumes[1], volumes


def test_bright_soft_tissue_is_not_bone():
    """An artefact beside the ramus, brighter than usual but not bone, doesn't thicken it."""
    gray, maps, mandible, skull, _tooth, canal = scan()
    beside = block(mandible.shape, (38, 20, 14), (52, 26, 44)) & ~mandible
    gray = np.where(beside, 330, gray)
    out, _report = hu.fuse(gray, maps, np.eye(3) * VOXEL)
    leak = (out[hu.MANDIBLE] > 127) & beside & ~nd.binary_dilation(mandible)
    assert not leak.any(), leak.sum()


def test_another_patient_is_refused():
    gray, maps, *_rest = scan()
    try:
        hu.fuse(np.full_like(gray, SOFT), maps, np.eye(3) * VOXEL)
    except ValueError as error:
        assert "bon CBCT" in str(error)
    else:
        raise AssertionError("no bone where the AI sees the mandible")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
