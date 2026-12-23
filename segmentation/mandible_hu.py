#!/usr/bin/env python3
"""Mandible of the AI segmentation redrawn from the CBCT's own gray values (Hounsfield units).

    python mandible_hu.py <CBCT: DICOM folder / file / .nrrd> <case>_probabilites.nrrd --sortie out.nrrd [--seuil HU]

The AI (DentalSegmentator) knows what is mandible, but its surface is approximate, and it often gives the posterior
border of the ramus and the condylar neck to "Maxilla & Upper Skull". A plain threshold has the true surface, but
no labels. Here the AI only says which bone is which; away from the teeth the surface is the CBCT's:
1. bone = gray value over a threshold (by default between the soft tissue around the AI mandible and its bone),
   raised where artefacts brighten the soft tissue;
2. bone the AI did not call mandible, but which touches it widely and is not attached to the skull, is mandible.
   If the joint is closed at the threshold, the piece is looked for at higher and higher ones;
3. mandible, skull and teeth each grow in the rest of the bone, meeting at its weakest points (watershed);
4. the mandible's map becomes the gray value itself (50 % = the threshold); near the teeth it stays the AI's,
   with a progressive transition, and where the image is full of artefacts. What it gained is taken from the
   maxilla's map. Teeth and canal: untouched.

The output is a probability .nrrd like the input (which is never modified), plus a JSON line on stdout (threshold
used, volumes in cm3). An error is one French sentence on stderr, exit code 1.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

MAXILLA, MANDIBLE, UPPER_TEETH, LOWER_TEETH, CANAL = range(5)

# Defaults (mm, cm3, HU); each one is a parameter of fuse()
SETTINGS = dict(
    level=0.27,             # threshold between the soft tissue (0) and the mandible's bone (1); 400 HU on a CT
    half_range=400.0,       # HU on each side of the threshold covered by the map's 0-100 %
    teeth_ai=1.0,           # up to this distance from the teeth: the AI's surface
    teeth_hu=3.0,           # from this distance: the CBCT's
    crowns=8.0,             # up to this distance from the teeth: no new bone farther than 'stray' from the AI mandible
    stray=1.5,
    local=4.0,              # radius over which the soft tissue's own level is averaged (artefacts raise it in places)
    artefact=(30.0, 90.0),  # HU of such a rise: under the first the CBCT's surface, over the second the AI's
    ai_core=0.8,            # deeper than this inside the AI mandible: always mandible (thin, porous condyle bone)
    dense=0.25,             # beyond 'stray' from the AI mandible, new bone needs a core this much denser (share of
    core=3.0,               # the bone - soft tissue contrast above the threshold), and lies within this distance of it
    min_core=0.03,          # cm3: smallest such core
    margin=20.0,            # around the AI mandible: how far missing bone is looked for
    contact=0.03,           # a piece is mandible if this share of its voxels touches the AI mandible
    max_piece=12.0,         # cm3: larger than this, it isn't a missing piece of mandible
    steps=6, step=100.0,    # thresholds tried to detach a piece from the skull (HU above the first)
    close=1.5,              # marrow openings closed up to this radius before filling the inside
    skin=0.8,               # thickness left to the CBCT under the surface; deeper is filled
    small_piece=2.0,        # cm3: a smaller loose piece below the mandible is dropped (hyoid bone)
)


def _distance(mask, spacing):
    """Distance (mm) of every voxel to a mask."""
    if not mask.any():
        return np.full(mask.shape, np.inf, np.float32)
    return nd.distance_transform_edt(~mask, sampling=spacing).astype(np.float32)


def _depth(mask, spacing):
    """Depth (mm) inside a mask; the crop's border doesn't count as an outside."""
    return nd.distance_transform_edt(np.pad(mask, 1, mode='edge'), sampling=spacing)[1:-1, 1:-1, 1:-1]


def _closing(mask, spacing, radius):
    """Morphological closing (mm); padded first, or a bone near the crop's border would grow towards it."""
    pad = [(int(np.ceil(radius / step)) + 1,) * 2 for step in spacing]
    ball = _distance(np.pad(mask, pad, mode='edge'), spacing) <= radius
    return (_depth(ball, spacing) > radius)[tuple(slice(a, -b) for a, b in pad)]


def levels(gray, mandible, others, spacing, least=200.0):
    """(soft tissue around the mandible, its bone), in HU: a CBCT is not calibrated like a CT. Less than 'least'
    between the two: these gray values are not the ones the AI saw (another patient, another scan)."""
    away = _distance(mandible, spacing)
    ring = (away > 2) & (away < 4) & ~others
    soft = float(np.median(gray[ring])) if ring.any() else 50.0
    bone = float(np.median(gray[mandible]))
    if bone - soft < least:
        raise ValueError("Pas d'os dans le CBCT là où l'IA voit la mandibule : est-ce le bon CBCT ?")
    return soft, bone


def local_excess(gray, labelled, soft, ceiling, spacing, radius):
    """How much (HU, never negative) the soft tissue around each voxel is brighter than usual: metal and field
    border artefacts can bring it to the bone threshold next to the ramus and the condyle."""
    tissue = (_distance(labelled, spacing) > 1.5) & (gray > soft - 250) & (gray < ceiling)
    sigma = radius / spacing
    weight = nd.gaussian_filter(tissue.astype(np.float32), sigma)
    mean = nd.gaussian_filter(np.where(tissue, gray, 0).astype(np.float32), sigma) / np.maximum(weight, 1e-6)
    return np.where(weight > 0.02, np.maximum(mean - soft, 0), 0)


def missing_pieces(gray, threshold, mandible, skull, teeth, voxel, s):
    """Bone outside the AI mandible that belongs to it: see 2. above."""
    found = np.zeros_like(mandible)
    around = nd.binary_dilation(mandible)
    near_teeth = nd.binary_dilation(teeth, iterations=2)
    labels, _n = nd.label(skull)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    main_skull = labels == sizes.argmax() if sizes.any() else skull
    for i in range(s["steps"]):
        bone = (gray >= threshold + i * s["step"]) & ~mandible & ~near_teeth & ~found
        labels, n = nd.label(bone)
        size = np.bincount(labels.ravel(), minlength=n + 1)
        touching = np.bincount(labels[around], minlength=n + 1)
        # the main skull piece is recognised by its bulk: the AI's own skull label can reach into the ramus
        good = (touching >= s["contact"] * size) & (size * voxel <= s["max_piece"] * 1000) & (touching > 20)
        good[0] = False
        bulk = np.bincount(labels[main_skull], minlength=n + 1)
        bulk[0] = 0
        if bulk.any() and bulk.max() * voxel > s["max_piece"] * 1000:
            good[bulk.argmax()] = False
        found |= good[labels]
    return found


def fuse(gray, maps, directions, threshold=None, **settings):
    """(new maps, report). gray (x, y, z) in HU, maps (5, x, y, z) uint8 0-255 on the same voxels, directions: 3 x 3,
    one row per voxel axis (mm, LPS)."""
    from skimage.segmentation import watershed
    s = {**SETTINGS, **settings}
    directions = np.asarray(directions, float)
    spacing = np.linalg.norm(directions, axis=1)
    voxel = abs(float(np.linalg.det(directions)))
    whole = maps[MANDIBLE] > 127
    if not whole.any():
        raise ValueError("Pas de mandibule dans la segmentation")
    corners = np.argwhere(whole)
    pad = np.ceil(s["margin"] / spacing).astype(int)
    low, high = np.maximum(corners.min(0) - pad, 0), np.minimum(corners.max(0) + pad + 1, whole.shape)
    crop = tuple(slice(a, b) for a, b in zip(low, high))
    gray = gray[crop].astype(np.float32)
    maxilla, mandible, upper, lower, canal = (maps[(k,) + crop] > 127 for k in range(5))
    teeth = upper | lower
    soft, hard = levels(gray, mandible, maxilla | teeth, spacing)
    contrast = hard - soft
    excess = local_excess(gray, mandible | maxilla | teeth, soft, soft + (s["level"] + 0.2) * contrast, spacing, s["local"])
    if threshold is None:
        threshold = round((soft + s["level"] * contrast) / 10) * 10.0
    gray = gray - (1 - s["level"]) * excess                  # same as raising the threshold there
    bone = gray >= threshold

    missing = missing_pieces(gray, threshold, mandible, maxilla, teeth, voxel, s)
    markers = np.zeros(gray.shape, np.int32)
    markers[bone & maxilla & ~missing] = 2
    markers[bone & mandible | missing] = 1
    markers[teeth] = 3
    labels = watershed(-gray, markers, mask=bone | teeth)
    region = labels == 1
    to_ai = _distance(mandible, spacing)
    core, n = nd.label(region & (to_ai > s["stray"]) & (gray >= threshold + s["dense"] * contrast))
    size = np.bincount(core.ravel(), minlength=n + 1)
    size[0] = 0
    core = (size * voxel >= s["min_core"] * 1000)[core]
    region &= (to_ai <= s["stray"]) | (_distance(core, spacing) <= s["core"])      # bright soft tissue: not bone

    # loose pieces: the condyles stay even detached, the hyoid bone (small, below) goes
    pieces, n = nd.label(region)
    size = np.bincount(pieces.ravel(), minlength=n + 1)
    size[0] = 0
    main = int(size.argmax())
    up = directions[:, 2]                                    # LPS: z towards the head
    height = np.array(nd.center_of_mass(region, pieces, range(1, n + 1))) @ up
    dropped = np.zeros(n + 1, bool)
    dropped[1:] = (size[1:] * voxel < s["small_piece"] * 1000) & (height < height[main - 1])
    dropped[main] = False
    loose = dropped[pieces]
    region &= ~loose
    ai = maps[(MANDIBLE,) + crop].astype(np.float32) / 255
    ai_pieces, n = nd.label(mandible)
    gone = np.bincount(ai_pieces[loose], minlength=n + 1) > 0
    gone[0] = False
    gone[np.unique(ai_pieces[region])] = False
    ai[nd.binary_dilation(gone[ai_pieces], iterations=3) & ~region] = 0

    # the inside (marrow, under the threshold) is filled
    closed = _closing(region, spacing, s["close"])
    filled = nd.binary_fill_holes(closed | region)
    for axis in range(3):                                    # marrow open towards a tooth socket or the canal
        for i in range(filled.shape[axis]):
            cut = (slice(None),) * axis + (i,)
            filled[cut] = nd.binary_fill_holes(filled[cut])
    others = np.isin(labels, (2, 3)) | teeth
    inside = (_depth(filled, spacing) > s["skin"]) & ~others
    inside |= (_depth(mandible, spacing) > s["ai_core"]) & (ai > 0.5) & ~teeth

    edge = nd.binary_dilation(region, iterations=2) & ~others
    surface = np.where(edge, np.clip(0.5 + (gray - threshold) / (2 * s["half_range"]), 0, 1), 0)
    surface[~region & (surface >= 0.5)] = 0.49              # bone of something else, or a loose fragment
    solid = np.maximum(surface, inside)
    solid = np.minimum(solid, 1 - maps[(CANAL,) + crop].astype(np.float32) / 255)
    to_teeth = _distance(teeth, spacing)
    solid[(to_teeth < s["crowns"]) & (to_ai > s["stray"])] = 0      # crowns the AI missed
    weight = np.clip((to_teeth - s["teeth_ai"]) / max(s["teeth_hu"] - s["teeth_ai"], 1e-6), 0, 1)
    low, high = s["artefact"]
    ends = _distance(core, spacing) > s["core"]    # the AI's surface is wrong where a piece was missing
    weight = np.where(ends, weight * np.clip((high - excess) / (high - low), 0, 1), weight)
    fused = weight * solid + (1 - weight) * ai

    out = maps.copy()
    out[(MANDIBLE,) + crop] = np.rint(fused * 255).astype(np.uint8)
    new = fused > 0.5
    taken = nd.binary_dilation(new & ~mandible & (labels == 1)) & ~(labels == 2)
    target = out[(MAXILLA,) + crop]
    target[taken] = np.minimum(target[taken], 60)
    report = dict(seuil=float(threshold), volume_ia=round(float(mandible.sum()) * voxel / 1000, 2),
                  volume=round(float(new.sum()) * voxel / 1000, 2),
                  ajoute=round(float((new & ~mandible).sum()) * voxel / 1000, 2),
                  retire=round(float((mandible & ~new).sum()) * voxel / 1000, 2),
                  repris_au_maxillaire=round(float((new & maxilla).sum()) * voxel / 1000, 2))
    return out, report


def read_maps(path):
    """(maps, header, directions, origin) of a probabilities .nrrd."""
    import nrrd
    maps, header = nrrd.read(str(path))
    if maps.ndim != 4 or maps.shape[0] != 5 or maps.dtype != np.uint8:
        raise ValueError("Il faut le fichier de probabilités (_probabilites.nrrd), pas des étiquettes")
    return maps, header, np.asarray(header["space directions"], float)[-3:], np.asarray(header["space origin"], float)


def read_gray(path, shape, directions, origin):
    """The CBCT's gray values (x, y, z), refused unless its voxels are those of the segmentation."""
    import SimpleITK as sitk
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dicom_input import read_input
    image = read_input(path)[0]
    rows = (np.array(image.GetDirection()).reshape(3, 3) * image.GetSpacing()).T
    # compared where it matters: the far corner must fall on the same voxel
    drift = np.abs((rows - directions) * np.array(shape)[:, None]).sum(0) + np.abs(np.array(image.GetOrigin()) - origin)
    if image.GetSize() != tuple(shape) or drift.max() > 0.5 * min(image.GetSpacing()):
        raise ValueError("Le CBCT et la segmentation n'ont pas la même grille : est-ce le bon CBCT ?")
    return sitk.GetArrayFromImage(image).T


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cbct", type=Path)
    parser.add_argument("probabilites", type=Path)
    parser.add_argument("--sortie", type=Path, required=True, help="nouveau fichier .nrrd (non compressé)")
    parser.add_argument("--seuil", type=float, default=None, help="HU (par défaut : trouvé dans l'image)")
    args = parser.parse_args()
    if args.sortie.resolve() == args.probabilites.resolve():
        parser.error("--sortie doit être un autre fichier que la segmentation")
    import nrrd
    try:
        maps, header, directions, origin = read_maps(args.probabilites)
        gray = read_gray(args.cbct, maps.shape[1:], directions, origin)
        fused, report = fuse(gray, maps, directions, args.seuil)
    except (ValueError, OSError, RuntimeError) as error:
        sys.exit(str(error))
    header["encoding"] = "raw"
    nrrd.write(str(args.sortie), fused, header)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
