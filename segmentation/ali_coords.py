"""ALI-CBCT output -> the scene's coordinates (LPS millimetres, = Blender world in OMFS Planner). numpy only.

ALI_CBCT reorients every volume to LPS (sitk.DICOMOrient), so its direction is the identity, then writes each
landmark as (index * spacing) - abs(origin) (environment.SavePredictedLandmarks). That is the true physical point
(origin + index * spacing) only when every origin component is <= 0. `from_ali` undoes it for any origin.

The landmark ids are ours (landmarks.LANDMARKS); ALI_TO_OMFS says which ALI label(s) give each one (several
labels = their midpoint).
"""

import json

import numpy as np

ALI_TO_OMFS = {
    'PO_R': ("RPo",), 'PO_L': ("LPo",), 'OR_R': ("ROr",), 'OR_L': ("LOr",), 'N': ("N",), 'BA': ("Ba",),
    'MF_R': ("RMeF",), 'MF_L': ("LMeF",), 'CA_R': ("LR3R",), 'CA_L': ("LL3R",),
    'POG': ("Pog",), 'ME': ("Me",), 'ANS': ("ANS",), 'PNS': ("PNS",), 'A': ("A",), 'B': ("B",),
    'UI': ("UR1O", "UL1O"), 'LI': ("LR1O", "LL1O"), 'CUSP_R': ("UR4O",), 'CUSP_L': ("UL4O",),
    'U3_R': ("UR3O",), 'U3_L': ("UL3O",), 'L3_R': ("LR3O",), 'L3_L': ("LL3O",),
    'U6_R': ("UR6MB",), 'U6_L': ("UL6MB",), 'L6_R': ("LR6MB",), 'L6_L': ("LL6MB",),
    'GN': ("Gn",), 'GO_R': ("RGo",), 'GO_L': ("LGo",), 'CO_R': ("RCo",), 'CO_L': ("LCo",),
    'S': ("S",), 'C2': ("C2",), 'C3': ("C3",), 'C4': ("C4",),
    'FZ_R': ("RFZyg",), 'FZ_L': ("LFZyg",), 'MZ_R': ("RMZyg",), 'MZ_L': ("LMZyg",), 'IF': ("IF",),
}


def from_ali(point, origin_lps):
    """The physical LPS point of an ALI-written point, given the origin of the LPS-oriented volume it was found in
    (x, y, z order, mm)."""
    point, origin = np.asarray(point, float), np.asarray(origin_lps, float)
    return point + np.abs(origin) + origin


def voxel_to_lps(ijk, origin, spacing, direction=np.eye(3)):
    """SimpleITK's TransformContinuousIndexToPhysicalPoint: origin + D @ (spacing * ijk), (x, y, z) order."""
    return np.asarray(origin, float) + np.asarray(direction, float) @ (np.asarray(spacing, float) * np.asarray(ijk, float))


def ras_to_lps(point):
    x, y, z = point
    return np.array([-x, -y, z], float)


def read_mrk(path):
    """{label: (x, y, z)} of a Slicer .mrk.json, in LPS (RAS files flipped)."""
    with open(path) as f:
        data = json.load(f)
    out = {}
    for markup in data["markups"]:
        ras = markup.get("coordinateSystem", "LPS").upper() == "RAS"
        for cp in markup["controlPoints"]:
            p = np.array(cp["position"], float)
            out[cp["label"]] = ras_to_lps(p) if ras else p
    return out


def to_omfs(ali_points, origin_lps):
    """{our landmark id: LPS point} from {ALI label: written point}; a landmark is left out if one of its labels
    is missing."""
    fixed = {label: from_ali(p, origin_lps) for label, p in ali_points.items()}
    result = {}
    for ours, labels in ALI_TO_OMFS.items():
        if all(label in fixed for label in labels):
            result[ours] = np.mean([fixed[label] for label in labels], axis=0)
    return result
