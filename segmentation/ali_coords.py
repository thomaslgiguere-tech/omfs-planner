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
    'U6_R': ("UR6MB",), 'U6_L': ("UL6MB",), 'L6_R': ("LR6MB",), 'L6_L': ("LL6MB",),
    'U1_R': ("UR1O",), 'U1A_R': ("UR1R",), 'U1_L': ("UL1O",), 'U1A_L': ("UL1R",),
    'L1_R': ("LR1O",), 'L1A_R': ("LR1R",), 'L1_L': ("LL1O",), 'L1A_L': ("LL1R",),
    'U6A_R': ("UR6R",), 'U6A_L': ("UL6R",), 'L6A_R': ("LR6R",), 'L6A_L': ("LL6R",),
    'GO_R': ("RGo",), 'GO_L': ("LGo",),
    'HA_R': ("RMCo", "RLCo"), 'HA_L': ("LMCo", "LLCo"),        # hinge axis: between the condylar poles
    'R1_R': ("RARa",), 'R1_L': ("LARa",), 'R3_R': ("RSig",), 'R3_L': ("LSig",), 'RA_R': ("RPRa",), 'RA_L': ("LPRa",),
    'S': ("S",), 'C2': ("C2",), 'C3': ("C3",), 'C4': ("C4",),
    'NP': ("IF",),                                             # incisive foramen = the nasopalatine point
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
