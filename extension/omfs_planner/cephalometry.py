"""Live cephalometry of the surgical plan (surgeon, 2026-12-04; model: the "Surgical Plan: Cephalometric Analyses"
page of a ProPlan CMF report). Short term, the only analysis: SNA, SNB, ANB and the maxillary occlusal plane, pre-op /
planned / delta, plus how far each dental and bony point moved (left / right, anterior / posterior, up / down).
More complex analyses: a later version.

Everything comes from the landmarks placed BEFORE the movement (they stay at their pre-op place). A landmark that
belongs to a moved segment is taken where that segment's current rigid movement carries it:
- the maxilla (A, ANS, PNS, incisors, first molars, premolar cusps) follows the Le Fort I distal segment, each
  point with the bony segment it is on when the Le Fort is segmental;
- the mandible (B, pogonion, menton, lower incisors and molars) follows the mandibular distal segment (BSSO);
- S and N never move (cranial base).
The movement is read from the segment itself (its matrix now against its stored pre-op matrix), so it is right
whatever moved it: typed numbers, drag handles, or later the maxillomandibular block.
Angles are measured in profile (projected on the midsagittal plane of the reference frame), as on a lateral
cephalogram. ANB keeps its sign (negative = class III), unlike the ProPlan table which prints it unsigned.
"""

from math import acos, degrees

from mathutils import Matrix, Vector

from . import landmarks, movement, ortho_movement, reference_frame

MAXILLA = ('A', 'ANS', 'UI', 'U6_R', 'U6_L', 'PNS')        # displacement table, in this order
MANDIBLE = ('B', 'POG', 'ME', 'LI', 'L6_R', 'L6_L')
CARRIER = {**{k: 'LEFORT' for k in MAXILLA + ortho_movement.OCCLUSAL}, **{k: 'BSSO' for k in MANDIBLE}}
ANGLES = (   # (key, label, landmarks needed)
    ('SNA', "SNA", ('S', 'N', 'A')),
    ('SNB', "SNB", ('S', 'N', 'B')),
    ('ANB', "ANB", ('S', 'N', 'A', 'B')),
    ('OCC', "Plan occlusal max.", ortho_movement.OCCLUSAL),
    ('CANT', "Cant occlusal", ortho_movement.OCCLUSAL),
)


def segment_movement(scene, kind):
    """World matrix taking the pre-op segment of this kind (LEFORT, BSSO) to where it is now (identity if none)."""
    seg = movement.segment_of(scene, kind)
    if seg is None or not seg.omfs_move.has_preop:
        return Matrix.Identity(4)
    return movement.current_movement(seg)


def positions(scene):
    """{landmark id: (pre-op world point, planned world point)} for the landmarks placed."""
    segs = {kind: movement.segment_of(scene, kind) for kind in ('LEFORT', 'BSSO')}
    moves = {kind: segment_movement(scene, kind) for kind in segs}
    found = {}
    for key in {'S', 'N'} | set(CARRIER):
        lm = landmarks.find(scene, key)
        if lm is None:
            continue
        pre = lm.matrix_world.translation.copy()
        kind = CARRIER.get(key)
        if kind and segs[kind] is not None:
            found[key] = (pre, movement.carry_landmark(scene, segs[kind], key, pre, moves[kind]))
        else:
            found[key] = (pre, pre)
    return found


def profile_angle(frame, vertex, a, b):
    """Angle a-vertex-b in degrees, both arms projected on the midsagittal plane (anterior, up)."""
    arms = []
    for point in (a, b):
        _left, anterior, up = reference_frame.to_clinical(frame, point - vertex)
        arms.append(Vector((anterior, up)))
    if arms[0].length < 1e-9 or arms[1].length < 1e-9:
        return None
    cosine = max(-1.0, min(1.0, arms[0].dot(arms[1]) / (arms[0].length * arms[1].length)))
    return degrees(acos(cosine))


def angles(frame, points):
    """{key: value} of the angles that can be measured from these points {id: world point}."""
    out = {}
    if all(k in points for k in ('S', 'N', 'A')):
        out['SNA'] = profile_angle(frame, points['N'], points['S'], points['A'])
    if all(k in points for k in ('S', 'N', 'B')):
        out['SNB'] = profile_angle(frame, points['N'], points['S'], points['B'])
    if out.get('SNA') is not None and out.get('SNB') is not None:
        out['ANB'] = out['SNA'] - out['SNB']
    if all(k in points for k in ortho_movement.OCCLUSAL):
        out['OCC'], out['CANT'] = ortho_movement.plane_angles(frame, *(points[k] for k in ortho_movement.OCCLUSAL))
    return out


def report(scene):
    """[(label, pre-op, planned)] for the angles (None where landmarks are missing), or None without a frame."""
    frame = reference_frame.find_frame(scene)
    if frame is None:
        return None
    found = positions(scene)
    before = angles(frame, {k: v[0] for k, v in found.items()})
    after = angles(frame, {k: v[1] for k, v in found.items()})
    return [(label, before.get(key), after.get(key)) for key, label, _needed in ANGLES]


def missing(scene):
    """Names of the landmarks the angles still need."""
    needed = []
    for _key, _label, ids in ANGLES:
        needed += [k for k in ids if k not in needed]
    return [landmarks.BY_ID[k][1] for k in needed if landmarks.find(scene, k) is None]


def displacements(scene):
    """[(group, landmark name, (left, anterior, up) mm)] of the dental and bony points placed, on the reference
    frame axes; the mandible's measured from its position at the time of the CT."""
    frame = reference_frame.find_frame(scene)
    if frame is None:
        return []
    found = positions(scene)
    rows = []
    for group, ids in (("Maxillaire", MAXILLA), ("Mandibule", MANDIBLE)):
        for key in ids:
            if key in found:
                pre, now = found[key]
                rows.append((group, landmarks.BY_ID[key][1], reference_frame.to_clinical(frame, now - pre)))
    return rows


def words(left, anterior, up):
    """ProPlan-style cells: ("0.4 G", "5.6 Ant", "1.6 Bas")."""
    def cell(value, plus, minus):
        return "0.0" if abs(value) < 0.05 else f"{abs(value):.1f} {plus if value > 0 else minus}"
    return cell(left, "G", "D"), cell(anterior, "Ant", "Post"), cell(up, "Haut", "Bas")
