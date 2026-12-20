"""The validated occlusion (surgeon, 2026-12-20): "Valider l'occlusion" at the end of the seating saves where every
arch piece is, relative to the anterior upper segment, as data on the upper impression (no new object).

The anterior segment dictates the maxilla's pre-op position: at Le Fort position 0 it is where the CBCT has it,
and the posterior segments (and the lower arch) are placed around it as the set-up has them. So each piece's
relation is  inv(A) @ M_k, where M_k is the piece's movement since its position zero and A the anterior
segment's (the mean of both halves when the centrals are split). Without a segmental set-up, A is the whole upper
arch's movement. The bony segments (bony_segments.place) and the mandible snap use these relations.
"""

import bpy
from mathutils import Matrix

from . import movement, occlusion_segments

KEY = "omfs_occlusion_record"


def flat(m):
    return [v for row in m for v in row]


def unflat(values):
    return Matrix([values[i:i + 4] for i in range(0, 16, 4)])


def motion(scene, obj):
    """World movement of an arch (or arch copy) since its position zero (moved by the seating in its block)."""
    return obj.matrix_world @ movement.preop_matrix(scene, obj).inverted()


def segment_motion(seg):
    """World movement of a set-up segment since position zero (where the cuts are)."""
    zero = seg.get("omfs_setup_zero")
    if zero is not None:
        zero = unflat(list(zero))
    else:   # segments split before the zero was stored: the copy has not moved since the split
        copy = seg.omfs_setup.source
        zero = Matrix(occlusion_segments.motion(copy).tolist()).inverted() @ Matrix(seg.omfs_setup.preop)
    return seg.matrix_world @ zero.inverted()


def anchor(segments):
    """The anterior segment's movement (mean of the two halves when the centrals are split)."""
    front = [s for s in segments if s.omfs_setup.anterior] or segments[len(segments) // 2:len(segments) // 2 + 1]
    a = segment_motion(front[0])
    if len(front) > 1:
        a = a.lerp(segment_motion(front[1]), 0.5)
    return a


def compute(scene):
    """{'segments': {number: relation}, 'lower': relation} from the arches where they are now, or (None, why)."""
    props = scene.omfs_occlusion
    upper, lower = props.upper, props.lower
    if upper is None or lower is None:
        return None, "Choisissez d'abord les deux empreintes (Assise de l'occlusion)"
    copy = occlusion_segments.setup_copy(scene, upper)
    segments = occlusion_segments.segments_of(scene, copy) if copy is not None else []
    a = anchor(segments) if segments else motion(scene, upper)
    back = a.inverted()
    record = {'segments': {s.omfs_setup.number: back @ segment_motion(s) for s in segments},
              'lower': back @ motion(scene, lower)}
    return record, None


def validate(scene):
    """Save the occlusion on the upper impression. Returns (record, why not)."""
    record, problem = compute(scene)
    if record is None:
        return None, problem
    scene.omfs_occlusion.upper[KEY] = {
        'segments': {str(k): flat(m) for k, m in record['segments'].items()},
        'lower': flat(record['lower'])}
    return record, None


def saved(scene):
    """The validated occlusion, or None."""
    upper = scene.omfs_occlusion.upper
    data = upper.get(KEY) if upper is not None else None
    if data is None:
        return None
    return {'segments': {int(k): unflat(list(v)) for k, v in data['segments'].items()},
            'lower': unflat(list(data['lower']))}


class OMFS_OT_validate_occlusion(bpy.types.Operator):
    """Enregistrer l'occlusion finale (la relation haut / bas et celle des segments, autour du segment antérieur)
    sur l'empreinte du haut. Les segments osseux du Le Fort se placent selon elle"""
    bl_idname = "omfs.validate_occlusion"
    bl_label = "Valider l'occlusion"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        record, problem = validate(context.scene)
        if record is None:
            self.report({'ERROR'}, problem)
            return {'CANCELLED'}
        from . import bony_segments
        placed = bony_segments.place(context.scene)
        self.report({'INFO'}, "Occlusion validée" + (f" ; {placed} segments osseux placés" if placed else ""))
        return {'FINISHED'}


classes = (OMFS_OT_validate_occlusion,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
