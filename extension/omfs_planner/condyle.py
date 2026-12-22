"""Rotation about the condylar hinge axis (surgeon, 2026-12-20 / 2026-12-21), in two parts:

- the opening: one angle for the whole mandible (distal segment, its teeth, both proximal segments) about the line
  through the hinge axis landmarks HA_R and HA_L (centre of each condyle); + = opens. It is applied on top of each
  segment's own movement (movement.world_movement), so 0 always gives back the planned position exactly, and the
  mandible in occlusion keeps following the Le Fort;
- each proximal segment (ramus + condyle) alone, about its own condyle: pitch, roll, yaw, no translation, to see how
  the fragments fit.

The axis is kept when the rotation is prepared: moving a landmark later changes nothing until "Reprendre l'axe".
"""

from math import radians

import bpy
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from . import landmarks, mandible_snap, movement, ortho_movement, params, reference_frame

HINGE = ('HA_R', 'HA_L')
SIDES = (('PROX_R', "droit"), ('PROX_L', "gauche"))


# --- The axis and the opening -----------------------------------------------------------------

def placed_axis(scene):
    """(right, left) world points of the hinge axis landmarks, or None if one is missing."""
    found = [landmarks.find(scene, k) for k in HINGE]
    if any(lm is None for lm in found):
        return None
    return tuple(lm.matrix_world.translation.copy() for lm in found)


def axis(scene):
    """(right, left) world points of the axis in use, or None before "Préparer"."""
    props = scene.omfs_condyle
    return (Vector(props.right), Vector(props.left)) if props.has_axis else None


def axis_changed(scene):
    """The landmarks were moved since the axis was taken."""
    used, now = axis(scene), placed_axis(scene)
    return used is not None and now is not None and any((a - b).length > 1e-3 for a, b in zip(used, now))


def turn(points, angle):
    """World rotation about the axis (right, left), radians; + = opens."""
    right, left = points          # turning about the patient's left takes the front down
    return Matrix.Translation(right) @ Matrix.Rotation(angle, 4, left - right) @ Matrix.Translation(-right)


def opening(scene, angle=None):
    """World rotation of the mandible about the hinge axis (identity before "Préparer"); angle: a trial, radians."""
    points = axis(scene)
    if angle is None:
        angle = scene.omfs_condyle.opening
    if points is None or angle == 0.0:
        return Matrix.Identity(4)
    return turn(points, angle)


# --- The segments ------------------------------------------------------------------------------

def proximals(scene):
    """{PROX_R / PROX_L: proximal segment} of the separated mandible, by the nearest hinge landmark."""
    distal, points = mandible_snap.mandible(scene), axis(scene) or placed_axis(scene)
    if distal is None or points is None:
        return {}
    found = {}
    for obj in scene.objects:
        if obj.type != 'MESH' or obj == distal or obj.omfs.made_by != distal.omfs.made_by or not obj.omfs.made_by:
            continue
        if obj.omfs_move.preset in movement.PROXIMAL:
            found[obj.omfs_move.preset] = obj
        elif obj.omfs.role == 'BONE':
            centre = obj.matrix_world @ (sum((Vector(c) for c in obj.bound_box), Vector()) / 8)
            right, left = ((centre - p).length for p in points)
            found['PROX_R' if right < left else 'PROX_L'] = obj
    return found


def is_ready(scene):
    return axis(scene) is not None and any(o.omfs_move.has_preop for o in proximals(scene).values())


def problem(scene):
    """Why the rotation can't be prepared now, or None."""
    if reference_frame.find_frame(scene) is None:
        return "Construisez d'abord le référentiel"
    if mandible_snap.mandible(scene) is None:
        return "Séparez d'abord la mandibule (BSSO)"
    missing = [landmarks.BY_ID[k][1] for k in HINGE if landmarks.find(scene, k) is None]
    if missing:
        return "À placer (Landmarks), au centre de chaque condyle : " + ", ".join(missing)
    return None


def apply(scene):
    """Every mandibular segment placed again (the opening or the axis changed)."""
    for obj in [mandible_snap.mandible(scene), *proximals(scene).values()]:
        if obj is not None:
            movement.apply(scene, obj)


def take_axis(scene):
    """The axis through the landmarks as they are now; each proximal turns about its own end of it."""
    props = scene.omfs_condyle
    props.right, props.left = placed_axis(scene)
    props.has_axis = True
    for kind, obj in proximals(scene).items():
        if obj.omfs_move.has_preop:
            obj.omfs_move.pivot = props.right if kind == 'PROX_R' else props.left
    apply(scene)


def prepare(scene):
    """Store the pre-op pose of the segments that have none (first use) and take the axis."""
    distal, found = mandible_snap.mandible(scene), proximals(scene)
    if not any(o.omfs_move.has_preop for o in found.values()):
        scene.omfs_condyle.opening = 0.0         # an angle left from a former separation
    if not distal.omfs_move.has_preop:
        movement.init_segment(scene, distal, kind='BSSO', followers=ortho_movement.default_followers(scene, distal))
    for kind, obj in found.items():
        if not obj.omfs_move.has_preop:
            movement.init_segment(scene, obj, kind=kind)
        obj.hide_set(False)
    take_axis(scene)
    return found


def incisor_opening(scene):
    """(left, anterior, up) in mm the opening alone gives the lower incisor midline, or None without the landmark."""
    lm, frame, seg = landmarks.find(scene, 'LI'), reference_frame.find_frame(scene), mandible_snap.mandible(scene)
    if lm is None or frame is None or seg is None or not seg.omfs_move.has_preop:
        return None
    point = movement.current_movement(seg) @ lm.matrix_world.translation
    return reference_frame.to_clinical(frame, point - opening(scene).inverted() @ point)


# --- Drawing -------------------------------------------------------------------------------------

def _draw_axis():
    """The hinge axis through both condyles, a little past each."""
    context = bpy.context
    scene = context.scene
    if not scene.omfs_condyle.show_axis or not is_ready(scene):
        return
    right, left = axis(scene)
    past = (left - right).normalized() * params.HINGE_AXIS_PAST
    gpu.state.depth_test_set('NONE')
    line = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    line.uniform_float("viewportSize", (context.region.width, context.region.height))
    line.uniform_float("lineWidth", 2.0)
    line.uniform_float("color", params.HINGE_AXIS_COLOUR)
    batch_for_shader(line, 'LINES', {"pos": [right - past, left + past]}).draw(line)


# --- Properties and operators ----------------------------------------------------------------------

class OMFS_CondyleProperties(bpy.types.PropertyGroup):
    opening: bpy.props.FloatProperty(
        name="Ouverture", subtype='ANGLE', step=10, min=radians(params.HINGE_MIN), max=radians(params.HINGE_MAX),
        update=lambda _props, context: apply(context.scene),
        description="Rotation de toute la mandibule (segment distal, dents du bas, segments proximaux) autour de "
                    "l'axe des condyles ; + = ouvre, 0 = position planifiée")
    show_axis: bpy.props.BoolProperty(name="Axe dans la vue", default=True,
                                      description="Dessiner l'axe qui passe par les deux condyles")
    has_axis: bpy.props.BoolProperty(options={'HIDDEN'})
    right: bpy.props.FloatVectorProperty(size=3, options={'HIDDEN'})   # world points, taken from HA_R / HA_L
    left: bpy.props.FloatVectorProperty(size=3, options={'HIDDEN'})


class OMFS_OT_condyle_prepare(bpy.types.Operator):
    """Garder la position préop des segments mandibulaires et prendre l'axe qui passe par les deux condyles
    (repères Hinge axis R et L)"""
    bl_idname = "omfs.condyle_prepare"
    bl_label = "Préparer la rotation condylienne"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene = context.scene
        why = problem(scene)
        if why:
            self.report({'ERROR'}, why)
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        found = prepare(scene)
        if len(found) < 2:
            self.report({'WARNING'}, f"{len(found)} segment(s) proximal(aux) trouvé(s) au lieu de 2")
        else:
            self.report({'INFO'}, "Prêt : " + ", ".join(o.name for o in found.values()))
        return {'FINISHED'}


class OMFS_OT_condyle_axis(bpy.types.Operator):
    """Reprendre l'axe là où sont maintenant les repères des condyles (les angles sont gardés)"""
    bl_idname = "omfs.condyle_axis"
    bl_label = "Reprendre l'axe"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        if problem(context.scene):
            self.report({'ERROR'}, problem(context.scene))
            return {'CANCELLED'}
        take_axis(context.scene)
        return {'FINISHED'}


class OMFS_OT_condyle_close(bpy.types.Operator):
    """Ouverture à 0° : la mandibule revient exactement à sa position planifiée"""
    bl_idname = "omfs.condyle_close"
    bl_label = "Ouverture à 0"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        context.scene.omfs_condyle.opening = 0.0
        return {'FINISHED'}


classes = (OMFS_CondyleProperties, OMFS_OT_condyle_prepare, OMFS_OT_condyle_axis, OMFS_OT_condyle_close)
_handles = []


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.omfs_condyle = bpy.props.PointerProperty(type=OMFS_CondyleProperties)
    if not bpy.app.background:
        _handles.append(bpy.types.SpaceView3D.draw_handler_add(_draw_axis, (), 'WINDOW', 'POST_VIEW'))


def unregister():
    for handle in _handles:
        bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
    _handles.clear()
    del bpy.types.Scene.omfs_condyle
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
