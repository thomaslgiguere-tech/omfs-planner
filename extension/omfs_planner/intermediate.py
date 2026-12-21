"""The intermediate splint's arches (surgeon, 2026-12-20 / 2026-12-21), mandible first: the operated mandible against
the upper arch brought back to its pre-op position.

The plan itself is not touched. The step shows two locked objects of its own, sharing the mesh data of the arches
they come from (the impressions, a dental STL, or the plan's CBCT teeth):
- the upper arch, whole, at its pre-op pose (the Le Fort is not cut yet when this splint is used);
- the lower arch where the planned mandible takes it, opening about the condylar axis included, live.
The splint tool (splint.py) then works on them like on any other arches. "Retour au plan" gives back the view, the
splint's former arches and the mandible's former opening; the step can be opened again as it was left.
"""

import bpy
import numpy as np
from math import degrees, radians
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

from . import (bony_segments, condyle, locking, mandible_snap, movement, occlusion_seating, occlusion_segments, params,
               roles, splint)

UPPER, LOWER, GHOST = "Intermédiaire: haut", "Intermédiaire: bas", "Intermédiaire: Le Fort"      # made_by
NAMES = {UPPER: "Arcade du haut (préop)", LOWER: "Arcade du bas (opérée)", GHOST: "Le Fort (préop)"}


# --- Where the arches come from -----------------------------------------------------------------

def whole(scene, obj):
    """The uncut arch behind a set-up copy or one of its segments."""
    if obj is not None and obj.omfs.made_by == occlusion_segments.SEGMENT_MADE_BY:
        obj = obj.omfs_setup.source
    if obj is not None and obj.omfs.made_by == occlusion_segments.MADE_BY:
        obj = obj.omfs_setup.source or scene.omfs_occlusion.upper
    return obj


def cbct_teeth(scene, jaw):
    """The plan's CBCT teeth of this jaw, uncut, or None."""
    teeth = (bony_segments.upper_teeth(scene) if jaw == 'UPPER' else None) or splint.scene_teeth(scene, jaw)
    return teeth if teeth is not None and teeth.omfs.made_by != bony_segments.MADE_BY else None


def sources(scene):
    """(upper, lower) arches the step is made from; None where one is missing."""
    props = scene.omfs_intermediate
    if props.source == 'TEETH':
        return cbct_teeth(scene, 'UPPER'), cbct_teeth(scene, 'LOWER')
    chosen = (props.upper if splint.is_arch(props.upper) else scene.omfs_occlusion.upper,
              props.lower if splint.is_arch(props.lower) else scene.omfs_occlusion.lower)
    return tuple(o if splint.is_arch(o) else None for o in (whole(scene, c) for c in chosen))


def fit(scan, scan_matrix, teeth, teeth_matrix):
    """Share of a scan's vertices lying on the CBCT teeth, both pre-op (about 0 = never registered on them)."""
    points = splint.local_vertices(scan)
    points = points[::max(1, len(points) // params.INTERMEDIATE_FIT_SAMPLES)]
    m = np.array(teeth_matrix.inverted() @ scan_matrix)
    points = points @ m[:3, :3].T + m[:3, 3]
    mesh = teeth.data
    tree = BVHTree.FromPolygons([v.co for v in mesh.vertices], [p.vertices for p in mesh.polygons])
    return float(np.mean([tree.find_nearest(p, params.INTERMEDIATE_FIT_REACH)[0] is not None for p in points]))


def problem(scene):
    """Why the step can't be opened now, or None (quick: drawn in the panel)."""
    mandible = mandible_snap.mandible(scene)
    if mandible is None:
        return "Séparez d'abord la mandibule (BSSO)"
    if not mandible.omfs_move.has_preop:
        return "Mettez d'abord la mandibule à sa position finale (Mandibule en occlusion sur le Le Fort)"
    upper, lower = sources(scene)
    if upper is None or lower is None:
        missing = " et ".join(n for n, o in (("du haut", upper), ("du bas", lower)) if o is None)
        return f"Arcade {missing} introuvable : choisissez-la, ou prenez l'autre source"
    if upper == lower:
        return "Le haut et le bas sont la même arcade"
    return None


def unregistered(scene):
    """Which impression is not on the CBCT teeth (the plan would then put it anywhere), or None."""
    if scene.omfs_intermediate.source == 'TEETH':
        return None
    for jaw, scan in zip(('UPPER', 'LOWER'), sources(scene)):
        teeth = cbct_teeth(scene, jaw)
        if teeth is None or teeth == scan:
            continue
        share = fit(scan, movement.preop_matrix(scene, scan), teeth, movement.preop_matrix(scene, teeth))
        if share < params.INTERMEDIATE_FIT_MIN:
            return f"{scan.name} n'est pas sur les dents du CBCT ({share * 100:.0f} % de contact) : recalez-la d'abord"
    return None


# --- The step's own objects ------------------------------------------------------------------------

def own(scene, tag):
    return next((o for o in scene.objects if o.omfs.made_by == tag), None)


def arches(scene):
    return own(scene, UPPER), own(scene, LOWER)


def linked_copy(scene, source, tag, matrix):
    """The step's object for this tag: same mesh data as its source (nothing copied), locked, at this pose."""
    obj = own(scene, tag)
    if obj is None:
        obj = bpy.data.objects.new(NAMES[tag], source.data)
        source.users_collection[0].objects.link(obj)
        obj.omfs.made_by = tag
    obj.data = source.data
    # not SCAN / TEETH: never taken for the patient's own arches by the other tools
    obj.omfs.role = 'MARKER' if tag == GHOST else 'OTHER'
    obj.color = params.INTERMEDIATE_COLOURS[tag == LOWER] if tag != GHOST else params.INTERMEDIATE_GHOST_COLOUR
    obj.matrix_world = matrix
    locking.set_locked(obj, True)
    return obj


def place_lower(scene):
    """The lower arch where the mandible is now (planned movement and opening)."""
    obj, mandible, source = own(scene, LOWER), mandible_snap.mandible(scene), sources(scene)[1]
    if None in (obj, mandible, source) or not mandible.omfs_move.has_preop:
        return
    obj.matrix_world = movement.current_movement(mandible) @ movement.preop_matrix(scene, source)


def update(scene):
    """The step's objects made or brought up to date with the plan and the chosen source."""
    upper, lower = sources(scene)
    linked_copy(scene, upper, UPPER, movement.preop_matrix(scene, upper))
    linked_copy(scene, lower, LOWER, Matrix.Identity(4))
    place_lower(scene)
    lefort = bony_segments.lefort(scene)
    if lefort is not None:
        linked_copy(scene, lefort, GHOST, movement.preop_matrix(scene, lefort))


def after_apply(scene, obj):
    """Hook of movement.apply: the mandible moved (Le Fort, opening), the lower arch follows."""
    if scene.omfs_intermediate.active and movement.preset_of(obj) == 'BSSO':
        place_lower(scene)


# --- Opening and leaving the step --------------------------------------------------------------------

def show(obj, visible):
    if obj is not None and obj.name in bpy.context.view_layer.objects:
        obj.hide_set(not visible)


def keep(items, objects):
    items.clear()
    for obj in objects:
        items.add().obj = obj


def step_objects(scene):
    """The step's arches, its Le Fort ghost and the coverage points on its arches."""
    made = [o for o in (own(scene, t) for t in (UPPER, LOWER, GHOST)) if o is not None]
    return made + [o for o in splint.all_points(scene) if o.parent in made]


def of_the_plan(scene):
    """What would be drawn over the step's arches: teeth, scans, the moved Le Fort, other splints and points."""
    mine = step_objects(scene)
    return [o for o in scene.objects if o not in mine and o.visible_get() and (
        (o.type == 'MESH' and (o.omfs.role in ('TEETH', 'SCAN') or o.omfs.made_by == bony_segments.MADE_BY
                               or movement.preset_of(o) == 'LEFORT'))
        or o.omfs.made_by in (splint.BLANK_TAG, splint.SOLID_TAG, splint.POINT_TAG))]


def set_opening(scene, angle):
    if condyle.is_ready(scene):
        scene.omfs_condyle.opening = angle


def show_blank(scene, visible=True):
    """The blank is shared with the final splint: seen only when it matches the arches in use."""
    blank = splint.find_blank(scene)
    if blank is not None:
        show(blank, visible and not splint.blank_stale(scene, blank))


def enter(scene):
    props, tool = scene.omfs_intermediate, scene.omfs_splint
    hidden = of_the_plan(scene)
    props.plan_opening = scene.omfs_condyle.opening
    props.former_upper, props.former_lower, props.former_kind = tool.upper, tool.lower, tool.kind
    update(scene)
    props.active = True
    keep(props.hidden, hidden)
    for obj in hidden:
        show(obj, False)
    for obj in step_objects(scene) + [i.obj for i in props.shown if i.obj is not None]:
        show(obj, True)
    if props.has_opening:
        set_opening(scene, props.opening)
    bpy.context.view_layer.update()
    tool.upper, tool.lower = arches(scene)
    tool.kind = 'INTERMEDIATE'
    show_blank(scene)


def leave(scene):
    props, tool = scene.omfs_intermediate, scene.omfs_splint
    solids = [o for o in splint.find_solids(scene) if o.visible_get()]      # intermediate splints made here
    keep(props.shown, solids)
    for obj in solids + step_objects(scene):
        show(obj, False)
    props.opening, props.has_opening = scene.omfs_condyle.opening, True
    props.active = False                      # from here the lower arch stays where the splint was made
    set_opening(scene, props.plan_opening)
    plan = [i.obj for i in props.hidden if i.obj is not None and i.obj.name in scene.objects]
    for obj in plan:
        show(obj, True)
    props.hidden.clear()
    bpy.context.view_layer.update()
    tool.upper, tool.lower = props.former_upper, props.former_lower
    tool.kind = props.former_kind
    show_blank(scene, splint.find_blank(scene) in plan)


# --- Contact between the arches ----------------------------------------------------------------------

def contact(scene, matrix=None, area=None):
    """(deepest overlap, smallest gap or None past the search distance), mm; matrix: a trial pose of the lower."""
    upper, lower = arches(scene)
    m = np.array(lower.matrix_world if matrix is None else matrix)
    points = splint.local_vertices(lower) @ m[:3, :3].T + m[:3, 3]
    d = occlusion_seating.signed_distances(points, upper, params.OCC_SEARCH_DISTANCE)[0]
    overlap = occlusion_seating.robust_overlap(d, occlusion_seating.vertex_areas(lower) if area is None else area)
    return overlap, float(np.nanmin(np.abs(d))) if np.isfinite(d).any() else None


def first_contact(scene):
    """The opening (radians) where the arches first touch when the mandible closes, or why there is none."""
    lower = own(scene, LOWER)
    closed = condyle.opening(scene).inverted() @ lower.matrix_world
    area = occlusion_seating.vertex_areas(lower)

    def touches(angle):
        return contact(scene, condyle.opening(scene, radians(angle)) @ closed, area)[0] > params.INTERMEDIATE_TOUCH

    angle = params.HINGE_MAX
    if touches(angle):
        return f"Les arcades se chevauchent encore à {angle:.0f}° d'ouverture"
    while not touches(angle - params.INTERMEDIATE_STEP):
        angle -= params.INTERMEDIATE_STEP
        if angle <= params.HINGE_MIN:
            return f"Aucun contact jusqu'à {params.HINGE_MIN:.0f}°"
    free, touching = angle, angle - params.INTERMEDIATE_STEP
    while free - touching > 0.01:
        middle = (free + touching) / 2
        free, touching = (free, middle) if touches(middle) else (middle, touching)
    return radians(free)


def measured_key(scene):
    return repr([(o.data.name, [round(v, 4) for row in o.matrix_world for v in row]) for o in arches(scene)])


def measure(scene):
    props = scene.omfs_intermediate
    overlap, gap = contact(scene)
    if overlap > params.INTERMEDIATE_TOUCH:
        props.measured = f"Chevauchement max : {overlap:.2f} mm"
    else:
        props.measured = (f"Plus petit écart : {gap:.2f} mm" if gap is not None
                          else f"Plus petit écart : plus de {params.OCC_SEARCH_DISTANCE:.0f} mm")
    props.overlapping = overlap > params.INTERMEDIATE_TOUCH
    props.measured_key = measured_key(scene)


def measured(scene):
    """The last measurement, or "" once the arches have moved."""
    props = scene.omfs_intermediate
    return props.measured if None not in arches(scene) and props.measured_key == measured_key(scene) else ""


# --- Properties and operators --------------------------------------------------------------------------

def _on_source(props, context):
    scene = context.scene
    if props.active and problem(scene) is None:
        update(scene)


class OMFS_IntermediateObject(bpy.types.PropertyGroup):
    obj: bpy.props.PointerProperty(type=bpy.types.Object)


class OMFS_IntermediateProperties(bpy.types.PropertyGroup):
    source: bpy.props.EnumProperty(
        name="Arcades", update=_on_source,
        items=(('SCANS', "Empreintes", "Les empreintes (ou un autre STL dentaire) recalées sur les dents du CBCT"),
               ('TEETH', "Dents de la scène", "Les dents CBCT du plan (couronnes moins précises, sauf si elles portent "
                                              "déjà celles du scan)")))
    upper: bpy.props.PointerProperty(name="Haut", type=bpy.types.Object, poll=roles.poll_pickable, update=_on_source,
                                     description="Arcade du haut entière, en position préop (par défaut : celle de "
                                                 "l'assise)")
    lower: bpy.props.PointerProperty(name="Bas", type=bpy.types.Object, poll=roles.poll_pickable, update=_on_source,
                                     description="Arcade du bas, en position préop : elle suit le mouvement de la "
                                                 "mandibule (par défaut : celle de l'assise)")
    active: bpy.props.BoolProperty(options={'HIDDEN'})
    opening: bpy.props.FloatProperty(options={'HIDDEN'})             # of the step, kept when leaving it
    has_opening: bpy.props.BoolProperty(options={'HIDDEN'})
    plan_opening: bpy.props.FloatProperty(options={'HIDDEN'})        # of the plan, given back
    hidden: bpy.props.CollectionProperty(type=OMFS_IntermediateObject, options={'HIDDEN'})   # shown again on leaving
    shown: bpy.props.CollectionProperty(type=OMFS_IntermediateObject, options={'HIDDEN'})    # shown again on entering
    former_upper: bpy.props.PointerProperty(type=bpy.types.Object, options={'HIDDEN'})
    former_lower: bpy.props.PointerProperty(type=bpy.types.Object, options={'HIDDEN'})
    former_kind: bpy.props.StringProperty(default='FINAL', options={'HIDDEN'})
    measured: bpy.props.StringProperty(options={'HIDDEN'})
    measured_key: bpy.props.StringProperty(options={'HIDDEN'})
    overlapping: bpy.props.BoolProperty(options={'HIDDEN'})


class OMFS_OT_intermediate_enter(bpy.types.Operator):
    """Montrer la mandibule opérée contre l'arcade du haut en préop (mandibule d'abord), prêtes pour le splint
    intermédiaire. Le plan ne change pas"""
    bl_idname = "omfs.intermediate_enter"
    bl_label = "Préparer le splint intermédiaire"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene = context.scene
        why = "L'étape est déjà ouverte" if scene.omfs_intermediate.active else problem(scene) or unregistered(scene)
        if why:
            self.report({'ERROR'}, why)
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        enter(scene)
        self.report({'INFO'}, "Haut en préop, bas avec la mandibule opérée")
        return {'FINISHED'}


class OMFS_OT_intermediate_leave(bpy.types.Operator):
    """Revenir au plan : mandibule à son ouverture d'avant, dents et os remontrés. Les arcades, les points et le splint
    intermédiaire sont gardés, cachés"""
    bl_idname = "omfs.intermediate_leave"
    bl_label = "Retour au plan"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        if not context.scene.omfs_intermediate.active:
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        leave(context.scene)
        return {'FINISHED'}


class OMFS_OT_intermediate_contact(bpy.types.Operator):
    """Fermer la mandibule autour de l'axe des condyles, depuis l'ouverture maximale, jusqu'au premier contact des
    dents"""
    bl_idname = "omfs.intermediate_contact"
    bl_label = "Fermer au premier contact"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene = context.scene
        if not scene.omfs_intermediate.active or not condyle.is_ready(scene) or None in arches(scene):
            self.report({'ERROR'}, "Ouvrez l'étape et préparez d'abord la rotation condylienne")
            return {'CANCELLED'}
        angle = first_contact(scene)
        if isinstance(angle, str):
            self.report({'ERROR'}, angle)
            return {'CANCELLED'}
        scene.omfs_condyle.opening = angle
        measure(scene)
        self.report({'INFO'}, f"Premier contact à {degrees(angle):.1f}°")
        return {'FINISHED'}


class OMFS_OT_intermediate_measure(bpy.types.Operator):
    """Mesurer le chevauchement ou le plus petit écart entre les deux arcades, là où elles sont"""
    bl_idname = "omfs.intermediate_measure"
    bl_label = "Mesurer l'écart"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        if None in arches(context.scene):
            return {'CANCELLED'}
        measure(context.scene)
        self.report({'INFO'}, context.scene.omfs_intermediate.measured)
        return {'FINISHED'}


classes = (OMFS_IntermediateObject, OMFS_IntermediateProperties, OMFS_OT_intermediate_enter, OMFS_OT_intermediate_leave,
           OMFS_OT_intermediate_contact, OMFS_OT_intermediate_measure)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.omfs_intermediate = bpy.props.PointerProperty(type=OMFS_IntermediateProperties)
    movement.after_apply.append(after_apply)


def unregister():
    if after_apply in movement.after_apply:
        movement.after_apply.remove(after_apply)
    del bpy.types.Scene.omfs_intermediate
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
