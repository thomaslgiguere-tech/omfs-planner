"""Opening relief of a splint (surgeon, 2026-12-21): once the splint is wired to the upper teeth, the lower teeth must
leave their imprints when the jaw opens. They go down and back along an arc about the condyles, so they catch on the
lingual walls of the imprints.

The opening is simulated: the lower teeth turned about the hinge axis (condyle.py) by small steps from where they are.
Under each vertex of the splint's underside, the highest point any pose reaches; the vertex is raised to it, along the
insertion axis. Vertices move, none is added: no undercut, no steps, the wire holes and texts (modifiers) stay.
The margin is nil in occlusion and grows with the opening, so the closed imprints keep their fit.

It works on a copy of the solid splint, the original hidden. Run again (other margin), the copy is made again from
the original, unless it was changed by hand since: then it is the one relieved.
"""

import json
from math import radians

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import condyle, params, splint

ATTRIBUTE = "omfs_relief"        # per vertex: mm raised (negative = raised and left thin)
SUFFIX = " allégée"


# --- The simulation ---------------------------------------------------------------------------

def margin_at(margin, angle):
    """mm kept around the teeth at this opening (degrees)."""
    return margin * min(1.0, angle / params.RELIEF_RAMP)


def neighbours(points, reach):
    """(owner, other, distance) of every pair of points closer than reach, sorted by owner (each with itself)."""
    tree = KDTree(len(points))
    for i, p in enumerate(points):
        tree.insert(p, i)
    tree.balance()
    owner, other, distance = [], [], []
    for i, p in enumerate(points):
        for _co, j, d in tree.find_range(p, reach):
            owner.append(i)
            other.append(j)
            distance.append(d)
    return np.array(owner), np.array(other), np.array(distance)


def tooth_heights(pieces, points, up, depsgraph, turn=None):
    """Height of the teeth above each point (negative = below), looking down on them; -inf where there is none."""
    nearest = np.full(len(points), np.inf)
    for obj in pieces:
        matrix = obj.matrix_world if turn is None else turn @ obj.matrix_world
        nearest = np.minimum(nearest, splint.first_hits(obj, points + splint.CENTRE_REACH * up, -up, depsgraph, matrix))
    return splint.CENTRE_REACH - nearest


def sweep(pieces, points, up, axis, margin, depsgraph):
    """(mm each point must rise to let the teeth out, last opening in degrees where they touch without margin)."""
    flat = points - np.outer(points @ up, up)
    level = points @ up
    if margin > 0:
        owner, other, distance = neighbours(flat, margin)
        first = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
        rise = level[other] - level[owner]
    need = np.zeros(len(points))
    last, angle, step = 0.0, 0.0, params.RELIEF_STEP
    clear_for = 0.0
    while angle + step <= params.RELIEF_OPENING + 1e-6:
        angle += step
        heights = tooth_heights(pieces, points, up, depsgraph, condyle.turn(axis, radians(angle)))
        touching = heights.max() > params.RELIEF_TOUCH
        gap = margin_at(margin, angle)
        if gap > 0:              # the teeth pushed out by a ball of this radius
            bump = np.sqrt(np.clip(gap ** 2 - distance ** 2, 0.0, None))
            heights = np.maximum.reduceat(np.where(distance <= gap, heights[other] + rise + bump, -np.inf), first)
        reached = heights.max() > params.RELIEF_TOUCH
        if reached and step > params.RELIEF_STEP:        # caught again after a clear stretch: back to small steps
            angle, step, clear_for = angle - step, params.RELIEF_STEP, 0.0
            continue
        if touching:
            last = angle
        need = np.maximum(need, heights)
        clear_for = 0.0 if reached else clear_for + step
        if clear_for >= params.RELIEF_COARSE_STEP:
            step = params.RELIEF_COARSE_STEP
    return np.where(need > params.RELIEF_TOUCH, need, 0.0), last


# --- The splint -------------------------------------------------------------------------------------

def geometry(obj):
    """(world vertices, triangles, vertex normals) of the object's own mesh (before its modifiers)."""
    mesh = obj.data
    points = splint.world_vertices(obj)
    mesh.calc_loop_triangles()
    triangles = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get("vertices", triangles)
    triangles = triangles.reshape(-1, 3)
    a, b, c = (points[triangles[:, k]] for k in range(3))
    face = np.cross(b - a, c - a)
    normals = np.stack([sum(np.bincount(triangles[:, k], face[:, i], len(points)) for k in range(3)) for i in range(3)], 1)
    return points, triangles, normals / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]


def thickness(tree, points, up):
    """mm of splint above each point of its underside; nan where the point is not on the underside."""
    axis, out = Vector(up), np.full(len(points), np.nan)
    for i, p in enumerate(points):
        p = Vector(p)
        if tree.ray_cast(p - axis * 1e-3, -axis)[0] is not None:       # more splint below
            continue
        _hit, normal, _face, distance = tree.ray_cast(p + axis * 1e-3, axis)
        if distance is not None and normal.dot(axis) > 0:
            out[i] = distance + 1e-3
    return out


def not_seated(heights):
    """Why these teeth are not the ones in this splint's imprints, or None."""
    inside, close = np.mean(heights > params.SPLINT_CLEARANCE), np.mean(np.abs(heights) < params.RELIEF_SEATED)
    if inside > params.RELIEF_OVERLAP_MAX or close < params.RELIEF_SEATED_MIN:
        return ("Les dents du bas ne sont pas dans les empreintes de cette plaque : remettez-les où elles étaient quand elle a "
                "été faite (ouverture, arcade du bas, étape du splint intermédiaire)")
    return None


def measure(scene, obj, margin, depsgraph):
    """(mm to raise each vertex, mm left above it, report) for the splint, or why it can't be done."""
    axis = condyle.axis(scene) or condyle.placed_axis(scene)
    if axis is None:
        return "Placez d'abord les deux condyles (Landmarks : axe charnière droit et gauche)"
    pieces = splint.lower_pieces(scene)
    if not pieces:
        return "Choisissez l'arcade du bas"
    up = np.array(splint.up_axis(scene))
    points, triangles, normals = geometry(obj)
    under = np.flatnonzero(normals @ up < -0.01)
    why = not_seated(tooth_heights(pieces, points[under], up, depsgraph)) if len(under) else "La plaque est vide"
    if why:
        return why
    need, last = sweep(pieces, points[under], up, axis, margin, depsgraph)
    hit = need > 0
    under, need = under[hit], need[hit]
    left = thickness(BVHTree.FromPolygons(points.tolist(), triangles.tolist()), points[under], up)
    on = ~np.isnan(left)
    under, need, left = under[on], need[on], left[on]
    raised = np.minimum(need, np.maximum(left - params.RELIEF_KEEP, 0.0))
    thin = (left - raised < params.RELIEF_THIN) & (left >= params.RELIEF_THIN)
    raise_by, thinned = np.zeros(len(points)), np.zeros(len(points), bool)
    raise_by[under], thinned[under] = raised, thin
    faces = triangles[(raise_by[triangles] > params.RELIEF_TOUCH).any(axis=1)]
    a, b, c = (points[faces[:, k]] for k in range(3))
    areas = np.abs(np.cross(b - a, c - a) @ up) / 2                     # seen from below
    report = {"margin": margin, "last": last, "area": float(areas.sum()),
              "thin_area": float(areas[thinned[faces].any(axis=1)].sum()),
              "deepest": float(raised.max()) if len(raised) else 0.0,
              "stuck": float((need - raised).max()) if len(raised) else 0.0,
              "thinnest": float((left - raised)[raised > params.RELIEF_TOUCH].min()) if (raised > params.RELIEF_TOUCH).any()
              else None}
    return raise_by, thinned, up, report


def checksum(mesh):
    """Tells whether the vertices were changed since."""
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    return f"{len(co)} {float(np.abs(co.astype(np.float64)).sum()):.3f}"


def info(obj):
    return json.loads(obj.get("omfs_relief_info", "{}")) if obj is not None else {}


def original(scene, obj):
    """The splint a relieved copy was made from, or None (not a copy, original deleted, copy changed by hand)."""
    source = obj.omfs_relief_source
    if source is None or source.name not in scene.objects or info(obj).get("checksum") != checksum(obj.data):
        return None
    return source


def relieve(scene, obj, margin, depsgraph):
    """The relieved copy of the splint (made again if obj is already one), or why there is none."""
    source = original(scene, obj) or obj
    result = measure(scene, source, margin, depsgraph)
    if isinstance(result, str):
        return result
    raise_by, thinned, up, report = result
    mesh = source.data.copy()
    to_local = np.array(source.matrix_world.to_3x3().inverted())
    co = splint.local_vertices(source) + np.outer(raise_by, to_local @ up)
    mesh.vertices.foreach_set("co", co.ravel())
    old = mesh.attributes.get(ATTRIBUTE)
    if old is not None:
        mesh.attributes.remove(old)
    mesh.attributes.new(ATTRIBUTE, 'FLOAT', 'POINT').data.foreach_set("value", np.where(thinned, -raise_by, raise_by))
    mesh.update()
    if source == obj:
        copy = source.copy()                 # the wire holes and texts are modifiers: copied too
        copy.data = mesh
        base = source.name.split(SUFFIX)[0]
        copy.name = base + SUFFIX
        source.users_collection[0].objects.link(copy)
        copy.omfs_relief_source = source
    else:
        copy, former = obj, obj.data
        copy.data = mesh
        if former.users == 0:
            bpy.data.meshes.remove(former)
    mesh.name = copy.name
    copy["omfs_relief_info"] = json.dumps(dict(report, checksum=checksum(mesh)))
    if "omfs_check" in copy:                 # the print check was the original's
        del copy["omfs_check"]
    source.hide_set(True)
    copy.hide_set(False)
    return copy


def summary(obj):
    """(lines to show, True if something is to be looked at)."""
    r = info(obj)
    if not r:
        return [], False
    if r["area"] == 0:
        return ["Rien n'accroche à l'ouverture"], False
    lines = [f"Allégé : {r['area']:.0f} mm², {r['deepest']:.2f} mm au plus",
             f"Accrochait jusqu'à {r['last']:.1f}°" if r["last"] else "Marge seulement, rien n'accrochait",
             f"Épaisseur min. : {r['thinnest']:.2f} mm"]
    if r["thin_area"] > 0:
        lines.append(f"Devenu mince (< {params.RELIEF_THIN:.1f} mm) : {r['thin_area']:.1f} mm²")
    if r["stuck"] > params.RELIEF_TOUCH:
        lines.append(f"Reste {r['stuck']:.2f} mm (marge comprise) : la plaque y est trop mince")
    return lines, r["thin_area"] > 0 or r["stuck"] > params.RELIEF_TOUCH


# --- Drawing -----------------------------------------------------------------------------------------

_batches = {}


def _zone(obj):
    """The relieved faces as two batches (relieved, thin), just under the surface; kept until the mesh changes."""
    key = (obj.name, info(obj).get("checksum"))
    if key not in _batches:
        _batches.clear()
        attribute = obj.data.attributes.get(ATTRIBUTE)
        if attribute is None or len(attribute.data) != len(obj.data.vertices):
            return None
        value = np.empty(len(attribute.data), np.float32)
        attribute.data.foreach_get("value", value)
        points, triangles, normals = geometry(obj)
        points = (points + normals * 0.03).astype(np.float32)
        shown = triangles[(np.abs(value)[triangles] > params.RELIEF_TOUCH).any(axis=1)]
        thin = (value[shown] < 0).any(axis=1)
        shader = gpu.shader.from_builtin('UNIFORM_COLOR')
        _batches[key] = [batch_for_shader(shader, 'TRIS', {"pos": points[t].reshape(-1, 3)}) if len(t) else None
                         for t in (shown[~thin], shown[thin])]
    return _batches[key]


def _draw_zone():
    context = bpy.context
    if not context.scene.omfs_splint.show_relief or context.mode != 'OBJECT':
        return
    for obj in splint.find_solids(context.scene):
        if "omfs_relief_info" not in obj or not obj.visible_get():
            continue
        batches = _zone(obj)
        if batches is None:
            continue
        shader = gpu.shader.from_builtin('UNIFORM_COLOR')
        gpu.state.depth_test_set('LESS_EQUAL')
        gpu.state.blend_set('ALPHA')
        for batch, colour in zip(batches, params.RELIEF_COLOURS):
            if batch is not None:
                shader.uniform_float("color", colour)
                batch.draw(shader)
        gpu.state.blend_set('NONE')
        gpu.state.depth_test_set('NONE')


# --- Operator ----------------------------------------------------------------------------------------

def target(context):
    """The solid splint the button works on, or None."""
    part = splint.current_part(context)
    return part if part is not None and part.omfs.made_by == splint.SOLID_TAG else None


class OMFS_OT_relieve_opening(bpy.types.Operator):
    """Simuler l'ouverture de la mandibule autour des condyles, la plaque tenue sur les dents du haut, et creuser le
    dessous de la plaque là où les dents du bas accrochent. Se fait sur une copie ; l'originale est gardée, cachée"""
    bl_idname = "omfs.relieve_opening"
    bl_label = "Alléger pour l'ouverture"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return target(context) is not None

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        scene, part = context.scene, target(context)
        context.window_manager.progress_begin(0, 1)       # the wait cursor
        result = relieve(scene, part, scene.omfs_splint.relief_margin, context.evaluated_depsgraph_get())
        context.window_manager.progress_end()
        if isinstance(result, str):
            self.report({'ERROR'}, result)
            return {'CANCELLED'}
        for other in context.selected_objects:
            other.select_set(False)
        context.view_layer.objects.active = result
        result.select_set(True)
        lines, warn = summary(result)
        self.report({'WARNING'} if warn else {'INFO'}, " ; ".join(lines))
        return {'FINISHED'}


_handles = []


def register():
    bpy.utils.register_class(OMFS_OT_relieve_opening)
    bpy.types.Object.omfs_relief_source = bpy.props.PointerProperty(type=bpy.types.Object, options={'HIDDEN'})
    if not bpy.app.background:
        _handles.append(bpy.types.SpaceView3D.draw_handler_add(_draw_zone, (), 'WINDOW', 'POST_VIEW'))


def unregister():
    for handle in _handles:
        bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
    _handles.clear()
    _batches.clear()
    del bpy.types.Object.omfs_relief_source
    bpy.utils.unregister_class(OMFS_OT_relieve_opening)
