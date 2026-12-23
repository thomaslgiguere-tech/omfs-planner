"""Text engraved into (or embossed on) any printed part: model, splint, cap, guide, bone
reconstruction... One tool for all (panel "Texte"), also used by the splint panel.

A label is placed by two clicks on the part's surface: where the text starts and where it ends.
That gives its place, its reading direction and its length in one gesture; the letters fit between
the clicks (up to a maximum height) and read from the outside, left to right from the first click.

The label is a small closed mesh (the "cutter"): the letters, laid on the surface along the line of
sight, pushed into the part (engraved) or out of it (embossed). A Boolean modifier on the part
subtracts or adds it, so the part's mesh is never modified until the modifiers are applied at export,
and the text, size or depth can change at any time. The cutter is drawn as a wireframe.
The letters lie on the part as shown, bars and other parts joined by a modifier before the text included;
if one of them moves, the text follows at its next change.

Anatomy straight from the CBCT or the scanner is never written on (its data is never modified):
make a model or a guide from it first. The print check and the STL export are
generic too: closed mesh with the text applied, material left under the engravings, letter size.
"""

import json

import bmesh
import bpy
import numpy as np
from bpy_extras import view3d_utils
from bpy_extras.io_utils import ExportHelper
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import landmarks, locking, params, roles

TEXT_TAG = "text label"         # made_by of a cutter
MODES = (
    ('ENGRAVE', "Gravé", "Lettres creusées dans la pièce"),
    ('EMBOSS', "En relief", "Lettres en relief sur la pièce"),
)
REACH = 5.0                     # mm: rays onto the surface start this far outside it
ANATOMY = {'BONE', 'TEETH', 'NERVE', 'SKIN', 'AIRWAY', 'SCAN', 'SEGMENT'}   # CBCT / scanner data: never written on

_surfaces = {}                  # (part, modifiers) -> (key, BVH tree, open edges) of the part before a text (no text Booleans)


def is_label(obj):
    return isinstance(obj, bpy.types.Object) and obj.type == 'MESH' and obj.omfs.made_by == TEXT_TAG


def can_carry(obj):
    """Can text go on this object? Any unlocked mesh (locked anatomy is protected), never a text itself."""
    return (isinstance(obj, bpy.types.Object) and obj.type == 'MESH' and not is_label(obj)
            and not locking.is_locked(obj))      # any role, anatomy too once unlocked (surgeon, 2026-12-17)


def target(context):
    """The part the Text panel works on: the active text's part, else the active object if it can
    carry text, else the part chosen in the panel."""
    active = context.view_layer.objects.active
    if is_label(active) and active.omfs_text.part is not None:
        return active.omfs_text.part
    if can_carry(active):
        return active
    chosen = context.scene.omfs_text_target
    return chosen if can_carry(chosen) and chosen.name in context.scene.objects else None


def labels_on(part):
    return [m.object for m in part.modifiers if m.type == 'BOOLEAN' and is_label(m.object)]


def shaping(part, label=None):
    """The visible modifiers that shape the part before this text is cut (all of them for a text not placed yet),
    without the other texts: a joined bar, pins, a thickness... What comes after the text doesn't carry it."""
    found = []
    for mod in part.modifiers:
        if mod.type == 'BOOLEAN' and is_label(mod.object):
            if mod.object == label:
                break
        elif mod.show_viewport:
            found.append(mod)
    return found


def fingerprint(mesh):
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    return len(mesh.vertices), len(mesh.polygons), hash(co.tobytes())


def modifier_key(part, mod, depsgraph):
    """Changes when the modifier's settings do, or the shape or place of the objects it uses."""
    key = [mod.name, mod.type]
    for prop in mod.bl_rna.properties:
        if prop.type not in {'POINTER', 'COLLECTION'} and not prop.is_readonly and not prop.identifier.startswith("show_"):
            value = getattr(mod, prop.identifier)
            key.append(tuple(value) if getattr(prop, "is_array", False) else str(value))
    others = [getattr(mod, "object", None), *getattr(getattr(mod, "collection", None), "all_objects", ())]
    for other in [o for o in others if isinstance(o, bpy.types.Object)]:
        place = part.matrix_world.inverted() @ other.matrix_world
        shape = fingerprint(other.evaluated_get(depsgraph).data) if other.type == 'MESH' else ()
        key.append((other.name, tuple(round(v, 5) for row in place for v in row), shape))
    return tuple(key)


def without_text(part, mods):
    """bmesh of the part shaped by these modifiers only (local coordinates)."""
    bm = bmesh.new()
    if not mods:
        bm.from_mesh(part.data)
        return bm
    keep = {m.name for m in mods}
    temp = part.copy()                              # shares the mesh: the part itself is not touched
    for mod in [m for m in temp.modifiers if m.name not in keep]:
        temp.modifiers.remove(mod)
    temp.hide_viewport = False                      # else it isn't evaluated
    bpy.context.scene.collection.objects.link(temp)
    try:
        evaluated = temp.evaluated_get(bpy.context.evaluated_depsgraph_get())
        bm.from_mesh(evaluated.to_mesh())
        evaluated.to_mesh_clear()
    finally:
        bpy.data.objects.remove(temp)
    return bm


def surface(part, label=None):
    """(key, BVH tree, open edges) of the part as shown but without its texts (local coordinates): the surface
    before this text is cut, so a label lies on a bar joined by a modifier, and never follows its own groove."""
    mods = shaping(part, label)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    key = (fingerprint(part.data), *(modifier_key(part, m, depsgraph) for m in mods))
    slot = (part.name, *(m.name for m in mods))
    if _surfaces.get(slot, (None,))[0] != key:
        bm = without_text(part, mods)
        _surfaces[slot] = (key, BVHTree.FromBMesh(bm), sum(1 for e in bm.edges if not e.is_manifold))
        bm.free()
    return _surfaces[slot]


def surface_of(part, label=None):
    return surface(part, label)[1]


def glyphs(text):
    """The letters as a flat mesh, 1 unit font size, centred on the origin: (xy vertices, faces)."""
    curve = bpy.data.curves.new("omfs text", 'FONT')
    curve.body = text
    curve.align_x, curve.align_y = 'CENTER', 'CENTER'
    temp = bpy.data.objects.new("omfs text", curve)
    bpy.context.scene.collection.objects.link(temp)
    mesh = bpy.data.meshes.new_from_object(temp.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(temp)
    bpy.data.curves.remove(curve)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bpy.data.meshes.remove(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    xy = np.array([v.co.xy[:] for v in bm.verts]).reshape(-1, 2)
    faces = [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    if len(xy):
        xy -= (xy.min(axis=0) + xy.max(axis=0)) / 2
    return xy, faces


def surface_path(part, tree, start, end, normal, samples=64):
    """The line drawn on the surface from one click to the other: (points, smoothed normals, length), world.
    The straight segment between the clicks, each point brought onto the surface (straight down the first
    click's normal, else the nearest surface point), so the text follows the part's curvature."""
    to_local, to_world = part.matrix_world.inverted(), part.matrix_world
    rot, rot_back = to_local.to_3x3(), to_world.to_3x3()
    down = (rot @ -Vector(normal)).normalized()
    points, normals = [], []
    for t in np.linspace(0.0, 1.0, samples):
        p = start.lerp(end, t)
        hit, face_normal, _i, _d = tree.ray_cast(to_local @ (p + Vector(normal) * REACH), down, 2 * REACH)
        if hit is None:
            hit, face_normal, _i, _d = tree.find_nearest(to_local @ p)
        points.append((to_world @ hit)[:])
        normals.append((rot_back @ face_normal).normalized()[:])
    points, normals = np.array(points), np.array(normals)
    kernel = np.ones(7) / 7                       # smooth normals: the letters don't follow every bump
    padded = np.pad(normals, ((3, 3), (0, 0)), mode='edge')
    normals = np.stack([np.convolve(padded[:, i], kernel, mode='valid') for i in range(3)], axis=1)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    return points, normals, length


def frame(start, end, normal):
    """Text axes: x from the first click to the second (along the surface), z out of the surface."""
    z = Vector(normal).normalized()
    x = Vector(end) - Vector(start)
    x = (x - z * x.dot(z)).normalized()
    return x, z.cross(x), z


def build(label):
    """(Re)make the cutter mesh from the label's settings. Returns a warning, or None."""
    t = label.omfs_text
    part = t.part
    if part is None:
        return "Pièce introuvable"
    xy, faces = glyphs(t.text or " ")
    mesh = label.data
    mesh.clear_geometry()
    if not faces:
        return "Texte vide"
    x, y, z = frame(t.start, t.end, t.normal)
    tree = surface_of(part, label)
    path, normals, length = surface_path(part, tree, Vector(t.start), Vector(t.end), z)
    size = np.ptp(xy, axis=0)
    scale = min(length / size[0], t.height / size[1])
    t.letter_height = size[1] * scale

    # Each letter vertex: at its place along the line drawn on the surface, across it by its height in the
    # letter, laid on the surface along the local normal (a label stuck on a curved part, not one plane
    # projected along the first click's normal: on a curving plate the far letters were stretched, and the
    # points that missed stayed in that plane as long bars, surgeon 2026-12-20).
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))))
    to_local, to_world = part.matrix_world.inverted(), part.matrix_world
    rot = to_local.to_3x3()
    surface, local_normals, missed = [], [], 0
    for u, v in xy * scale:
        at = length / 2 + u
        point = np.array([np.interp(at, arc, path[:, i]) for i in range(3)])
        normal = np.array([np.interp(at, arc, normals[:, i]) for i in range(3)])
        normal /= np.linalg.norm(normal)
        i = min(max(int(np.searchsorted(arc, at)), 1), len(path) - 1)
        tangent = path[i] - path[i - 1]
        tangent -= normal * tangent.dot(normal)
        tangent /= np.linalg.norm(tangent)
        across = np.cross(normal, tangent)
        p = Vector(point + across * v)
        n = Vector(normal)
        hit, face_normal, _index, _distance = tree.ray_cast(to_local @ (p + n * REACH), (rot @ -n).normalized(), 2 * REACH)
        if hit is None:
            missed += 1
            hit = tree.find_nearest(to_local @ p)[0]
        surface.append((to_world @ hit)[:])
        local_normals.append(normal)
    surface, z_ = np.array(surface), np.array(local_normals)
    over = params.TEXT_OVERLAP
    if t.mode == 'ENGRAVE':
        outer, inner = surface + z_ * over, surface - z_ * t.depth
    else:
        outer, inner = surface + z_ * t.depth, surface - z_ * over

    # Closed cutter: outer letters, inner letters (reversed), walls along the letters' outlines.
    n = len(xy)
    edges = {}
    for f in faces:
        for a, b in zip(f, f[1:] + f[:1]):
            edges[(a, b)] = edges.get((a, b), 0) + 1
    outline = [(a, b) for (a, b) in edges if (b, a) not in edges]
    polys = [list(f) for f in faces] + [[i + n for i in reversed(f)] for f in faces]
    polys += [[b, a, a + n, b + n] for a, b in outline]
    mesh.from_pydata(np.concatenate([outer, inner]).tolist(), [], polys)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    label.matrix_world.identity()
    if missed:
        return f"Le texte déborde de la surface ({missed} points)"
    return None


def boolean_solver(part, label=None):
    """Manifold on a closed part: fast enough to stay live. It leaves a part with open edges unchanged, without
    any error (a scanned mandible, 2026-12-22): Exact there, slower. A shell closed by its Solidify is closed."""
    return 'MANIFOLD' if surface(part, label)[2] == 0 else 'EXACT'


def set_solvers(part):
    """The solver of every text on the part, after its mesh changed."""
    for mod in part.modifiers:
        if mod.type == 'BOOLEAN' and is_label(mod.object):
            mod.solver = boolean_solver(part, mod.object)


def add_label(part, start, end, normal, settings):
    """New label on a part, from two surface points. `settings` gives text, height, depth, mode."""
    label = bpy.data.objects.new(f"Texte: {settings.text}", bpy.data.meshes.new("Texte"))
    for coll in part.users_collection:
        coll.objects.link(label)
    label.omfs.made_by = TEXT_TAG
    label.display_type = 'WIRE'
    label.hide_render = True
    t = label.omfs_text
    t.part, t.start, t.end, t.normal = part, start, end, normal
    t.text, t.height, t.depth, t.mode = settings.text, settings.height, settings.depth, settings.mode
    warning = build(label)
    attach(label)
    return label, warning


def attach(label):
    """The Boolean modifier on the part: subtract the letters (engraved) or add them (embossed)."""
    t = label.omfs_text
    mod = next((m for m in t.part.modifiers if m.type == 'BOOLEAN' and m.object == label), None)
    if mod is None:
        mod = t.part.modifiers.new(label.name, 'BOOLEAN')
        mod.object = label
    mod.solver = boolean_solver(t.part, label)
    mod.operation = 'DIFFERENCE' if t.mode == 'ENGRAVE' else 'UNION'


def rebuild_on(part):
    """The part's surface changed (a rebuilt blank): lay its labels on it again."""
    for slot in [s for s in _surfaces if s[0] == part.name]:
        del _surfaces[slot]
    for label in labels_on(part):
        if label.omfs_text.part == part:
            build(label)
    set_solvers(part)


def remove_label(label):
    for obj in bpy.data.objects:
        for mod in [m for m in obj.modifiers if m.type == 'BOOLEAN' and m.object == label]:
            obj.modifiers.remove(mod)
    mesh = label.data
    bpy.data.objects.remove(label)
    if mesh.users == 0:
        bpy.data.meshes.remove(mesh)


def wall_under(label):
    """Thinnest part left under the engraved letters (mm), along the line of sight; None if embossed
    or if nothing is found under the letters."""
    t = label.omfs_text
    if t.mode != 'ENGRAVE' or t.part is None:
        return None
    x, y, z = frame(t.start, t.end, t.normal)
    tree = surface_of(t.part, label)
    to_local = t.part.matrix_world.inverted()
    down = (to_local.to_3x3() @ -z).normalized()
    n = len(label.data.vertices) // 2
    thinnest = None
    for v in label.data.vertices[n:]:            # bottom of the letters, inside the part
        p = label.matrix_world @ v.co
        hit = tree.ray_cast(to_local @ p, down, 20.0)[0]
        if hit is not None:
            left = ((t.part.matrix_world @ hit) - p).length
            thinnest = left if thinnest is None else min(thinnest, left)
    return thinnest


def printed_state(part, depsgraph):
    """(open edges, volume, vertices, faces) of the part with its modifiers applied."""
    depsgraph.update()
    evaluated = part.evaluated_get(depsgraph)
    bm = bmesh.new()
    bm.from_mesh(evaluated.to_mesh())
    state = (sum(1 for e in bm.edges if not e.is_manifold), bm.calc_volume(signed=True), len(bm.verts), len(bm.faces))
    bm.free()
    evaluated.to_mesh_clear()
    return state


def print_check(part, depsgraph):
    """Checks on the part as it will be printed (every modifier applied): closed mesh, material left
    under each engraving, letter size. The texts are switched off, then on again one by one: the openings the
    part had without them, and any text that changes nothing. Stored on the part."""
    mods = [m for m in part.modifiers if m.type == 'BOOLEAN' and is_label(m.object)]
    shown = [m.show_viewport for m in mods]
    written = {}
    try:
        for mod in mods:
            mod.show_viewport = False
        state = printed_state(part, depsgraph)
        open_before = state[0]
        for mod, show in zip(mods, shown):
            previous = state
            if show:
                mod.show_viewport = True
                state = printed_state(part, depsgraph)
            written[mod.object.name] = state != previous
    finally:
        for mod, show in zip(mods, shown):
            mod.show_viewport = show
    open_count, volume = state[:2]
    texts = [{"name": label.name, "height": label.omfs_text.letter_height, "wall": wall_under(label),
              "written": written[label.name]} for label in labels_on(part)]
    result = {"open_edges": open_count, "open_before": open_before, "volume": volume, "texts": texts}
    result["ok"] = (open_count == 0 and volume > 0 and all(x["written"] for x in texts)
                    and all(x["wall"] is None or x["wall"] >= params.PRINT_MIN_WALL for x in texts)
                    and all(x["height"] >= params.TEXT_MIN_HEIGHT for x in texts))
    part["omfs_check"] = json.dumps(result)
    return result


def last_check(part):
    return json.loads(part.get("omfs_check", "{}")) if part else {}


# --- Properties -------------------------------------------------------------------------------

def _on_label(t, context):
    label = t.id_data
    if is_label(label) and t.part is not None:
        build(label)
        attach(label)
        label.name = f"Texte: {t.text}"


class OMFS_TextSettings(bpy.types.PropertyGroup):
    """A label's own settings (on the cutter object), or the settings for the next label (scene)."""
    text: bpy.props.StringProperty(name="Texte", default="", update=_on_label,
                                   description="Le texte à graver: initiales, date, côté, type de gouttière")
    height: bpy.props.FloatProperty(
        name="Hauteur max", subtype='DISTANCE', default=params.TEXT_HEIGHT, min=0.5, soft_max=10.0, step=10,
        update=_on_label,
        description="Hauteur maximale des lettres: le texte remplit l'espace entre les deux clics, sans dépasser")
    depth: bpy.props.FloatProperty(
        name="Profondeur", subtype='DISTANCE', default=params.TEXT_DEPTH, min=0.1, soft_max=2.0, step=5,
        update=_on_label, description="Profondeur de la gravure, ou hauteur du relief")
    mode: bpy.props.EnumProperty(name="Mode", items=MODES, default='ENGRAVE', update=_on_label)
    part: bpy.props.PointerProperty(type=bpy.types.Object, name="Pièce")
    start: bpy.props.FloatVectorProperty(size=3, subtype='XYZ')
    end: bpy.props.FloatVectorProperty(size=3, subtype='XYZ')
    normal: bpy.props.FloatVectorProperty(size=3, subtype='XYZ', default=(0, 0, 1))
    letter_height: bpy.props.FloatProperty(name="Hauteur des lettres", subtype='DISTANCE')


# --- Placing ----------------------------------------------------------------------------------

def surface_hit(context, region, mouse, part):
    """World point and normal under the mouse on the part, or None."""
    origin = view3d_utils.region_2d_to_origin_3d(region, region.data, mouse)
    direction = view3d_utils.region_2d_to_vector_3d(region, region.data, mouse)
    to_local = part.matrix_world.inverted()
    depsgraph = context.evaluated_depsgraph_get()
    hit, location, normal, _index = part.ray_cast(to_local @ origin, to_local.to_3x3() @ direction,
                                                  depsgraph=depsgraph)
    if not hit:
        return None
    return part.matrix_world @ location, (part.matrix_world.to_3x3() @ normal).normalized()


class OMFS_OT_place_text(bpy.types.Operator):
    """Click where the text starts, then where it ends, on the part's surface. The letters fit
    between the two clicks and read from the outside, left to right from the first click"""
    bl_idname = "omfs.place_text"
    bl_label = "Placer le texte (2 clics)"
    bl_options = {'REGISTER', 'UNDO'}

    part_name: bpy.props.StringProperty()
    settings_path: bpy.props.StringProperty(description="Data path (from the scene) of the settings to use")

    def invoke(self, context, event):
        self.part = bpy.data.objects.get(self.part_name)
        if self.part is None:
            return {'CANCELLED'}
        self.settings = context.scene.path_resolve(self.settings_path)
        if not self.settings.text.strip():
            self.report({'ERROR'}, "Écrivez d'abord le texte")
            return {'CANCELLED'}
        self.area = context.area if context.area and context.area.type == 'VIEW_3D' else next(
            (a for a in context.screen.areas if a.type == 'VIEW_3D'), None)
        if self.area is None:
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        self.first = None
        self.area.header_text_set(f"Texte « {self.settings.text} »: cliquez où il commence sur {self.part.name}"
                                  "   |   Clic droit / Échap: annuler")
        context.window.cursor_modal_set('CROSSHAIR')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def finish(self, context):
        self.area.header_text_set(None)
        context.window.cursor_modal_restore()

    def modal(self, context, event):
        if event.value == 'PRESS' and event.type in {'RIGHTMOUSE', 'ESC'}:
            self.finish(context)
            return {'CANCELLED'}
        if event.type != 'LEFTMOUSE' or event.value != 'PRESS':
            return {'PASS_THROUGH'}   # orbit, pan and zoom keep working
        under_mouse = landmarks.viewport_region_under_mouse(self.area, event)
        if under_mouse is None:
            return {'PASS_THROUGH'}
        hit = surface_hit(context, *under_mouse, self.part)
        if hit is None:
            self.report({'WARNING'}, f"Cliquez sur {self.part.name}")
            return {'RUNNING_MODAL'}
        if self.first is None:
            self.first = hit
            self.area.header_text_set(f"Texte « {self.settings.text} »: cliquez où il finit"
                                      "   |   Clic droit / Échap: annuler")
            return {'RUNNING_MODAL'}
        self.finish(context)
        (start, n1), (end, n2) = self.first, hit
        if (end - start).length < 1.0:
            self.report({'ERROR'}, "Les deux clics sont trop proches")
            return {'CANCELLED'}
        label, warning = add_label(self.part, start, end, (n1 + n2).normalized(), self.settings)
        for other in context.selected_objects:
            other.select_set(False)
        context.view_layer.objects.active = label
        label.select_set(True)
        if warning:
            self.report({'WARNING'}, warning)
        return {'FINISHED'}


class OMFS_OT_check_part(bpy.types.Operator):
    """Check the part as it will be printed: closed mesh with every modifier applied (text, pins,
    tubes...), material left under the engravings, letter size"""
    bl_idname = "omfs.check_part"
    bl_label = "Vérifier"

    part_name: bpy.props.StringProperty()

    def execute(self, context):
        part = bpy.data.objects.get(self.part_name)
        if part is None:
            return {'CANCELLED'}
        result = print_check(part, context.evaluated_depsgraph_get())
        self.report({'INFO'} if result["ok"] else {'WARNING'},
                    "Prêt à imprimer" if result["ok"] else "À corriger: voir le panneau")
        return {'FINISHED'}


class OMFS_OT_export_part(bpy.types.Operator, ExportHelper):
    """Export the part as STL, every modifier applied (text, pins...), in the patient's original
    coordinates (1 unit = 1 mm)"""
    bl_idname = "omfs.export_part"
    bl_label = "Exporter STL"
    filename_ext = ".stl"
    filter_glob: bpy.props.StringProperty(default="*.stl", options={'HIDDEN'})

    part_name: bpy.props.StringProperty(options={'HIDDEN'})

    def invoke(self, context, event):
        part = bpy.data.objects.get(self.part_name)
        if part is not None and not self.filepath:
            self.filepath = bpy.path.clean_name(part.name) + ".stl"
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        part = bpy.data.objects.get(self.part_name)
        if part is None:
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        selected, active = list(context.selected_objects), context.view_layer.objects.active
        hidden = part.hide_get()
        part.hide_set(False)
        for obj in selected:
            obj.select_set(False)
        part.select_set(True)
        try:
            bpy.ops.wm.stl_export(filepath=self.filepath, export_selected_objects=True,
                                  apply_modifiers=True, use_scene_unit=False)
        finally:
            part.select_set(False)
            part.hide_set(hidden)
            for obj in selected:
                obj.select_set(True)
            context.view_layer.objects.active = active
        self.report({'INFO'}, f"Exporté: {self.filepath}")
        return {'FINISHED'}


class OMFS_OT_select_text(bpy.types.Operator):
    """Select this text to change its words, size, depth or mode (or the part, to add a new text)"""
    bl_idname = "omfs.select_text"
    bl_label = "Choisir le texte"

    label_name: bpy.props.StringProperty()

    def execute(self, context):
        label = bpy.data.objects.get(self.label_name)
        if not (is_label(label) or can_carry(label)):
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        for other in context.selected_objects:
            other.select_set(False)
        label.hide_set(False)
        context.view_layer.objects.active = label
        label.select_set(True)
        return {'FINISHED'}


class OMFS_OT_remove_text(bpy.types.Operator):
    """Remove this text and its Boolean modifier (the part itself is untouched)"""
    bl_idname = "omfs.remove_text"
    bl_label = "Retirer le texte"
    bl_options = {'REGISTER', 'UNDO'}

    label_name: bpy.props.StringProperty()

    def execute(self, context):
        label = bpy.data.objects.get(self.label_name)
        if is_label(label):
            remove_label(label)
        return {'FINISHED'}


classes = (OMFS_TextSettings, OMFS_OT_place_text, OMFS_OT_check_part, OMFS_OT_export_part, OMFS_OT_select_text,
           OMFS_OT_remove_text)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Object.omfs_text = bpy.props.PointerProperty(type=OMFS_TextSettings)
    bpy.types.Scene.omfs_text_next = bpy.props.PointerProperty(type=OMFS_TextSettings)   # for the next text
    bpy.types.Scene.omfs_text_target = bpy.props.PointerProperty(
        name="Pièce", type=bpy.types.Object, poll=lambda _s, o: can_carry(o),
        description="Où écrire quand l'objet actif ne peut pas porter de texte (anatomie, rien de sélectionné)")


def unregister():
    del bpy.types.Scene.omfs_text_target
    del bpy.types.Scene.omfs_text_next
    del bpy.types.Object.omfs_text
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
