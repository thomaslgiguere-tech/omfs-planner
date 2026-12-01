"""Soft tissue that follows the bone: the skin in front of a moved segment (genioplasty, Le Fort I, mandible) moves
with it by a soft-tissue / hard-tissue ratio from the literature, live, to see the profile change (surgeon,
2026-11-30). Ticked / unticked to compare with the pre-op profile.

How (never touching the skin's mesh data):
1. "Lier les tissus mous" (bind) finds, for every skin vertex, its nearest point on each moving segment (and the
   segment's followers, e.g. the upper teeth of the Le Fort) at their pre-op pose: the anchor. Its weight =
   ratio (params.SOFT_TISSUE_RATIOS, interpolated between the segment's landmarks) x fall-off with the distance
   (full up to SOFT_FULL_MM, none from SOFT_ZERO_MM) x share where the fixed bone is about as close, smoothed
   over the mesh. Stored on the skin as attributes: omfs_w<k> (weight), omfs_a<k> (anchor, skin space, pre-op),
   omfs_al<k> (the anchor in the segment's own pre-op space).
2. A Geometry Nodes modifier moves each vertex by sum_k w_k * (M_k @ al_k - a_k), M_k being the segment's
   current transform read live by an Object Info node: dragging or typing a movement updates the skin at once.
3. "Profil préop": a linked copy of the skin (same mesh data, no modifier), see-through, for the before / after.

Blender concepts: a vertex attribute is a value stored per vertex (like a colour); Geometry Nodes compute a new
evaluated mesh from it, the original stays as it is (Meshmixer: none, its edits are destructive). Object Info gives
another object's position live (a dependency: moving it re-evaluates the skin).
"""

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import landmarks, locking, movement, params

MODIFIER = "Tissus mous prédits"
PREOP_SUFFIX = " (préop)"
PREOP_TAG = "Peau préop"


# --- What moves, what doesn't -------------------------------------------------------------------------

def skin_of(scene):
    """The skin to deform: the one already bound, else the first SKIN mesh that is not a pre-op copy."""
    skins = [obj for obj in scene.objects
             if obj.type == 'MESH' and obj.omfs.role == 'SKIN' and obj.omfs.made_by != PREOP_TAG]
    return next((obj for obj in skins if obj.modifiers.get(MODIFIER) is not None), next(iter(skins), None))


def movers(scene):
    """[(segment, [meshes that move with it])]: every segment with a pre-op pose, with its followers."""
    found = []
    for seg in movement.segments(scene):
        if not seg.omfs_move.has_preop and not (seg.parent and seg.parent.omfs.role == 'BLOCK'):
            continue
        members = [seg] + [item.obj for item in seg.omfs_move.followers
                           if item.obj is not None and item.obj.type == 'MESH' and item.obj.name in scene.objects]
        found.append((seg, members))
    return found


def _bvh(scene, objects, preop=True):
    """One BVH tree of these meshes in world space, at their pre-op pose (or where they are)."""
    verts, polys = [], []
    for obj in objects:
        matrix = movement.preop_matrix(scene, obj) if preop else obj.matrix_world
        mesh = obj.data
        co = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3) @ np.array(matrix.to_3x3(), np.float32).T + np.array(matrix.translation, np.float32)
        base = sum(len(v) for v in verts)
        verts.append(co)
        polys += [[base + i for i in p.vertices] for p in mesh.polygons]
    if not verts:
        return None
    return BVHTree.FromPolygons(np.vstack(verts).tolist(), polys, all_triangles=False)


def _distances(tree, points, limit):
    """(distance, nearest point) per point; inf / the point itself beyond the limit."""
    dist = np.full(len(points), np.inf)
    near = points.copy()
    if tree is None:
        return dist, near
    for i, p in enumerate(points):
        hit = tree.find_nearest(Vector(p), limit)
        if hit[0] is not None:
            near[i] = hit[0]
            dist[i] = hit[3]
    return dist, near


def ratio_field(scene, kind, anchors):
    """The soft / hard ratio at each anchor: inverse-squared-distance mix of the segment's landmark ratios."""
    table = [(landmarks.find(scene, lm), r) for lm, r in params.SOFT_TISSUE_RATIOS.get(kind, ())]
    table = [(np.array(obj.matrix_world.translation), r) for obj, r in table if obj is not None]
    if not table:
        return np.full(len(anchors), params.SOFT_DEFAULT_RATIO)
    weights = np.stack([1.0 / (np.sum((anchors - p) ** 2, axis=1) + 1.0) for p, _r in table])
    ratios = np.array([r for _p, r in table])
    return (weights * ratios[:, None]).sum(axis=0) / weights.sum(axis=0)


def _smooth(mesh, values, steps):
    """Average each vertex with its neighbours, a few times (weights without seams)."""
    edges = np.empty(len(mesh.edges) * 2, np.int64)
    mesh.edges.foreach_get("vertices", edges)
    a, b = edges[0::2], edges[1::2]
    count = np.bincount(np.concatenate([a, b]), minlength=len(values)).astype(float) + 1.0
    for _ in range(steps):
        total = values.copy()
        np.add.at(total, a, values[b])
        np.add.at(total, b, values[a])
        values = total / count
    return values


# --- Bind ---------------------------------------------------------------------------------------------

def bind(scene, skin):
    """Compute the anchors and weights on the skin and (re)build its modifier. Returns the number of segments."""
    found = movers(scene)
    mesh = skin.data
    co = np.empty(len(mesh.vertices) * 3, np.float64)
    mesh.vertices.foreach_get("co", co)
    local = co.reshape(-1, 3)
    to_world = np.array(skin.matrix_world)
    world = local @ to_world[:3, :3].T + to_world[:3, 3]
    moving = {o.name for _s, members in found for o in members}
    fixed = [o for o in scene.objects if o.type == 'MESH' and o.omfs.role in ('BONE', 'TEETH')
             and o.name not in moving and o.visible_get()]
    d_fixed, _ = _distances(_bvh(scene, fixed, preop=False), world, params.SOFT_ZERO_MM + params.SOFT_BLEND_MM)

    dists, anchors = [], []
    for seg, members in found:
        d, near = _distances(_bvh(scene, members), world, params.SOFT_ZERO_MM)
        dists.append(d)
        anchors.append(near)
    nearest = np.argmin(np.stack(dists), axis=0) if dists else None
    to_skin = np.array(skin.matrix_world.inverted())
    for k, (seg, _members) in enumerate(found):
        d = dists[k]
        falloff = np.clip((params.SOFT_ZERO_MM - d) / (params.SOFT_ZERO_MM - params.SOFT_FULL_MM), 0.0, 1.0)
        share = np.clip(0.5 + (d_fixed - d) / (2.0 * params.SOFT_BLEND_MM), 0.0, 1.0)
        weight = falloff * share * (nearest == k) * ratio_field(scene, movement.preset_of(seg), anchors[k])
        weight = _smooth(mesh, np.nan_to_num(weight), params.SOFT_SMOOTH_STEPS)
        preop_inv = np.array(movement.preop_matrix(scene, seg).inverted())
        a_world = anchors[k]
        a_skin = a_world @ to_skin[:3, :3].T + to_skin[:3, 3]
        a_seg = a_world @ preop_inv[:3, :3].T + preop_inv[:3, 3]
        _attribute(mesh, f"omfs_w{k}", 'FLOAT', weight)
        _attribute(mesh, f"omfs_a{k}", 'FLOAT_VECTOR', a_skin)
        _attribute(mesh, f"omfs_al{k}", 'FLOAT_VECTOR', a_seg)
    _modifier(skin, [seg for seg, _m in found])
    skin["omfs_soft_bound"] = [seg.name for seg, _m in found]
    return len(found)


def _attribute(mesh, name, kind, values):
    """A point attribute holding these values (replaced if there)."""
    if name in mesh.attributes:
        mesh.attributes.remove(mesh.attributes[name])
    attr = mesh.attributes.new(name, kind, 'POINT')
    attr.data.foreach_set("vector" if kind == 'FLOAT_VECTOR' else "value",
                          np.asarray(values, np.float32).ravel())


# --- The live deformation (Geometry Nodes) ------------------------------------------------------------

def build_group(name, count):
    """Set Position offset = sum_k w_k (M_k @ al_k - a_k), M_k from Object Info (RELATIVE) of the k-th segment."""
    tree = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    face = tree.interface
    face.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    for k in range(count):
        face.new_socket(f"Segment {k}", in_out='INPUT', socket_type='NodeSocketObject')
    face.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    nodes, link = tree.nodes, tree.links.new

    def node(kind, **settings):
        n = nodes.new(kind)
        for key, value in settings.items():
            setattr(n, key, value)
        return n

    def attribute(attr, data_type):
        n = node('GeometryNodeInputNamedAttribute', data_type=data_type)
        n.inputs["Name"].default_value = attr
        return n.outputs["Attribute"]

    group_in, group_out = node('NodeGroupInput'), node('NodeGroupOutput')
    total = None
    for k in range(count):
        info = node('GeometryNodeObjectInfo', transform_space='RELATIVE')   # the segment, in the skin's space
        link(group_in.outputs[f"Segment {k}"], info.inputs["Object"])
        now = node('FunctionNodeTransformPoint')
        link(attribute(f"omfs_al{k}", 'FLOAT_VECTOR'), now.inputs["Vector"])
        link(info.outputs["Transform"], now.inputs["Transform"])
        moved = node('ShaderNodeVectorMath', operation='SUBTRACT')
        link(now.outputs["Vector"], moved.inputs[0])
        link(attribute(f"omfs_a{k}", 'FLOAT_VECTOR'), moved.inputs[1])
        scaled = node('ShaderNodeVectorMath', operation='SCALE')
        link(moved.outputs["Vector"], scaled.inputs[0])
        link(attribute(f"omfs_w{k}", 'FLOAT'), scaled.inputs["Scale"])
        if total is None:
            total = scaled.outputs["Vector"]
        else:
            add = node('ShaderNodeVectorMath', operation='ADD')
            link(total, add.inputs[0])
            link(scaled.outputs["Vector"], add.inputs[1])
            total = add.outputs["Vector"]
    setpos = node('GeometryNodeSetPosition')
    link(group_in.outputs["Geometry"], setpos.inputs["Geometry"])
    if total is not None:
        link(total, setpos.inputs["Offset"])
    link(setpos.outputs["Geometry"], group_out.inputs["Geometry"])
    return tree


def _modifier(skin, segments):
    old = skin.modifiers.get(MODIFIER)
    if old is not None:
        group = old.node_group
        skin.modifiers.remove(old)
        if group is not None and group.users == 0:
            bpy.data.node_groups.remove(group)
    tree = build_group(f"OMFS tissus mous ({skin.name})", len(segments))
    mod = skin.modifiers.new(MODIFIER, 'NODES')
    mod.node_group = tree
    for k, seg in enumerate(segments):
        ident = next(s.identifier for s in tree.interface.items_tree
                     if s.item_type == 'SOCKET' and s.in_out == 'INPUT' and s.name == f"Segment {k}")
        getattr(mod.properties.inputs, ident).value = seg
    skin.update_tag()


def predicted_shown(skin):
    mod = skin.modifiers.get(MODIFIER) if skin is not None else None
    return mod is not None and mod.show_viewport


def show_predicted(skin, show):
    mod = skin.modifiers.get(MODIFIER)
    if mod is not None:
        mod.show_viewport = mod.show_render = show


def is_bound(skin):
    return skin is not None and skin.modifiers.get(MODIFIER) is not None


# --- Pre-op profile -----------------------------------------------------------------------------------

def preop_copy(scene, skin):
    for obj in scene.objects:
        if obj.omfs.made_by == PREOP_TAG and obj.data == skin.data:
            return obj
    return None


def set_preop_shown(scene, skin, show):
    """A linked copy of the skin (same mesh data, no modifier: the pre-op face), see-through. Role SKIN so the
    section contours include it."""
    ghost = preop_copy(scene, skin)
    if not show:
        if ghost is not None:
            bpy.data.objects.remove(ghost)
        return None
    if ghost is None:
        ghost = bpy.data.objects.new(skin.name + PREOP_SUFFIX, skin.data)
        for coll in skin.users_collection:
            coll.objects.link(ghost)
        ghost.omfs.role = 'SKIN'
        ghost.omfs.made_by = PREOP_TAG
        ghost.matrix_world = skin.matrix_world
        ghost.color = params.SOFT_PREOP_COLOUR
        ghost.show_transparent = True
        locking.set_locked(ghost, True)
    return ghost


# --- Operators ----------------------------------------------------------------------------------------

class OMFS_OT_soft_bind(bpy.types.Operator):
    """Relier la peau aux segments déplaçables (génioplastie, Le Fort, mandibule) : elle les suivra selon les
    rapports tissus mous / os de la littérature. À refaire si un segment est recoupé"""
    bl_idname = "omfs.soft_bind"
    bl_label = "Lier les tissus mous"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return skin_of(context.scene) is not None and bool(movers(context.scene))

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        skin = skin_of(context.scene)
        count = bind(context.scene, skin)
        self.report({'INFO'}, f"{skin.name} liée à {count} segment(s)")
        return {'FINISHED'}


class OMFS_OT_soft_profile(bpy.types.Operator):
    """Profil : coupe sagittale sur le plan médiosagittal du référentiel, vue de côté orthographique. Avec le
    profil préop affiché, les deux contours de la peau (avant / après) se lisent directement"""
    bl_idname = "omfs.soft_profile"
    bl_label = "Vue de profil"

    def execute(self, context):
        props = context.scene.omfs_section
        props.enabled, props.orientation, props.use_frame = True, 'SAGITTAL', True
        props.offset, props.show_contours = 0.0, True        # the frame's midsagittal plane (through nasion)
        if context.area is not None and context.area.type == 'VIEW_3D':
            bpy.ops.omfs.section_view()
        return {'FINISHED'}


def _get_predicted(props):
    return predicted_shown(skin_of(bpy.context.scene))


def _set_predicted(props, value):
    skin = skin_of(bpy.context.scene)
    if skin is not None:
        show_predicted(skin, value)


def _get_preop(props):
    skin = skin_of(bpy.context.scene)
    return skin is not None and preop_copy(bpy.context.scene, skin) is not None


def _set_preop(props, value):
    skin = skin_of(bpy.context.scene)
    if skin is not None:
        set_preop_shown(bpy.context.scene, skin, value)


class OMFS_SoftTissueProperties(bpy.types.PropertyGroup):
    predicted: bpy.props.BoolProperty(
        name="Tissus mous prédits", get=_get_predicted, set=_set_predicted,
        description="La peau suit les segments déplacés (rapports de la littérature). Décoché : peau préopératoire")
    preop: bpy.props.BoolProperty(
        name="Profil préop", get=_get_preop, set=_set_preop,
        description="Copie transparente de la peau préopératoire, pour comparer avant / après (aussi en coupe)")


classes = (OMFS_SoftTissueProperties, OMFS_OT_soft_bind, OMFS_OT_soft_profile)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.omfs_soft = bpy.props.PointerProperty(type=OMFS_SoftTissueProperties)


def unregister():
    del bpy.types.Scene.omfs_soft
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
