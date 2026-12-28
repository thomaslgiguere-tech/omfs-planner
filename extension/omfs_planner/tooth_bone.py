"""Teeth and bone in one printable solid (surgeon, 2026-12-28): the segmentation gives the mandible and its teeth as
two meshes, a printed model needs one.

A plain Boolean union is not enough: the two surfaces are smoothed apart, so thin gaps and tiny contacts run all along
the roots (hundreds of loose pieces on a real case), and Blender's Manifold solver silently does nothing when a mesh has
a single open edge (one stray triangle is enough). So, on copies (the sources are never modified):

1. each mesh is cleaned: small holes closed, crumbs and inner cavities (pulp, voids in the bone) dropped, so the print
   is solid;
2. a filler is made where the way from the bone to the tooth is shorter than the gap: distance to the bone + distance
   to the teeth < gap, on a grid of signed distances. It exists only between the two, so further than the gap from the
   bone the crowns keep their exact triangles;
3. bone + filler + teeth: Boolean union (Manifold solver);
4. the result is checked: volume expected, one piece, closed. A union that did not work is an error, never a result.
"""

import bmesh
import bpy
import numpy as np

from . import guide_workshop, landmarks, locking, model_base, params, registration, roles, splint, volume_scene

MADE_BY = "Dents + os"
REPORT = "omfs_tooth_bone"   # custom property of the result: [pieces, open edges]


class MergeError(Exception):
    """Message for the surgeon."""


# --- Triangles ----------------------------------------------------------------------------------

def world_triangles(obj, depsgraph):
    """(vertices, triangles) of the object as displayed, in world millimetres."""
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    tris = registration.triangles(mesh)
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    evaluated.to_mesh_clear()
    m = np.array(obj.matrix_world)
    if np.linalg.det(m[:3, :3]) < 0:
        tris = tris[:, ::-1]
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3], tris


def edge_uses(tris, count):
    """(edges, inverse, uses): the undirected edges, the edge of each triangle side (01, 12, 20: 3 per triangle), and
    how many triangles use each edge."""
    sides = np.sort(tris[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    keys, inverse, uses = np.unique(sides[:, 0] * count + sides[:, 1], return_inverse=True, return_counts=True)
    return np.stack((keys // count, keys % count), 1), inverse.reshape(-1, 3), uses


def signed_volumes(co, tris):
    p = co[tris]
    return np.einsum('ij,ij->i', p[:, 0], np.cross(p[:, 1], p[:, 2])) / 6


def compact(co, tris):
    used, inverse = np.unique(tris, return_inverse=True)
    return co[used], inverse.reshape(-1, 3)


def solid_pieces(co, tris, smallest):
    """The solid pieces only: crumbs under `smallest` mm3 (a stray triangle is one) and inner cavities (closed shells
    facing inwards) left out; a big open piece stays, for the caller to refuse. Returns (vertices, triangles, number of
    pieces)."""
    edges, inverse, uses = edge_uses(tris, len(co))
    labels = model_base.components(len(co), edges[:, 0], edges[:, 1])[tris[:, 0]]
    _names, first, piece = np.unique(labels, return_index=True, return_inverse=True)
    corners = co[tris] - co[tris[first, 0]][piece][:, None]          # from the piece itself: an open crumb has no volume
    volumes = np.bincount(piece, np.einsum('ij,ij->i', corners[:, 0], np.cross(corners[:, 1], corners[:, 2])) / 6)
    is_open = np.bincount(piece, (uses[inverse] % 2 == 1).any(1)) > 0
    keep = np.where(is_open, abs(volumes), volumes) >= smallest
    return (*compact(co, tris[keep[piece]]), int(keep.sum()))


def close_small_holes(co, tris):
    """Holes of at most TOOTH_BONE_HOLE edges closed (a triangle lost by an export is enough to stop the union)."""
    mesh = bpy.data.meshes.new("holes")
    volume_scene.fill_mesh(mesh, (co, tris, np.empty((0, 4), np.int64)))
    bm = bmesh.new()
    bm.from_mesh(mesh)
    border = [e for e in bm.edges if e.is_boundary]
    made = bmesh.ops.holes_fill(bm, edges=border, sides=params.TOOTH_BONE_HOLE)["faces"]
    bmesh.ops.triangulate(bm, faces=made)
    bm.to_mesh(mesh)
    bm.free()
    out = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", out)
    result = out.reshape(-1, 3), registration.triangles(mesh)
    bpy.data.meshes.remove(mesh)
    return result


def clean(co, tris, name):
    """A solid ready for the union: closed, facing outwards, without crumbs or cavities."""
    if not len(tris):
        raise MergeError(f"{name}: objet vide")
    if (edge_uses(tris, len(co))[2] == 1).any():
        co, tris = close_small_holes(co, tris)
    if signed_volumes(co, tris).sum() < 0:
        tris = tris[:, ::-1]
    co, tris, pieces = solid_pieces(co, tris, params.TOOTH_BONE_MIN_PIECE)
    if not pieces:
        raise MergeError(f"{name}: aucun volume utilisable")
    holes = int((edge_uses(tris, len(co))[2] % 2 == 1).sum())
    if holes:
        raise MergeError(f"{name} est ouvert ({holes} arêtes libres): il faut un volume fermé (pas une empreinte)")
    return co, tris


# --- Edges shared by more than two triangles ----------------------------------------------------

def pair_around(co, tris, edge, faces):
    """The faces around an edge two by two, neighbours in angle and facing opposite ways."""
    a, b = edge
    axis = co[b] - co[a]
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    u = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    turns = []
    for face in faces:
        corners = tris[face].tolist()
        apex = co[next(c for c in corners if c not in (a, b))] - co[a]
        forward = corners[(corners.index(a) + 1) % 3] == b
        turns.append((np.arctan2(apex @ v, apex @ u), forward, face))
    turns.sort()
    first = next(i for i, t in enumerate(turns) if t[1])
    turns = turns[first:] + turns[:first]
    pairs = []
    while turns:
        _angle, forward, face = turns.pop(0)
        other = next((i for i, t in enumerate(turns) if t[1] != forward), None)
        if other is None:
            break
        pairs.append((face, turns.pop(other)[2]))
    return pairs


def split_shared_edges(co, tris):
    """Two parts of the surface touching along an edge (4 triangles on it) given each their own copy of it: nothing
    moves, and every edge has exactly two triangles, as the print checks ask."""
    middles = {}
    while True:                                   # a middle point on each: the copies can then differ by it alone
        edges, inverse, uses = edge_uses(tris, len(co))
        todo = [e for e in np.flatnonzero(uses > 2) if not (set(edges[e].tolist()) & middles.keys())]
        if not todo:
            break
        taken, added, replaced = set(), [], []
        co_new = []
        for e in todo:
            faces = np.flatnonzero((inverse == e).any(1)).tolist()
            if taken & set(faces):
                continue                          # one split per triangle and per round
            taken.update(faces)
            a, b = edges[e].tolist()
            middle = len(co) + len(co_new)
            middles[middle] = True
            co_new.append((co[a] + co[b]) / 2)
            for face in faces:
                corners = tris[face]
                replaced.append(face)
                added.append(np.where(corners == b, middle, corners))
                added.append(np.where(corners == a, middle, corners))
        co = np.vstack((co, co_new))
        tris = np.vstack((np.delete(tris, replaced, axis=0), added))
    edges, inverse, uses = edge_uses(tris, len(co))
    shared = np.flatnonzero(uses > 2)
    if not len(shared):
        return co, tris
    # Around each end of those edges, the triangles reached through paired edges share one copy of the vertex.
    touched = np.unique(edges[shared])
    near = np.flatnonzero(np.isin(tris, touched).any(1))
    around, pairs = {}, {}
    for face in near.tolist():
        for e in inverse[face].tolist():
            around.setdefault(e, []).append(face)
    tris, extra = tris.copy(), []
    for e, faces in around.items():
        if uses[e] > 2:
            pairs[e] = pair_around(co, tris, edges[e].tolist(), faces)
        elif len(faces) == 2:
            pairs[e] = [tuple(faces)]
    by_vertex = {}
    for e, found in pairs.items():
        for vertex in edges[e].tolist():
            by_vertex.setdefault(vertex, []).extend(found)
    old = tris.copy()
    for vertex in touched.tolist():
        fan = {f: f for f in near[(old[near] == vertex).any(1)].tolist()}

        def root(f):
            while fan[f] != f:
                f = fan[f]
            return f
        for f, g in by_vertex.get(vertex, ()):
            fan[root(f)] = root(g)
        for other in sorted({root(f) for f in fan})[1:]:
            faces = [f for f in fan if root(f) == other]
            tris[faces] = np.where(old[faces] == vertex, len(co) + len(extra), tris[faces])
            extra.append(co[vertex])
    return (np.vstack((co, extra)) if extra else co), tris


# --- Filler between the roots and the bone ------------------------------------------------------

def distance_grid(co, tris, low, shape, reach):
    """Signed distance (mm, negative inside) to a closed surface on a grid, exact up to `reach` mm from it."""
    import openvdb
    voxel = params.TOOTH_BONE_VOXEL
    grid = openvdb.FloatGrid.createLevelSetFromPolygons(((co - low) / voxel).astype(np.float32),
                                                        triangles=tris.astype(np.uint32), halfWidth=reach / voxel)
    out = np.empty(shape, np.float32)
    grid.copyToArray(out)
    return out * voxel


def filler(bone, teeth, gap):
    """((vertices, triangles) or None, overlap mm3): what lies between bone and teeth less than `gap` apart, going a
    little into both so the union holds."""
    import openvdb
    voxel = params.TOOTH_BONE_VOXEL
    low = np.maximum(bone[0].min(0), teeth[0].min(0)) - gap - 2 * voxel
    high = np.minimum(bone[0].max(0), teeth[0].max(0)) + gap + 2 * voxel
    if (high <= low).any():
        return None, 0.0
    shape = tuple(np.ceil((high - low) / voxel).astype(int) + 1)
    to_bone, to_teeth = (distance_grid(*part, low, shape, gap + 3 * voxel) for part in (bone, teeth))
    overlap = float(((to_bone < 0) & (to_teeth < 0)).sum()) * voxel ** 3
    way = np.maximum(to_bone, 0) + np.maximum(to_teeth, 0)
    if not (way < gap).any():
        return None, overlap
    outside = gap + voxel
    grid = openvdb.FloatGrid(outside)
    grid.copyFromArray(np.ascontiguousarray(np.pad(np.minimum(way, outside), 1, constant_values=outside)))
    points, tris, quads = grid.convertToPolygons(isovalue=gap, adaptivity=0.0)
    quads = quads.reshape(-1, 4)
    tris = np.vstack((tris.reshape(-1, 3), quads[:, [0, 1, 2]], quads[:, [0, 2, 3]])).astype(np.int64)
    co = (points.astype(float) - 1.0) * voxel + low
    if signed_volumes(co, tris).sum() < 0:
        tris = tris[:, ::-1]
    co, tris, pieces = solid_pieces(co, tris, voxel ** 3)
    return ((co, tris) if pieces else None), overlap


# --- Union --------------------------------------------------------------------------------------

def union(context, parts):
    """Boolean union (Manifold solver) of closed (vertices, triangles) solids."""
    objects = []
    for co, tris in parts:
        mesh = bpy.data.meshes.new("union")
        volume_scene.fill_mesh(mesh, (co, tris, np.empty((0, 4), np.int64)))
        objects.append(bpy.data.objects.new("union", mesh))
        context.scene.collection.objects.link(objects[-1])
    try:
        for other in objects[1:]:
            mod = objects[0].modifiers.new("Union", 'BOOLEAN')
            mod.operation, mod.solver, mod.object = 'UNION', 'MANIFOLD', other
        return world_triangles(objects[0], context.evaluated_depsgraph_get())
    finally:
        for obj in objects:
            mesh = obj.data
            bpy.data.objects.remove(obj)
            bpy.data.meshes.remove(mesh)


def merge(context, bone, teeth, gap):
    """(vertices, triangles, pieces) of bone and teeth in one solid, as displayed, in world coordinates."""
    depsgraph = context.evaluated_depsgraph_get()
    solids = [clean(*world_triangles(obj, depsgraph), obj.name) for obj in (bone, teeth)]
    between, overlap = filler(*solids, gap)
    if between is None:
        raise MergeError(f"{teeth.name} et {bone.name} sont à plus de {gap:.1f} mm l'un de l'autre: vérifiez les deux "
                         "objets choisis, ou augmentez l'espace comblé")
    co, tris = union(context, (solids[0], between, solids[1]))
    expected = sum(signed_volumes(*s).sum() for s in solids) - overlap
    if signed_volumes(co, tris).sum() < params.TOOTH_BONE_VOLUME_MIN * expected:
        raise MergeError("L'union Boolean n'a pas fonctionné (volume trop petit): rien n'a été créé")
    co, tris = split_shared_edges(co, tris)
    return solid_pieces(co, tris, params.TOOTH_BONE_MIN_PIECE)


# --- Settings, operator -------------------------------------------------------------------------

class OMFS_ToothBoneSettings(bpy.types.PropertyGroup):
    bone: bpy.props.PointerProperty(name="Os", type=bpy.types.Object, poll=roles.poll_pickable,
                                    description="L'os du modèle à imprimer (vide = la mandibule du cas)")
    teeth: bpy.props.PointerProperty(name="Dents", type=bpy.types.Object, poll=roles.poll_pickable,
                                     description="Les dents entières (avec racines) du même os (vide = les dents du bas)")
    gap: bpy.props.FloatProperty(
        name="Espace comblé (mm)", default=params.TOOTH_BONE_GAP, min=0.4, max=3.0, precision=1, step=10,
        description="L'espace entre la racine et l'os est rempli là où il est plus mince que cette valeur. Au collet, "
                    "le remplissage remonte d'au plus autant sur la dent; plus haut, la couronne reste identique")


def sources(scene):
    """(bone, teeth) to merge: those chosen, else the case's mandible and lower teeth."""
    s = scene.omfs_tooth_bone
    bone = s.bone if roles.pickable(s.bone) else next(iter(landmarks.mandibles(scene)), None)
    teeth = s.teeth if roles.pickable(s.teeth) else splint.scene_teeth(scene, 'LOWER')
    return bone, teeth


class OMFS_OT_merge_tooth_bone(bpy.types.Operator):
    """Fusionner les dents et l'os en un seul volume plein, prêt à imprimer: l'espace mince autour des racines est
    comblé, puis Boolean Union, puis le résultat est vérifié. C'est un nouvel objet: l'os et les dents d'origine sont
    cachés, jamais modifiés. Quelques secondes.
    Meshmixer: Edit > Boolean Union (sans le comblement ni la vérification)"""
    bl_idname = "omfs.merge_tooth_bone"
    bl_label = "Fusionner dents + os"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        bone, teeth = sources(context.scene)
        return bone is not None and teeth is not None and bone != teeth

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        bone, teeth = sources(context.scene)
        window = context.window
        if window is not None:
            window.cursor_set('WAIT')
        try:
            co, tris, pieces = merge(context, bone, teeth, context.scene.omfs_tooth_bone.gap)
        except MergeError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        finally:
            if window is not None:
                window.cursor_set('DEFAULT')
        mesh = bpy.data.meshes.new(f"{bone.name} + dents")
        volume_scene.fill_mesh(mesh, (co, tris, np.empty((0, 4), np.int64)))
        model = bpy.data.objects.new(mesh.name, mesh)
        guide_workshop.workshop_collection(context.scene).objects.link(model)
        model.omfs.role, model.omfs.made_by = 'OTHER', MADE_BY
        model.color = bone.color
        locking.set_locked(model, False)
        holes = int((edge_uses(tris, len(co))[2] != 2).sum())
        model[REPORT] = [pieces, holes]
        for source in (bone, teeth):
            source.hide_set(True)
        context.scene.omfs_guide.guide = model
        guide_workshop.make_active(context, model)
        if pieces == 1 and not holes:
            self.report({'INFO'}, f"{model.name}: un seul volume fermé")
        else:
            self.report({'WARNING'}, f"{model.name}: {pieces} morceaux, {holes} arêtes à corriger")
        return {'FINISHED'}


def last_model(scene):
    """The last merged model still in the scene, or None."""
    made = [o for o in scene.objects if o.omfs.made_by == MADE_BY and REPORT in o]
    return made[-1] if made else None


classes = (OMFS_ToothBoneSettings, OMFS_OT_merge_tooth_bone)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.omfs_tooth_bone = bpy.props.PointerProperty(type=OMFS_ToothBoneSettings)


def unregister():
    del bpy.types.Scene.omfs_tooth_bone
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
