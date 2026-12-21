"""Segmental Le Fort, step 2: the set-up's interdental cuts carried onto the bone (surgeon, 2026-11-19 / 2026-12-20).

The occlusal set-up (occlusion_segments.py) cut the upper impression into segments along chosen interdental cuts
(a plane tilted between the roots near the arch, a palatal plane beyond). The same cuts, at the same place (they are
in the CBCT's coordinates), now split the Le Fort I segment and the CBCT upper teeth, so each bony segment carries
exactly the teeth of one set-up segment and bone and teeth move as one piece.

How: a closed cutter per segment, the region on that segment's side of the sheets (surface nets on a grid of the
set-up's labels, each vertex on its sheet), shrunk by half the saw kerf (ORTHO_KERF, the Le Fort's; the teeth, cut
at their contact, keep zero thickness), then a Boolean Intersect of the source with it: each piece is closed, its cut
face lies on the sheet. New meshes: the Le Fort segment and the CBCT teeth are never modified, only hidden; "Retirer" brings them back. Each bony piece is named after its set-up segment
("Le Fort segment 2"), its teeth piece is parented to it (they move together).
"""

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import locking, movement, occlusion_segments, params

MADE_BY = "Montage osseux"


def setup_copy(scene):
    """The set-up copy whose cuts are carried (the source of the set-up segments), or None."""
    for obj in scene.objects:
        if obj.omfs.made_by == occlusion_segments.SEGMENT_MADE_BY and obj.omfs_setup.source is not None:
            return obj.omfs_setup.source
    return None


def lefort(scene):
    """The Le Fort I distal segment (ortho_osteotomy), or None."""
    return next((o for o in scene.objects if o.type == 'MESH' and o.omfs.role == 'SEGMENT'
                 and o.omfs_move.preset == 'LEFORT' and o.omfs.made_by != MADE_BY), None)


def upper_teeth(scene):
    """The CBCT upper teeth (imported from the segmentation), or None."""
    obj = scene.objects.get("Dents du haut")
    return obj if obj is not None and obj.omfs.role == 'TEETH' else None


def pieces(scene):
    return sorted((o for o in scene.objects if o.omfs.made_by == MADE_BY), key=lambda o: o.name)


def label_grid(st, cuts, low, high, step):
    """Grid points over the box (low, high) at position zero and the set-up segment of each: (points, labels)."""
    axes = [np.arange(a - 2 * step, b + 3 * step, step) for a, b in zip(low, high)]
    g = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1)
    lab = occlusion_segments.point_labels(st, cuts, g.reshape(-1, 3))[0].reshape(g.shape[:3])
    return g, lab


def region_cutter(st, cuts, g, lab, k, kerf):
    """Closed mesh around segment k's side of the cuts (surface nets on the label grid): one vertex per grid cell
    the border crosses, at the mean of the points where the cell's edges cross the sheets, so on a flat part of a
    sheet the cutter's face is exactly on it. Then moved inwards by half the kerf. None if k is nowhere."""
    inside = lab == k
    inside[[0, -1]] = False                       # the grid's outer layer outside: a closed mesh
    inside[:, [0, -1]] = False
    inside[:, :, [0, -1]] = False
    if not inside.any():
        return None
    cells = np.array(inside.shape) - 1
    sums = np.zeros(tuple(cells) + (3,))
    counts = np.zeros(tuple(cells))
    crossings = []
    for d in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[d], hi[d] = slice(0, -1), slice(1, None)
        change = inside[tuple(lo)] != inside[tuple(hi)]
        idx = np.argwhere(change)
        a = g[tuple(lo)][change]
        b = g[tuple(hi)][change]
        t = occlusion_segments.split_points(st, cuts, a, b)
        points = a + t[:, None] * (b - a)
        d1, d2 = (d + 1) % 3, (d + 2) % 3
        for o1 in (-1, 0):                        # the edge's four cells
            for o2 in (-1, 0):
                cell = idx.copy()
                cell[:, d1] += o1
                cell[:, d2] += o2
                np.add.at(sums, tuple(cell.T), points)
                np.add.at(counts, tuple(cell.T), 1)
        crossings.append((d, idx, inside[tuple(lo)][change]))
    active = counts > 0
    index = -np.ones(tuple(cells), dtype=np.int64)
    index[active] = np.arange(active.sum())
    verts = sums[active] / counts[active][:, None]
    quads = []
    for d, idx, lower_in in crossings:
        d1, d2 = (d + 1) % 3, (d + 2) % 3
        ring = []
        for o1, o2 in ((-1, -1), (0, -1), (0, 0), (-1, 0)):   # counter-clockwise about +d
            cell = idx.copy()
            cell[:, d1] += o1
            cell[:, d2] += o2
            ring.append(index[tuple(cell.T)])
        ring = np.stack(ring, axis=1)
        ring[~lower_in] = ring[~lower_in, ::-1]   # outward: towards the outside end of the edge
        quads.append(ring)
    quads = np.concatenate(quads)
    mesh = bpy.data.meshes.new("Coupe osseuse (calcul)")
    mesh.from_pydata(verts.tolist(), [], quads.tolist())
    if kerf > 0:
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.normal_update()
        for v in bm.verts:                         # half the saw's kerf on each side of the cut
            v.co -= v.normal * kerf / 2
        bm.to_mesh(mesh)
        bm.free()
    return mesh


def intersect(scene, source, zero, cutter):
    """The source's mesh inside the cutter (Boolean Intersect), vertices at position zero; None if empty."""
    temp = bpy.data.objects.new("Coupe osseuse (calcul)", source.data)
    scene.collection.objects.link(temp)
    temp.matrix_world = zero
    tool = bpy.data.objects.new("Coupe osseuse (outil)", cutter)
    scene.collection.objects.link(tool)
    mod = temp.modifiers.new("Coupe", 'BOOLEAN')
    mod.operation, mod.object = 'INTERSECT', tool
    result = None
    for solver in ('MANIFOLD', 'EXACT'):          # the fast solver needs closed meshes, the exact one does not
        mod.solver = solver
        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        mesh = bpy.data.meshes.new_from_object(temp.evaluated_get(depsgraph))
        if len(mesh.polygons):
            result = mesh
            break
        bpy.data.meshes.remove(mesh)
    bpy.data.objects.remove(temp)
    bpy.data.objects.remove(tool)
    if result is not None:
        result.transform(zero)
    return result


def carry(scene):
    """Split the Le Fort segment and the CBCT upper teeth along the set-up's cuts. Returns (bony pieces, message
    if something is missing)."""
    copy = setup_copy(scene)
    if copy is None:
        return [], "Séparez d'abord le montage en segments (Assise de l'occlusion > segmentaire)"
    bone = lefort(scene)
    if bone is None:
        return [], "Séparez d'abord le Le Fort I (Ostéotomies orthognathiques)"
    remove(scene)
    with bpy.context.temp_override(scene=scene):
        st = occlusion_segments.state(copy)
    cuts = occlusion_segments.picked_cuts(copy, st)
    teeth = upper_teeth(scene)
    made = {}
    for source, kind in ((bone, "Le Fort segment"), (teeth, "Dents du haut segment")):
        if source is None:
            continue
        zero = movement.preop_matrix(scene, source)
        move = source.matrix_world @ zero.inverted()      # the pieces start where the source is now
        w = np.array(zero)
        co = np.array([tuple(v.co) for v in source.data.vertices]) @ w[:3, :3].T + w[:3, 3]
        g, lab = label_grid(st, cuts, co.min(axis=0), co.max(axis=0), params.BONY_GRID_STEP)
        kerf = params.ORTHO_KERF if source.omfs.role == 'SEGMENT' else 0.0         # the teeth: cut at their contact
        for k in range(st['count']):
            cutter = region_cutter(st, cuts, g, lab, k, kerf)
            if cutter is None:
                continue
            mesh = intersect(scene, source, zero, cutter)
            bpy.data.meshes.remove(cutter)
            if mesh is None:
                continue
            name = f"{kind} {k + 1}"
            mesh.name = name
            centre = Vector(np.array([tuple(v.co) for v in mesh.vertices]).mean(axis=0))
            mesh.transform(Matrix.Translation(-centre))
            obj = bpy.data.objects.new(name, mesh)
            for coll in source.users_collection:
                coll.objects.link(obj)
            obj.matrix_world = move @ Matrix.Translation(centre)
            obj.omfs.made_by = MADE_BY
            obj.omfs.role = source.omfs.role
            obj["omfs_setup_number"] = k + 1
            obj["omfs_bony_zero"] = [v for row in Matrix.Translation(centre) for v in row]   # at position zero
            obj.color = params.SEG_COLOURS[k % len(params.SEG_COLOURS)][:3] + (1.0,)
            locking.set_locked(obj, False)
            made.setdefault(k, []).append(obj)
        source.hide_set(True)
    for k, objects in made.items():                       # the teeth move with their bone, the bone with the Le Fort
        bone_piece = next((o for o in objects if o.omfs.role == 'SEGMENT'), None)
        for obj in objects:
            parent = bone if obj is bone_piece else bone_piece
            if parent is not None:
                world = obj.matrix_world.copy()
                obj.parent = parent
                obj.matrix_world = world
            if obj is not bone_piece:
                locking.set_locked(obj, True)
    bony = sorted((o for objects in made.values() for o in objects if o.omfs.role == 'SEGMENT'), key=lambda o: o.name)
    place(scene)
    return bony, None


def place(scene):
    """Each bony segment where the validated occlusion puts it around the anterior segment, at the Le Fort's
    current movement (at Le Fort position 0 the anterior segment is at its pre-op place, the posterior ones are
    already moved by the set-up). Returns how many were placed (0 without a validated occlusion)."""
    from . import occlusion_record
    record = occlusion_record.saved(scene)
    bone = lefort(scene)
    if record is None or bone is None:
        return 0
    move = bone.matrix_world @ movement.preop_matrix(scene, bone).inverted()
    count = 0
    for obj in pieces(scene):
        relation = record['segments'].get(obj.get("omfs_setup_number"))
        if obj.omfs.role != 'SEGMENT' or relation is None:
            continue
        obj.matrix_world = move @ relation @ occlusion_record.unflat(list(obj["omfs_bony_zero"]))
        count += 1
    return count


# --- Landmarks on the bony segments (surgeon, 2026-12-20) -------------------------------------

WITH_LEFORT = ('ANS', 'A', 'PNS')   # skeletal midline points: exactly the Le Fort's movement, never a piece's own offset
_nearest = {}   # (piece meshes, point) -> number of the closest segment


def nearest_number(objects, point):
    """Set-up number of the bony or teeth piece closest to a pre-op world point (pieces at position zero)."""
    key = (tuple(o.data.session_uid for o in objects), tuple(round(v, 3) for v in point))
    if key not in _nearest:
        if len(_nearest) > 200:                           # old cuts
            _nearest.clear()
        best = None
        for obj in objects:
            co = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
            obj.data.vertices.foreach_get("co", co)
            zero = np.array(list(obj["omfs_bony_zero"])).reshape(4, 4)
            d = ((co.reshape(-1, 3) @ zero[:3, :3].T + zero[:3, 3] - np.array(point)) ** 2).sum(axis=1).min()
            if best is None or d < best[0]:
                best = (d, obj["omfs_setup_number"])
        _nearest[key] = best[1]
    return _nearest[key]


def landmark_movement(scene, bone, lm_id, point, w):
    """World movement of a maxillary landmark, w being the Le Fort's: the one of the bony segment it is on. The
    upper incisor midline goes with the anterior segment (between its two halves when the centrals are split).
    ANS, A and PNS are not tied to a piece (surgeon, 2026-12-21): no displacement until the Le Fort moves, then its
    movement alone."""
    if lm_id in WITH_LEFORT:
        return w
    objects = pieces(scene)
    bony = {o["omfs_setup_number"]: o for o in objects if o.omfs.role == 'SEGMENT' and o.parent == bone}
    if not bony:
        return w
    chosen = []
    if lm_id == 'UI':
        front = [s.omfs_setup.number for s in scene.objects
                 if s.omfs.made_by == occlusion_segments.SEGMENT_MADE_BY and s.omfs_setup.anterior]
        chosen = [bony[n] for n in front if n in bony]
    if not chosen:
        number = nearest_number(objects, point)
        chosen = [bony[number]] if number in bony else []
    if not chosen:
        return w
    from . import occlusion_record
    now = w @ movement.preop_matrix(scene, bone)
    moves = [now @ o.matrix_parent_inverse @ o.matrix_basis
             @ occlusion_record.unflat(list(o["omfs_bony_zero"])).inverted() for o in chosen]
    return moves[0] if len(moves) == 1 else moves[0].lerp(moves[1], 0.5)


def remove(scene):
    """The bony pieces removed, the Le Fort segment and the CBCT upper teeth shown again."""
    for obj in pieces(scene):
        mesh = obj.data
        bpy.data.objects.remove(obj)
        if mesh is not None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    for source in (lefort(scene), upper_teeth(scene)):
        if source is not None:
            source.hide_set(False)


class OMFS_OT_carry_cuts_to_bone(bpy.types.Operator):
    """Reporter les traits interdentaires du montage sur l'os du Le Fort I et les dents CBCT du haut: un segment
    osseux par segment du montage, ses dents avec lui. Le Le Fort et les dents d'origine sont seulement cachés"""
    bl_idname = "omfs.carry_cuts_to_bone"
    bl_label = "Reporter les traits sur l'os du Le Fort"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        bony, problem = carry(context.scene)
        if problem:
            self.report({'ERROR'}, problem)
            return {'CANCELLED'}
        self.report({'INFO'}, f"{len(bony)} segments osseux : " + ", ".join(o.name for o in bony))
        return {'FINISHED'}


class OMFS_OT_remove_bony_segments(bpy.types.Operator):
    """Retirer les segments osseux et revenir au Le Fort entier"""
    bl_idname = "omfs.remove_bony_segments"
    bl_label = "Retirer les segments osseux"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        remove(context.scene)
        return {'FINISHED'}


classes = (OMFS_OT_carry_cuts_to_bone, OMFS_OT_remove_bony_segments)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
