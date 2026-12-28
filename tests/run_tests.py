"""Headless tests, run inside Blender:

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python tests/run_tests.py

Uses synthetic meshes only (tools/make_test_case.py), written to a temporary folder.
"""

import json
import os
import shutil
import sys
from math import atan2, degrees, radians
import tempfile
import threading
import time
import traceback
from pathlib import Path

import bpy
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "extension"), str(REPO / "tools")]

import make_test_case  # noqa: E402
import omfs_planner  # noqa: E402
from mathutils import Euler, Matrix, Vector  # noqa: E402
from mathutils.kdtree import KDTree
from mathutils.bvhtree import BVHTree  # noqa: E402
import bmesh  # noqa: E402
from omfs_planner import locking  # noqa: E402
from omfs_planner import crown_fusion, measure, occlusion_prepare, occlusion_segments, occlusion_segment_seat, ortho_movement  # noqa: E402
from omfs_planner import tooth_bone, analysis, point_balls, soft_tissue, distance_map, guide_workshop, landmarks, movement, occlusion, occlusion_seating, osteotomy, params, reference_frame, registration, roles, section, section_contours, snapshot, splint, splint_holes, text_labels, cylinders, pins, model_base, tidy, screws, sleeves, trim, print_chain, print_profiles, print_scene, volume_scene, mandible_fusion, ortho_osteotomy, new_case, installation  # noqa: E402

omfs_planner.register()


def test_role_from_filename():
    cases = {
        "mandible_bone.stl": 'BONE', "Segmentation_Mandible.stl": 'BONE', "os.stl": 'BONE',
        "lower_teeth.obj": 'TEETH', "MandibleTeeth.stl": 'TEETH',
        "lowerjaw_scan.ply": 'SCAN', "IOS_lower.stl": 'SCAN', "ios_teeth.stl": 'SCAN',
        "Patient-LowerJaw.stl": 'SCAN', "LowerScanSTL.stl": 'SCAN',
        "Mandibular canal.stl": 'NERVE', "IAN_left.stl": 'NERVE', "Skin.stl": 'SKIN',
        "Maxilla.stl": 'BONE', "random.stl": 'OTHER', "cosmos.stl": 'OTHER',
    }
    for filename, expected in cases.items():
        got = roles.role_from_filename(filename)
        assert got == expected, f"{filename}: expected {expected}, got {got}"


def test_import_case():
    with tempfile.TemporaryDirectory() as folder:
        make_test_case.main(folder)
        result = bpy.ops.omfs.import_case(directory=folder)
    assert result == {'FINISHED'}, result

    units = bpy.context.scene.unit_settings
    assert units.length_unit == 'MILLIMETERS' and abs(units.scale_length - 0.001) < 1e-9
    slots = bpy.context.scene.transform_orientation_slots
    assert slots[0].type == 'LOCAL' and all(s.type == 'DEFAULT' for s in slots[1:]), "orientation should be local"

    expected = {"mandible_bone": 'BONE', "lower_teeth": 'TEETH', "lowerjaw_scan": 'SCAN'}
    for name, role in expected.items():
        obj = bpy.data.objects.get(name)
        assert obj is not None, f"missing object {name}"
        assert obj.data.name == name, f"mesh data of {name} is called {obj.data.name}"
        assert obj.omfs.role == role, f"{name}: role {obj.omfs.role}"
        assert tuple(round(c, 2) for c in obj.color) == roles.COLORS[role], f"{name}: colour"
        locked = role in roles.LOCKED_BY_DEFAULT
        assert obj.hide_select == locked and all(obj.lock_location) == locked, f"{name}: lock"

    # Raw coordinates kept (no axis conversion): teeth boxes are centred at z = -60 + 18.
    teeth = bpy.data.objects["lower_teeth"]
    zs = [v.co.z for v in teeth.data.vertices]
    assert abs(min(zs) - (-42 - 4.5)) < 1e-3 and abs(max(zs) - (-42 + 4.5)) < 1e-3, (min(zs), max(zs))
    assert tuple(teeth.rotation_euler) == (0, 0, 0) and tuple(teeth.scale) == (1, 1, 1)


def test_toggle_lock():
    bone = bpy.data.objects["mandible_bone"]
    bpy.ops.omfs.toggle_lock(object_name=bone.name)
    assert not bone.hide_select and not any(bone.lock_location)
    bpy.ops.omfs.toggle_lock(object_name=bone.name)
    assert bone.hide_select and all(bone.lock_rotation)


def test_place_landmark():
    scene = bpy.context.scene
    bone = bpy.data.objects["mandible_bone"]
    vertices_before = [tuple(v.co) for v in bone.data.vertices]

    pog = landmarks.place(scene, 'POG', (0, -30, -60), bone)
    assert pog.type == 'EMPTY' and pog.name == "Pogonion" and pog.omfs.role == 'LANDMARK'
    assert pog.omfs.surface == bone.name and pog.hide_select, "landmark should be locked"
    assert pog.users_collection[0].name == landmarks.COLLECTION

    again = landmarks.place(scene, 'POG', (1, -31, -61), bone)   # placing again moves it
    assert again == pog and tuple(pog.location) == (1, -31, -61)
    assert sum(o.omfs.landmark == 'POG' for o in scene.objects) == 1
    assert [tuple(v.co) for v in bone.data.vertices] == vertices_before, "bone mesh changed"

    bpy.ops.omfs.toggle_landmarks()
    assert pog.hide_get(), "toggle should hide the landmarks"
    landmarks.place(scene, 'POG', (1, -31, -61), bone)
    assert not pog.hide_get(), "placing a landmark shows it again"

    ai = landmarks.place(scene, 'POG', (2, -31, -61), bone, made_by=landmarks.AI_TAG)
    assert ai == pog and point_balls.ball_colour(pog) == params.LANDMARK_AI_COLOUR, "an AI landmark is orange"
    landmarks.place(scene, 'POG', (1, -31, -61), bone)
    assert pog.omfs.made_by == "" and point_balls.ball_colour(pog) == params.POINT_BALL_COLOUR, \
        "re-placed by hand: the surgeon's (green)"

    bpy.ops.omfs.delete_landmark(landmark_id='POG')
    assert landmarks.find(scene, 'POG') is None

    # One click, then the next landmark: the next missing one of the same group, in panel order.
    assert landmarks.next_missing(scene, 'MF_R') == 'MF_L'
    mf_l = landmarks.place(scene, 'MF_L', (1, -31, -61), bone)
    assert landmarks.next_missing(scene, 'MF_R') == 'CA_R', "an already placed landmark is skipped"
    assert landmarks.next_missing(scene, 'ME') is None, "the chain stops at the end of the group"
    assert landmarks.next_missing(scene, 'N') == 'BA'
    # The canine apices are clicked with the mandible hidden: the bone the mandibular landmarks sit on.
    assert landmarks.mandibles(scene) == [bone]
    assert 'CA_R' in landmarks.HIDE_MANDIBLE and 'CA_L' in landmarks.HIDE_MANDIBLE
    bpy.data.objects.remove(mf_l)


# Landmarks in LPS millimetres, with FH exactly on z = 0 and the midline on x = 0.
FRAME_POINTS = {
    'PO_R': Vector((-55, 80, 0)), 'PO_L': Vector((55, 80, 0)),
    'OR_R': Vector((-30, 5, 2)), 'OR_L': Vector((30, 5, -2)),   # midpoint on FH, orbits uneven
    'N': Vector((0, -5, 25)), 'BA': Vector((0, 70, -20)),
}


def assert_close(a, b, label, tol=1e-4):
    assert (Vector(a) - Vector(b)).length < tol, f"{label}: {tuple(a)} != {tuple(b)}"


def test_frame_axes():
    m = reference_frame.frame_matrix(FRAME_POINTS)
    assert_close(m.col[0].xyz, (1, 0, 0), "x = patient left")
    assert_close(m.col[1].xyz, (0, 1, 0), "y = posterior")
    assert_close(m.col[2].xyz, (0, 0, 1), "z = superior")
    assert_close(m.translation, (0, -5, 0), "origin = nasion projected on FH")


def test_frame_follows_head_rotation():
    # Same skull, tilted and turned: the frame must turn with it.
    turn = Matrix.Translation((90, 100, 80)) @ Euler((0.3, -0.1, 0.2)).to_matrix().to_4x4()
    m = reference_frame.frame_matrix({k: turn @ v for k, v in FRAME_POINTS.items()})
    expected = turn @ reference_frame.frame_matrix(FRAME_POINTS)
    for i in range(4):
        assert_close(m.col[i], expected.col[i], f"column {i}")


def test_build_frame_and_clinical_values():
    scene = bpy.context.scene
    frame = reference_frame.build(scene, FRAME_POINTS)
    assert frame.omfs.role == 'REFERENCE' and frame.hide_select
    assert len(frame.children) == 3 and all(c.omfs.role == 'REFERENCE' for c in frame.children)
    assert reference_frame.build(scene, FRAME_POINTS) == frame, "building again must update, not duplicate"
    left, anterior, up = reference_frame.to_clinical(frame, (2, -6, -1))   # LPS displacement
    assert_close((left, anterior, up), (2, 6, -1), "6 mm forward, 1 mm down, 2 mm left")


def box_object(name, role, center, size):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    bmesh.ops.translate(bm, vec=center, verts=bm.verts)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.omfs.role = role
    return obj


def volume(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    v = bm.calc_volume()
    bm.free()
    return v


def test_osteotomy():
    scene = bpy.context.scene
    reference_frame.build(scene, FRAME_POINTS)       # frame axes = world axes
    bone = box_object("Chin box", 'BONE', (0, 0, -50), (60, 40, 30))   # z from -65 to -35
    landmarks.place(scene, 'MF_R', (-20, 0, -40), bone)
    landmarks.place(scene, 'MF_L', (20, 0, -40), bone)
    landmarks.place(scene, 'POG', (0, -20, -55), bone)
    canal = box_object("Canal", 'NERVE', (-20, 5, -43), (2, 2, 0.001))  # 2 mm above the cut, right

    cut = osteotomy.add_cut(scene)
    props = cut.omfs_cut
    assert props.source == bone, "source should default to the bone under the pogonion"
    assert abs(bone.color[3] - params.CUT_BONE_ALPHA) < 1e-3, "bone see-through while the cut is placed"
    props.see_through = False
    assert bone.color[3] == 1.0
    props.see_through = True
    assert abs(osteotomy.height_on_plane(props, 0, 0) - (-5)) < 1e-6   # 5 mm below foramina

    rows = {label: d for label, d, _m in osteotomy.safety_rows(scene, cut)}
    assert abs(rows["Mental foramen R"] - 5) < 1e-4 and abs(rows["Mental foramen L"] - 5) < 1e-4, rows
    assert abs(rows["Nerve canal R"] - 2) < 1e-3 and rows["Nerve canal L"] is None, rows

    props.profile_angle = radians(10)    # rises anteriorly
    assert osteotomy.height_on_plane(props, 0, -20) > osteotomy.height_on_plane(props, 0, 20)
    props.profile_angle = 0
    props.frontal_angle = radians(10)    # left side higher
    assert osteotomy.height_on_plane(props, 20, 0) > osteotomy.height_on_plane(props, -20, 0)
    props.frontal_angle = 0

    assert props.extent_r == props.extent_l == params.CUT_POSTERIOR_EXTENT == 30.0, "default: far behind the foramina"
    props.extent_r = props.extent_l = 15.0
    vertices_before = len(bone.data.vertices)
    segment = osteotomy.apply_cut(bpy.context, cut)
    # Segment: x -30..30, y -20..15 (posterior extent), z -65..-45 -> 60 * 35 * 20 mm3.
    assert abs(volume(segment) - 42000) < 1, volume(segment)
    assert segment.omfs.role == 'SEGMENT'
    assert not [o for o in scene.objects if o.name.endswith(" proximal")], "no proximal copy (surgeon, 2026-12-17)"
    assert len(bone.data.vertices) == vertices_before and not bone.hide_get(), "source intact, still shown"
    assert bone.color[3] == 1.0, "opaque again once the cut is applied"
    assert props.applied_state == repr(osteotomy.state(props))

    helpers = osteotomy.cut_helpers(scene)
    assert {o.name for o in helpers} == {"Osteotomy plane", "Star R", "Star L"}
    assert all(o.hide_get() for o in helpers), "applying the cut hides the plane and stars"
    bpy.ops.omfs.toggle_cut_helpers()
    assert not any(o.hide_get() for o in helpers)

    osteotomy.apply_cut(bpy.context, cut)   # re-applying replaces, never duplicates
    assert sum(o.omfs.made_by == cut.name for o in scene.objects) == 1
    assert {o.name for o in scene.objects if o.omfs.role == 'MARKER'} == {"Star R", "Star L"}
    for obj in (canal,):
        bpy.data.objects.remove(obj)


def test_registration():
    scene = bpy.context.scene
    bone = box_object("Reg bone", 'BONE', (300, 0, -10), (60, 60, 20))   # top surface at z = 0
    bpy.ops.mesh.primitive_monkey_add(size=30, location=(300, 0, 5))   # asymmetric: ICP can lock on
    teeth = bpy.context.active_object
    teeth.name, teeth.omfs.role = "Reg teeth", 'TEETH'
    bpy.ops.object.transform_apply(location=True, scale=True)
    bpy.ops.object.modifier_add(type='SUBSURF')
    bpy.ops.object.modifier_apply(modifier=teeth.modifiers[0].name)
    scan = bpy.data.objects.new("Reg scan", teeth.data.copy())
    scene.collection.objects.link(scan)
    scan.omfs.role = 'SCAN'
    scan.omfs_reg.target, scan.omfs_reg.bone = teeth, bone
    true_pose = scan.matrix_world.copy()
    scan.matrix_world = Matrix.Translation((40, -30, 20)) @ Euler((0.4, -0.2, 0.9)).to_matrix().to_4x4()

    # Point pairs on the same vertices of both meshes, then a rigid fit.
    for n, vi in enumerate((0, 150, 300, 450), start=1):
        registration.add_point(scene, scan, f"REG_S{n}", f"Scan pt {n}",
                               scan.matrix_world @ scan.data.vertices[vi].co, parent=scan)
        registration.add_point(scene, scan, f"REG_T{n}", f"CBCT pt {n}", teeth.data.vertices[vi].co)
    assert len(registration.point_pairs(scene, scan)) == 4
    registration.set_points_hidden(scene, scan, True)
    assert not registration.points_visible(scene, scan)
    registration.set_points_hidden(scene, scan, False)
    rms = registration.align_points(scene, scan)
    assert rms < 1e-3, rms

    # Nudge it off by 1 degree and 0.6 mm, then ICP on the crowns must bring it back.
    registration.move_scan(scan, Matrix.Translation((0.4, -0.3, 0.3)) @ Euler((0.0175, 0, 0)).to_matrix().to_4x4()
                           @ scan.matrix_world)
    bvh = registration.crown_region_bvh(teeth, bone)
    count = registration.suggest_crowns(scan, bvh)
    indices = registration.crown_indices(scan)
    assert count == len(indices) > 100, count
    assert all(teeth.data.vertices[i].co.z > 0 for i in indices[:200]), "crowns must be above the bone"
    registration.icp(scan, bvh, indices)
    d = registration.crown_distances(scan, registration.teeth_bvh(teeth), indices)
    assert d.mean() < 0.001, d.mean()
    error = max((scan.matrix_world @ v.co - true_pose @ v.co).length for v in scan.data.vertices)
    assert error < 0.01, error
    assert all(abs(s - 1) < 1e-6 for s in scan.matrix_world.to_scale()), "registration must stay rigid"
    assert [tuple(v.co) for v in scan.data.vertices] == [tuple(v.co) for v in teeth.data.vertices], \
        "scan vertices must never change"


def test_fuse_cbct_crowns_onto_scan():
    """Modifier la géométrie des dents CBCT: crowns land on the scan's crowns, roots never move."""
    scene = bpy.context.scene

    def sphere(name, radius, segments):
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=segments // 2, radius=radius)
        bmesh.ops.translate(bm, vec=(-700, 0, 3), verts=bm.verts)
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        return obj

    teeth = sphere("Fuse teeth", 5.0, 32)                  # CBCT tooth: crown above z = 1.5, root below
    teeth.omfs.role = 'TEETH'
    scan = sphere("Fuse scan", 5.3, 96)                    # true crown 0.3 mm bigger, finer mesh
    scan.omfs.role = 'SCAN'
    bm = bmesh.new()
    bm.from_mesh(scan.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if all(v.co.z < 0 for v in f.verts)], context='FACES')
    for v in bm.verts:                                      # gingiva: 1.5 mm thick over the tooth
        if v.co.z < 1.5:
            radial = Vector((v.co.x + 700, v.co.y, 0)).normalized()
            v.co += radial * 1.5 * (1.5 - max(v.co.z, 0.0)) / 1.5
    bm.to_mesh(scan.data)                                   # open, with a "gingiva" band 0 < z < 1.5
    bm.free()
    group = scan.vertex_groups.new(name=registration.CROWNS_GROUP)
    group.add([v.index for v in scan.data.vertices if v.co.z > 1.5], 1.0, 'REPLACE')
    scan.omfs_reg.target = teeth
    scan.omfs_reg.frozen = True
    original = teeth.data
    roots = {tuple(v.co) for v in original.vertices if v.co.z < -0.5}

    assert bpy.ops.omfs.fuse_crowns(scan_name=scan.name) == {'FINISHED'}
    mesh = teeth.data
    assert mesh is not original and teeth.omfs_fusion.original is original, "CBCT mesh kept untouched"
    assert crown_fusion.is_fused(teeth) and splint.is_arch(teeth), "splints / cap can use the fused teeth"
    assert not scan.visible_get(), "scan set aside"
    kept = {tuple(v.co) for v in mesh.vertices}
    assert roots <= kept, "roots never move"
    crown = crown_fusion.crown_mask(teeth)
    assert crown.sum() > 100
    scan_bvh = BVHTree.FromPolygons([v.co for v in scan.data.vertices], [p.vertices for p in scan.data.polygons])
    on_scan = [scan_bvh.find_nearest(mesh.vertices[i].co)[3] for i in np.flatnonzero(crown)]
    assert max(on_scan) < 1e-4, max(on_scan)
    assert max(v.co.z for v in mesh.vertices) > 3 + 5.25, "crown top now on the scan"
    f = teeth.omfs_fusion
    assert 0 <= f.mean < 0.01 and f.p95 < 0.02, (f.mean, f.p95)
    assert f.exact_faces > 100, f"scan triangles transplanted ({f.exact_note})"
    exact = {tuple(v.co) for v in scan.data.vertices if v.co.z > 3.0}   # crown proper, away from the gum line
    assert exact <= kept, "crown proper: the scan's own vertices, exactly"
    edges = {}
    for poly in mesh.polygons:
        for key in poly.edge_keys:
            edges[key] = edges.get(key, 0) + 1
    assert set(edges.values()) == {2}, "closed: the seam joins the scan triangles to the CBCT tooth"
    assert splint.towards_teeth(teeth, np.array((0.0, 0.0, -1.0)))[2] > 0, "teeth end = crowns"

    assert bpy.ops.omfs.restore_cbct_teeth(teeth_name=teeth.name) == {'FINISHED'}
    assert teeth.data is original and teeth.data.name == "Fuse teeth" and not crown_fusion.is_fused(teeth)
    for obj in (teeth, scan):
        bpy.data.objects.remove(obj)


def test_freeze_teeth_position():
    """Figer la position dentaire: the registered pose becomes the scan's position zero (identity),
    nothing moves in the world, and later tools come back to it."""
    scene = bpy.context.scene
    bpy.ops.mesh.primitive_monkey_add(size=20, location=(0, 0, 0))
    scan = bpy.context.active_object
    scan.name, scan.omfs.role = "Freeze scan", 'SCAN'
    registered = Matrix.Translation((-260, 40, 15)) @ Euler((0.3, -0.1, 0.7)).to_matrix().to_4x4()
    scan.matrix_world = registered
    file_co = [v.co.copy() for v in scan.data.vertices]
    point = registration.add_point(scene, scan, "REG_S1", "Freeze pt", registered @ file_co[5], parent=scan)
    ghost = bpy.data.objects.new("Freeze ghost", scan.data)    # e.g. a pre-op ghost sharing the mesh
    scene.collection.objects.link(ghost)
    ghost.matrix_world = Matrix.Translation((0, 0, 30)) @ registered
    bpy.context.view_layer.update()
    world = [scan.matrix_world @ v.co for v in scan.data.vertices]
    ghost_world = ghost.matrix_world @ scan.data.vertices[5].co
    point_world = point.matrix_world.translation.copy()

    scan.omfs_reg.points_rms = 0.2
    assert bpy.ops.omfs.freeze_scan(scan_name=scan.name) == {'FINISHED'}
    bpy.context.view_layer.update()
    assert scan.omfs_reg.frozen
    assert scan.matrix_basis == Matrix(), "position zero = identity transform"
    assert max((scan.matrix_world @ v.co - w).length for v, w in zip(scan.data.vertices, world)) < 1e-4
    assert (ghost.matrix_world @ scan.data.vertices[5].co - ghost_world).length < 1e-4
    assert (point.matrix_world.translation - point_world).length < 1e-4
    back = registration.file_matrix(scan)
    assert max((back @ v.co - c).length for v, c in zip(scan.data.vertices, file_co)) < 1e-4, \
        "file coordinates stay recoverable"
    try:
        bpy.ops.omfs.align_points(scan_name=scan.name)
        raise AssertionError("frozen: no re-registration")
    except RuntimeError as error:
        assert "cannée" in str(error)

    scan.matrix_world = Matrix.Translation((3, 0, 0))   # moved by hand, then back to its position zero
    assert bpy.ops.omfs.reset_scan(scan_name=scan.name) == {'FINISHED'}
    assert scan.matrix_basis == Matrix() and abs(scan.omfs_reg.points_rms - 0.2) < 1e-6, "results kept"

    # The upper arch's pre-positioning reads a frozen lower arch in its scanner frame, as before.
    upper = bpy.data.objects.new("Freeze upper", scan.data.copy())
    scene.collection.objects.link(upper)
    upper.data.transform(back)                      # same file coordinates as the lower scan
    lower_unfrozen = bpy.data.objects.new("Freeze lower ref", upper.data)
    scene.collection.objects.link(lower_unfrozen)
    lower_unfrozen.matrix_world = registered
    frozen_flip, ref_flip = occlusion.flip_above(upper, scan, 3.0), occlusion.flip_above(upper, lower_unfrozen, 3.0)
    assert all(abs(a - b) < 1e-4 for ra, rb in zip(frozen_flip, ref_flip) for a, b in zip(ra, rb))

    assert bpy.ops.omfs.unfreeze_scan(scan_name=scan.name) == {'FINISHED'}
    assert not scan.omfs_reg.frozen
    icons = {i.identifier for i in bpy.types.UILayout.bl_rna.functions["prop"].parameters["icon"].enum_items}
    assert 'FREEZE' in icons
    for obj in (point, ghost, upper, lower_unfrozen, scan):
        bpy.data.objects.remove(obj)


def test_prepare_arches_isolate_and_clean_borders():
    """First step of the occlusion seating: only the two arches visible, ragged borders cleaned, still open."""
    scene = bpy.context.scene

    def ragged_arch(name, z):
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=60, y_segments=30, size=15.0)
        for v in bm.verts:                                   # wavy border, like a scan's
            if v.is_boundary:
                v.co.x += 0.2 * ((v.index * 7919) % 5 - 2) / 2
        a, b = bm.verts.new((40, 0, 0)), bm.verts.new((40.5, 0, 0))   # crumb: one loose triangle
        bm.faces.new((a, b, bm.verts.new((40, 0.5, 0))))
        edge = [v for v in bm.verts if v.is_boundary and abs(v.co.y + 15) < 1e-4][:2]
        bm.faces.new((edge[0], edge[1], bm.verts.new((edge[0].co.x, -16.5, 0))))   # spike on the border
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        obj.omfs.role = 'SCAN'
        obj.location.z = z
        return obj

    upper, lower = ragged_arch("Prep upper", 600), ragged_arch("Prep lower", 590)
    other = bpy.data.objects.new("Prep other", None)
    scene.collection.objects.link(other)
    already_hidden = bpy.data.objects.new("Prep hidden", None)
    scene.collection.objects.link(already_hidden)
    already_hidden.hide_set(True)
    props = scene.omfs_occlusion
    props.upper, props.lower = upper, lower
    centre = {i: v.co.copy() for i, v in enumerate(upper.data.vertices) if abs(v.co.x) < 5 and abs(v.co.y) < 5}
    before = len(upper.data.vertices)
    original = upper.data

    assert bpy.ops.omfs.prepare_arches() == {'FINISHED'}
    layer = bpy.context.view_layer
    assert upper.visible_get() and lower.visible_get()
    assert not other.visible_get(), "everything else is hidden"
    assert all(not o.visible_get(view_layer=layer) for o in scene.objects if o not in (upper, lower))
    mesh = upper.data
    assert mesh is not original and upper.omfs_untrimmed is original, "original borders kept"
    assert len(mesh.vertices) < before
    bm = bmesh.new()
    bm.from_mesh(mesh)
    assert any(e.is_boundary for e in bm.edges), "the scan stays open"
    assert not any(occlusion_prepare._is_spike(f, radians(params.OCC_TRIM_SPIKE_ANGLE)) for f in bm.faces), "no spike"
    assert any(sum(e.is_boundary for e in f.edges) == 2 for f in bm.faces), "square corners are not spikes"
    assert len(occlusion_prepare._islands(bm)) == 1, "crumb removed"
    assert max(abs(v.co.y) for v in bm.verts) < 15.0 - params.OCC_TRIM_BAND + 0.6, "band removed at the border"
    bm.free()
    kept = {tuple(round(c, 5) for c in v.co) for v in mesh.vertices}
    assert all(tuple(round(c, 5) for c in co) in kept for co in centre.values()), "inside never moved"

    assert bpy.ops.omfs.show_hidden() == {'FINISHED'}
    assert other.visible_get() and not already_hidden.visible_get(), "exactly what was visible comes back"
    assert bpy.ops.omfs.restore_borders() == {'FINISHED'}
    assert upper.data is original and len(upper.data.vertices) == before and upper.omfs_untrimmed is None
    assert upper.data.name == "Prep upper"
    props.upper = props.lower = None
    for obj in (upper, lower, other, already_hidden):
        bpy.data.objects.remove(obj)


def test_guide_workshop_tools_are_documented():
    icons = {i.identifier for i in bpy.types.UILayout.bl_rna.functions["prop"].parameters["icon"].enum_items}
    assert 'FACE_MAPS' in icons, "icon of the zone summary"
    for t in guide_workshop.TOOLS.values():
        assert t.icon in icons, f"{t.id}: unknown icon {t.icon}"
        assert t.tip and t.meshmixer, f"{t.id}: tooltip incomplete"
        tip = bpy.types.OMFS_OT_guide_tool.description(bpy.context, type("P", (), {"tool": t.id})())
        assert "Meshmixer" in tip, tip
    sections = {s[0] for s in guide_workshop.SECTIONS} | {'START'}
    assert {t.section for t in guide_workshop.TOOLS.values()} <= sections


def test_densify_keeps_the_surface():
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=10.0)
    bmesh.ops.translate(bm, vec=(-500, 0, 0), verts=bm.verts)
    mesh = bpy.data.meshes.new("Densify")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Densify", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.omfs.role = 'GUIDE'
    before = [tuple(v.co) for v in mesh.vertices]
    tree = BVHTree.FromPolygons(before, [tuple(p.vertices) for p in mesh.polygons])
    for p in mesh.polygons:
        p.select = p.center.z > 0      # the upper half
    picked = {i for p in mesh.polygons if p.select for i in p.vertices}
    guide_workshop.make_active(bpy.context, obj)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.omfs.densify()
    bpy.ops.object.mode_set(mode='OBJECT')
    assert [tuple(v.co) for v in mesh.vertices[:len(before)]] == before, "existing vertices never move"
    new = [v.co for v in mesh.vertices[len(before):]]
    assert len(new) > 0
    assert all(tree.find_nearest(co)[3] < 1e-4 for co in new), "new vertices lie on the old surface"
    assert all(co.z > -1e-4 for co in new), "only the selection is densified"
    assert all(len(p.vertices) == 3 for p in mesh.polygons), "still triangles (seam faces split too)"
    assert min(p.area for p in mesh.polygons) > 1e-3, "no flat sliver triangle"
    assert len(picked) < len(mesh.vertices)


def test_guide_workshop():
    scene = bpy.context.scene
    bone = box_object("Workshop bone", 'BONE', (-300, 0, 0), (40, 20, 20))
    locking.set_locked(bone, True)
    vertices_before = [tuple(v.co) for v in bone.data.vertices]
    scene.omfs_guide.source = bone

    def run(tool_id):
        error = guide_workshop.TOOLS[tool_id].run(bpy.context)
        assert error is None, f"{tool_id}: {error}"

    copy = guide_workshop.paint_copy(bpy.context)   # made by the first stroke (Sculpt needs a window)
    assert copy is not None and copy.data != bone.data and not locking.is_locked(copy)
    assert copy["omfs_copy_of"] == bone.name and guide_workshop.paint_copy(bpy.context) == copy, "made once"
    bone.hide_set(True)                              # painting: the copy stands in for the bone

    # Sculpt operators crash without a window: stand in for Mask Extract's output (a shell with a
    # Solidify modifier) and test our post-processing of it.
    guide = box_object("Extracted", 'OTHER', (-300, 0, 10), (40, 20, 0.001))
    guide.modifiers.new("Solidify", 'SOLIDIFY')
    guide_workshop.finish_extracted_guide(bpy.context, guide)
    assert guide.omfs.role == 'GUIDE' and guide.name.startswith("Guide")
    assert [m.type for m in guide.modifiers] == ['DISPLACE', 'SOLIDIFY'], [m.type for m in guide.modifiers]
    assert abs(guide.modifiers[1].thickness - params.GUIDE_THICKNESS) < 1e-6
    assert not guide.modifiers[1].use_even_offset, "even thickness spikes at sharp border folds"
    assert copy.hide_get(), "the copy is hidden after an extraction: clicks must reach the guide"
    assert not bone.hide_get(), "and the bone is back"
    assert not any(m.show_in_editmode for m in guide.modifiers), "Edit Mode shows the footprint, not the shell"
    copy.hide_set(False)
    assert scene.omfs_guide.guide == guide, "the extracted guide is the one the tools modify"
    guide_workshop.make_active(bpy.context, copy)
    run('ADD_CLEARANCE')                             # copy active: the modifier goes to the guide
    assert not copy.modifiers and bpy.context.active_object == guide
    assert [m.type for m in guide.modifiers] == ['DISPLACE', 'SOLIDIFY'], "updated, not duplicated"

    # Adjustable cylinders, Boolean, apply.
    coll = guide_workshop.workshop_collection(scene)
    tube = cylinders.add(bpy.context, 10.0, params.SLEEVE_TUBE_LENGTH, "Tube", coll, Matrix.Translation((-300, 0, 10)))
    assert abs(tube.dimensions.x - 10.0) < 1e-3
    # Adjustable: pulling the top end keeps the bottom end in place; typed sizes are exact.
    bore = cylinders.add(bpy.context, 4.1, params.SLEEVE_TUBE_LENGTH, "Bore", coll,
                         Matrix.LocRotScale(Vector((-300, 0, 10)), Euler((radians(90), 0, 0)).to_quaternion(), None))
    bottom = bore.location - cylinders.axis(bore) * bore.omfs_cylinder.length / 2
    cylinders.set_length(bore, 12.0, 'BOTTOM')
    bpy.context.view_layer.update()
    assert (bore.location - cylinders.axis(bore) * 6.0 - bottom).length < 1e-5
    bore.omfs_cylinder.diameter = 4.25
    bpy.context.view_layer.update()
    assert abs(bore.dimensions.x - 4.25) < 1e-3 and abs(bore.dimensions.z - 12.0) < 1e-3
    bpy.data.objects.remove(bore)
    guide_workshop.make_active(bpy.context, guide)
    scene.omfs_guide.cutter = tube
    run('BOOL_UNION')
    assert guide.modifiers[-1].type == 'BOOLEAN' and guide.modifiers[-1].object == tube
    run('ADD_REMESH')
    run('APPLY_MODIFIERS')
    assert not guide.modifiers and len(guide.data.polygons) > 0

    # Zones: face sets painted in Sculpt Mode are a face attribute; stand in for two strokes.
    assert guide_workshop.chosen_zone(bpy.context)[0] is None, "no zone painted yet"
    sets = copy.data.attributes.new(guide_workshop.FACE_SETS, 'INT', 'FACE')
    sets.data.foreach_set("value", [1, 1, 2, 2, 3, 1])   # base 1, then zones 2 and 3
    zone, faces = guide_workshop.chosen_zone(bpy.context)
    assert zone == 3 and list(faces) == [False, False, False, False, True, False], "last painted by default"
    scene.omfs_guide.zone = 2
    zone, faces = guide_workshop.chosen_zone(bpy.context)
    assert zone == 2 and int(faces.sum()) == 2 and "n° 2" in guide_workshop.zone_summary(bpy.context)
    guide_workshop.set_mask(copy.data, faces)
    mask = [d.value for d in copy.data.attributes[guide_workshop.MASK].data]
    in_zone = {copy.data.loops[i].vertex_index for p in copy.data.polygons if faces[p.index] for i in p.loop_indices}
    assert all((m == 1.0) == (i in in_zone) for i, m in enumerate(mask)), mask
    assert [tuple(v.co) for v in bone.data.vertices] == vertices_before, "zones live on the copy only"

    bpy.context.view_layer.objects.active = bone
    assert guide_workshop.editable_active(bpy.context)[0] == guide, "locked anatomy: the tools act on the guide"
    assert [tuple(v.co) for v in bone.data.vertices] == vertices_before, "the bone must never change"
    bpy.data.objects.remove(copy)


def test_guide_cut_edge():
    # Uses the cut from test_osteotomy: frame = world axes, plane at z = -45 (flat).
    scene = bpy.context.scene
    cut = osteotomy.find_cut(scene)
    cut.omfs_cut.profile_angle = cut.omfs_cut.frontal_angle = 0
    plane_z = (cut.matrix_world @ Vector((0, 0, osteotomy.height_on_plane(cut.omfs_cut, 0, 0)))).z
    for tool_id, check in (('CUT_KEEP_ABOVE', lambda zs: abs(min(zs) - plane_z) < 1e-3 and max(zs) > plane_z),
                           ('CUT_KEEP_BELOW', lambda zs: abs(max(zs) - plane_z) < 1e-3 and min(zs) < plane_z)):
        guide = box_object("Edge guide", 'GUIDE', (0, -40, plane_z), (20, 10, 20))
        guide_workshop.make_active(bpy.context, guide)
        assert guide_workshop.TOOLS[tool_id].run(bpy.context) is None
        assert guide_workshop.TOOLS[tool_id].run(bpy.context) is None   # again: updates, no duplicate
        assert [m.name for m in guide.modifiers] == [guide_workshop.CUT_EDGE_MODIFIER]
        assert guide_workshop.TOOLS['APPLY_MODIFIERS'].run(bpy.context) is None
        zs = [(guide.matrix_world @ v.co).z for v in guide.data.vertices]
        assert check(zs), (tool_id, plane_z, min(zs), max(zs))
        bpy.data.objects.remove(guide)


def bumpy_shell(name):
    """Open, wavy surface standing in for an extracted guide (before its thickness is applied)."""
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=20, y_segments=20, size=10)
    for v in bm.verts:
        v.co.z = 0.6 * ((v.index * 7919) % 13) / 13   # deterministic bumps
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.omfs.role = 'GUIDE'
    solidify = obj.modifiers.new("Épaisseur", 'SOLIDIFY')
    solidify.thickness, solidify.offset = 3.0, 1.0
    return obj


def test_smooth_outside_keeps_intrados():
    plain, smoothed = bumpy_shell("Plain shell"), bumpy_shell("Smoothed shell")
    inner = [tuple(v.co) for v in smoothed.data.vertices]
    guide_workshop.make_active(bpy.context, smoothed)
    assert guide_workshop.TOOLS['SMOOTH_OUTSIDE'].run(bpy.context) is None
    assert [m.type for m in smoothed.modifiers] == ['SOLIDIFY', 'SMOOTH']
    assert guide_workshop.TOOLS['HIDE_AND_SMOOTH'].run(bpy.context), "must refuse while thickness is unapplied"
    for obj in (plain, smoothed):
        guide_workshop.make_active(bpy.context, obj)
        assert guide_workshop.TOOLS['APPLY_MODIFIERS'].run(bpy.context) is None
    def nearest_distance(obj, point):
        return min((v.co - Vector(point)).length for v in obj.data.vertices)

    assert max(nearest_distance(smoothed, p) for p in inner) < 1e-5, "the intrados must not move"
    moved = max(nearest_distance(plain, v.co) for v in smoothed.data.vertices)
    assert moved > 0.05, f"the outer face should be smoothed ({moved})"
    for obj in (plain, smoothed):
        bpy.data.objects.remove(obj)


def test_select_linked_flat():
    cube = box_object("Flat cube", 'GUIDE', (500, 0, 0), (10, 10, 10))
    guide_workshop.make_active(bpy.context, cube)
    bpy.ops.object.mode_set(mode='EDIT')
    for angle, expected in ((40, 1), (100, 6)):   # cube faces meet at 90 degrees
        bpy.ops.mesh.select_mode(type='FACE')
        bpy.ops.mesh.select_all(action='DESELECT')
        bpy.ops.object.mode_set(mode='OBJECT')
        cube.data.polygons[0].select = True
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.omfs.select_linked_flat(sharpness=radians(angle))
        bpy.ops.object.mode_set(mode='OBJECT')
        count = sum(f.select for f in cube.data.polygons)
        assert count == expected, (angle, count)
        bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.data.objects.remove(cube)


def assert_same_matrix(a, b, label, tol=1e-4):
    diff = max(abs(a[i][j] - b[i][j]) for i in range(4) for j in range(4))
    assert diff < tol, f"{label}: matrices differ by {diff}"


def test_occlusion_blocks_are_rigid():
    scene = bpy.context.scene
    upper = box_object("Upper scan", 'SCAN', (0, 0, 10), (40, 30, 8))
    lower = box_object("Lower scan", 'SCAN', (0, 0, -10), (40, 30, 8))
    bone = box_object("Mandible", 'BONE', (0, 5, -30), (60, 50, 30))
    lower.matrix_world = Matrix.Translation((1, 2, 3))   # e.g. after its registration
    bpy.context.view_layer.update()
    preop_lower, preop_bone = lower.matrix_world.copy(), bone.matrix_world.copy()
    shape = occlusion.shape_fingerprint(bone)

    props = scene.omfs_occlusion
    props.upper, props.lower = upper, lower
    block = occlusion.find_block(scene, 'LOWER')
    assert lower.parent is block and upper.parent is occlusion.find_block(scene, 'UPPER')
    assert block.hide_get(), "block arrows hidden until 'Sélectionner le bloc'"
    props.pick_lower = bone                                # picker adds, then clears itself
    assert bone.parent is block and props.pick_lower is None
    bpy.context.view_layer.update()
    for obj, pose in ((lower, preop_lower), (bone, preop_bone)):
        assert_same_matrix(obj.matrix_world, pose, f"{obj.name} unchanged on joining")
    assert occlusion.movement_summary(scene, block) is None

    occlusion.set_ghosts(scene, block, True)
    ghost = occlusion.ghost_of(bone)
    assert ghost.data is bone.data                         # linked duplicate: no new mesh data
    motion = Matrix.Translation((0, -5, 2)) @ Matrix.Rotation(radians(4), 4, 'X')
    block.matrix_world = motion @ block.matrix_world
    bpy.context.view_layer.update()
    assert_same_matrix(bone.matrix_world, motion @ preop_bone, "bone moves with the block")
    assert_same_matrix(ghost.matrix_world, preop_bone, "ghost stays pre-op")
    assert occlusion.shape_fingerprint(bone) == shape and occlusion.shape_intact(bone)
    (_x, y, z), angle, _in_frame = occlusion.movement_summary(scene, block)
    assert abs(angle - 4) < 1e-3, angle

    occlusion.remove_member(bone)                          # back to pre-op, ghost gone
    bpy.context.view_layer.update()
    assert_same_matrix(bone.matrix_world, preop_bone, "removed bone back at pre-op")
    assert occlusion.ghost_of(bone) is None and bone.name in bpy.data.objects

    occlusion.back_to_preop(block)
    bpy.context.view_layer.update()
    assert_same_matrix(lower.matrix_world, preop_lower, "block back to pre-op")

    lower.data.vertices[0].co.x += 0.01                    # any change to the shape is caught
    lower.data.update()
    bpy.context.view_layer.update()
    assert not occlusion.shape_intact(lower)

    props.upper = props.lower = None
    for obj in (upper, lower, bone, *occlusion.members(block)):
        bpy.data.objects.remove(obj)
    for arch_id in ('UPPER', 'LOWER'):
        bpy.data.objects.remove(occlusion.find_block(scene, arch_id))


def dense_box(name, role, center, size):
    obj = box_object(name, role, center, size)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=12, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(obj.data)
    bm.free()
    return obj


def test_occlusion_springs_and_overlap():
    scene = bpy.context.scene
    props = scene.omfs_occlusion
    upper = dense_box("Upper arch", 'SCAN', (0, 0, 10), (40, 30, 8))    # occlusal surface at z = 6
    lower = dense_box("Lower arch", 'SCAN', (0, 0, -10), (40, 30, 8))   # occlusal surface at z = -6
    props.upper, props.lower = upper, lower
    block = occlusion.find_block(scene, 'UPPER')                        # the lower arch never moves
    shape = occlusion.shape_fingerprint(upper)
    # Springs "want" 1 mm of overlap and the upper 2 mm to the right (-X).
    for i, (x, y) in enumerate(((-12, -8), (12, -8), (0, 8)), start=1):
        occlusion_seating.add_point(scene, f"OCC_U{i}", f"Haut {i}", Vector((x + 2, y, 7)), upper)
        occlusion_seating.add_point(scene, f"OCC_L{i}", f"Bas {i}", Vector((x, y, -6)), lower)
    bpy.context.view_layer.update()
    assert len(occlusion_seating.point_pairs(scene)) == 3

    def bottom_of_upper():
        return min((upper.matrix_world @ v.co).z for v in upper.data.vertices)

    upside_down = Matrix.Translation((5, 3, -20)) @ Matrix.Rotation(radians(180), 4, 'X')
    for tolerance, expected, start in ((0.2, 0.2, None), (5.0, 1.0, None), (0.2, 0.2, upside_down)):
        occlusion.back_to_preop(block)   # resisted at 0.2 mm, pure point fit, then from upside down
        if start is not None:
            block.matrix_world = start @ block.matrix_world
        bpy.context.view_layer.update()
        props.tolerance_anterior = props.tolerance_posterior = tolerance
        props.spring_share = 100.0   # springs only: the magnet would also pull the box sides together
        bpy.ops.omfs.seat_occlusion()
        overlap = -6.0 - bottom_of_upper()
        assert abs(overlap - expected) < 0.1, (tolerance, overlap)
        shift = block.matrix_world.translation.x - occlusion.preop_matrix(block).translation.x
        assert abs(shift + 2.0) < 0.1, (tolerance, shift)
        assert_same_matrix(lower.matrix_world, Matrix(), "the lower arch stays")
        assert abs(props.max_overlap - expected) < 0.15, (tolerance, props.max_overlap)
        assert props.area_anterior > 0 and props.area_left > 0 and props.area_right > 0
    assert lower.data.color_attributes.get(occlusion_seating.MAP_ATTRIBUTE) is not None

    # Springs that stop 1 mm short of contact: alone they leave the gap, with the magnet it closes.
    for up, _low in occlusion_seating.point_pairs(scene):
        up.matrix_world = Matrix.Translation(up.matrix_world.translation - Vector((2, 0, 2)))   # z = 5, no shift
    gaps = {}
    for share in (100.0, 70.0):
        occlusion.back_to_preop(block)
        bpy.context.view_layer.update()
        props.tolerance_anterior = props.tolerance_posterior = 0.2
        props.spring_share = share
        bpy.ops.omfs.seat_occlusion()
        gaps[share] = bottom_of_upper() + 6.0
    assert abs(gaps[100.0] - 1.0) < 0.1, gaps
    assert gaps[70.0] < params.OCC_CONTACT, gaps                         # pulled into contact
    assert occlusion_seating.tripod(props), (props.area_right, props.area_anterior, props.area_left)
    occlusion.back_to_preop(block)
    bpy.context.view_layer.update()
    occlusion_seating.add_point(scene, "OCC_U4", "Haut 4", Vector((0, -8, 7)), upper)   # all lower points
    occlusion_seating.add_point(scene, "OCC_L4", "Bas 4", Vector((0, -8, -6)), lower)  # on y = -8 but one
    for obj in occlusion_seating.occlusion_points(scene):
        if obj.omfs.landmark in ("OCC_U3", "OCC_L3"):
            bpy.data.objects.remove(obj)
    bpy.context.view_layer.update()
    assert occlusion_seating.points_spread(occlusion_seating.seatings(scene)[0]) < occlusion_seating.MIN_SPREAD   # one line: refused
    assert occlusion.shape_fingerprint(upper) == shape          # only the block moved

    below = box_object("Edge probe", 'SCAN', (0, 0, 0), (10, 10, 10))          # point straight below a
    d, _c, _n = occlusion_seating.signed_distances(np.array([[5.0, 0.0, -9.0]]), below, 20.0)   # side face
    assert d[0] > 0, d                                                      # closest = an edge: outside
    bpy.data.objects.remove(below)
    # Canine springs (no shift wanted) against the three others (2 mm shift): the canines win more
    # as their weight grows.
    for up, _low in occlusion_seating.point_pairs(scene):
        up.matrix_world = Matrix.Translation(up.matrix_world.translation + Vector((2, 0, 2)))   # back to x + 2, z = 7
    for key, x in (('CR', -10), ('CL', 10)):
        occlusion_seating.add_point(scene, f"OCC_U{key}", key, Vector((x, -12, 7)), upper)
        occlusion_seating.add_point(scene, f"OCC_L{key}", key, Vector((x, -12, -6)), lower)
    bpy.context.view_layer.update()
    assert [occlusion_seating.pair_key(up) for up, _low in occlusion_seating.point_pairs(scene)][:2] == ['CR', 'CL']
    left = {}
    for weight in (1.0, 3.0):
        occlusion.back_to_preop(block)
        bpy.context.view_layer.update()
        props.tolerance_anterior = props.tolerance_posterior = 5.0
        props.spring_share, props.canine_weight = 100.0, weight
        bpy.ops.omfs.seat_occlusion()
        lengths = occlusion_seating.spring_lengths(scene)                 # canines first
        left[weight] = (np.mean(lengths[:2]), np.mean(lengths[2:]))
    assert left[3.0][0] < 0.7 * left[1.0][0], left                       # canines held closer
    assert left[3.0][1] > left[1.0][1], left                             # at the others' expense
    for key in ('CR', 'CL'):
        occlusion_seating.remove_pair(scene, key)

    d = np.array([-3.0, -0.4, -0.4, -0.3, 0.2])                        # one spike, then a real overlap
    area = np.array([0.01, 0.05, 0.05, 0.05, 1.0])
    assert abs(occlusion_seating.robust_overlap(d, area) - 0.4) < 1e-9

    icons = bpy.types.UILayout.bl_rna.functions['prop'].parameters['icon'].enum_items.keys()
    assert all(icon in icons for icon, _text in occlusion_seating.legend())

    colours = occlusion_seating.overlap_colours(np.array([-2.0, -0.9, -0.6, -0.2, 0.1, 0.5, 3.0, np.nan]))
    expected = [occlusion_seating.MAGENTA, occlusion_seating.RED, occlusion_seating.ORANGE, occlusion_seating.YELLOW,
                occlusion_seating.GREEN, occlusion_seating.BLUE, occlusion_seating.GREY, occlusion_seating.GREY]
    assert np.allclose(colours, expected), colours

    props.upper = props.lower = None
    for obj in occlusion_seating.occlusion_points(scene) + [upper, lower]:
        bpy.data.objects.remove(obj)
    for arch_id in ('UPPER', 'LOWER'):
        bpy.data.objects.remove(occlusion.find_block(scene, arch_id))


def test_occlusion_anterior_limit():
    """Springs asking for 1 mm of overlap: the front teeth (in front of the canine points) stop at their own limit, the back teeth at theirs. Then a hand position is kept."""
    scene = bpy.context.scene
    props = scene.omfs_occlusion
    upper = dense_box("Upper arch", 'SCAN', (0, 0, 10), (46, 38, 8))             # wider: no shared edges
    lower = dense_box("Lower arch", 'SCAN', (0, -4, -10), (40, 22, 8))           # back teeth, top at z = -6
    front = dense_box("Front teeth", 'SCAN', (0, 11, -10), (40, 8, 8))           # y > 7, top at z = -6
    bm = bmesh.new()
    bm.from_mesh(lower.data)
    bm.from_mesh(front.data)
    bm.to_mesh(lower.data)
    bm.free()
    bpy.data.objects.remove(front)
    props.upper, props.lower = upper, lower
    block = occlusion.find_block(scene, 'UPPER')
    for key, x, y in (('CR', -12, 5), ('CL', 12, 5), ('1', -12, -12), ('2', 12, -12)):
        occlusion_seating.add_point(scene, f"OCC_U{key}", key, Vector((x, y, 7)), upper)
        occlusion_seating.add_point(scene, f"OCC_L{key}", key, Vector((x, y, -6)), lower)
    bpy.context.view_layer.update()
    assert occlusion_seating.zone_ready(scene)
    upper_plane, lower_plane = occlusion_seating.zone_planes(scene)
    assert upper_plane[1][1] > 0.99 and lower_plane[1][1] > 0.99                 # towards the incisors (+Y)
    assert abs(upper_plane[0][1] - (5 - params.OCC_CANINE_ZONE_MARGIN)) < 1e-6   # behind the canine tip
    assert abs(lower_plane[0][1] - 5) < 1e-6
    bpy.ops.omfs.toggle_occlusion_points()                                       # one click hides points, springs, zone lines
    assert not occlusion_seating.points_visible(scene)
    assert all(o.hide_get() for o in occlusion_seating.occlusion_points(scene))
    assert occlusion_seating.zone_ready(scene) and len(occlusion_seating.point_pairs(scene)) == 4  # still active

    def overlaps():
        """How deep the upper's underside goes below the lower's top (z = -6) over the front and back teeth."""
        points = registration.vertex_coords(upper)
        bottom = points[np.abs(points[:, 2] - points[:, 2].min()) < 3.0]
        over = np.abs(bottom[:, 0]) < 19.0
        front_z = bottom[over & (bottom[:, 1] > 8.0) & (bottom[:, 1] < 14.0)][:, 2].min()
        back_z = bottom[over & (bottom[:, 1] < 0.0) & (bottom[:, 1] > -14.0)][:, 2].min()
        return -6.0 - front_z, -6.0 - back_z

    props.spring_share = 100.0
    for anterior, posterior in ((0.0, 0.3), (0.2, 0.5)):
        occlusion.back_to_preop(block)
        bpy.context.view_layer.update()
        props.tolerance_anterior, props.tolerance_posterior = anterior, posterior
        bpy.ops.omfs.seat_occlusion()
        front_overlap, back_overlap = overlaps()
        assert front_overlap < anterior + 0.03, (anterior, front_overlap)
        assert back_overlap < posterior + 0.03, (posterior, back_overlap)
        assert back_overlap > front_overlap + 0.1, (front_overlap, back_overlap)  # the limits differ
        assert props.max_overlap_anterior < anterior + 0.05, props.max_overlap_anterior
        assert props.max_overlap_posterior < posterior + 0.05, props.max_overlap_posterior
    bpy.ops.omfs.toggle_occlusion_points()                                       # seated while hidden; shown again
    assert occlusion_seating.points_visible(scene)
    bpy.ops.omfs.toggle_overlap_map()                                            # the map hides them ...
    assert props.show_map and not occlusion_seating.points_visible(scene)
    bpy.ops.omfs.toggle_overlap_map()                                            # ... and gives them back
    assert not props.show_map and occlusion_seating.points_visible(scene)

    props.upper = None                                                           # field cleared: no zone, no error
    assert not occlusion_seating.zone_ready(scene)
    props.upper = upper

    # Without the canine springs there is no anterior zone: the posterior limit is everywhere.
    for key in ('CR', 'CL'):
        occlusion_seating.remove_pair(scene, key)
    bpy.context.view_layer.update()
    assert not occlusion_seating.zone_ready(scene)

    # Hand position, no spring at all: "from here" keeps it and the magnet only closes the gap.
    for key in ('1', '2'):
        occlusion_seating.remove_pair(scene, key)
    occlusion.back_to_preop(block)
    props.spring_share, props.tolerance_posterior = 0.0, 0.2
    block.matrix_world = Matrix.Translation((3, 0, -6)) @ block.matrix_world     # 6 mm gap: out of the magnet's range
    bpy.context.view_layer.update()
    try:
        bpy.ops.omfs.seat_occlusion(from_here=True)
    except RuntimeError as error:
        assert "Rien ne guide" in str(error)
    else:
        raise AssertionError("expected an error: nothing can move the block")

    block.matrix_world = Matrix.Translation((0, 0, -4)) @ block.matrix_world     # 2 mm gap, 3 mm to the left
    bpy.context.view_layer.update()
    bpy.ops.omfs.seat_occlusion(from_here=True)
    assert abs(block.matrix_world.translation.x - occlusion.preop_matrix(block).translation.x - 3) < 0.01
    assert abs(block.matrix_world.translation.y - occlusion.preop_matrix(block).translation.y) < 0.01
    yaw = block.matrix_world.to_3x3().col[0].y                                    # X axis swinging towards Y
    assert abs(yaw) < 1e-4, yaw                                                   # the midline did not move
    assert overlaps()[1] > -0.3, overlaps()                                       # gap closed
    assert overlaps()[1] < 0.25, overlaps()

    props.spring_share = params.OCC_SPRING_SHARE
    props.upper = props.lower = None
    for obj in [upper, lower]:
        bpy.data.objects.remove(obj)
    for arch_id in ('UPPER', 'LOWER'):
        bpy.data.objects.remove(occlusion.find_block(scene, arch_id))


def test_midline_spring():
    """One named spring, listed after the canines and before the numbered ones, ordinary weight."""
    scene = bpy.context.scene
    props = scene.omfs_occlusion
    upper = dense_box("Upper arch", 'SCAN', (0, 0, 10), (46, 38, 8))
    lower = dense_box("Lower arch", 'SCAN', (0, 0, -10), (40, 30, 8))
    props.upper, props.lower = upper, lower
    for key, x in (('1', 8), ('CR', -12), ('ML', 0)):
        occlusion_seating.add_point(scene, f"OCC_U{key}", key, Vector((x, 10, 6)), upper)
        occlusion_seating.add_point(scene, f"OCC_L{key}", key, Vector((x, 10, -6)), lower)
    bpy.context.view_layer.update()
    pairs = occlusion_seating.point_pairs(scene)
    assert [occlusion_seating.pair_key(up) for up, _low in pairs] == ['CR', 'ML', '1']
    assert occlusion_seating.pair_label(pairs[1][0]) == "Midline"
    assert not occlusion_seating.is_canine(pairs[1][0])
    assert list(occlusion_seating.pair_weights(occlusion_seating.point_pairs(scene), 3.0)) == [3.0, 1.0, 1.0]
    assert not occlusion_seating.zone_ready(scene)                                # the midline makes no zone
    for key in ('1', 'CR', 'ML'):
        occlusion_seating.remove_pair(scene, key)
    props.upper = props.lower = None
    for obj in [upper, lower]:
        bpy.data.objects.remove(obj)
    for arch_id in ('UPPER', 'LOWER'):
        bpy.data.objects.remove(occlusion.find_block(scene, arch_id))


def test_spring_release():
    """Springs bring the arches "macro": shorter than the release distance they pull less (10 % at 0), and
    what they lose goes to the magnet; springs only (100 %) or release 0: full strength."""
    scene = bpy.context.scene
    props = scene.omfs_occlusion
    upper = dense_box("Upper arch", 'SCAN', (0, 0, 10), (40, 30, 8))
    lower = dense_box("Lower arch", 'SCAN', (0, 0, -10), (40, 30, 8))
    props.upper, props.lower = upper, lower
    for key, gap in (('1', 0.0), ('2', 1.5), ('3', 6.0)):
        occlusion_seating.add_point(scene, f"OCC_U{key}", key, Vector((0, int(key) * 5, 6)), upper)
        occlusion_seating.add_point(scene, f"OCC_L{key}", key, Vector((0, int(key) * 5, 6 - gap)), lower)
    bpy.context.view_layer.update()
    pairs = occlusion_seating.seatings(scene)[0].pairs
    props.spring_release = 3.0
    fade = occlusion_seating.spring_fade(scene, pairs, 0.7)
    r = params.OCC_SPRING_RESIDUAL
    assert np.allclose(fade, [r, r + (1 - r) * 0.5, 1.0]), fade
    assert np.allclose(occlusion_seating.spring_fade(scene, pairs, 1.0), 1.0), "springs only: no release"
    props.spring_release = 0.0
    assert np.allclose(occlusion_seating.spring_fade(scene, pairs, 0.7), 1.0), "release off"
    props.spring_release = params.OCC_SPRING_RELEASE
    for key in ('1', '2', '3'):
        occlusion_seating.remove_pair(scene, key)
    props.upper = props.lower = None
    for obj in [upper, lower]:
        bpy.data.objects.remove(obj)
    for arch_id in ('UPPER', 'LOWER'):
        bpy.data.objects.remove(occlusion.find_block(scene, arch_id))


def test_anatomy_pickers_take_segmentation_imports():
    """Teeth / bone imported from the Segmentation workspace (made_by "Segmentation") can be chosen for the scan's
    registration and the genioplasty; the workspace's own surfaces (another scene) cannot; since 2026-12-17 any
    other surface of the plan can be chosen too (the role no longer filters the pickers)."""
    scene = bpy.context.scene
    imported = box_object("Dents du bas", 'TEETH', (0, 0, 0), (10, 10, 10))
    imported.omfs.made_by = "Segmentation"
    other = bpy.data.scenes.new("Segmentation test")
    working = bpy.data.objects.new("Seg · Dents du bas", imported.data)
    working.omfs.role = 'TEETH'
    other.collection.objects.link(working)
    helper = box_object("Generated", 'TEETH', (0, 0, 0), (1, 1, 1))
    helper.omfs.made_by = "Splint"
    poll = registration._is_role('TEETH')
    assert poll(None, imported), "the planning scene's imported teeth"
    assert not poll(None, working), "not the Segmentation workspace's surface (another scene)"
    assert poll(None, helper), "any surface of the plan (surgeon, 2026-12-17)"
    bone = box_object("Mandibule", 'BONE', (0, 0, 0), (10, 10, 10))
    bone.omfs.made_by = "Segmentation"
    assert osteotomy._is_bone(None, bone), "genioplasty: the imported mandible"
    scan = box_object("Scan", 'SCAN', (0, 0, 0), (10, 10, 10))
    scan.omfs_reg["target"] = working               # chosen before the fix (stored as is, bypassing the poll)
    registration.default_partners(scene, scan)
    assert scan.omfs_reg.target == imported, "the workspace surface is replaced by its import in this scene"
    for obj in (imported, helper, bone, scan, working):
        bpy.data.objects.remove(obj)
    bpy.data.scenes.remove(other)


def test_open_border_is_ignored():
    plane = box_object("Open scan", 'SCAN', (0, 0, 0), (10, 10, 1))
    bm = bmesh.new()
    bm.from_mesh(plane.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.normal.z > 0.5], context='FACES')   # open the top
    bm.to_mesh(plane.data)
    bm.free()
    border = occlusion_seating.border_polygons(plane.data)
    assert border.sum() == 4 and not border.all(), border   # the four side faces touch the hole
    bpy.data.objects.remove(plane)


def test_flip_upper_above_lower():
    scene = bpy.context.scene
    props = scene.omfs_occlusion
    upper = dense_box("Upper stacked", 'SCAN', (1, 2, 4), (40, 30, 8))   # both scanner exports teeth up,
    lower = dense_box("Lower stacked", 'SCAN', (0, 0, 4), (40, 30, 8))   # one inside the other
    for registered in (Matrix(), Matrix.Translation((10, -5, 30)) @ Matrix.Rotation(radians(20), 4, 'X')):
        lower.matrix_world = registered
        props.upper, props.lower = upper, lower
        bpy.ops.omfs.flip_upper_arch(gap=5.0)
        bpy.context.view_layer.update()
        relative = lower.matrix_world.inverted() @ upper.matrix_world   # in the lower scan's frame
        assert_close(relative.col[2].xyz, (0, 0, -1), "teeth down")
        assert_close(relative.col[1].xyz, (0, 1, 0), "incisors stay anterior")
        low_top = max(v.co.z for v in lower.data.vertices)
        up_bottom = min((relative @ v.co).z for v in upper.data.vertices)
        assert abs(up_bottom - low_top - 5.0) < 1e-3, up_bottom - low_top
        block = occlusion.find_block(scene, 'UPPER')
        assert occlusion.movement_summary(scene, block) is None            # not a surgical movement
        assert_close(block.matrix_world.translation, occlusion.world_bbox_centre(upper), "block recentred")
        props.upper = props.lower = None
    for obj in (upper, lower):
        bpy.data.objects.remove(obj)
    for arch_id in ('UPPER', 'LOWER'):
        bpy.data.objects.remove(occlusion.find_block(scene, arch_id))


def test_section_plane():
    scene = bpy.context.scene
    props = scene.omfs_section
    props.use_frame, props.thickness = False, 2.0
    for orientation, normal in (('AXIAL', (0, 0, 1)), ('CORONAL', (0, -1, 0)), ('SAGITTAL', (1, 0, 0))):
        props.orientation, props.offset = orientation, 10.0
        m = section.plane_matrix(scene)
        assert_close(m.col[2].xyz, normal, f"{orientation} normal (up / anterior / left)")
        assert abs(m.to_3x3().determinant() - 1) < 1e-6, f"{orientation}: right-handed axes"
        assert_close(m.translation, Vector(normal) * 10, f"{orientation}: 10 mm along the normal")
        n = Vector(normal)
        assert section.in_slab(scene, n * 10.9) and section.in_slab(scene, n * 9.1), "inside the 2 mm slab"
        assert not section.in_slab(scene, n * 11.1) and not section.in_slab(scene, n * 8.9), "outside the slab"
        view_dir = section.view_rotation(scene) @ Vector((0, 0, 1))   # towards the viewer
        assert abs(abs(view_dir.dot(n)) - 1) < 1e-6, f"{orientation}: view perpendicular to the plane"
    props.orientation = 'AXIAL'
    assert_close(section.view_rotation(scene) @ Vector((0, 0, 1)), (0, 0, -1), "axial seen from the feet")
    props.flip_view = True
    assert_close(section.view_rotation(scene) @ Vector((0, 0, 1)), (0, 0, 1), "other side: from above")
    props.flip_view = False

    # The reference frame drives the standard planes (hook for the clinical planes).
    frame = reference_frame.find_frame(scene)
    props.use_frame, props.offset = True, 0.0
    assert_close(section.plane_matrix(scene).translation, frame.matrix_world.translation, "offset 0 = frame origin")

    # A custom object: its local XY plane.
    empty = bpy.data.objects.new("Section test", None)
    scene.collection.objects.link(empty)
    empty.matrix_world = Matrix.Translation((5, 6, 7)) @ Euler((0.4, 0, 0)).to_matrix().to_4x4()
    props.orientation, props.custom, props.offset = 'CUSTOM', empty, 3.0
    z = empty.matrix_world.col[2].xyz
    assert_close(section.plane_matrix(scene).translation, Vector((5, 6, 7)) + 3 * z, "custom plane, shifted 3 mm")
    props.custom = None
    assert section.plane_matrix(scene) is None and section.slab_planes(scene) is None
    bpy.data.objects.remove(empty)
    props.orientation, props.offset = 'AXIAL', 0.0


def section_measures(obj, scene):
    """(contour length, cap area, number of loops, open lines?) of obj on the section plane."""
    plane = section.plane_matrix(scene)
    cut = section_contours.cut(obj, plane, bpy.context.evaluated_depsgraph_get())
    length = float(np.linalg.norm(cut.segments[:, 1] - cut.segments[:, 0], axis=1).sum())
    area = section_contours.rows_area(section_contours.cap_rows(plane, cut.loops))
    return length, area, len(cut.loops), cut.open_lines


def test_section_contours():
    scene = bpy.context.scene
    props = scene.omfs_section
    props.use_frame, props.orientation, props.offset = False, 'AXIAL', 0.0
    box = dense_box("Contour box", 'BONE', (0, 0, 0), (20, 10, 10))
    length, area, loops, open_lines = section_measures(box, scene)
    assert abs(length - 60) < 1e-3 and abs(area - 200) < 1e-3 and loops == 1 and not open_lines, (length, area)
    plane = section.plane_matrix(scene)
    cut = section_contours.cut(box, plane, bpy.context.evaluated_depsgraph_get())
    points, tris = section_contours.rows_quads(plane, section_contours.cap_rows(plane, cut.loops))
    assert tris.dtype == np.int32 and points.dtype == np.float32, "GPU buffers: 4-byte ints and floats"

    props.offset = -5 + 3 * 10 / 13   # exactly through a row of vertices
    length, area, loops, _ = section_measures(box, scene)
    assert abs(length - 60) < 1e-3 and abs(area - 200) < 1e-3 and loops == 1, ("through vertices", length, area)
    props.offset = 7.0
    assert section_measures(box, scene)[0] == 0, "plane above the box: nothing"

    box.location.z = 6.0   # the box follows its object transform
    length, area, _, _ = section_measures(box, scene)
    assert abs(area - 200) < 1e-3, ("moved box", area)
    box.location.z = 0.0

    # A box with a box-shaped hole: the cap is a ring (even-odd fill).
    props.offset = 0.0
    hole = box_object("Contour hole", 'BONE', (0, 0, 0), (10, 4, 20))
    tube = box.copy()
    tube.data = box.data.copy()
    scene.collection.objects.link(tube)
    bm = bmesh.new()
    bm.from_mesh(tube.data)
    bm.from_mesh(hole.data)   # second shell inside the first
    bm.to_mesh(tube.data)
    bm.free()
    length, area, loops, _ = section_measures(tube, scene)
    assert loops == 2 and abs(area - (200 - 40)) < 1e-3, ("ring", loops, area)

    # An open surface (like a scan): outline, no cap.
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=10, y_segments=10, size=5)
    bmesh.ops.rotate(bm, verts=bm.verts, matrix=Matrix.Rotation(radians(90), 3, 'X'))
    sheet = bpy.data.objects.new("Contour sheet", bpy.data.meshes.new("Contour sheet"))
    bm.to_mesh(sheet.data)
    bm.free()
    scene.collection.objects.link(sheet)
    length, area, loops, open_lines = section_measures(sheet, scene)
    assert open_lines and loops == 0 and abs(length - 10) < 1e-3, ("open sheet", length, loops)

    for obj in (box, hole, tube, sheet):
        bpy.data.objects.remove(obj)


def test_section_overlap_and_intersection():
    scene = bpy.context.scene
    props = scene.omfs_section
    props.use_frame, props.orientation, props.offset = False, 'AXIAL', 0.0
    a = box_object("Overlap A", 'GUIDE', (0, 0, 0), (20, 10, 10))
    b = box_object("Overlap B", 'BONE', (10, 0, 0), (10, 10, 10))
    far = box_object("Overlap far", 'BONE', (0, 40, 0), (5, 5, 5))
    depsgraph = bpy.context.evaluated_depsgraph_get()
    plane = section.plane_matrix(scene)
    hidden = [o for o in section.visible_meshes(scene) if o not in (a, b, far)]
    for obj in hidden:
        obj.hide_set(True)
    found = section_contours.overlaps(scene, plane, depsgraph)
    assert len(found) == 1 and {found[0][0], found[0][1]} == {a.name, b.name}, found
    assert abs(found[0][3] - 50) < 0.01, ("overlap 5 x 10 mm on the section", found[0][3])

    # 3D: exact common volume, without touching A or B.
    verts_before = len(a.data.vertices)
    props.inter_a, props.inter_b = a, b
    assert bpy.ops.omfs.show_intersection() == {'FINISHED'}
    overlay = analysis.find_intersection(scene)
    assert overlay.data == a.data and overlay.omfs.role == 'ANALYSIS', "overlay shares A's mesh"
    volume, closed = analysis.intersection_volume(overlay, bpy.context.evaluated_depsgraph_get())
    assert abs(volume - 500) < 0.01 and closed, ("5 x 10 x 10 mm", volume)
    b.location.x = 2.0   # live: B moves, the Boolean follows
    volume, _ = analysis.intersection_volume(overlay, bpy.context.evaluated_depsgraph_get())
    assert abs(volume - 300) < 0.01, ("after moving B 2 mm", volume)
    assert len(a.data.vertices) == verts_before and not a.modifiers, "A untouched"
    assert bpy.ops.omfs.show_intersection() == {'FINISHED'} and analysis.find_intersection(scene) is None
    assert len(a.data.vertices) == verts_before and a.data.users == 1, "removing the overlay leaves A as it was"

    # A nearly closed mesh (a few open edges, like a CT segmentation): Exact solver, snapshot.
    bm = bmesh.new()
    bm.from_mesh(b.data)
    bm.faces.ensure_lookup_table()
    bm.faces.remove(bm.faces[0])   # 4 open edges out of 12: above the threshold, so allow it here
    bm.to_mesh(b.data)
    bm.free()
    params.ANALYSIS_MAX_OPEN_EDGES, saved = 0.5, params.ANALYSIS_MAX_OPEN_EDGES
    overlay = analysis.make_intersection(scene, a, b)
    params.ANALYSIS_MAX_OPEN_EDGES = saved
    assert analysis.is_snapshot(overlay) and overlay.data != a.data and not analysis.snapshot_stale(overlay)
    b.location.x = 3.0
    bpy.context.view_layer.update()   # matrix_world follows on the next evaluation
    assert analysis.snapshot_stale(overlay), "moving B makes the snapshot stale"
    snapshot = overlay.data.name
    analysis.remove_intersection(scene)
    assert snapshot not in bpy.data.meshes and a.data.users == 1, "snapshot mesh removed with its overlay"

    # An open mesh has no inside: refused.
    sheet = bpy.data.objects.new("Overlap sheet", bpy.data.meshes.new("Overlap sheet"))
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=2, y_segments=2, size=5)
    bm.to_mesh(sheet.data)
    bm.free()
    scene.collection.objects.link(sheet)
    assert isinstance(analysis.make_intersection(scene, a, sheet), str), "open mesh refused"

    props.inter_a = props.inter_b = None
    for obj in (a, b, far, sheet):
        bpy.data.objects.remove(obj)
    for obj in hidden:
        obj.hide_set(False)


def test_distance_map():
    scene = bpy.context.scene
    props = scene.omfs_section
    target = box_object("Distance target", 'TEETH', (0, 0, 0), (10, 10, 10))
    source = dense_box("Distance source", 'GUIDE', (10, 0, 0), (2, 2, 2))
    attributes_before = len(source.data.attributes)
    props.dist_source, props.dist_target = source, target
    assert bpy.ops.omfs.distance_map() == {'FINISHED'}
    d, p, q = distance_map.closest(source, bpy.context.evaluated_depsgraph_get())
    assert abs(d - 4.0) < 1e-3 and abs(p.x - 9) < 1e-3 and abs(q.x - 5) < 1e-3, ("4 mm gap", d, p, q)

    source.location.x = -4.5   # live: 0.5 mm inside the target's x = 5 face
    d, _p, _q = distance_map.closest(source, bpy.context.evaluated_depsgraph_get())
    assert abs(d - (-0.5)) < 1e-3, ("negative inside the target", d)

    source.location.x = -2.5   # nearest vertices 1.5 mm from the face: yellow with defaults 1 / 2
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = source.evaluated_get(depsgraph).data
    d = np.array([a.value for a in mesh.attributes[distance_map.DISTANCE].data])
    colours = np.array([a.color for a in mesh.attributes[distance_map.COLOUR].data])
    i = int(np.argmin(d))
    assert abs(d[i] - 1.5) < 1e-3 and np.allclose(colours[i], distance_map.YELLOW), (d[i], colours[i])
    props.dist_yellow = 1.4   # thresholds are live modifier inputs
    mesh = source.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    assert np.allclose(mesh.attributes[distance_map.COLOUR].data[i].color, distance_map.GREEN), "now green"
    props.dist_yellow = params.DIST_YELLOW

    assert len(source.data.attributes) == attributes_before, "the source mesh itself gets no attribute"
    assert bpy.ops.omfs.distance_map() == {'FINISHED'} and not source.modifiers, "one click removes the map"
    props.dist_source = props.dist_target = None
    for obj in (source, target):
        bpy.data.objects.remove(obj)


def test_measurements():
    from types import SimpleNamespace as NS
    scene = bpy.context.scene
    scene.omfs_measures.clear()
    m = measure.add(scene, Vector((0, 0, 0)), Vector((3, 4, 12)))
    assert abs(measure.distance(m) - 13.0) < 1e-6, "absolute 3D distance in mm"
    measure.add(scene, Vector((1, 1, 1)), Vector((1, 1, 2)))
    assert len(measure.segments(scene)) == 2
    scene.omfs_measure_show = False
    assert measure.segments(scene) == [], "hidden"
    scene.omfs_measure_show = True
    assert bpy.ops.omfs.delete_measure(index=0) == {'FINISHED'}
    assert len(scene.omfs_measures) == 1 and abs(measure.distance(scene.omfs_measures[0]) - 1.0) < 1e-6
    assert bpy.ops.omfs.delete_measure() == {'FINISHED'} and len(scene.omfs_measures) == 0, "all deleted"
    # The slab hides z > 5: a point there can't be picked (kept when n . p + d >= 0).
    rv3d = NS(use_clip_planes=True, clip_planes=[(0, 0, -1, 5)])
    assert measure.clipped(rv3d, Vector((0, 0, 6))) and not measure.clipped(rv3d, Vector((0, 0, 4)))
    assert not measure.clipped(NS(use_clip_planes=False, clip_planes=[]), Vector((0, 0, 6)))
    # Snapshot without the section tool: a plain view name.
    enabled = scene.omfs_section.enabled
    scene.omfs_section.enabled = False
    assert snapshot.snapshot_name(scene).startswith("vue_")
    scene.omfs_section.enabled = enabled


def test_snapshot_helpers():
    from types import SimpleNamespace as NS
    assert snapshot.bar_length(12.0) == 10, "10 mm bar at 12 px/mm (120 px)"
    assert snapshot.bar_length(1.0) == 100 and snapshot.bar_length(300.0) == 0.5
    assert "repository" in snapshot.folder_problem(str(REPO / "docs")), "never inside the repo"
    assert snapshot.folder_problem("") and snapshot.folder_problem("/no/such/folder")
    with tempfile.TemporaryDirectory() as folder:
        assert snapshot.folder_problem(folder) is None
        scene = bpy.context.scene
        scene.omfs_section.orientation, scene.omfs_section.offset = 'CORONAL', -12.34
        enabled = scene.omfs_section.enabled
        scene.omfs_section.enabled = True
        name = snapshot.snapshot_name(scene)
        scene.omfs_section.enabled = enabled
        assert name.startswith("section_coronal_-12.3mm_") and name.endswith(".png"), name

        # Visible part of a 100 x 60 viewport: sidebar over the right 30 px, header over the top 10 px.
        window = NS(type='WINDOW', x=0, y=0, width=100, height=60)
        area = NS(x=0, y=0, regions=[window, NS(type='UI', x=70, y=0, width=30, height=60),
                                     NS(type='TOOLS', x=0, y=0, width=1, height=60),
                                     NS(type='HEADER', x=0, y=50, width=100, height=10)])
        assert snapshot.visible_rect(area, window) == (0, 0, 70, 50), snapshot.visible_rect(area, window)

        pixels = np.zeros((50, 70, 4), np.float32)
        pixels[..., 0], pixels[..., 3] = 1, 1
        out = str(Path(folder) / "out.png")
        snapshot.save_png(pixels, out)
        result = bpy.data.images.load(out)
        assert tuple(result.size) == (70, 50), result.size
        bpy.data.images.remove(result)
    scene.omfs_section.orientation, scene.omfs_section.offset = 'AXIAL', 0.0


def test_tooth_bone_merge():
    """Teeth and bone in one closed piece, though a gap runs all around the root and the bone lacks a triangle; the
    crown and the sources unchanged; objects too far apart refused."""
    scene = bpy.context.scene
    bone = box_object("Merge bone", 'BONE', (0, 0, 0), (30, 20, 20))
    socket = box_object("Merge socket", 'OTHER', (0, 0, 6), (6.8, 6.8, 12))
    mod = bone.modifiers.new("socket", 'BOOLEAN')
    mod.operation, mod.object = 'DIFFERENCE', socket
    bpy.context.view_layer.update()
    mesh = bpy.data.meshes.new_from_object(bone.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bone.modifiers.clear()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[0]], context='FACES_ONLY')
    bm.faces.new([bm.verts.new(co) for co in ((40, 40, 40), (43, 40, 40), (40, 43, 40))])   # a stray triangle
    bm.to_mesh(bone.data)
    bm.free()
    bpy.data.objects.remove(socket)
    tooth = box_object("Merge tooth", 'TEETH', (0, 0, 10), (6, 6, 19))   # 0.4 mm around, 0.5 mm below, 9.5 mm out
    before = [[tuple(v.co) for v in o.data.vertices] for o in (bone, tooth)]
    settings = scene.omfs_tooth_bone
    settings.bone, settings.teeth, settings.gap = bone, tooth, 1.0
    assert bpy.ops.omfs.merge_tooth_bone() == {'FINISHED'}
    model = bpy.context.active_object
    assert list(model[tooth_bone.REPORT]) == [1, 0], list(model[tooth_bone.REPORT])
    assert print_scene.open_edges(model.data) == 0
    full = 30 * 20 * 20 + 6 * 6 * 9.5
    assert full - 1 < volume(model) < full + 30, f"solid, with a small fillet at the neck: {volume(model):.1f}"
    crown = [v.co for v in model.data.vertices if v.co.z > 11.3]
    assert crown and all(abs(max(abs(c.x), abs(c.y)) - 3) < 1e-4 or abs(c.z - 19.5) < 1e-4 for c in crown), "crown changed"
    assert before == [[tuple(v.co) for v in o.data.vertices] for o in (bone, tooth)], "sources modified"
    assert bone.hide_get() and tooth.hide_get() and scene.omfs_guide.guide == model

    tooth.location.z = 30
    bpy.context.view_layer.update()
    try:
        bpy.ops.omfs.merge_tooth_bone()
        raise AssertionError("teeth far from the bone should be refused")
    except RuntimeError as error:
        assert "l'un de l'autre" in str(error)
    tooth.location.z = 10
    bm = bmesh.new()
    bm.from_mesh(tooth.data)
    bmesh.ops.delete(bm, geom=list(bm.faces)[:3], context='FACES')
    bm.to_mesh(tooth.data)
    bm.free()
    params.TOOTH_BONE_HOLE, kept = 3, params.TOOTH_BONE_HOLE
    try:
        bpy.ops.omfs.merge_tooth_bone()
        raise AssertionError("open teeth should be refused")
    except RuntimeError as error:
        assert "ouvert" in str(error), error
    finally:
        params.TOOTH_BONE_HOLE = kept
    scene.omfs_guide.guide = settings.bone = settings.teeth = None
    for obj in (bone, tooth, model):
        bpy.data.objects.remove(obj)


def test_tooth_bone_shared_edge():
    """Two cubes touching along one edge only: every edge gets exactly two triangles, nothing moves."""
    a, b = box_object("Edge a", 'OTHER', (0, 0, 0), (2, 2, 2)), box_object("Edge b", 'OTHER', (2, 2, 0), (2, 2, 2))
    bm = bmesh.new()
    for obj in (a, b):
        bm.from_mesh(obj.data)
        bpy.data.objects.remove(obj)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    co = np.array([v.co for v in bm.verts], float)
    tris = np.array([[v.index for v in f.verts] for f in bm.faces])
    bm.free()
    assert (tooth_bone.edge_uses(tris, len(co))[2] == 4).sum() == 1
    out, split = tooth_bone.split_shared_edges(co, tris)
    assert (tooth_bone.edge_uses(split, len(out))[2] == 2).all()
    assert abs(tooth_bone.signed_volumes(out, split).sum() - 16) < 1e-6


def test_workshop_brushes_exist():
    """Every sculpt brush of the workshop is in Blender's essentials (a renamed asset would only fail on the click),
    with its button in section 7."""
    path = Path(bpy.utils.system_resource('DATAFILES')) / "assets/brushes/essentials_brushes-mesh_sculpt.blend"
    with bpy.data.libraries.load(str(path)) as (there, _here):
        missing = set(guide_workshop.BRUSHES) - set(there.brushes)
    assert not missing, missing
    assert guide_workshop.TOOLS['BRUSH_INFLATE'].section == 'SCULPT'


def test_segmental_cut_candidates():
    """Segmentaire: on a synthetic upper arch (12 touching teeth on a U, crowns down, a flat palate above), one
    candidate cut per contact, through the contact; chosen cuts and the midline make numbered segments."""
    scene = bpy.context.scene
    bm = bmesh.new()
    n_teeth, spacing = 12, 7.6
    # a U: half circle in front (radius 22), straight sides behind; arc length from the midline
    def on_arch(t):
        r = 22.0
        if abs(t) <= np.pi * r / 2:
            a = t / r
            return np.array((r * np.sin(a), r * np.cos(a))), np.array((np.cos(a), -np.sin(a)))
        side = np.sign(t)
        return np.array((side * r, -(abs(t) - np.pi * r / 2))), np.array((0.0, -side))
    centres = [(k - (n_teeth - 1) / 2) * spacing for k in range(n_teeth)]
    for c in centres:
        pos, tan = on_arch(c)
        geom = bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=1.0)
        m = Matrix(((tan[0] * 4.0, -tan[1] * 4.6, 0, pos[0]), (tan[1] * 4.0, tan[0] * 4.6, 0, pos[1]),
                    (0, 0, 4.0, -4.0), (0, 0, 0, 1)))
        bmesh.ops.transform(bm, matrix=m, verts=geom['verts'])
    crown_count = len(bm.verts)
    palate = bmesh.ops.create_grid(bm, x_segments=40, y_segments=40, size=24.0)
    bmesh.ops.translate(bm, vec=(0, -6, 2.0), verts=palate['verts'])
    mesh = bpy.data.meshes.new("Seg arch")
    bm.to_mesh(mesh)
    bm.free()
    upper = bpy.data.objects.new("Seg arch", mesh)
    scene.collection.objects.link(upper)
    upper.omfs.role = 'SCAN'
    group = upper.vertex_groups.new(name=registration.CROWNS_GROUP)
    group.add(list(range(crown_count)), 1.0, 'REPLACE')
    scene.omfs_occlusion.upper = upper

    block = occlusion.find_block(scene, 'UPPER')
    spring_point = occlusion_seating.add_point(scene, "OCC_U1", "Haut 1", Vector((0, 22, -8)), upper)
    copy = occlusion_segments.make_copy(scene, upper)
    assert copy.data is not upper.data and not upper.visible_get() and occlusion_segments.setup_copy(scene, upper) == copy
    # the copy takes the scan's place in the upper block (the scan never moves again), with the springs' points
    assert copy.parent == block and upper.parent is None and spring_point.parent == copy
    assert occlusion_seating.upper_parts(scene) == [copy]
    assert_close(spring_point.matrix_world.translation, (0, 22, -8), "spring point unchanged")
    block.matrix_world = Matrix.Translation((0, 3, 1)) @ block.matrix_world
    bpy.context.view_layer.update()
    assert_close(copy.matrix_world.translation, (0, 3, 1), "the copy moves with the block")
    assert upper.matrix_world == Matrix(), "the scan doesn't"

    # choosing the cuts: map off, springs hidden, lower arch see-through; everything given back after
    lower_before, color = scene.omfs_occlusion.lower, (0.2, 0.4, 0.6, 0.9)
    see = bpy.data.objects.new("Seg see-through", bpy.data.meshes.new("Seg see-through"))
    scene.collection.objects.link(see)
    see.color = color
    scene.omfs_occlusion.lower = see
    before = occlusion_segments.clear_view(bpy.context)
    assert abs(see.color[3] - params.SEG_LOWER_ALPHA) < 1e-6 and spring_point.hide_get()
    occlusion_segments.restore_view(bpy.context, before)
    assert_close(see.color, color, "the lower arch's colour given back")
    assert not spring_point.hide_get() and not scene.omfs_segmental.lower_faded and len(see.keys()) == 0
    scene.omfs_segmental.lower_faded = True      # by hand, then another lower arch is chosen
    scene.omfs_occlusion.lower = lower_before
    scene.omfs_segmental.lower_faded = False
    assert_close(see.color, color, "an arch no longer chosen gets its colour back too")
    bpy.data.objects.remove(see)
    assert not occlusion_segments.is_split(scene)
    st = occlusion_segments.state(copy)   # read at position zero, whatever the block did
    bpy.data.objects.remove(spring_point)
    arch = st['arch']
    origin, anterior, to_left, _occlusal = arch['frame']
    found = [(origin + q[0] * to_left + q[1] * anterior)[:2]
             for q in (arch['curve'][np.argmin(np.abs(arch['s'] - c['s']))] for c in arch['cuts'])]
    truth = [on_arch((a + b) / 2)[0] for a, b in zip(centres[:-1], centres[1:])]
    assert len(found) == len(truth), (len(found), len(truth))
    for t in truth:   # every contact has its candidate, through it (the curve runs mid-crown)
        d = min(np.linalg.norm(f - t) for f in found)
        assert d < 1.5, (t, d)
    assert any(c['central'] for c in arch['cuts']), "the contact between the centrals continues the midline"

    right = max((c for c in arch['cuts'] if c['side'] < 0 and not c['central']), key=lambda c: c['s'])   # nearest midline
    left = min((c for c in arch['cuts'] if c['side'] > 0 and not c['central']), key=lambda c: c['s'])
    for c in (right, left):
        occlusion_segments.toggle(copy, arch['cuts'].index(c))
    st = occlusion_segments.state(copy)
    assert st['count'] == 3, st['count']
    lab = st['labels']
    co = st['co']
    side = (co - origin) @ to_left                   # + = the patient's left
    far_right, front, far_left = np.argmin(side), np.argmax(co[:crown_count, 1]), np.argmax(side)
    assert (lab[far_right], lab[front], lab[far_left]) == (0, 1, 2), (lab[far_right], lab[front], lab[far_left])
    occlusion_segments.toggle(copy, arch['cuts'].index(right))   # click again: removed
    assert occlusion_segments.state(copy)['count'] == 2
    occlusion_segments.toggle(copy, arch['cuts'].index(right))

    # Split with zero thickness: nothing removed (same area), the new vertices on the cuts' planes
    def area(obj):
        return sum(p.area for p in obj.data.polygons)
    whole = area(copy)
    pieces = occlusion_segments.split(scene, copy)
    centre = sum((o.matrix_world @ v.co for o in pieces for v in o.data.vertices), Vector()) / sum(len(o.data.vertices) for o in pieces)
    zero = sum((v.co for v in copy.data.vertices), Vector()) / len(copy.data.vertices)
    assert (centre - zero - Vector((0, 3, 1))).length < 0.5, "the segments start where the copy was (block moved)"
    for o in pieces:   # back to position zero for the checks below
        o.matrix_world = Matrix.Translation((0, -3, -1)) @ o.matrix_world
        o.omfs_setup.preop = o.matrix_world
    assert [o.name for o in pieces] == ["Segment 1", "Segment 2", "Segment 3"] and not copy.visible_get()
    assert occlusion_segments.is_split(scene)
    try:   # the hidden whole arch must not be moved under its segments
        bpy.ops.omfs.seat_occlusion()
        raise AssertionError("whole-arch seating accepted on a split arch")
    except RuntimeError as error:
        assert "segments" in str(error), error
    assert abs(sum(area(o) for o in pieces) - whole) < 1e-3 * whole, (sum(area(o) for o in pieces), whole)
    assert [o.omfs_setup.anterior for o in pieces] == [False, True, False]
    assert [o.omfs_setup.hold for o in pieces] == [70.0, 100.0, 70.0], "the incisors' angulation: 100 %"
    assert len(pieces[1].omfs_setup.contacts) == 2 and len(pieces[0].omfs_setup.contacts) == 1
    on_plane = [abs((Vector(o.matrix_world @ v.co) - Vector(right['point'])).dot(Vector(right['normal'])))
                for o in pieces[:2] for v in o.data.vertices]
    assert sum(d < 1e-4 for d in on_plane) > 20, "vertices exactly on the right cut's plane, on both sides"

    # Seat on a flat lower arch 0.5 mm below the cusps: down to the overlap limit; 100 %: the angle kept exactly
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=80, y_segments=80, size=40.0)
    bmesh.ops.translate(bm, vec=(0, 0, -8.5), verts=bm.verts)
    mesh = bpy.data.meshes.new("Seg lower")
    bm.to_mesh(mesh)
    bm.free()
    lower = bpy.data.objects.new("Seg lower", mesh)
    scene.collection.objects.link(lower)
    lower.omfs.role = 'SCAN'
    scene.omfs_occlusion.lower = lower
    props = scene.omfs_occlusion
    back = pieces[0]
    for o in pieces[1:]:                             # the angulation hold alone: no neighbour in the way
        o.hide_set(True)
    back.omfs_setup.hold = 100.0
    back.matrix_world = Matrix.Translation((0, 0, 0.4)) @ back.matrix_world @ Matrix.Rotation(radians(3), 4, 'X')
    _n, ok, turned, overlap = occlusion_segment_seat.seat_segment(scene, back)
    low = min((back.matrix_world @ v.co).z for v in back.data.vertices)
    assert turned < 1e-4, turned
    assert -8.5 - props.tolerance_posterior - 0.05 < low < -8.5 + 0.05, (low, props.tolerance_posterior)
    # 70 %: some rotation allowed towards the contact, less than the whole tilt
    back.matrix_world = Matrix(back.omfs_setup.preop) @ Matrix.Rotation(radians(3), 4, 'X')
    back.omfs_setup.hold = 70.0
    _n, ok, turned, _overlap = occlusion_segment_seat.seat_segment(scene, back)
    assert 0.0 < turned < 3.0, turned
    for o in pieces[1:]:
        o.hide_set(False)

    def neighbour_overlap(seg):
        """Deepest overlap (mm) of a segment into its neighbours."""
        worst = 0.0
        co = registration.vertex_coords(seg, world=True)
        for other in pieces:
            if other != seg:
                d = occlusion_seating.signed_distances(co, other, params.OCC_SEARCH_DISTANCE)[0]
                d = d[~np.isnan(d)]
                worst = max([worst] + ([-float(d.min())] if len(d) else []))
        return worst

    # pushed 1 mm into its neighbour and lifted (surgeon, 2026-12-20: drove into the canine): it seats on the lower
    # arch without entering the neighbour beyond SEG_NEIGHBOUR_OVERLAP
    for o in pieces:
        o.matrix_world = Matrix(o.omfs_setup.preop)
    back.omfs_setup.hold = 70.0
    towards = (sum((pieces[1].matrix_world @ v.co for v in pieces[1].data.vertices), Vector()) / len(pieces[1].data.vertices)
               - sum((back.matrix_world @ v.co for v in back.data.vertices), Vector()) / len(back.data.vertices))
    towards.z = 0.0
    back.matrix_world = Matrix.Translation(towards.normalized() * 1.0 + Vector((0, 0, 0.6))) @ back.matrix_world
    assert neighbour_overlap(back) > 0.3, "the test starts inside the neighbour"
    occlusion_segment_seat.seat_segment(scene, back)
    assert neighbour_overlap(back) < params.SEG_NEIGHBOUR_OVERLAP + 0.05, neighbour_overlap(back)
    low = min((back.matrix_world @ v.co).z for v in back.data.vertices)
    assert low < -8.5 + 0.1, f"still seated on the lower arch ({low})"

    # "Selon la courbe": the anterior segment, lifted 1.5 mm and shifted, comes back to its neighbours' contacts
    front = pieces[1]
    for o in pieces:
        o.matrix_world = Matrix(o.omfs_setup.preop)
    front.matrix_world = Matrix.Translation((0.8, 0.0, 1.5)) @ front.matrix_world

    def gaps():
        return [((front.matrix_world @ Vector(c.co)) - (c.other.matrix_world @ Vector(c.other_co))).length
                for c in front.omfs_setup.contacts]
    start = max(gaps())
    occlusion_segment_seat.seat_segment(scene, front, curve=True)
    assert max(gaps()) < 0.5 * start, (start, gaps())
    assert neighbour_overlap(front) < params.SEG_NEIGHBOUR_OVERLAP + 0.05, "along the curve, never into a neighbour"
    low = min((front.matrix_world @ v.co).z for v in front.data.vertices)
    assert low < -8.5 + 0.05, "still in occlusion: the incisors touch"

    # the overlap map on a split set-up: each segment and the lower arch coloured, the deepest overlap read
    occlusion_seating.write_overlap_map(scene)
    for obj in pieces + [lower]:
        assert obj.data.color_attributes.get(occlusion_seating.MAP_ATTRIBUTE) is not None, obj.name
    assert [u for u, _a in occlusion_seating.map_uppers(scene)] == pieces
    assert 0.0 <= props.max_overlap < 0.5, props.max_overlap
    assert occlusion_seating.map_is_current(scene)
    front.matrix_world = Matrix.Translation((0, 0, 0.3)) @ front.matrix_world
    assert not occlusion_seating.map_is_current(scene), "a segment moved: the map is out of date"

    # The set-up's cuts carried onto a Le Fort bone (surgeon, 2026-12-20): one closed bony piece per set-up segment,
    # on the same side of the cuts as that segment's teeth, the kerf taken off; the Le Fort only hidden
    from omfs_planner import bony_segments
    zero = registration.vertex_coords(copy, world=False) @ np.array(movement.preop_matrix(scene, copy))[:3, :3].T \
        + np.array(movement.preop_matrix(scene, copy))[:3, 3]
    low_c, high_c = zero.min(axis=0), zero.max(axis=0)
    bone = dense_box("Maxillaire distal (Le Fort I)", 'SEGMENT', tuple((low_c + high_c) / 2 + np.array((0, 0, 6))),
                     tuple(high_c - low_c + np.array((4, 4, 6))))
    bone.omfs_move.preset = 'LEFORT'
    count = bone.data.vertices[:] and len(bone.data.vertices)
    bony, problem = bony_segments.carry(scene)
    assert problem is None and len(bony) == 3 and not bone.visible_get(), (problem, bony)
    assert [o.name for o in bony] == ["Le Fort segment 1", "Le Fort segment 2", "Le Fort segment 3"]
    total = 0.0
    for piece in bony:
        bm = bmesh.new()
        bm.from_mesh(piece.data)
        assert all(e.is_manifold for e in bm.edges), f"{piece.name} closed"
        total += bm.calc_volume()
        bm.free()
        labels = occlusion_segments.point_labels(occlusion_segments.state(copy), occlusion_segments.picked_cuts(
            copy, occlusion_segments.state(copy)), registration.vertex_coords(piece, world=True))[0]
        mine = np.bincount(labels).argmax()                # the bone is at identity: world = position zero
        assert mine + 1 == piece["omfs_setup_number"], (piece.name, mine)
    whole = float(np.prod(high_c - low_c + np.array((4, 4, 6))))
    assert 0.95 * whole < total < whole, (total, whole)              # the kerf taken off, nothing else
    assert len(bone.data.vertices) == count, "the Le Fort's own mesh untouched"

    # "Valider l'occlusion" (surgeon, 2026-12-20): the set-up taken relative to the anterior segment; at Le Fort
    # position 0 the anterior bony segment stays at its pre-op place, a posterior one is moved as in the set-up
    from omfs_planner import occlusion_record
    setup = occlusion_segments.segments_of(scene, copy)
    whole = Matrix.Translation((1.0, 2.0, 3.0)) @ Matrix.Rotation(0.1, 4, 'Z')    # the whole set-up seated
    extra = Matrix.Translation((0.5, 0.0, 0.0)) @ Matrix.Rotation(0.05, 4, 'X')   # one posterior segment's own
    back = next(o for o in setup if not o.omfs_setup.anterior)
    for o in setup:
        zero_k = occlusion_record.unflat(list(o["omfs_setup_zero"]))
        o.matrix_world = whole @ (extra if o is back else Matrix()) @ zero_k
    record, problem = occlusion_record.validate(scene)
    assert problem is None and occlusion_record.saved(scene) is not None, problem
    for o in setup:
        want = extra if o is back else Matrix()
        got = record['segments'][o.omfs_setup.number]
        assert max(abs(a - b) for r1, r2 in zip(got, want) for a, b in zip(r1, r2)) < 1e-4, (o.name, got)
    assert bony_segments.place(scene) == 3
    bpy.context.view_layer.update()
    for piece in bony:
        zero_k = occlusion_record.unflat(list(piece["omfs_bony_zero"]))
        want = (extra if piece["omfs_setup_number"] == back.omfs_setup.number else Matrix()) @ zero_k
        assert (piece.matrix_world.translation - want.translation).length < 1e-3, piece.name
    before = [piece.matrix_world.translation.copy() for piece in bony]
    bone.matrix_world = Matrix.Translation((0.0, 0.0, 5.0))                  # the Le Fort moved: its segments follow
    bpy.context.view_layer.update()
    for piece, was in zip(bony, before):
        assert (piece.matrix_world.translation - was - Vector((0, 0, 5))).length < 1e-3, piece.name
    bone.matrix_world = Matrix()

    # surgeon, 2026-12-20: with the Le Fort hidden behind its bony segments, the handles still drive it, and the
    # landmarks go with the bony segment they are on (the incisor midline with the anterior one)
    from omfs_planner import cephalometry, cephalometry_table
    kept = {lm.name for lm in landmarks.all_landmarks(scene)}
    old = {k: landmarks.find(scene, k).matrix_world.translation.copy() for k in ('UI', 'U6_L', 'PNS') if landmarks.find(scene, k)}
    reference_frame.build(scene, FRAME_POINTS)
    bpy.context.view_layer.update()
    assert not any(movement.is_bony_piece(o) for o in movement.segments(scene))
    assert movement.segment_of(scene, 'LEFORT') == bone
    back_piece = next(o for o in bony if o["omfs_setup_number"] == back.omfs_setup.number)
    front_piece = next(o for o in bony if any(s.omfs_setup.anterior and s.omfs_setup.number == o["omfs_setup_number"]
                                              for s in setup))
    on = {'UI': occlusion_record.unflat(list(front_piece["omfs_bony_zero"])) @ front_piece.data.vertices[0].co,
          'U6_L': occlusion_record.unflat(list(back_piece["omfs_bony_zero"])) @ max(
              back_piece.data.vertices, key=lambda v: abs(v.co.x)).co}
    on['PNS'] = on['U6_L'].copy()          # on the same moved piece, yet it goes with the Le Fort alone (2026-12-21)
    for lm_id, co in on.items():
        landmarks.place(scene, lm_id, co)
    bpy.context.view_layer.update()
    movement.init_segment(scene, bone, kind='LEFORT')
    scene.omfs_movement.segment = back_piece
    assert movement.active_segment(scene) == bone and not bone.visible_get() and movement.in_view(bone)
    scene.omfs_movement.segment = None
    assert cephalometry_table.is_shown(scene) and len(cephalometry_table.cells(scene)) == 5
    for advance in (0.0, 4.0):
        bone.omfs_move.anterior = advance
        w = movement.world_movement(scene, bone)
        found = cephalometry.positions(scene)
        assert (found['UI'][1] - w @ on['UI']).length < 1e-3, "the incisor midline: as the Le Fort"
        assert (found['U6_L'][1] - w @ extra @ on['U6_L']).length < 1e-3, "a posterior tooth: with its bony segment"
        assert (found['PNS'][1] - on['PNS'] - (w @ on['PNS'] - on['PNS'])).length < 1e-3, "PNS: the Le Fort's movement"
        if not advance:
            assert (found['PNS'][1] - on['PNS']).length < 1e-4, "PNS: 0 until the Le Fort moves"
        bpy.context.view_layer.update()
        assert (back_piece.matrix_world @ occlusion_record.unflat(list(back_piece["omfs_bony_zero"])).inverted()
                @ on['U6_L'] - found['U6_L'][1]).length < 1e-3, "the point stays on the bone shown"
    movement.back_to_preop(scene, bone)
    for lm in [o for o in landmarks.all_landmarks(scene) if o.name not in kept]:
        bpy.data.objects.remove(lm)
    for lm_id, co in old.items():
        landmarks.place(scene, lm_id, co)

    for o in setup:
        o.matrix_world = Matrix(o.omfs_setup.preop)
    del scene.omfs_occlusion.upper[occlusion_record.KEY]
    bony_segments.remove(scene)
    assert not bony_segments.pieces(scene) and bone.visible_get()
    bpy.data.objects.remove(bone)

    occlusion_segments.unsplit(scene, copy)
    assert not occlusion_segments.segments_of(scene, copy) and copy.visible_get()
    scene.omfs_occlusion.upper = scene.omfs_occlusion.lower = None
    for obj in (copy, upper, lower):
        bpy.data.objects.remove(obj)


def test_mandible_snap():
    """Mandibule en occlusion (surgeon, 2026-12-20): the BSSO distal segment and the lower teeth go where the
    validated occlusion puts them on the Le Fort, follow it when it moves, and stop following once released."""
    from omfs_planner import mandible_snap, occlusion_record
    scene = bpy.context.scene
    reference_frame.build(scene, FRAME_POINTS)
    for obj in [o for o in scene.objects if o.omfs.role == 'SEGMENT']:
        obj.omfs.role = 'OTHER'
    lefort = box_object("Snap Le Fort", 'SEGMENT', (0, -30, -40), (50, 40, 20))
    lefort.omfs_move.preset = 'LEFORT'
    mandible = box_object("Snap mandibule distale", 'SEGMENT', (0, -30, -89), (50, 40, 20))
    mandible.omfs_move.preset = 'BSSO'
    lower = box_object("Snap lower teeth", 'TEETH', (0, -30, -75), (40, 30, 10))        # roots 1 mm in the mandible
    upper = box_object("Snap upper scan", 'SCAN', (0, -30, -56), (40, 30, 4))
    scene.omfs_occlusion.upper = upper
    ortho_movement.prepare(scene, lefort)
    assert mandible_snap.problem(scene) is not None, "no validated occlusion yet"
    relation = Matrix.Translation((0.0, -2.0, 1.0)) @ Matrix.Rotation(0.05, 4, 'X')
    upper[occlusion_record.KEY] = {'segments': {}, 'lower': occlusion_record.flat(relation)}
    assert mandible_snap.problem(scene) is None
    assert bpy.ops.omfs.snap_mandible() == {'FINISHED'}
    assert scene.omfs_lefort.mmf_from_occlusion and mandible.omfs_move.locked
    for chosen in (lefort, mandible, None):          # the handles are the Le Fort's, whatever was chosen before
        scene.omfs_movement.segment = chosen
        assert movement.active_segment(scene) == lefort, chosen
    assert {f.obj for f in mandible.omfs_move.followers} == {lower}, [f.obj.name for f in mandible.omfs_move.followers]

    def close(a, b):
        return max(abs(x - y) for r1, r2 in zip(a, b) for x, y in zip(r1, r2)) < 1e-4
    assert close(movement.current_movement(mandible), relation), "Le Fort at 0: the mandible at the relation"
    lefort.omfs_move.anterior, lefort.omfs_move.yaw = 4.0, radians(2)     # the Le Fort moved: the mandible follows
    w = movement.world_movement(scene, lefort)
    assert close(movement.current_movement(mandible), w @ relation)
    assert close(lower.matrix_world @ Matrix(mandible.omfs_move.followers[0].preop).inverted(), w @ relation)
    assert bpy.ops.omfs.release_mandible() == {'FINISHED'}
    pose = mandible.matrix_world.copy()
    lefort.omfs_move.anterior = 0.0
    assert mandible.matrix_world == pose and not mandible.omfs_move.locked, "released: it stays"
    scene.omfs_occlusion.upper = None
    for obj in (lefort, mandible, lower, upper):
        bpy.data.objects.remove(obj)


def test_condylar_rotation():
    """Rotation condylienne (surgeon, 2026-12-20): the whole mandible opens about the axis of both condyles and comes
    back exactly; the Le Fort moved meanwhile still carries it; each proximal turns about its own condyle only."""
    from math import sin
    from omfs_planner import cephalometry, condyle, mandible_snap, occlusion_record
    scene = bpy.context.scene
    reference_frame.build(scene, FRAME_POINTS)       # x left, y posterior, z up
    for obj in [o for o in scene.objects if o.omfs.role == 'SEGMENT']:
        obj.omfs.role = 'OTHER'
    kept = {o.name for o in scene.objects}
    lefort = box_object("Hinge Le Fort", 'SEGMENT', (0, -30, -40), (50, 40, 20))
    lefort.omfs_move.preset = 'LEFORT'
    distal = box_object("Hinge distale", 'SEGMENT', (0, -30, -89), (50, 40, 20))
    distal.omfs_move.preset = 'BSSO'
    lower = box_object("Hinge lower teeth", 'TEETH', (0, -30, -75), (40, 30, 10))
    right = box_object("Hinge ramus droit", 'BONE', (-45, 55, -30), (8, 30, 60))
    left = box_object("Hinge ramus gauche", 'BONE', (45, 55, -30), (8, 30, 60))
    upper = box_object("Hinge upper scan", 'SCAN', (0, -30, -56), (40, 30, 4))
    for obj in (distal, right, left):
        obj.omfs.made_by = "Ortho osteotomy: Mandibule"
    for obj in (right, left):
        locking.set_locked(obj, True)
    for key in ('HA_R', 'HA_L'):
        old = landmarks.find(scene, key)
        if old is not None:
            bpy.data.objects.remove(old)
    ortho_movement.prepare(scene, lefort)
    assert condyle.problem(scene) is not None and bpy.ops.omfs.condyle_prepare.poll()
    hinge = {'HA_R': Vector((-45, 65, 0)), 'HA_L': Vector((45, 65, 0)), 'LI': Vector((0, -45, -70))}
    for key, co in hinge.items():
        landmarks.place(scene, key, co)
    bpy.context.view_layer.update()

    def close(a, b, tol=1e-3):
        return max(abs(x - y) for r1, r2 in zip(a, b) for x, y in zip(r1, r2)) < tol
    before = {o.name: o.matrix_world.copy() for o in (distal, lower, right, left)}
    assert bpy.ops.omfs.condyle_prepare() == {'FINISHED'}
    assert condyle.is_ready(scene) and condyle.proximals(scene) == {'PROX_R': right, 'PROX_L': left}
    assert all(close(bpy.data.objects[n].matrix_world, m) for n, m in before.items()), "preparing moves nothing"
    assert right.omfs.role == 'BONE' and locking.is_locked(right), "still a locked bone"
    assert right not in movement.segments(scene) and movement.segment_of(scene, 'PROX_R') == right
    scene.omfs_movement.segment = None
    assert movement.active_segment(scene) == lefort, "never a proximal unless chosen"

    props = scene.omfs_condyle
    props.opening = radians(20)
    turn = condyle.opening(scene)
    for key in ('HA_R', 'HA_L'):
        assert_close(turn @ hinge[key], hinge[key], "the condyles stay in place", 1e-3)
    for name, was in before.items():
        assert close(bpy.data.objects[name].matrix_world, turn @ was), name
    _l, anterior, up = condyle.incisor_opening(scene)
    chord = 2 * sin(radians(10)) * (hinge['LI'] - Vector((0, 65, 0))).length
    assert up < -10 and abs((anterior ** 2 + up ** 2) ** 0.5 - chord) < 0.01, (anterior, up, chord)
    assert_close(cephalometry.positions(scene)['LI'][1], turn @ hinge['LI'], "the landmarks open too", 1e-3)

    # in occlusion on the Le Fort, moved while open: opening on top; closed again = exactly the occlusion
    relation = Matrix.Translation((0.0, -2.0, 1.0)) @ Matrix.Rotation(0.05, 4, 'X')
    scene.omfs_occlusion.upper = upper
    upper[occlusion_record.KEY] = {'segments': {}, 'lower': occlusion_record.flat(relation)}
    assert bpy.ops.omfs.snap_mandible() == {'FINISHED'}
    lefort.omfs_move.anterior = 4.0
    w = movement.world_movement(scene, lefort)
    assert close(movement.current_movement(distal), turn @ w @ relation)
    assert close(movement.current_movement(right), turn), "the ramus doesn't follow the Le Fort"

    # a proximal alone, on top of it: about its condyle, the other segments untouched
    scene.omfs_movement.segment = right
    assert movement.active_segment(scene) == right
    others = [o.matrix_world.copy() for o in (distal, left)]
    right.omfs_move.pitch, right.omfs_move.yaw = radians(6), radians(-3)
    assert_close(movement.current_movement(right) @ hinge['HA_R'], hinge['HA_R'], "about the condyle", 1e-3)
    assert [o.matrix_world for o in (distal, left)] == others and not close(movement.current_movement(right), turn)
    assert bpy.ops.omfs.condyle_close() == {'FINISHED'}
    assert close(movement.current_movement(distal), w @ relation) and close(left.matrix_world, before[left.name])
    assert abs(right.omfs_move.pitch - radians(6)) < 1e-6, "its own rotation stays"

    # the landmark moved: nothing changes until the axis is taken again
    landmarks.place(scene, 'HA_R', hinge['HA_R'] + Vector((0, 2, 0)))
    bpy.context.view_layer.update()
    pose = right.matrix_world.copy()
    right.omfs_move.roll = 0.0
    assert condyle.axis_changed(scene) and close(right.matrix_world, pose)
    assert bpy.ops.omfs.condyle_axis() == {'FINISHED'} and not condyle.axis_changed(scene)
    assert_close(movement.current_movement(right) @ (hinge['HA_R'] + Vector((0, 2, 0))),
                 hinge['HA_R'] + Vector((0, 2, 0)), "about the new point", 1e-3)
    bpy.ops.omfs.segment_preop(segment_name=right.name)
    assert close(right.matrix_world, before[right.name])

    scene.omfs_lefort.mmf_from_occlusion = props.has_axis = False
    scene.omfs_occlusion.upper = scene.omfs_movement.segment = None
    for obj in [o for o in scene.objects if o.name not in kept]:
        bpy.data.objects.remove(obj)


def test_opening_relief():
    """Alléger pour l'ouverture (surgeon, 2026-12-21): the lower teeth leave their imprints along the condyles' arc;
    only what they hit is hollowed, on a copy; the closed imprint keeps its fit."""
    from omfs_planner import condyle, opening_relief
    scene = bpy.context.scene
    reference_frame.build(scene, FRAME_POINTS)       # x left, y posterior, z up
    axis = (Vector((-45, 65, 0)), Vector((45, 65, 0)))
    scene.omfs_condyle.right, scene.omfs_condyle.left = axis
    scene.omfs_condyle.has_axis = True
    tool = scene.omfs_splint
    former = tool.kind, tool.upper, tool.lower
    tooth = box_object("Relief dent", 'SCAN', (0, -30, -60), (6, 6, 4))       # its top at -58
    tool.kind, tool.lower = 'FINAL', tooth

    # a plate 4 mm thick (-60 to -56), its underside pressed on the tooth with 0.1 mm of clearance
    xs, ys = np.arange(-6, 6.01, 0.2), np.arange(-36, -23.99, 0.2)
    gx, gy = (g.ravel() for g in np.meshgrid(xs, ys, indexing='ij'))
    inside = (np.abs(gx) < 3.15) & (np.abs(gy + 30) < 3.15)
    low = np.stack([gx, gy, np.where(inside, -57.9, -60.0)], 1)
    high = np.stack([gx, gy, np.full(len(gx), -56.0)], 1)
    n, m = len(xs), len(ys)
    at = lambda i, j: i * m + j
    quads = [(at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)) for i in range(n - 1) for j in range(m - 1)]
    rim = ([at(i, 0) for i in range(n)] + [at(n - 1, j) for j in range(1, m)]
           + [at(i, m - 1) for i in range(n - 2, -1, -1)] + [at(0, j) for j in range(m - 2, 0, -1)])
    faces = [tuple(v + n * m for v in q) for q in quads] + [q[::-1] for q in quads]
    faces += [(a, b, b + n * m, a + n * m) for a, b in zip(rim, rim[1:] + rim[:1])]
    mesh = bpy.data.meshes.new("Relief plaque")
    mesh.from_pydata(np.concatenate([low, high]).tolist(), [], faces)
    plate = bpy.data.objects.new("Relief plaque", mesh)
    scene.collection.objects.link(plate)
    plate.omfs.made_by = splint.SOLID_TAG
    plate.modifiers.new("Trous pour fil", 'BOOLEAN')
    bpy.context.view_layer.update()
    bpy.context.view_layer.objects.active = plate
    assert splint.open_edges(mesh) == 0
    before = splint.local_vertices(plate).copy()

    tool.relief_margin = 0.0
    assert bpy.ops.omfs.relieve_opening() == {'FINISHED'}
    copy = bpy.context.view_layer.objects.active
    assert copy != plate and copy.omfs_relief_source == plate and not plate.visible_get()
    assert np.array_equal(splint.local_vertices(plate), before), "the original is untouched"
    assert "Trous pour fil" in copy.modifiers and len(copy.data.polygons) == len(faces)
    moved = splint.local_vertices(copy) - before
    raised = moved[:, 2] > 0.02
    assert raised.any() and np.abs(moved[:, :2]).max() < 1e-4 and not raised[n * m:].any(), "up only, underside only"
    assert (before[raised][:, 1] > -27).all(), "only behind the tooth: it goes down and back"
    assert not raised[:n * m][inside].any(), "the closed imprint keeps its fit"
    depsgraph, up = bpy.context.evaluated_depsgraph_get(), np.array((0.0, 0.0, 1.0))
    under = splint.world_vertices(copy)[:n * m]
    under = under[~inside]

    def deepest(margin_axis=axis):
        return max(opening_relief.tooth_heights([tooth], under, up, depsgraph, condyle.turn(margin_axis, radians(a))).max()
                   for a in np.arange(0.1, 10, 0.1))
    assert deepest() < 0.03, "the way out is free"
    under = low[~inside]
    assert deepest() > 0.2, "it was not"

    # again with the margin: made again from the original, same object, wider
    tool.relief_margin = 0.3
    assert bpy.ops.omfs.relieve_opening() == {'FINISHED'}
    assert bpy.context.view_layer.objects.active == copy
    assert (splint.local_vertices(copy) - before)[:, 2].sum() > moved[:, 2].sum() * 1.05
    assert (splint.local_vertices(copy)[:, 2] >= before[:, 2] - 1e-5).all()
    assert not (splint.local_vertices(copy) - before)[:n * m][inside].any(), "no margin in occlusion"
    copy.data.vertices[0].co.x -= 0.5                 # changed by hand: never thrown away
    assert opening_relief.original(scene, copy) is None

    # teeth that are not in the imprints are refused
    tooth.location.z += 1.0
    bpy.context.view_layer.update()
    assert "empreintes" in opening_relief.relieve(scene, plate, 0.3, bpy.context.evaluated_depsgraph_get())
    scene.omfs_condyle.has_axis = False
    tool.kind, tool.upper, tool.lower = former
    for obj in (copy, plate, tooth):
        bpy.data.objects.remove(obj)


def test_intermediate_splint():
    """Splint intermédiaire (surgeon, 2026-12-20): the upper arch back at pre-op, the lower with the operated mandible,
    opening included; first contact on the hinge arc; the plan untouched and given back as it was."""
    from omfs_planner import condyle, intermediate, occlusion_record
    scene = bpy.context.scene
    reference_frame.build(scene, FRAME_POINTS)       # x left, y posterior, z up
    for obj in [o for o in scene.objects if o.omfs.role in ('SEGMENT', 'TEETH')]:
        obj.omfs.role = 'OTHER'
    kept = {o.name for o in scene.objects}

    def grid(name, role, center, size):              # a box dense enough to measure a contact on
        obj = box_object(name, role, center, size)
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=15, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        bm.free()
        return obj
    lefort = box_object("Inter Le Fort", 'SEGMENT', (0, -30, -40), (50, 40, 20))
    lefort.omfs_move.preset = 'LEFORT'
    distal = box_object("Inter distale", 'SEGMENT', (0, -30, -89), (50, 40, 20))
    distal.omfs_move.preset = 'BSSO'
    right = box_object("Inter ramus droit", 'BONE', (-45, 55, -30), (8, 30, 60))
    left = box_object("Inter ramus gauche", 'BONE', (45, 55, -30), (8, 30, 60))
    for obj in (distal, right, left):
        obj.omfs.made_by = "Ortho osteotomy: Mandibule"
    upper_teeth = grid("Inter dents haut", 'TEETH', (0, -30, -54), (40, 30, 10))
    lower_teeth = grid("Inter dents bas", 'TEETH', (0, -30, -65), (40, 30, 10))
    upper = grid("Inter scan haut", 'SCAN', (0, -30, -54), (40, 30, 10))
    lower = grid("Inter scan bas", 'SCAN', (0, -30, -65), (40, 30, 10))
    stray = grid("Inter scan perdu", 'SCAN', (0, 300, 300), (40, 30, 10))
    for key, co in {'HA_R': (-45, 65, 0), 'HA_L': (45, 65, 0), 'LI': (0, -45, -60)}.items():
        old = landmarks.find(scene, key)
        if old is not None:
            bpy.data.objects.remove(old)
        landmarks.place(scene, key, Vector(co))
    bpy.context.view_layer.update()

    def close(a, b, tol=1e-3):
        return max(abs(x - y) for r1, r2 in zip(a, b) for x, y in zip(r1, r2)) < tol
    props, tool = scene.omfs_intermediate, scene.omfs_splint
    ortho_movement.prepare(scene, lefort)
    assert intermediate.problem(scene) is not None, "the mandible has no planned position yet"
    scene.omfs_occlusion.upper, scene.omfs_occlusion.lower = upper, lower
    tool.upper = tool.lower = None
    tool.kind = 'FINAL'
    assert bpy.ops.omfs.condyle_prepare() == {'FINISHED'}
    relation = Matrix.Translation((0.0, -2.0, 0.5))
    upper[occlusion_record.KEY] = {'segments': {}, 'lower': occlusion_record.flat(relation)}
    assert bpy.ops.omfs.snap_mandible() == {'FINISHED'}
    lefort.omfs_move.anterior, lefort.omfs_move.up = 4.0, 3.0      # planned: impacted 3 mm, the mandible with it
    plan = {o.name: o.matrix_world.copy() for o in (lefort, distal, right, left, upper_teeth, lower_teeth, upper, lower)}

    # an impression never registered on the CBCT teeth is refused
    assert intermediate.problem(scene) is None
    props.upper = stray
    assert "recalez" in intermediate.unregistered(scene)
    props.upper = None
    assert intermediate.unregistered(scene) is None

    assert bpy.ops.omfs.intermediate_enter() == {'FINISHED'} and props.active
    top, bottom = intermediate.arches(scene)
    assert (tool.upper, tool.lower, tool.kind) == (top, bottom, 'INTERMEDIATE')
    assert top.data == upper.data and bottom.data == lower.data, "same mesh data, nothing copied"
    assert close(top.matrix_world, Matrix.Identity(4)), "the upper arch is at pre-op, not with the Le Fort"
    planned = movement.current_movement(distal)
    assert close(bottom.matrix_world, planned)
    assert not any(o.visible_get() for o in (lefort, upper_teeth, lower_teeth, upper, lower)) and distal.visible_get()
    assert locking.is_locked(top) and locking.is_locked(bottom)

    # the impacted mandible overlaps the pre-op arch: open, then close on the first contact
    assert bpy.ops.omfs.intermediate_measure() == {'FINISHED'}
    assert props.overlapping and "Chevauchement" in intermediate.measured(scene)
    scene.omfs_condyle.opening = radians(15)
    turn = condyle.opening(scene)
    assert close(bottom.matrix_world, turn @ planned), "the arch opens with the mandible"
    assert intermediate.measured(scene) == "", "an old measurement is never shown"
    assert bpy.ops.omfs.intermediate_contact() == {'FINISHED'}
    contact = scene.omfs_condyle.opening
    assert radians(0.5) < contact < radians(15), degrees(contact)
    assert intermediate.contact(scene)[0] <= params.INTERMEDIATE_TOUCH
    scene.omfs_condyle.opening = contact - radians(0.3)
    assert intermediate.contact(scene)[0] > params.INTERMEDIATE_TOUCH, "closer overlaps"
    scene.omfs_condyle.opening = contact
    splint.add_coverage_point(scene, top, Vector((0, -45, -55)), 'U')
    point = splint.all_points(scene)[-1]

    # back to the plan: everything as it was; opened again: as it was left, on the plan of the day
    assert bpy.ops.omfs.intermediate_leave() == {'FINISHED'} and not props.active
    assert abs(scene.omfs_condyle.opening) < 1e-6
    for name, was in plan.items():
        assert close(bpy.data.objects[name].matrix_world, was), name
    assert all(o.visible_get() for o in (lefort, upper_teeth, lower_teeth, upper, lower))
    assert not any(o.visible_get() for o in (top, bottom, point))
    assert tool.upper is None and tool.lower is None and tool.kind == 'FINAL'
    lefort.omfs_move.anterior = 5.0
    assert bpy.ops.omfs.intermediate_enter() == {'FINISHED'}
    assert intermediate.arches(scene) == (top, bottom) and point.parent == top and point.visible_get()
    assert abs(scene.omfs_condyle.opening - contact) < 1e-6
    assert close(bottom.matrix_world, movement.current_movement(distal)) and close(top.matrix_world, Matrix.Identity(4))

    # the other source, live
    teeth = {'UPPER': upper_teeth, 'LOWER': lower_teeth}
    find, intermediate.cbct_teeth = intermediate.cbct_teeth, lambda _scene, jaw: teeth[jaw]
    props.source = 'TEETH'
    assert (top.data, bottom.data) == (upper_teeth.data, lower_teeth.data)
    assert close(bottom.matrix_world, movement.current_movement(distal))
    props.source = 'SCANS'
    intermediate.cbct_teeth = find
    assert bpy.ops.omfs.intermediate_leave() == {'FINISHED'}

    scene.omfs_lefort.mmf_from_occlusion = scene.omfs_condyle.has_axis = props.has_opening = False
    scene.omfs_occlusion.upper = scene.omfs_occlusion.lower = scene.omfs_movement.segment = None
    for obj in [o for o in scene.objects if o.name not in kept]:
        bpy.data.objects.remove(obj)


def test_lefort_movement():
    """Mouvement du Le Fort: the maxilla and the upper teeth (and their scan) move as one block on the reference
    frame; points and occlusal plane followed live; the lower teeth stay."""
    scene = bpy.context.scene
    reference_frame.build(scene, FRAME_POINTS)       # frame axes = world axes (x left, y posterior)
    for obj in [o for o in scene.objects if o.omfs.role == 'SEGMENT']:
        obj.omfs.role = 'OTHER'
    seg = box_object("Maxillaire distal (Le Fort I)", 'SEGMENT', (0, -30, -40), (50, 40, 20))
    seg.omfs.made_by = "Ortho osteotomy: Maxillaire"
    teeth = box_object("Le Fort upper teeth", 'TEETH', (0, -30, -54), (40, 30, 10))   # roots 1 mm in the maxilla
    lower = box_object("Le Fort lower teeth", 'TEETH', (0, -30, -75), (40, 30, 10))
    scan = box_object("Le Fort upper scan", 'SCAN', (0, -30, -56), (40, 30, 4))
    scan.omfs_reg.target = teeth
    placed = {'UI': (0, -45, -58), 'CUSP_R': (-20, -30, -56), 'CUSP_L': (20, -30, -56), 'ANS': (0, -50, -32),
              'PNS': (0, 0, -35), 'A': (0, -48, -40)}
    for lm_id, co in placed.items():
        landmarks.place(scene, lm_id, co, seg)
    bpy.context.view_layer.update()
    assert movement.preset_of(seg) == 'LEFORT' and ortho_movement.segment(scene) == seg
    assert movement.segment_of(scene, 'GENIO') is None, "the genioplasty panel doesn't show the Le Fort"
    teeth_preop, lower_preop = teeth.matrix_world.copy(), lower.matrix_world.copy()

    ortho_movement.prepare(scene, seg)
    props = seg.omfs_move
    assert props.preset == 'LEFORT' and props.axes == 'FRAME' and props.pivot_kind == 'UI'
    assert {f.obj for f in props.followers} == {teeth, scan}, [f.obj.name for f in props.followers]

    props.anterior, props.up = 5.0, 2.0
    assert_close(teeth.matrix_world.translation, teeth_preop.translation + Vector((0, -5, 2)), "teeth follow")
    assert_close(scan.matrix_world.translation, (0, -5, 2), "scan follows")
    assert lower.matrix_world == lower_preop, "the mandible's teeth stay (they will follow the occlusion)"
    rows = {name: d for name, _p, d in movement.tracked_rows(scene, seg)}
    assert set(rows) == {"ANS", "PNS", "Point A", "Upper incisor midline"}, "cusps: occlusal plane only"
    assert_close(rows["ANS"], (0, 5, 2), "ANS: 5 forward, 2 up")

    (sag0, cant0), (sag1, cant1) = ortho_movement.occlusal_report(scene, seg)
    assert abs(sag0 - degrees(atan2(2, 15))) < 1e-4 and abs(cant0) < 1e-6 and abs(sag1 - sag0) < 1e-4
    props.pitch = radians(5)                         # front up, about the upper incisor
    (_s, _c), (sag1, cant1) = ortho_movement.occlusal_report(scene, seg)
    assert abs(sag1 - (sag0 - 5)) < 1e-3 and abs(cant1) < 1e-3, (sag1, cant1)
    props.pitch, props.roll = 0.0, radians(3)        # left side up
    (_s, _c), (sag1, cant1) = ortho_movement.occlusal_report(scene, seg)
    assert abs(cant1 - 3) < 1e-3, cant1
    assert_close(movement.tracked_rows(scene, seg)[2][2], (0, 5, 2), "the pivot (incisor) only translates")

    from types import SimpleNamespace as NS
    from omfs_planner import ortho_ui

    class Layout:                                    # records labels: the panel draws without errors
        labels = []

        def __getattr__(self, name):
            return lambda *args, **kwargs: Layout.labels.append(kwargs.get("text", "")) or self

        def __setattr__(self, name, value):
            pass
    context = NS(scene=scene, region=NS(width=300), preferences=bpy.context.preferences)
    ortho_ui.OMFS_PT_lefort_movement.draw(NS(layout=Layout()), context)
    assert any(t.startswith("Sagittal") for t in Layout.labels) and "Bougent ensemble" in Layout.labels, Layout.labels

    # Additive (surgeon, 2026-11-19): 10 mm advance and 2 degrees about point A, then pivot on PNS and correct the
    # pitch from there: nothing restarts from zero, the correction turns about PNS where it is now.
    movement.back_to_preop(scene, seg)
    props.pivot_kind = 'A'
    props.anterior, props.pitch = 10.0, radians(2)
    pose = seg.matrix_world.copy()
    w = movement.world_movement(scene, seg)
    pns, a = (Vector(placed[k]) for k in ('PNS', 'A'))
    pns_now, a_now = w @ pns, w @ a
    props.pivot_kind = 'PNS'
    assert max(abs(x - y) for r, q in zip(seg.matrix_world, pose) for x, y in zip(r, q)) < 1e-4, \
        "changing the pivot doesn't move anything"
    assert abs(props.pitch - radians(2)) < 1e-6, "the rotation is kept"
    assert_close(movement.tracked_rows(scene, seg)[3][2], movement.displacement(scene, seg, pns), "now: PNS's movement")
    props.pitch = radians(3)                          # +1 degree, about PNS
    w = movement.world_movement(scene, seg)
    assert_close(w @ pns, pns_now, "PNS stays put")
    turn = Matrix.Rotation(radians(1), 3, Vector((-1, 0, 0)))   # + pitch = front up: about -left
    assert_close(w @ a, pns_now + turn @ (a_now - pns_now), "A turns 1 degree about PNS")
    assert_close(teeth.matrix_world @ Vector(), w @ Vector(), "the teeth follow the whole movement")

    movement.back_to_preop(scene, seg)
    assert_close(teeth.matrix_world.translation, teeth_preop.translation, "teeth back exactly")
    props.anterior = 4.0
    movement.remove_follower(seg, [f.obj for f in props.followers].index(teeth))
    assert_close(teeth.matrix_world.translation, teeth_preop.translation, "no longer following: pre-op")
    movement.add_follower(scene, seg, teeth)
    assert_close(teeth.matrix_world.translation, teeth_preop.translation + Vector((0, -4, 0)), "follows again")
    assert movement.follower_problem(scene, seg, teeth), "can't follow twice"
    movement.release_followers(seg)
    assert_close(teeth.matrix_world.translation, teeth_preop.translation, "released: pre-op")
    for lm_id in placed:
        bpy.data.objects.remove(landmarks.find(scene, lm_id))
    for obj in (seg, teeth, lower, scan):
        bpy.data.objects.remove(obj)
    scene.omfs_movement.segment = None


def test_cephalometry_live():
    """Céphalométrie du plan (surgeon, 2026-12-04; ProPlan's "Surgical Plan: Cephalometric Analyses"): SNA, SNB, ANB
    and the maxillary occlusal plane pre-op / planned, from the landmarks placed before the movement; the maxilla's
    points follow the Le Fort segment, the mandible's the mandibular distal segment, S and N never move."""
    from math import acos
    from omfs_planner import cephalometry
    scene = bpy.context.scene
    reference_frame.build(scene, FRAME_POINTS)       # frame axes = world axes (x left, y posterior, z up)
    for obj in [o for o in scene.objects if o.omfs.role == 'SEGMENT']:
        obj.omfs.role = 'OTHER'
    before = {lm.omfs.landmark for lm in landmarks.all_landmarks(scene)}
    maxilla = box_object("Maxillaire distal (Le Fort I)", 'SEGMENT', (0, -30, -40), (50, 40, 20))
    maxilla.omfs.made_by = "Ortho osteotomy: Maxillaire"
    mandible = box_object("Mandibule distale", 'SEGMENT', (0, -40, -80), (50, 40, 30))
    mandible.omfs.made_by = "Ortho osteotomy: Mandibule"
    placed = {'S': (0, 60, 30), 'N': (0, -5, 25), 'A': (0, -8, -35), 'B': (0, -2, -75), 'UI': (0, -45, -58),
              'CUSP_R': (-20, -30, -56), 'CUSP_L': (20, -30, -56), 'ANS': (0, -50, -32), 'LI': (0, -43, -60),
              'POG': (0, -4, -90)}
    for lm_id, co in placed.items():
        landmarks.place(scene, lm_id, co)
    bpy.context.view_layer.update()

    def profile(vertex, a, b):                       # independent: (anterior, up) = (-y, z) here
        u = Vector((-(a[1] - vertex[1]), a[2] - vertex[2]))
        v = Vector((-(b[1] - vertex[1]), b[2] - vertex[2]))
        return degrees(acos(u.dot(v) / (u.length * v.length)))

    S, N, A, B = (Vector(placed[k]) for k in 'SNAB')
    rows = {label: (pre, now) for label, pre, now in cephalometry.report(scene)}
    assert abs(rows["SNA"][0] - profile(N, S, A)) < 1e-4 and rows["SNA"][0] == rows["SNA"][1], "no segment: same"
    assert abs(rows["ANB"][0] - (profile(N, S, A) - profile(N, S, B))) < 1e-4, "ANB = SNA - SNB, signed"
    assert abs(rows["Plan occlusal max."][0] - degrees(atan2(2, 15))) < 1e-4, "same plane as the Le Fort panel"
    assert cephalometry.missing(scene) == [], cephalometry.missing(scene)

    ortho_movement.prepare(scene, maxilla)
    movement.init_segment(scene, mandible, kind='BSSO')
    assert movement.segment_of(scene, 'BSSO') == mandible
    maxilla.omfs_move.anterior = 5.0                 # maxilla 5 mm forward: SNA up, SNB unchanged
    rows = {label: (pre, now) for label, pre, now in cephalometry.report(scene)}
    assert abs(rows["SNA"][1] - profile(N, S, A + Vector((0, -5, 0)))) < 1e-4 and rows["SNA"][1] > rows["SNA"][0]
    assert abs(rows["SNB"][1] - rows["SNB"][0]) < 1e-9, "the mandible did not move"
    assert abs((rows["ANB"][1] - rows["ANB"][0]) - (rows["SNA"][1] - rows["SNA"][0])) < 1e-6
    mandible.omfs_move.anterior, mandible.omfs_move.up = 3.0, 1.0
    rows = {label: (pre, now) for label, pre, now in cephalometry.report(scene)}
    assert abs(rows["SNB"][1] - profile(N, S, B + Vector((0, -3, 1)))) < 1e-4, "B follows the mandible"
    maxilla.omfs_move.pitch = radians(5)             # front up about the upper incisor: the plane flattens by 5
    rows = {label: (pre, now) for label, pre, now in cephalometry.report(scene)}
    occ = rows["Plan occlusal max."]
    assert abs(occ[1] - (occ[0] - 5)) < 1e-3, occ
    maxilla.omfs_move.pitch = 0.0

    moved = {(group, name): d for group, name, d in cephalometry.displacements(scene)}
    assert_close(moved[("Maxillaire", "Point A")], (0, 5, 0), "A: 5 forward")
    assert_close(moved[("Mandibule", "Point B")], (0, 3, 1), "B: 3 forward, 1 up, from its CBCT position")
    assert ("Maxillaire", "Molar 16 MB cusp") not in moved, "only the landmarks placed"
    assert cephalometry.words(0.4, 5.6, -1.6) == ("0.4 G", "5.6 Ant", "1.6 Bas")
    assert cephalometry.words(-0.2, -3.0, 0.01) == ("0.2 D", "3.0 Post", "0.0")

    from types import SimpleNamespace as NS
    from omfs_planner import ortho_ui

    class Layout:                                    # records labels: the panel draws without errors
        labels = []

        def __getattr__(self, name):
            return lambda *args, **kwargs: Layout.labels.append(kwargs.get("text", "")) or self

        def __setattr__(self, name, value):
            pass
    context = NS(scene=scene, region=NS(width=300), preferences=NS(system=NS(ui_scale=1.0)))   # headless: scale 0
    ortho_ui.OMFS_PT_cephalometry.draw(NS(layout=Layout()), context)
    assert "SNA" in Layout.labels and "5.0 Ant" in Layout.labels, Layout.labels

    for lm_id in set(placed) - before:
        bpy.data.objects.remove(landmarks.find(scene, lm_id))
    for obj in (maxilla, mandible):
        bpy.data.objects.remove(obj)
    scene.omfs_movement.segment = None


def test_segment_movement():
    scene = bpy.context.scene
    reference_frame.build(scene, FRAME_POINTS)       # frame axes = world axes (x left, y posterior)
    for obj in [o for o in scene.objects if o.omfs.role == 'SEGMENT']:
        obj.omfs.role = 'OTHER'                       # earlier tests' segments: not the one moved here
    seg = box_object("Chin segment", 'SEGMENT', (0, -10, -60), (40, 30, 15))
    landmarks.place(scene, 'POG', (0, -25, -58), seg)
    landmarks.place(scene, 'ME', (0, -20, -67), seg)
    bpy.context.view_layer.update()                  # matrix_world of the new landmarks
    vertices = [v.co.copy() for v in seg.data.vertices]
    movement.init_segment(scene, seg)
    props = seg.omfs_move
    assert movement.active_segment(scene) == seg and props.pivot_kind == 'POG'
    assert props.axes == 'FRAME', "no osteotomy plane: reference frame axes"
    assert seg.lock_location[0] and seg.lock_rotation[0], "G / R must not bypass the movement values"
    preop = seg.matrix_world.copy()

    props.anterior, props.up, props.left = 6.0, -2.0, 1.0
    assert_close(seg.matrix_world.translation, (1, -6, -2), "6 forward (-y), 2 down, 1 left")
    rows = {name: d for name, _p, d in movement.tracked_rows(scene, seg)}
    assert_close(rows["Pogonion"], (1, 6, -2), "pogonion moves by the translation")
    assert movement.describe(*rows["Pogonion"]) == ["6.0 mm avance", "2.0 mm bas", "1.0 mm gauche"]

    props.pitch = radians(10)                        # front up, about the pogonion
    rows = {name: d for name, _p, d in movement.tracked_rows(scene, seg)}
    assert_close(rows["Pogonion"], (1, 6, -2), "the pivot only translates")
    # Menton is 5 mm behind, 9 mm below the pogonion: front up swings it forward.
    angle = radians(10)
    y, z = 5 * np.cos(angle) - 9 * np.sin(angle), -5 * np.sin(angle) - 9 * np.cos(angle)
    assert_close(rows["Menton"], (1, 6 + (5 - y), -2 + (z + 9)), "menton about the pogonion")
    assert rows["Menton"][1] > 6 and rows["Menton"][2] < -2, "forward and down"

    for kind in ('ME', 'CENTRE', 'POG'):              # changing the pivot never moves the segment
        before = seg.matrix_world.copy()
        props.pivot_kind = kind
        assert_same_matrix(seg.matrix_world, before, f"pivot {kind}")
    assert abs(props.anterior - 6.0) < 1e-4, "back on the pogonion: same numbers"

    props.roll, props.yaw = radians(5), radians(-3)
    menton = landmarks.find(scene, 'ME').matrix_world.translation
    moved = seg.matrix_world @ preop.inverted() @ menton
    d = movement.displacement(scene, seg, menton)
    assert_close((moved - menton), (d[0], -d[1], d[2]), "labels = where the segment takes the point")

    props.yaw = radians(5)                           # + yaw: the front turns to the left
    front = seg.matrix_world @ preop.inverted() @ Vector((0, -40, -60))
    pivot_now = seg.matrix_world @ preop.inverted() @ Vector((0, -25, -58))
    assert (front - pivot_now).x > 0
    props.roll, props.yaw = 0.0, radians(0)
    props.roll = radians(5)                          # + roll: the left side goes up
    side_l = seg.matrix_world @ preop.inverted() @ Vector((20, -25, -58))
    side_r = seg.matrix_world @ preop.inverted() @ Vector((-20, -25, -58))
    assert side_l.z > side_r.z

    # The cutting guide follows the same movement, with its Boolean tools; it goes back exactly.
    guide = box_object("Cut guide", 'GUIDE', (0, -30, -55), (30, 4, 10))
    sleeve = box_object("Sleeve", 'OTHER', (0, -33, -55), (4, 4, 6))
    hole = guide.modifiers.new("Trou", 'BOOLEAN')
    hole.object = sleeve
    guide_preop, sleeve_preop = guide.matrix_world.copy(), sleeve.matrix_world.copy()
    movement.guide_follows(scene, seg, guide)
    w = seg.matrix_world @ preop.inverted()
    assert_same_matrix(guide.matrix_world, w @ guide_preop, "guide moved like the segment")
    assert_same_matrix(sleeve.matrix_world, w @ sleeve_preop, "its sleeve too")
    props.anterior = 8.0                             # moved again: re-applying starts from pre-op
    movement.guide_follows(scene, seg, guide)
    assert_same_matrix(guide.matrix_world, seg.matrix_world @ preop.inverted() @ guide_preop, "re-applied")
    movement.guide_back(guide)
    assert_same_matrix(guide.matrix_world, guide_preop, "guide back")
    assert_same_matrix(sleeve.matrix_world, sleeve_preop, "sleeve back")
    assert not movement.guide_moved(guide)
    for obj in (guide, sleeve):
        bpy.data.objects.remove(obj)

    bpy.ops.omfs.segment_preop()
    assert_same_matrix(seg.matrix_world, preop, "back to pre-op")
    assert all((v.co - c).length == 0 for v, c in zip(seg.data.vertices, vertices)), "mesh untouched"
    bpy.data.objects.remove(seg)
    for lm in ('POG', 'ME'):
        bpy.data.objects.remove(landmarks.find(scene, lm))


def test_reapplied_cut_keeps_movement():
    scene = bpy.context.scene
    reference_frame.build(scene, FRAME_POINTS)
    bone = box_object("Chin bone 2", 'BONE', (0, 0, -50), (60, 40, 30))
    landmarks.place(scene, 'MF_R', (-20, 0, -40), bone)
    landmarks.place(scene, 'MF_L', (20, 0, -40), bone)
    landmarks.place(scene, 'POG', (0, -20, -55), bone)
    bpy.context.view_layer.update()
    cut = osteotomy.add_cut(scene)
    cut.omfs_cut.source = bone
    segment = osteotomy.apply_cut(bpy.context, cut)
    assert segment.omfs_move.has_preop and segment.omfs_move.pivot_kind == 'POG'
    segment.omfs_move.anterior = 4.0
    segment.omfs_move.pitch = radians(-5)
    moved = segment.matrix_world.copy()
    cut.omfs_cut.below_foramina = 6.0
    segment = osteotomy.apply_cut(bpy.context, cut)
    assert abs(segment.omfs_move.anterior - 4.0) < 1e-6 and abs(segment.omfs_move.pitch + radians(5)) < 1e-6
    assert_same_matrix(segment.matrix_world, moved, "the new segment takes the planned position")



def test_genioplasty_on_bsso_distal_segment():
    """The genioplasty can be cut in the distal segment of a BSSO instead of the native mandible (surgeon,
    2026-12-17): it is offered as the bone to cut, only the chin segment is made, the distal segment stays
    intact and shown."""
    scene = bpy.context.scene
    cut = osteotomy.find_cut(scene)                  # from test_reapplied_cut_keeps_movement
    distal = box_object("Mandibule distale (BSSO)", 'SEGMENT', (0, 0, -50), (60, 40, 30))
    distal.omfs.made_by = "BSSO"
    assert osteotomy._is_bone(None, distal), "offered as the bone to cut"
    before = cut.omfs_cut.source
    cut.omfs_cut.source = distal
    count = len(distal.data.vertices)
    segment = osteotomy.apply_cut(bpy.context, cut)
    assert segment.omfs.role == 'SEGMENT' and segment.data.polygons and segment != distal
    assert len(distal.data.vertices) == count and not distal.hide_get() and distal.omfs.role == 'SEGMENT'
    assert not [o for o in scene.objects if o.name.endswith(" proximal")]
    cut.omfs_cut.source = before
    osteotomy.apply_cut(bpy.context, cut)
    bpy.data.objects.remove(distal)


def test_movement_on_osteotomy_plane():
    scene = bpy.context.scene
    cut = osteotomy.find_cut(scene)                  # from test_reapplied_cut_keeps_movement
    cut.omfs_cut.profile_angle = radians(10)         # the cut rises anteriorly
    segment = osteotomy.apply_cut(bpy.context, cut)
    props = segment.omfs_move
    assert props.axes == 'CUT'
    movement.back_to_preop(scene, segment)
    a = movement.cut_axes(scene, segment)
    assert_close(a.col[2], (0, np.sin(radians(10)), np.cos(radians(10))), "up = the cut's normal")
    assert_close(a.col[0], (1, 0, 0), "left unchanged by a profile angle")

    props.anterior = 5.0                             # slides along the cut: forward and up on the face
    pog = landmarks.find(scene, 'POG').matrix_world.translation
    on_cut = movement.displacement(scene, segment, pog)
    on_face = movement.displacement(scene, segment, pog, movement.frame_axes(scene))
    assert_close(on_cut, (0, 5, 0), "5 mm along the cut")
    assert_close(on_face, (0, 5 * np.cos(radians(10)), 5 * np.sin(radians(10))), "= forward + up on the face")

    props.pitch, props.up = radians(4), -1.0
    before = segment.matrix_world.copy()
    props.axes = 'FRAME'                             # same pose, numbers rewritten
    assert_same_matrix(segment.matrix_world, before, "changing the axes never moves the segment")
    props.axes = 'CUT'
    assert_same_matrix(segment.matrix_world, before, "and back")
    assert abs(props.anterior - 5.0) < 1e-4 and abs(props.up + 1.0) < 1e-4 and abs(props.pitch - radians(4)) < 1e-5

    frontal = movement.cut_axes(scene, segment)      # a frontal tilt keeps anterior in the midsagittal plane
    cut.omfs_cut.frontal_angle = radians(8)
    tilted = movement.cut_axes(scene, segment)
    assert abs(tilted.col[1].x) < 1e-6 and abs(tilted.col[2].dot(tilted.col[1])) < 1e-6
    assert (tilted.col[2] - frontal.col[2]).length > 0.1
    cut.omfs_cut.frontal_angle = 0.0


def test_polish_protects_intrados():
    scene = bpy.context.scene
    bone = box_object("Polish bone", 'BONE', (0, 300, 0), (40, 40, 20))   # top face at z = 10
    scene.omfs_guide.source = bone
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=8, y_segments=8, size=10.0)
    bmesh.ops.translate(bm, vec=(0, 300, 10), verts=bm.verts)
    mesh = bpy.data.meshes.new("Footprint")
    bm.to_mesh(mesh)
    bm.free()
    guide = bpy.data.objects.new("Footprint", mesh)
    scene.collection.objects.link(guide)
    guide.modifiers.new("Solidify", 'SOLIDIFY')
    guide_workshop.finish_extracted_guide(bpy.context, guide)
    assert guide_workshop.TOOLS['APPLY_MODIFIERS'].run(bpy.context) is None
    protected = guide_workshop.protect_intrados(bpy.context, guide)
    mask = np.array([d.value for d in guide.data.attributes[guide_workshop.MASK].data])
    z = np.array([v.co.z for v in guide.data.vertices])
    assert protected == int((mask == 1).sum()) and protected > 0
    assert np.allclose(z[mask == 1], 10 + params.GUIDE_CLEARANCE, atol=1e-3), "the intrados is protected"
    assert np.allclose(z[mask == 0], 10 + params.GUIDE_CLEARANCE + params.GUIDE_THICKNESS, atol=1e-3), \
        "the outer surface is free to polish"
    for obj in (guide, bone):
        bpy.data.objects.remove(obj)

    # A cap on an intra-oral scan: its intrados (facing the scan) is protected the same way.
    scan = box_object("Polish scan", 'SCAN', (0, 300, 0), (40, 40, 20))
    cap = box_object("Polish cap", 'GUIDE', (0, 300, 10 + params.GUIDE_CLEARANCE + 1.5), (20, 20, 3))
    protected = guide_workshop.protect_intrados(bpy.context, cap)
    z = np.array([v.co.z for v in cap.data.vertices]) + cap.matrix_world.translation.z
    mask = np.array([d.value for d in cap.data.attributes[guide_workshop.MASK].data])
    assert protected > 0 and np.all(z[mask == 1] < 11) and np.all(z[mask == 0] > 12), "the scan side is protected"
    for obj in (cap, scan):
        bpy.data.objects.remove(obj)


def test_sleeves_on_screws_and_mega_boolean():
    from omfs_planner import sleeves
    scene = bpy.context.scene
    guide = box_object("Sleeve guide", 'GUIDE', (0, 600, 0), (30, 10, 10))
    scene.omfs_guide.guide = guide
    screw = screws.add_screw(scene, Vector((0, 590, 0)), "a", Vector((0, 615, 0)), "b")   # along +Y, through the guide
    found, t = sleeves.nearest_screw(scene, Vector((1, 593, 50)), Vector((0, 0, -1)))
    assert found == screw and abs(t - 3) < 1e-4, "the click picks the screw, at its point under the mouse"
    assert sleeves.nearest_screw(scene, Vector((40, 593, 50)), Vector((0, 0, -1)))[0] is None, "too far: none"
    tube = sleeves.add_sleeve(bpy.context, guide, 'TUBE', screw, -2.0)
    assert (cylinders.axis(tube) - Vector((0, 1, 0))).length < 1e-6, "along the screw"
    assert (tube.matrix_world.translation - Vector((0, 588, 0))).length < 1e-4, "where it was slid to"
    sleeves.add_boolean(guide, tube, 'UNION')
    bore = sleeves.add_sleeve(bpy.context, guide, 'BORE', screw, -2.0)
    sleeves.add_boolean(guide, bore, 'DIFFERENCE')
    hole = sleeves.add_fixation_hole(bpy.context, guide, Vector((10, 600, 5)), Vector((0, 0, 1)))
    cut = box_object("Sleeve cut", 'OTHER', (0, 600, -20), (50, 50, 20))
    mod = guide.modifiers.new(guide_workshop.CUT_EDGE_MODIFIER, 'BOOLEAN')
    mod.operation, mod.object = 'DIFFERENCE', cut
    guide_workshop.order_booleans(guide)
    assert [m.object for m in guide.modifiers] == [tube, bore, cut, hole], "unions, holes, cut edge, fixation last"
    # A male of the cap crosses the tube: the tube is subtracted from the cap too.
    cap = box_object("Sleeve cap", 'GUIDE', (0, 580, 20), (20, 10, 4))
    male = box_object("Sleeve male", 'OTHER', (0, 588, 3), (2, 2, 30))
    male.omfs.made_by = pins.PART_TAG
    mod = cap.modifiers.new("male", 'BOOLEAN')
    mod.operation, mod.object = 'UNION', male
    scene.omfs_pins.cap = cap
    report, error = sleeves.mega_boolean(bpy.context)
    assert error is None and not guide.modifiers and not cap.modifiers, (report, error)
    assert tube.name in report and bore.name in report and hole.name not in report, report
    assert all(o.hide_get() for o in (tube, bore, hole, cut, male)), "the tools are put away"
    scene.omfs_pins.cap = scene.omfs_guide.guide = None
    for obj in (guide, cap, male, cut, tube, bore, hole, screw):
        bpy.data.objects.remove(obj)


def test_irrigation_hole():
    # On a finished guide (no modifiers left): two points give the hole, past both ends; it is dug last
    # and the Mega Boolean (run again) applies it. The volume removed is the channel's.
    from omfs_planner import sleeves
    scene = bpy.context.scene
    guide = box_object("Irrigation guide", 'GUIDE', (0, 750, 0), (30, 10, 10))
    scene.omfs_guide.guide = guide
    before = volume(guide)
    start, end = Vector((-15, 750, 2)), Vector((5, 750, 2))       # from the guide's side face, 20 mm in
    hole = sleeves.add_irrigation_hole(bpy.context, guide, start, end)
    assert hole.omfs_cylinder.kind == 'IRRIGATION'
    assert abs(hole.omfs_cylinder.length - (20 + 2 * params.IRRIGATION_OVERSHOOT)) < 1e-6
    assert (cylinders.axis(hole) - Vector((1, 0, 0))).length < 1e-6, "from the start to the end"
    assert (hole.matrix_world.translation - (start + end) / 2).length < 1e-6
    cut = box_object("Irrigation cut", 'OTHER', (0, 750, -20), (50, 50, 20))
    mod = guide.modifiers.new(guide_workshop.CUT_EDGE_MODIFIER, 'BOOLEAN')
    mod.operation, mod.object = 'DIFFERENCE', cut
    guide_workshop.order_booleans(guide)
    assert [m.object for m in guide.modifiers] == [cut, hole], "dug after the cut edge, with the fixation holes"
    guide.modifiers.remove(guide.modifiers[guide_workshop.CUT_EDGE_MODIFIER])
    report, error = sleeves.mega_boolean(bpy.context)
    assert error is None and not guide.modifiers, (report, error)
    removed = before - volume(guide)
    r = params.IRRIGATION_DIAMETER / 2
    inside = 20 + params.IRRIGATION_OVERSHOOT                    # the end overshoots into the guide
    expected = np.pi * r * r * inside * (np.sin(2 * np.pi / cylinders.SEGMENTS) * cylinders.SEGMENTS / (2 * np.pi))
    assert abs(removed - expected) / expected < 0.01, (removed, expected)
    scene.omfs_guide.guide = None
    for obj in (guide, hole, cut):
        bpy.data.objects.remove(obj)


def test_apply_skips_disabled_modifiers():
    """Mega Boolean / Apply: a Boolean whose cutter was deleted and one switched off in the view no longer
    stop it halfway (surgeon, 2026-11-09: "Modifier is disabled, skipping apply")."""
    scene = bpy.context.scene
    guide = box_object("Skip guide", 'GUIDE', (0, 800, 0), (30, 10, 10))
    gone = cylinders.add(bpy.context, 2.0, 20.0, "Skip gone", scene.collection, Matrix.Translation((5, 800, 0)))
    off = cylinders.add(bpy.context, 2.0, 20.0, "Skip off", scene.collection, Matrix.Translation((-5, 800, 0)))
    kept = cylinders.add(bpy.context, 2.0, 20.0, "Skip kept", scene.collection, Matrix.Translation((0, 800, 0)))
    for cutter in (gone, off, kept):
        sleeves.add_boolean(guide, cutter, 'DIFFERENCE')
    bpy.data.objects.remove(gone)                                                # deleted by hand
    guide.modifiers[f"Trou {off.name}"].show_viewport = False                    # eye closed
    before = volume(guide)
    skipped = []
    assert guide_workshop.apply_stack(bpy.context, guide, skipped) == 1
    assert len(skipped) == 2 and [m.name for m in guide.modifiers] == [f"Trou {off.name}"], skipped
    assert volume(guide) < before - 25, "the live hole was dug (2 mm through 10 mm: about 31 mm3)"
    for obj in (guide, off, kept):
        bpy.data.objects.remove(obj)


def test_applied_hole_wins_over_a_later_union():
    """Case 1 (2026-11-05): sleeve bore applied early, a pin boss united over it later filled the bore."""
    scene = bpy.context.scene
    guide = box_object("Late guide", 'GUIDE', (0, 700, 0), (30, 10, 10))
    bore = cylinders.add(bpy.context, 4.0, 20.0, "Late bore", scene.collection,
                         Matrix.Translation((0, 700, 0)) @ Matrix.Rotation(radians(90), 4, 'X'))
    sleeves.add_boolean(guide, bore, 'DIFFERENCE')
    assert guide_workshop.apply_stack(bpy.context, guide) == 1
    assert dict(guide[guide_workshop.APPLIED_DIFFERENCES]) == {bore.name: f"Trou {bore.name}"}

    def in_bore():
        """Points of the bore's axis inside the guide's material."""
        tree = guide_workshop.world_tree(guide)
        axis = [bore.matrix_world @ Vector((0, 0, z / 2)) for z in range(-19, 20)]
        return [p for p in axis if model_base.inside(tree, p)]

    assert not in_bore()
    far = box_object("Late far boss", 'OTHER', (12, 700, 8), (4, 4, 4))
    boss = box_object("Late boss", 'OTHER', (0, 708, 0), (8, 8, 8))    # over the bore's mouth
    for obj in (far, boss):
        sleeves.add_boolean(guide, obj, 'UNION')
    assert guide_workshop.redo_differences(guide) == [bore.name], "redone once, because the boss reaches it"
    assert guide_workshop.redo_differences(guide) == [], "already in the stack"
    guide_workshop.apply_stack(bpy.context, guide)
    assert not in_bore(), "the bore stays open through the boss"
    assert volume(guide) > 30 * 10 * 10, "the bosses were added"
    far2 = box_object("Late far 2", 'OTHER', (12, 700, -8), (4, 4, 4))
    sleeves.add_boolean(guide, far2, 'UNION')
    assert guide_workshop.redo_differences(guide) == [], "a union away from the bore leaves it alone"
    for obj in (guide, bore, far, boss, far2):
        bpy.data.objects.remove(obj)


def test_plane_cut():
    def evaluated_volume(obj):
        mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        bm = bmesh.new()
        bm.from_mesh(mesh)
        v = bm.calc_volume(signed=True)
        bm.free()
        obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
        return v

    guide = box_object("Trim guide", 'GUIDE', (0, 800, 0), (30, 10, 10))
    plane = trim.start_cut(bpy.context, guide, Vector((10, 800, 0)), Vector((0, 1, 0)), Vector((-1, 0, 0)))
    assert abs(evaluated_volume(guide) - 2500) < 1, "the smaller side (x > 10) goes, whatever the normal said"
    assert plane.show_in_front and trim.find_cut(guide)[0] == plane
    trim.flip_cut(guide)
    assert abs(evaluated_volume(guide) - 500) < 1, "flipped: the other side goes"
    plane.matrix_world.translation.x = 0
    assert abs(evaluated_volume(guide) - 1500) < 1, "the cut follows the plane"
    trim.cancel_cut(bpy.context, guide)
    assert not guide.modifiers and trim.find_cut(guide) == (None, None)
    assert not [o for o in bpy.data.objects if o.name.startswith(trim.plane_name(guide))], "helpers removed"
    trim.start_cut(bpy.context, guide, Vector((10, 800, 0)), Vector((0, 0, 1)), Vector((1, 0, 0)))
    assert trim.apply_cut(bpy.context, guide) is None
    assert not guide.modifiers and trim.is_closed(guide.data), "applied, still closed"
    assert abs(volume(guide) - 2500) < 1
    assert not [o for o in bpy.data.objects if o.name.startswith(trim.plane_name(guide))]
    # An open shell thickened by Solidify, a tube already waiting: the cut goes between them.
    shell = box_object("Trim shell", 'GUIDE', (0, 850, 0), (30, 10, 0.001))
    shell.modifiers.new("Solidify", 'SOLIDIFY')
    tube = box_object("Trim tube", 'OTHER', (14, 850, 0), (4, 4, 4))
    sleeves.add_boolean(shell, tube, 'UNION')
    trim.start_cut(bpy.context, shell, Vector((10, 850, 0)), Vector((0, 1, 0)), Vector((1, 0, 0)))
    assert [m.name for m in shell.modifiers] == ["Solidify", guide_workshop.TRIM_MODIFIER, f"Union {tube.name}"]
    guide_workshop.order_booleans(shell)
    assert shell.modifiers[1].name == guide_workshop.TRIM_MODIFIER, "the trim stays before the other Booleans"
    assert trim.apply_cut(bpy.context, shell) is None
    assert [m.name for m in shell.modifiers] == [f"Union {tube.name}"], "the tube stays live"
    for obj in (guide, shell, tube):
        bpy.data.objects.remove(obj)


def test_erase_and_fill():
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=10.0)
    for f in bm.faces:
        f.select = f.calc_center_median().z > 8      # a cap to remove
    kept = {tuple(round(c, 6) for c in v.co) for v in bm.verts if not all(f.select for f in v.link_faces)}
    holes, left_open = trim.erase_and_fill(bm)
    assert holes == 1 and left_open == 0
    assert all(e.is_manifold for e in bm.edges), "closed again"
    after = {tuple(round(c, 6) for c in v.co) for v in bm.verts}
    assert kept <= after, "the rest of the mesh, rim included, did not move"
    patch = [v.co for v in bm.verts if tuple(round(c, 6) for c in v.co) not in kept]
    assert len(patch) > 3, "the patch is as fine as the rim"
    assert all(7.0 < co.z < 9.5 and co.length < 10 for co in patch), "a smooth membrane on the rim"
    assert bm.calc_volume(signed=True) > 0, "faces of the patch point outwards like the rest"
    bm.free()


def test_zones_by_angle_and_mask():
    box = box_object("Angle box", 'OTHER', (0, 400, 0), (10, 10, 10))
    bm = bmesh.new()
    bm.from_mesh(box.data)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=3, use_grid_fill=True)   # flat faces next to each other
    bm.to_mesh(box.data)
    bm.free()
    mesh = box.data
    assert guide_workshop.zones_by_angle_of(mesh, radians(20)) == 6, "a cube's 90 degree creases make 6 zones"
    assert guide_workshop.zones_by_angle_of(mesh, radians(100)) == 1, "no fold sharper than 100 degrees"
    guide_workshop.zones_by_angle_of(mesh, radians(20))
    sets = guide_workshop.face_sets(mesh)
    top = np.array([p.normal.z > 0.9 for p in mesh.polygons])
    assert len(set(sets[top])) == 1, "one zone per face of the cube"
    guide_workshop.mask_faces(mesh, sets == sets[top][0], 1.0)
    z = np.array([v.co.z for v in mesh.vertices])
    mask = guide_workshop.read_mask(mesh)
    assert np.all(mask[z > 4.99] == 1) and np.all(mask[z < 4.99] == 0), "clicked zone masked, nothing else"
    guide_workshop.mask_faces(mesh, sets == sets[top][0], 0.0)
    assert not guide_workshop.read_mask(mesh).any(), "Ctrl + click unmasks"
    bpy.data.objects.remove(box)


def open_scan(name, bm):
    """A scan object from a bmesh (freed), role SCAN."""
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.omfs.role = 'SCAN'
    return obj


def model_vertices_on_scan(model, scan):
    """How many of the model's vertices sit exactly on a vertex of the scan."""
    scan_points = {tuple(v.co) for v in scan.data.vertices}
    return sum(tuple(v.co) in scan_points for v in model.data.vertices)


def assert_base_faces_down(model, up):
    """Every triangle of the flat base looks away from the teeth. A reversed one is part of a sheet without
    thickness folded over the base: the mesh is still closed, so the open edges check can't see it."""
    co = registration.vertex_coords(model)
    up = np.array(up)
    on_base = co @ up < (co @ up).min() + 1e-3
    base = [p for p in model.data.polygons if all(on_base[list(p.vertices)])]
    assert base, "the model has a flat base"
    reversed_faces = [p.index for p in base if np.array(p.normal) @ up >= 0]
    assert not reversed_faces, f"{len(reversed_faces)} of {len(base)} base triangles face the wrong way"


def test_model_base_plate_triangles():
    """The base's outline is filled exactly, whichever way it turns; a crossed outline is refused."""
    angles = np.linspace(0, np.pi, 120)
    ring = [np.stack((r * np.cos(angles), r * np.sin(angles)), 1) for r in (30, 18)]
    u_shape = np.concatenate((ring[0], ring[1][::-1]))                # a horseshoe seen from below
    for outline, sign in ((u_shape, 1), (u_shape[::-1].copy(), -1)):
        tris = np.array(model_base.plate_triangles(outline))
        areas = model_base.signed_area(*(outline[tris[:, k]] for k in range(3)))
        assert len(tris) == len(outline) - 2 and np.all(areas * sign > 0), "no triangle reversed"
    bow_tie = np.array([(0, 0), (10, 10), (10, 0), (0, 10)], float)
    assert model_base.plate_triangles(bow_tie) is None, "a crossed outline can't be filled"


def test_model_base_horseshoe():
    scene = bpy.context.scene
    verts, tris = make_test_case.arch_tube(arch_radius=25, tube_radius=4, z=0)
    bm = bmesh.new()
    for co in verts:
        bm.verts.new(co)
    bm.verts.ensure_lookup_table()
    for tri in tris:
        bm.faces.new([bm.verts[i] for i in tri])
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().z < -2], context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    scan = open_scan("Horseshoe scan", bm)
    settings = scene.omfs_model
    settings.scan = scan
    settings.teeth_band = 3.0                     # the crown: the top 3 mm of the tube
    assert bpy.ops.omfs.make_model() == {'FINISHED'}
    model = model_base.model_of(scene, scan)
    report = model_base.last_report(model)
    assert not report["palate"] and report["bar"] is not None, report
    assert report["open_edges"] == 0, "the model is closed"
    assert_base_faces_down(model, report["up_vector"])
    assert report["protected_removed"] == 0 and report["protected_edge"] == 0, report
    assert model_vertices_on_scan(model, scan) == report["kept"], "kept vertices of the scan never move"
    z = np.array([v.co.z for v in model.data.vertices])
    top = max(v.co.z for v in scan.data.vertices)
    assert abs(z.min() - (top - settings.height)) < 1e-4, "flat base at the height asked"
    assert model.modifiers["Barre de renfort"].object is not None
    assert report["bar_anchored"], "both ends of the bar are inside the model"
    assert report["pieces"] == 1, "the bar joins both sides into one solid"
    settings.use_bar = False                      # settings rebuild the model
    assert model_base.last_report(model)["bar"] is None and "Barre de renfort" not in model.modifiers
    bar = bpy.data.objects.get(f"Barre — {model.name}")
    assert bar is None, "no bar left behind"
    settings.use_bar = True
    # A setting whose base can't be filled: the old model stays, marked out of date until a rebuild works.
    fill, old_mesh = model_base.plate_triangles, model.data
    model_base.plate_triangles = lambda flat: None
    try:
        settings.height += 1
    finally:
        model_base.plate_triangles = fill
    assert "ne peut pas être fermée" in model_base.last_error(model) and model.data == old_mesh
    settings.height -= 1
    assert model_base.last_error(model) == "" and model.data != old_mesh, "rebuilt: up to date again"
    for obj in (model, bpy.data.objects[f"Barre — {model.name}"], scan):
        bpy.data.objects.remove(obj)


def horseshoe_scan(name, z, flip):
    """An open U-shaped arch scan: a half tube cut open on its base side (below, or above if flipped)."""
    verts, tris = make_test_case.arch_tube(arch_radius=25, tube_radius=4, z=z)
    bm = bmesh.new()
    for co in verts:
        bm.verts.new(co)
    bm.verts.ensure_lookup_table()
    for tri in tris:
        bm.faces.new([bm.verts[i] for i in tri])
    side = 1 if flip else -1
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if (f.calc_center_median().z - z) * side > 2], context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    return open_scan(name, bm)


def test_model_pins():
    scene = bpy.context.scene
    settings = scene.omfs_model
    settings.teeth_band = 3.0
    lower_scan = horseshoe_scan("Pins LowerJaw", 0, False)
    upper_scan = horseshoe_scan("Pins UpperJaw", 9, True)
    models = []
    for scan in (lower_scan, upper_scan):
        settings.scan = scan
        assert bpy.ops.omfs.make_model() == {'FINISHED'}
        models.append(model_base.model_of(scene, scan))
    lower, upper = models
    assert model_base.pin_models(scene) == (lower, upper), "found by name"
    point, up = pins.model_base_plane(lower)
    top = max(v.co.z for v in lower_scan.data.vertices)
    assert up.z > 0.99 and abs(point.z - (top - settings.height)) < 1e-3, (point, up)
    foot = point + Vector((0, -12, 0))                 # in the horseshoe's opening, near its middle
    site = pins.add_model_site(scene, lower, upper, foot)
    s = site.omfs_pin
    p = scene.omfs_pins
    assert s.kind == 'MODEL' and s.has_stem and pins.sites(scene, 'GUIDE') == []
    stop = site.matrix_world.translation
    assert abs((stop - point).dot(up) - (p.cone_length + p.floor)) < 1e-4, "the boss stands on the base plane"
    arm_start = Vector((0, 25, 9 + 4))                 # top of the upper model's front, facing up... any point
    assert pins.set_arm(scene, site, upper, arm_start, Vector((0, -1, 0))) is None
    dg = bpy.context.evaluated_depsgraph_get()
    for model in (lower, upper):
        bm = bmesh.new()
        bm.from_mesh(model.evaluated_get(dg).to_mesh())
        assert len(model_base.bmesh_pieces(bm)) == 1, f"{model.name}: the pin parts join it into one solid"
        assert all(e.is_manifold for e in bm.edges), model.name
        bm.free()
    for kind in ("bossage", "logement", "tige", "mâle", "bras"):
        assert bpy.data.objects.get(pins.part_name(site, kind)) is not None, kind
    # Printed too tight, stacks already applied: a wider clearance still widens the bore.
    for model in (lower, upper):
        guide_workshop.apply_stack(bpy.context, model)
    axis = site.matrix_world.to_3x3() @ Vector((0, 0, 1))
    probe = stop - axis + axis.orthogonal().normalized() * (p.base_diameter / 2 + p.clearance + 0.05)
    assert model_base.inside(guide_workshop.world_tree(lower), probe), "in the boss, just past the bore"
    default = p.clearance
    p.clearance = default + 0.25
    guide_workshop.apply_stack(bpy.context, lower)
    assert not model_base.inside(guide_workshop.world_tree(lower), probe), "the bore is wider"
    assert trim.is_closed(lower.data), "and the model still closed"
    p.clearance = default
    pins.remove_site(site)
    assert not any(m.type == 'BOOLEAN' and m.name.startswith("Pin modèle") for m in lower.modifiers)
    settings.teeth_band = params.MODEL_TEETH_BAND
    for obj in [o for o in bpy.data.objects if o.name.startswith("Barre —")] + [lower, upper, lower_scan, upper_scan]:
        bpy.data.objects.remove(obj)


def test_model_base_keeps_the_palate():
    scene = bpy.context.scene
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=20)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().z < 0], context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    scan = open_scan("Palate scan", bm)
    settings = scene.omfs_model
    settings.scan = scan
    settings.height = 10.0                        # less than the dome: must be overridden
    settings.flip = False
    assert bpy.ops.omfs.make_model() == {'FINISHED'}
    model = model_base.model_of(scene, scan)
    report = model_base.last_report(model)
    assert report["palate"] and report["bar"] is None, report
    assert report["height"] >= 20 + params.MODEL_UNDER_PALATE - 1e-3, "the base goes under the whole palate"
    assert report["open_edges"] == 0
    assert_base_faces_down(model, report["up_vector"])
    assert model_vertices_on_scan(model, scan) == report["kept"]
    settings.height = params.MODEL_HEIGHT
    for obj in (model, scan):
        bpy.data.objects.remove(obj)


def u_arch_scan(name):
    """Open scan: a U-shaped ridge of teeth (top, h = 0), a palate 14 mm deep inside the U, the vestibule
    dropping outside. Returns (scan, depth of each vertex below the ridge, inside the U)."""
    bm = bmesh.new()
    curve = np.array([(22 * np.cos(t), 20 * np.sin(t) - 2) for t in np.linspace(0, np.pi, 200)]
                     + [(s * 22, y) for s in (-1, 1) for y in np.linspace(-2, -25, 50)])
    for x in np.arange(-35, 35.01, 0.5):
        for y in np.arange(-30, 30.01, 0.5):
            d = np.min(np.hypot(curve[:, 0] - x, curve[:, 1] - y))
            h = -0.2 * d if d <= 2 else -0.4 - 13.6 * min(1.0, (d - 2) / 6)
            bm.verts.new((x, y, h))
    bm.verts.ensure_lookup_table()
    nx, ny = len(np.arange(-35, 35.01, 0.5)), len(np.arange(-30, 30.01, 0.5))
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            bm.faces.new((bm.verts[a], bm.verts[a + ny], bm.verts[a + ny + 1], bm.verts[a + 1]))
    return open_scan(name, bm)


def test_model_base_upper_without_palate():
    """"Inclure le palais" off: the palate goes, the upper model is a horseshoe closed by the bar (8 mm)."""
    scene = bpy.context.scene
    scan = u_arch_scan("U arch scan")
    settings = scene.omfs_model
    settings.scan, settings.flip = scan, False
    assert abs(settings.bar_diameter - 8.0) < 1e-6 and params.MODEL_BAR_DIAMETER == 8.0, "bar doubled"
    co = registration.vertex_coords(scan)
    deep = (co[:, 2] < -12) & (np.abs(co[:, 0]) < 14) & (co[:, 1] > -20) & (co[:, 1] < 10)   # the palate's vault
    ridge = co[:, 2] > -0.2                                                    # the teeth
    reports = {}
    for include in (True, False):
        settings.include_palate = include
        assert bpy.ops.omfs.make_model() == {'FINISHED'}
        model = model_base.model_of(scene, scan)
        reports[include] = report = model_base.last_report(model)
        assert report["open_edges"] == 0, report
        assert_base_faces_down(model, report["up_vector"])
        present = {tuple(np.round(p, 4)) for p in registration.vertex_coords(model)}
        assert all(tuple(np.round(p, 4)) in present for p in co[ridge]), "every tooth vertex kept"
        vault = sum(tuple(np.round(p, 4)) in present for p in co[deep])
        if include:
            assert report["palate"] and report["bar"] is None and vault == deep.sum(), (report, vault)
        else:
            assert not report["palate"] and report["palate_removed"], report
            assert vault == 0, f"{vault} palate vertices left"
            assert report["bar"] is not None, "closed by the bar, like the lower"
            assert abs(report["height"] - settings.height) < 1e-6, "the base is the set height, not under a palate"
    settings.include_palate = True
    for obj in [o for o in bpy.data.objects if o.name.startswith("Barre —")] + [model_base.model_of(scene, scan), scan]:
        bpy.data.objects.remove(obj)


def test_bite_check():
    scene = bpy.context.scene

    def surface(name, z):
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=60, y_segments=30, size=1.0)
        for v in bm.verts:
            x, y = v.co.x * 20, v.co.y * 10                # 40 x 20 mm
            v.co = (x, y, z + np.sin(x * 0.7) * np.cos(y * 0.9) + 0.3 * np.sin(x * 0.23 + y))   # cusps
        return open_scan(name, bm)

    upper = surface("Test UpperJaw", 1.0)
    lower = surface("Test LowerJaw", -1.0)
    bm = bmesh.new()                        # the bite: a strip of each arch, captured together
    for arch in (upper, lower):
        part = bmesh.new()
        part.from_mesh(arch.data)
        bmesh.ops.delete(part, geom=[f for f in part.faces if not -15 < f.calc_center_median().x < 0],
                         context='FACES')
        mesh = bpy.data.meshes.new("part")
        part.to_mesh(mesh)
        part.free()
        bm.from_mesh(mesh)
        bpy.data.meshes.remove(mesh)
    bite = open_scan("Test BiteScan", bm)
    bite.matrix_world = Matrix.Translation((40, -30, 25)) @ Matrix.Rotation(radians(70), 4, Vector((1, 2, 3)))
    bite_data = [tuple(v.co) for v in bite.data.vertices]
    settings = scene.omfs_model
    settings.bite, settings.upper, settings.lower = bite, upper, lower
    assert bpy.ops.omfs.check_bite() == {'FINISHED'}
    result = model_base.last_bite(scene)
    assert result["ok"], f"the bite's shape fits wherever the bite object sits: {result}"
    assert result["gap"] < 0.05, result
    assert not model_base.bite_stale(scene, result)
    assert [tuple(v.co) for v in bite.data.vertices] == bite_data, "the bite's mesh is never changed"
    lower.location.z -= 1.0                 # the arches no longer in the bite's occlusion
    bpy.context.view_layer.update()
    assert model_base.bite_stale(scene, result), "moving an arch makes the check stale"
    bpy.ops.omfs.check_bite()
    result = model_base.last_bite(scene)
    assert not result["ok"], result
    settings.bite = settings.upper = settings.lower = None
    del scene["omfs_bite_check"]
    for obj in (bpy.data.objects[f"{bite.name} (recalé, contrôle)"], bite, upper, lower):
        bpy.data.objects.remove(obj)


def test_up_axis_from_the_arches():
    """No reference frame: up comes from the arches, whatever file axis the scanner used (case1: Y)."""
    scene = bpy.data.scenes.new("No frame")              # earlier tests left a frame in the main scene
    props = scene.omfs_splint
    upper, lower = tube_scan("Up upper", 9), tube_scan("Up lower", -9)
    turn = Matrix.Rotation(radians(-90), 4, 'X')        # the occlusal axis becomes the file's Y
    for obj in (upper, lower):
        obj.matrix_world = turn @ obj.matrix_world
        scene.collection.objects.link(obj)
    props.kind, props.upper, props.lower = 'FINAL', upper, lower
    assert reference_frame.find_frame(scene) is None
    up = splint.up_axis(scene)
    assert up.dot(turn.to_3x3() @ Vector((0, 0, 1))) > 0.99, up
    # A cap on one open scan: up points at its teeth, away from its open border.
    bm = bmesh.new()
    bm.from_mesh(lower.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().z < -9], context='FACES')
    bm.to_mesh(lower.data)
    bm.free()
    props.kind, props.cap_arch = 'CHAPE', lower
    up = splint.up_axis(scene)
    assert up.dot(turn.to_3x3() @ Vector((0, 0, 1))) > 0.99, f"teeth side of an open scan: {up}"
    for obj in (upper, lower):
        bpy.data.objects.remove(obj)
    bpy.data.scenes.remove(scene)


def test_arch_curve():
    scene = bpy.context.scene
    reference_frame.build(scene, FRAME_POINTS)       # up = world Z
    lower = box_object("Lower arch scan", 'SCAN', (0, -400, -5), (60, 50, 10))   # occlusal surface z = 0
    upper = box_object("Upper arch scan", 'SCAN', (0, -400, 9), (60, 50, 10))    # occlusal surface z = 4
    bpy.context.view_layer.update()
    props = scene.omfs_splint
    props.kind, props.upper, props.lower, props.centre = 'FINAL', upper, lower, True
    assert splint.arches(scene) == [upper, lower]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    clicks = [(-25, -390, 0), (-15, -410, 0), (0, -420, 4), (15, -410, 0), (25, -390, 0)]   # on either arch
    for c in clicks:
        placed = splint.add_point(scene, Vector(c), depsgraph)
        assert abs(placed.z - 2.0) < 1e-4, f"halfway between the arches: {placed}"
    curve = splint.find_curve(scene)
    points = splint.curve_points(curve)
    assert len(points) == 5 and curve.omfs.role == 'ARCH'
    assert all((p - Vector((c[0], c[1], 2.0))).length < 1e-4 for p, c in zip(points, clicks)), "through each click"
    chord = sum(((points[i + 1] - points[i]).length for i in range(4)))
    assert splint.curve_length(curve) >= chord - 1e-3
    splint.remove_last_point(scene)
    assert len(splint.curve_points(curve)) == 4

    props.kind, props.cap_arch = 'CHAPE', lower      # a cap: points stay on the surface clicked
    assert splint.arches(scene) == [lower]
    assert abs(splint.add_point(scene, Vector((0, -400, 0)), depsgraph).z) < 1e-6
    bpy.ops.omfs.arch_curve_clear()
    assert splint.find_curve(scene) is None
    for obj in (lower, upper):
        bpy.data.objects.remove(obj)


def tube_scan(name, z, segments=48):
    verts, tris = make_test_case.arch_tube(arch_radius=45, tube_radius=5, z=z, segments=segments)   # crown 10 mm wide, 16 high
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], tris)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.omfs.role = 'SCAN'
    obj.location.y = 500
    return obj


def cover(scene, upper, lower, top=12.0, bottom=6.0, angles=(20, 90, 160)):
    """Splint coverage points on the tubes' buccal side: the top surface at `top`, the bottom at `bottom`."""
    for obj in splint.coverage_points(scene):
        bpy.data.objects.remove(obj)
    for a in angles:
        u = radians(a)
        for arch, z, side in ((upper, top, 'U'), (lower, bottom, 'L')):
            splint.add_coverage_point(scene, arch, Vector((50 * np.cos(u), 500 + 50 * np.sin(u), z)), side)
    bpy.context.view_layer.update()


def test_splint_limit_drawing():
    """The tube drawn between the splint's points lies on the teeth's buccal side, whatever the clicking order; the cap's
    line stays over its curve and never sinks into the teeth."""
    scene = bpy.context.scene
    props = scene.omfs_splint
    upper, lower = tube_scan("Limit upper", 12.0, 96), tube_scan("Limit lower", 0.0, 96)
    bpy.context.view_layer.update()
    props.kind, props.upper, props.lower = 'FINAL', upper, lower
    depsgraph = bpy.context.evaluated_depsgraph_get
    cover(scene, upper, lower, angles=(90,))
    assert splint.limit_line(scene, 'U', depsgraph()) is None, "one point: no line yet"
    cover(scene, upper, lower, angles=(90, 160, 20, 55))
    for side, z in (('U', 12.0), ('L', 6.0)):
        points = [np.array(o.matrix_world.translation) for o in splint.coverage_points(scene, side)]
        line = splint.limit_line(scene, side, depsgraph())
        angles = np.degrees(np.arctan2(line[:, 1] - 500, line[:, 0]))
        assert (np.diff(angles) > 0).all() or (np.diff(angles) < 0).all(), "from one end to the other, never backwards"
        assert all(np.linalg.norm(line - p, axis=1).min() < 0.5 for p in points), "through every point"
        assert np.abs(line[:, 2] - z).max() < 0.05, "at the height of the points"
    r = np.linalg.norm(splint.limit_line(scene, 'U', depsgraph())[:, :2] - (0, 500), axis=1)
    assert np.abs(r - 50).max() < 0.3, f"on the buccal surface: {r.min():.2f} to {r.max():.2f}"
    verts, normals, tris = point_balls.tube(splint.limit_line(scene, 'U', depsgraph()), 0.4)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0) and tris.max() == len(verts) - 1

    first = splint.coverage_points(scene, 'U')[0]            # a point slid along its tooth: the line follows
    first.matrix_world = Matrix.Translation((0, 550, 14.0))
    bpy.context.view_layer.update()
    assert splint.limit_line(scene, 'U', depsgraph())[:, 2].max() > 13.5

    props.kind, props.cap_arch = 'CHAPE', lower
    for a in (150, 90, 30):
        splint.add_point(scene, Vector((45 * np.cos(radians(a)), 500 + 45 * np.sin(radians(a)), 3.0)), depsgraph())
    curve = splint.find_curve(scene)
    line, points = splint.cap_line(scene, curve, depsgraph())
    off = np.linalg.norm(line[:, :2] - (0, 500), axis=1) - 45
    crown = 8 * np.sqrt(1 - (off / 5) ** 2)                  # the tube's top there
    assert len(points) == 3 and (line[:, 2] - crown).min() > -0.3, f"in the crowns: {(line[:, 2] - crown).min():.2f}"
    bpy.ops.omfs.arch_curve_clear()
    for obj in splint.all_points(scene) + [upper, lower]:
        bpy.data.objects.remove(obj)


def test_splint_arch_sources():
    """Splint and cap on any dental STL or on the plan's teeth, whole or cut into segments (surgeon, 2026-12-21)."""
    from omfs_planner import bony_segments
    scene = bpy.context.scene
    reference_frame.build(scene, FRAME_POINTS)
    kept = {o.name for o in scene.objects}
    renamed = [o for o in scene.objects if o.omfs.role == 'TEETH']
    for obj in renamed:
        obj.omfs.role = 'OTHER'
    lower, upper = tube_scan("Arch bas", 0, 480), tube_scan("Arch haut", 18, 480)
    lower.omfs.role, upper.omfs.role = 'OTHER', 'TEETH'
    bpy.context.view_layer.update()
    props = scene.omfs_splint
    props.kind, props.upper, props.lower = 'FINAL', upper, lower
    assert splint.arches(scene) == [upper, lower], "never a choice silently ignored"
    cover(scene, upper, lower)
    props.imprint = False
    depsgraph = bpy.context.evaluated_depsgraph_get()

    def built():
        blank = splint.build_blank(scene, bpy.context.evaluated_depsgraph_get())
        assert not isinstance(blank, str), blank
        return np.array([tuple(v.co) for v in blank.data.vertices])
    props.imprint = True
    whole = built()
    upper.hide_set(True)
    splint._trees.clear()
    assert np.allclose(built(), whole, atol=1e-3), "a hidden arch is read too"

    # the same upper teeth in two pieces: one arch, the same splint
    pieces = []
    for number, left in ((1, False), (2, True)):
        mesh = upper.data.copy()
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if (f.calc_center_median().x > 0) != left], context='FACES')
        bm.to_mesh(mesh)
        bm.free()
        piece = bpy.data.objects.new(f"Arch haut segment {number}", mesh)
        scene.collection.objects.link(piece)
        piece.matrix_world = upper.matrix_world
        piece.omfs.role, piece.omfs.made_by = 'TEETH', bony_segments.MADE_BY
        pieces.append(piece)
    bpy.context.view_layer.update()
    assert bpy.ops.omfs.arch_from_scene(slot='upper', jaw='UPPER') == {'FINISHED'}
    assert props.upper == pieces[0] and splint.upper_pieces(scene) == pieces
    assert not splint.coverage_points(scene, 'U') and len(splint.other_points(scene)) == 3, "points stay on their arch"
    bpy.ops.omfs.remove_splint_point(others=True)
    assert not splint.other_points(scene) and len(splint.coverage_points(scene, 'L')) == 3
    for a in (20, 90, 160):
        u = radians(a)
        splint.add_coverage_point(scene, pieces[int(a < 90)], Vector((50 * np.cos(u), 500 + 50 * np.sin(u), 12.0)), 'U')
    cut = built()                                    # the vertices doubled along the cut shift the grid a little
    tree = KDTree(len(cut))
    for i, co in enumerate(cut):
        tree.insert(co, i)
    tree.balance()
    gap, at = max((tree.find(co)[2], tuple(co)) for co in whole[::50])
    print(f"cut arch: {gap:.3f} mm from the whole one, at {at}")
    assert gap < 0.2, "a cut arch gives the same splint"
    pieces[1].location.z += 1.0
    bpy.context.view_layer.update()
    assert splint.blank_stale(scene, splint.find_blank(scene)), "a moved segment asks for an update"

    props.kind = 'CHAPE'
    assert bpy.ops.omfs.arch_from_scene(slot='cap_arch', jaw='UPPER') == {'FINISHED'}
    assert splint.arches(scene) == pieces
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "arcade.stl"
        verts, tris = make_test_case.arch_tube(arch_radius=45, tube_radius=5, z=0)
        make_test_case.write_stl(path, verts, tris)
        assert bpy.ops.omfs.arch_from_file(filepath=str(path), slot='cap_arch') == {'FINISHED'}
    assert props.cap_arch.name.startswith("arcade") and props.cap_arch.omfs.role == 'SCAN'
    frame = reference_frame.find_frame(scene)
    if frame is not None:                            # without a frame: raw CBCT teeth lie on the patient's axes
        frame.omfs.role = 'OTHER'
        props.cap_arch = pieces[0]
        assert_close(splint.up_axis(scene), Vector((0, 0, 1)), "patient up")
        frame.omfs.role = 'REFERENCE'
    props.kind, props.upper, props.lower, props.cap_arch, props.imprint = 'FINAL', None, None, None, False
    for obj in renamed:
        obj.omfs.role = 'TEETH'
    for obj in [o for o in scene.objects if o.name not in kept]:
        bpy.data.objects.remove(obj)


def test_splint_blank():
    scene = bpy.context.scene
    reference_frame.build(scene, FRAME_POINTS)       # up = world Z
    lower, upper = tube_scan("Lower tube", 0), tube_scan("Upper tube", 18)   # 2 mm gap: bite at z = 9
    bpy.context.view_layer.update()
    props = scene.omfs_splint
    props.kind, props.upper, props.lower = 'FINAL', upper, lower
    props.edge_round = props.splint_edge_round = 0.0   # sharp: flat faces measured exactly (rim tested below)
    bpy.ops.omfs.arch_curve_clear()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    assert "point" in splint.build_blank(scene, depsgraph), "no coverage point yet: refused"
    cover(scene, upper, lower)                       # covers the upper teeth up to z 12, the lower down to 6
    points = splint.coverage_points(scene)
    assert len(points) == 6 and points[0].parent is upper and all(p.omfs.role == 'MARKER' for p in points)

    blank = splint.build_blank(scene, depsgraph)
    assert not isinstance(blank, str), blank
    mesh = blank.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    assert all(e.is_manifold for e in bm.edges) and bm.calc_volume() > 0, "closed, outward normals"
    bm.free()
    # Crown band z 6 to 12. The 16-sided tubes have a vertex ring at 67.5 degrees in that band (z 7.4),
    # 5 * cos(67.5) = 1.91 mm off their axis: plus the splint's clearances, 0.5 buccal and 2.0 lingual.
    info = splint.blank_info(blank)
    expected = 2 * 5 * np.cos(radians(67.5)) + params.SPLINT_BUCCAL_CLEARANCE + params.SPLINT_LINGUAL_CLEARANCE
    assert abs(info["width_min"] - expected) < 0.3 and info["width_max"] < expected + 0.8, (info, expected)   # max: the tube's open ends
    n = len(mesh.vertices) // 2
    z = np.array([v.co.z for v in mesh.vertices])
    assert np.allclose(z[:n], 12, atol=1e-3) and np.allclose(z[n:], 6, atol=1e-3), "the surfaces through the points"
    assert 125 < info["length"] < 150, f"an automatic arch, end to end of the half torus (141 mm): {info['length']}"
    line = splint.centreline(scene, depsgraph, 1.0)
    r = np.hypot(line[0][:, 0], line[0][:, 1] - 500)
    assert np.abs(r[5:-5] - 45).max() < 1.5, "the centre line runs in the middle of the crowns"

    props.splint_buccal_margin = 4.0                 # only the buccal side grows, live
    assert abs(splint.blank_info(blank)["width_min"] - (expected + 4.0 - params.SPLINT_BUCCAL_CLEARANCE)) < 0.3
    assert not splint.blank_stale(scene, blank)
    up = splint.coverage_points(scene, 'U')[1]       # the front upper point raised 2 mm: a surface, not a slab
    up.matrix_world = Matrix.Translation(up.matrix_world.translation + Vector((0, 0, 2)))
    bpy.context.view_layer.update()
    assert splint.blank_stale(scene, blank), "a moved point asks for an update"
    splint.build_blank(scene, depsgraph)
    co = np.array([tuple(v.co) for v in blank.data.vertices])[:n if len(blank.data.vertices) // 2 == n else None]
    top = np.array([tuple(v.co) for v in blank.data.vertices])[:len(blank.data.vertices) // 2]
    front = top[top[:, 1] > 540][:, 2].max()
    side = top[top[:, 1] < 510][:, 2].max()
    assert front > 13.5 and abs(side - 12) < 0.3, (front, side)
    props.splint_buccal_margin = params.SPLINT_BUCCAL_CLEARANCE

    props.kind, props.cap_arch = 'CHAPE', lower      # a cap: unchanged, on its clicked curve
    bpy.ops.omfs.arch_curve_clear()
    for a in (10, 50, 90, 130, 170):
        u = radians(a)
        splint.add_point(scene, Vector((45 * np.cos(u), 500 + 45 * np.sin(u), 8)), depsgraph)
    assert splint.find_blank(scene) == blank and splint.build_blank(scene, depsgraph) == blank
    z = [v.co.z for v in blank.data.vertices]
    assert abs(min(z) - (8 - params.SPLINT_CAP_DEPTH)) < 1e-3 and abs(max(z) - 11) < 1e-3, \
        "0.8 mm down onto the teeth, 3 mm above"
    curve_length = splint.curve_length(splint.find_curve(scene))
    assert abs(splint.blank_info(blank)["length"] - curve_length) < 0.5, "the cap stops at the ends of its curve"
    bpy.ops.omfs.remove_splint_point(name="")
    assert not splint.coverage_points(scene)
    for obj in (lower, upper, blank):
        bpy.data.objects.remove(obj)
    bpy.ops.omfs.arch_curve_clear()



def test_splint_reaches_the_last_coverage_points():
    """The splint's ends go to the most distal coverage points (plus SPLINT_POINT_END), even where the crowns
    near the mean bite height are only the front teeth (surgeon, 2026-12-14: bite higher at the molars, a
    splint ending at the canines); never past the crowns."""
    angles = np.linspace(0, np.pi, 400)
    arch = np.stack((45 * np.cos(angles), 45 * np.sin(angles)), 1)     # crowns: a half circle, 141 mm
    front = arch[(angles > np.radians(60)) & (angles < np.radians(120))]  # near the mean bite: the front only
    reach = np.stack((45 * np.cos(np.radians([20, 160])), 45 * np.sin(np.radians([20, 160]))), 1)
    line = splint.centre_on_crowns(arch.copy(), arch, [front, front], 1.0)
    short = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
    line = splint.centre_on_crowns(arch.copy(), arch, [front, front], 1.0, must_reach=reach)
    long = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
    expected = 45 * np.radians(140) + 2 * params.SPLINT_POINT_END
    assert short < 55 and abs(long - expected) < 3, (short, long, expected)
    far = np.stack((45 * np.cos(np.radians([1, 179])), 45 * np.sin(np.radians([1, 179]))), 1)
    line = splint.centre_on_crowns(arch.copy(), arch, [front, front], 1.0, must_reach=far)
    assert np.linalg.norm(np.diff(line, axis=0), axis=1).sum() < 45 * np.pi + 1, "never past the crowns"


def test_splint_imprint():
    scene = bpy.context.scene
    reference_frame.build(scene, FRAME_POINTS)       # up = world Z
    lower, upper = tube_scan("Lower tube", 0), tube_scan("Upper tube", 18)   # lower top z 8, upper bottom z 10
    bpy.context.view_layer.update()
    props = scene.omfs_splint
    props.kind, props.upper, props.lower = 'FINAL', upper, lower
    props.edge_round = props.splint_edge_round = 0.0
    bpy.ops.omfs.arch_curve_clear()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    def click(z):
        for a in (10, 50, 90, 130, 170):
            u = radians(a)
            splint.add_point(scene, Vector((45 * np.cos(u), 500 + 45 * np.sin(u), z)), depsgraph)

    def faces(blank):
        n = len(blank.data.vertices) // 2
        z = np.array([v.co.z for v in blank.data.vertices])
        return z[:n], z[n:]

    cover(scene, upper, lower)
    props.imprint = True
    blank = splint.build_blank(scene, depsgraph)
    top, bottom = faces(blank)
    gap = params.SPLINT_CLEARANCE
    assert abs(bottom.max() - (8 + gap)) < 0.02 and abs(top.min() - (10 - gap)) < 0.02, (bottom.max(), top.min())
    assert abs(bottom.min() - 6) < 1e-3 and abs(top.max() - 12) < 1e-3, "flat where no tooth is met"
    bm = bmesh.new()
    bm.from_mesh(blank.data)
    assert all(e.is_manifold for e in bm.edges) and bm.calc_volume() > 0
    bm.free()
    info = splint.blank_info(blank)
    assert info["contact_area"] == 0 and abs(info["thinnest"] - (2 - 2 * gap)) < 0.05, info

    upper.location.z = -2.5                          # arches overlapping by 0.5 mm: holes at the contacts
    bpy.context.view_layer.update()
    blank = splint.build_blank(scene, depsgraph)
    top, bottom = faces(blank)
    assert (top >= bottom - 1e-6).all() and splint.blank_info(blank)["contact_area"] > 0

    solid = splint.solidify(scene)                   # frozen into its own object, holes at the contacts
    assert not isinstance(solid, str), solid
    assert solid != blank and blank.hide_get() and splint.find_solids(scene) == [solid]
    info = splint.blank_info(solid)
    assert info["welded"] > 0 and info["open_edges"] == 0, info
    assert len(solid.data.vertices) < len(blank.data.vertices), "the contact patches are gone"
    bm = bmesh.new()
    bm.from_mesh(solid.data)
    assert bm.calc_volume() > 0
    bm.free()
    count = len(solid.data.vertices)
    props.splint_buccal_margin = 3.0                 # the settings no longer touch the solid
    assert len(solid.data.vertices) == count and len(blank.data.vertices) != count
    props.splint_buccal_margin = params.SPLINT_BUCCAL_CLEARANCE
    bpy.data.objects.remove(solid)
    blank.hide_set(False)

    upper.location.z = 0
    props.kind, props.cap_arch = 'CHAPE', upper      # a cap hanging under the upper arch
    bpy.ops.omfs.arch_curve_clear()
    click(10)
    bpy.context.view_layer.update()
    assert splint.cap_on_upper(scene)
    blank = splint.build_blank(scene, depsgraph)
    top, bottom = faces(blank)
    assert abs(top.max() - (10 + params.SPLINT_CAP_DEPTH)) < 1e-3 and abs(bottom.min() - 7) < 1e-3
    assert abs(top.min() - (10 - gap)) < 0.02 and abs(bottom.max() - 7) < 1e-3, "only the top is pressed"
    props.imprint = False

    # The clearance is a rolled ball: a vertical tooth wall (cols 0-9 at 1 mm, nothing beyond) is
    # cleared sideways too, and the step down happens outside the tooth.
    step = np.where(np.arange(14) < 10, 1.0, -np.inf)[None, :].repeat(5, axis=0)
    out = splint.dilate(step, 0.1, 0.1, 0.05, np.full(5, 0.05))[2]
    assert np.allclose(out[:10], 1.1) and abs(out[10] - (1 + 0.1 * np.sqrt(0.75))) < 1e-9
    assert abs(out[11] - 1.0) < 1e-9 and np.isneginf(out[12])
    bpy.ops.omfs.remove_splint_point(name="")
    for obj in (lower, upper, blank):
        bpy.data.objects.remove(obj)
    bpy.ops.omfs.arch_curve_clear()


def test_splint_rounded_rim_and_wire_holes():
    """Rounded rim on the blank; wire holes only in the buccal flange, never on the teeth, one Boolean."""
    scene = bpy.context.scene
    reference_frame.build(scene, FRAME_POINTS)       # up = world Z
    lower, upper = tube_scan("Lower tube", 0), tube_scan("Upper tube", 18)   # bite at z = 9
    bpy.context.view_layer.update()
    props = scene.omfs_splint
    props.kind, props.upper, props.lower = 'FINAL', upper, lower
    props.splint_edge_round, props.splint_buccal_margin, props.imprint = 1.0, 6.0, True
    bpy.ops.omfs.arch_curve_clear()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    cover(scene, upper, lower)
    blank = splint.build_blank(scene, depsgraph)
    n = len(blank.data.vertices) // 2
    z = np.array([v.co.z for v in blank.data.vertices])
    assert abs(z[:n].max() - 12) < 1e-3 and abs(z[:n].min() - (10 - params.SPLINT_CLEARANCE)) < 0.02
    rim = z[0]                                        # first row, lingual edge: a corner of the outline
    assert abs(rim - 11) < 1e-3 and abs(z[n] - 7) < 1e-3, (rim, z[n])   # 1 mm down / up at the very edge
    bm = bmesh.new()
    bm.from_mesh(blank.data)
    assert all(e.is_manifold for e in bm.edges) and bm.calc_volume() > 0
    volume = bm.calc_volume()
    bm.free()

    flange = splint_holes.Flange(scene, blank, depsgraph)
    need = params.SPLINT_WIRE_HOLE_DIAMETER / 2 + params.SPLINT_WIRE_HOLE_TEETH_GAP
    _c, error = flange.place(Vector((0, 543, 9)), params.SPLINT_WIRE_HOLE_DIAMETER)       # lingual of the curve
    assert error and "lingual" in error
    hole, error = splint_holes.place_hole(scene, blank, Vector((0, 545.5, 9)), params.SPLINT_WIRE_HOLE_DIAMETER,
                                          depsgraph)                                       # on the teeth: pushed
    assert error is None, error
    centre = hole.matrix_world.translation
    assert centre.y > 545.5 and flange.teeth_distance(np.array(centre)) >= need - 1e-6
    assert abs(centre.z - 9) < 1e-3 and (hole.matrix_world.col[2].xyz - Vector((0, 0, 1))).length < 1e-6
    for tube in (lower, upper):                       # across the axis, over the splint's height: clear
        co = np.array([tube.matrix_world @ v.co for v in tube.data.vertices])
        band = (co[:, 2] > 5.5) & (co[:, 2] < 12.5)
        assert np.hypot(co[band, 0] - centre.x, co[band, 1] - centre.y).min() >= need - 1e-6
    _h, error = splint_holes.place_hole(scene, blank, Vector((47 * np.cos(radians(60)), 500 + 47 * np.sin(radians(60)), 9)),
                                        params.SPLINT_WIRE_HOLE_DIAMETER, depsgraph)
    assert error is None, error
    mods = [m for m in blank.modifiers if m.type == 'BOOLEAN' and m.operand_type == 'COLLECTION']
    assert len(mods) == 1 and len(splint_holes.holes(scene)) == 2, "one Boolean for every hole"
    evaluated = blank.evaluated_get(bpy.context.evaluated_depsgraph_get())
    bm = bmesh.new()
    bm.from_mesh(evaluated.to_mesh())
    evaluated.to_mesh_clear()
    expected = 2 * np.pi * (params.SPLINT_WIRE_HOLE_DIAMETER / 2) ** 2 * 6      # two holes through 6 mm
    assert all(e.is_manifold for e in bm.edges) and abs((volume - bm.calc_volume()) - expected) < 0.25 * expected
    bm.free()
    props.wire_hole_diameter = 2.0                    # every hole follows
    assert all(abs(max(v.co.x for v in h.data.vertices) - 1.0) < 1e-4 for h in splint_holes.holes(scene))

    props.splint_buccal_margin = 1.0                  # flange too narrow: refused, never on the teeth
    blank = splint.build_blank(scene, depsgraph)
    _c, error = splint_holes.Flange(scene, blank, depsgraph).place(Vector((0, 546, 9)), 1.5)
    assert error and "bord" in error, error
    bpy.ops.omfs.remove_wire_hole()
    assert not splint_holes.holes(scene)
    props.wire_hole_diameter = params.SPLINT_WIRE_HOLE_DIAMETER
    props.splint_buccal_margin, props.imprint = params.SPLINT_BUCCAL_CLEARANCE, False
    props.edge_round, props.splint_edge_round = params.SPLINT_EDGE_ROUND, params.SPLINT_SPLINT_EDGE_ROUND
    bpy.ops.omfs.remove_splint_point(name="")
    for obj in (lower, upper, blank):
        bpy.data.objects.remove(obj)
    bpy.ops.omfs.arch_curve_clear()


def test_splint_text_and_checks():
    scene = bpy.context.scene
    reference_frame.build(scene, FRAME_POINTS)       # up = world Z
    lower, upper = tube_scan("Lower tube", 0), tube_scan("Upper tube", 18)
    bpy.context.view_layer.update()
    props = scene.omfs_splint
    props.kind, props.upper, props.lower, props.imprint = 'FINAL', upper, lower, False
    bpy.ops.omfs.arch_curve_clear()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    cover(scene, upper, lower)
    blank = splint.build_blank(scene, depsgraph)     # flat top at z 12, bottom at 6

    def volume(obj):
        mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        bm = bmesh.new()
        bm.from_mesh(mesh)
        v = bm.calc_volume()
        bm.free()
        return v

    before = volume(blank)
    settings = scene.omfs_text_next
    settings.text, settings.height, settings.depth, settings.mode = "AB 12", 3.0, 0.5, 'ENGRAVE'
    # Two clicks on the top, at the front of the arch (y 544, the middle of the band), reading along +x.
    label, warning = text_labels.add_label(blank, Vector((-5, 544, 12)), Vector((5, 544, 12)), Vector((0, 0, 1)), settings)
    assert warning is None, warning
    bm = bmesh.new()
    bm.from_mesh(label.data)
    assert all(e.is_manifold for e in bm.edges) and bm.calc_volume() > 0, "the cutter is closed"
    bm.free()
    z = [v.co.z for v in label.data.vertices]
    assert abs(min(z) - 11.5) < 1e-3 and abs(max(z) - (12 + params.TEXT_OVERLAP)) < 1e-3
    xs = [v.co.x for v in label.data.vertices]
    assert max(xs) - min(xs) <= 10 + 1e-3 and label.omfs_text.letter_height <= 3 + 1e-6
    engraved = volume(blank)
    assert engraved < before, "letters cut into the top"
    assert abs(text_labels.wall_under(label) - 5.5) < 1e-3, "12 - 0.5 - 6 mm left under the letters"
    result = splint.check(blank, bpy.context.evaluated_depsgraph_get())
    assert result["open_edges"] == 0 and result["ok"], result

    label.omfs_text.mode = 'EMBOSS'                  # live: the same letters now stand out
    assert volume(blank) > before and blank.modifiers[0].operation == 'UNION'
    props.splint_buccal_margin = 2.0                 # rebuilt blank: the text follows
    assert abs(max(v.co.z for v in label.data.vertices) - 12.5) < 1e-3 and volume(blank) > before

    solid = splint.solidify(scene)                   # text placed before solidifying comes along
    assert text_labels.labels_on(solid) == [label]
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "splint.stl")
        bpy.ops.omfs.export_part(filepath=path, part_name=solid.name)
        assert Path(path).stat().st_size > 1000

    text_labels.remove_label(label)
    assert not blank.modifiers and not solid.modifiers
    props.splint_buccal_margin = params.SPLINT_BUCCAL_CLEARANCE
    bpy.ops.omfs.remove_splint_point(name="")
    for obj in (lower, upper, blank, solid):
        bpy.data.objects.remove(obj)
    bpy.ops.omfs.arch_curve_clear()



def test_text_follows_a_curved_part():
    """Text placed along a curving part (a cylinder, R 15 mm, a quarter turn) stays on its surface: every letter
    point within the engraving depth of it, none left in the first click's plane (surgeon, 2026-12-20: on a
    curving plate the far letters stretched and long bars appeared)."""
    scene = bpy.context.scene
    bpy.ops.mesh.primitive_cylinder_add(vertices=256, radius=15.0, depth=30.0, location=(0, 1100, 0),
                                        rotation=(0, radians(90), 0))          # axis along x
    part = bpy.context.active_object
    part.name = "Plaque courbe"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    settings = scene.omfs_text_next
    settings.text, settings.height, settings.depth, settings.mode = "Plaque courbe 123", 3.0, 0.6, 'ENGRAVE'
    start = Vector((0, 1100 + 15 * np.cos(radians(10)), 15 * np.sin(radians(10))))     # a quarter turn round x
    end = Vector((0, 1100 + 15 * np.cos(radians(100)), 15 * np.sin(radians(100))))
    start.x, end.x = -1.0, 1.0
    normal = (start - Vector((start.x, 1100, 0))).normalized()
    label, warning = text_labels.add_label(part, start, end, normal, settings)
    assert warning is None, warning
    co = np.array([tuple(v.co) for v in label.data.vertices])
    r = np.hypot(co[:, 1] - 1100, co[:, 2])
    assert r.min() > 15 - 0.6 - 0.05 and r.max() < 15 + params.TEXT_OVERLAP + 0.05, (r.min(), r.max())
    text_labels.remove_label(label)
    bpy.data.objects.remove(part)


def test_universal_text():
    """The same text tool on any part (a guide, a model...), never on locked anatomy (unlocked: allowed)."""
    scene = bpy.context.scene
    guide = box_object("Text guide", 'GUIDE', (0, 700, 0), (30, 10, 10))      # top face at z = 5
    bone = box_object("Text bone", 'BONE', (0, 750, 0), (30, 10, 10))
    locking.set_locked(bone, True)
    assert text_labels.can_carry(guide) and not text_labels.can_carry(bone), "locked CBCT data is never written on"
    locking.set_locked(guide, True)
    assert not text_labels.can_carry(guide), "locked: not editable"
    locking.set_locked(guide, False)
    settings = scene.omfs_text_next
    settings.text, settings.height, settings.depth, settings.mode = "G1", 4.0, 0.6, 'ENGRAVE'
    label, warning = text_labels.add_label(guide, Vector((-6, 700, 5)), Vector((6, 700, 5)), Vector((0, 0, 1)), settings)
    assert warning is None, warning
    result = text_labels.print_check(guide, bpy.context.evaluated_depsgraph_get())
    assert result["ok"] and abs(result["texts"][0]["wall"] - 9.4) < 1e-3, result
    bpy.context.view_layer.objects.active = label
    assert text_labels.target(bpy.context) == guide, "the active text's part"
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "guide.stl")
        assert bpy.ops.omfs.export_part(filepath=path, part_name=guide.name) == {'FINISHED'}
        assert Path(path).stat().st_size > 1000

    # On a dental model: the text follows when the model is made again.
    model_settings = scene.omfs_model
    model_settings.teeth_band = 3.0
    scan = horseshoe_scan("Text LowerJaw", 0, False)
    model_settings.scan = scan
    bpy.ops.omfs.make_model()
    model = model_base.model_of(scene, scan)
    base, up = pins.model_base_plane(model)
    front = Vector((0, -29, base.z + 5))              # on the front wall, outside the horseshoe
    hit = model.ray_cast(front, Vector((0, 1, 0)))
    assert hit[0], "the model's front wall"
    text_labels.add_label(model, hit[1] + Vector((-5, 0, 0)), hit[1] + Vector((5, 0, 0)), hit[2], settings)
    model_label = text_labels.labels_on(model)[0]
    model_settings.height = 18.0                      # rebuilds the model
    assert text_labels.labels_on(model) == [model_label]
    assert text_labels.print_check(model, bpy.context.evaluated_depsgraph_get())["open_edges"] == 0
    model_settings.height, model_settings.teeth_band = params.MODEL_HEIGHT, params.MODEL_TEETH_BAND
    for obj in [o for o in bpy.data.objects if o.name.startswith("Barre —")] + [label, model_label, guide, bone, model, scan]:
        bpy.data.objects.remove(obj)


def test_text_on_a_joined_bar():
    """Text on a bar joined by a Boolean that isn't applied: the letters lie on the bar, at their normal size, not
    stretched down to the part's own mesh around it. They follow the bar once it has moved, and what is joined after
    the text doesn't carry it."""
    settings = bpy.context.scene.omfs_text_next
    settings.text, settings.height, settings.depth, settings.mode = "G1", 4.0, 0.6, 'ENGRAVE'
    depsgraph = bpy.context.evaluated_depsgraph_get

    def heights(label):
        """(highest, lowest) letter point and width along x, relative to the part."""
        co = np.array([v.co[:] for v in label.data.vertices])
        return round(co[:, 2].max(), 3), round(co[:, 2].min(), 3), float(np.ptp(co[:, 0]))

    over = params.TEXT_OVERLAP
    for solver in ('MANIFOLD', 'EXACT'):
        part = box_object("Text base", 'GUIDE', (0, 800, 0), (40, 40, 10))         # top face at z = 5
        bar = box_object("Text bar", 'GUIDE', (0, 800, 6), (30, 6, 6))             # top face at z = 9
        join = part.modifiers.new("Barre", 'BOOLEAN')
        join.object, join.operation, join.solver = bar, 'UNION', solver
        meshes = len(bpy.data.objects), len(bpy.data.meshes)
        label, warning = text_labels.add_label(part, Vector((-8, 800, 9)), Vector((8, 800, 9)), Vector((0, 0, 1)), settings)
        assert (len(bpy.data.objects), len(bpy.data.meshes)) == (meshes[0] + 1, meshes[1] + 1), "nothing left behind"
        top, bottom, width = heights(label)
        assert warning is None and (top, bottom) == (round(9 + over, 3), 8.4) and width < 16.1, (solver, warning, top, bottom, width)
        check = text_labels.print_check(part, depsgraph())
        assert check["ok"] and check["open_edges"] == 0 and abs(check["texts"][0]["wall"] - 13.4) < 1e-3, (solver, check)
        label.omfs_text.mode = 'EMBOSS'
        assert heights(label)[:2] == (9.6, round(9 - over, 3)) and text_labels.print_check(part, depsgraph())["ok"]

        bar.location.z += 1.0                          # the bar moved: followed at the text's next change
        label.omfs_text.mode = 'ENGRAVE'
        assert heights(label)[:2] == (round(10 + over, 3), 9.4), heights(label)
        plate = box_object("Text plate", 'GUIDE', (0, 800, 12), (40, 40, 2))       # joined after the text: over it
        after = part.modifiers.new("Plaque", 'BOOLEAN')
        after.object, after.operation, after.solver = plate, 'UNION', solver
        text_labels.rebuild_on(part)
        assert heights(label)[:2] == (round(10 + over, 3), 9.4), heights(label)
        text_labels.remove_label(label)
        for obj in (part, bar, plate):
            bpy.data.objects.remove(obj)


def test_text_on_a_part_with_openings():
    """Engraved and embossed text on a closed part (Manifold) and on the same part with a hole (Exact: Manifold
    would leave it unchanged, silently; surgeon, 2026-12-22): the volume changes, no new open edge. The solver
    follows the part when its mesh changes; a shell closed by a Solidify modifier stays on Manifold."""
    settings = bpy.context.scene.omfs_text_next
    settings.text, settings.height, settings.depth = "G1", 4.0, 0.6

    def measure(obj):
        """(open edges, volume) with the modifiers; the volume seen from the hole, so it adds nothing to it."""
        bm = bmesh.new()
        bm.from_mesh(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh())
        bmesh.ops.translate(bm, vec=(0, -800, 5), verts=bm.verts)          # the hole's plane through the origin
        found = sum(1 for e in bm.edges if not e.is_manifold), bm.calc_volume(signed=True)
        bm.free()
        return found

    def grid_box(name):
        part = box_object(name, 'GUIDE', (0, 800, 0), (30, 10, 10))        # top face at z = 5
        bm = bmesh.new()
        bm.from_mesh(part.data)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=4, use_grid_fill=True)
        bm.to_mesh(part.data)
        bm.free()
        return part

    def pierce(part):
        bm = bmesh.new()
        bm.from_mesh(part.data)
        below = min(bm.faces, key=lambda f: (f.calc_center_median() - Vector((0, 800, -5))).length)
        bmesh.ops.delete(bm, geom=[below], context='FACES')
        bm.to_mesh(part.data)
        bm.free()

    ends = Vector((-6, 800, 5)), Vector((6, 800, 5)), Vector((0, 0, 1))
    for name, solver, opened in (("Text closed", 'MANIFOLD', 0), ("Text pierced", 'EXACT', 4)):
        part = grid_box(name)
        if opened:
            pierce(part)
        before = measure(part)
        assert before[0] == opened, before
        settings.mode = 'ENGRAVE'
        label, warning = text_labels.add_label(part, *ends, settings)
        assert warning is None and part.modifiers[0].solver == solver
        engraved = measure(part)
        assert engraved[0] == opened and engraved[1] < before[1] - 1.0, (name, before, engraved)
        label.omfs_text.mode = 'EMBOSS'
        embossed = measure(part)
        assert embossed[0] == opened and embossed[1] > before[1] + 1.0, (name, before, embossed)
        check = text_labels.print_check(part, bpy.context.evaluated_depsgraph_get())
        assert (check["open_before"], check["open_edges"], check["ok"]) == (opened, opened, not opened), check
        assert check["texts"][0]["written"] and part.modifiers[0].show_viewport, check
        if opened:
            part.modifiers[0].solver = 'MANIFOLD'      # a text placed before this fix: right again once edited
            check = text_labels.print_check(part, bpy.context.evaluated_depsgraph_get())
            assert not check["texts"][0]["written"] and not check["ok"], "nothing written: said"
            label.omfs_text.depth = 0.5
        else:
            pierce(part)                               # the part's surface changed
            text_labels.rebuild_on(part)
        assert part.modifiers[0].solver == 'EXACT'
        part.modifiers.new("Coque", 'SOLIDIFY')
        assert text_labels.boolean_solver(part) == 'MANIFOLD'
        text_labels.remove_label(label)
        bpy.data.objects.remove(part)


def test_used_tools_are_put_away():
    scene = bpy.context.scene
    part = box_object("Tidy part", 'GUIDE', (0, 800, 0), (20, 10, 10))
    cutter = box_object("Tidy cutter", 'OTHER', (0, 800, 5), (4, 4, 4))
    spare = box_object("Tidy spare", 'OTHER', (30, 800, 0), (4, 4, 4))       # never used: stays
    bone = box_object("Tidy bone", 'BONE', (0, 830, 0), (10, 10, 10))
    home = cutter.users_collection[0]
    mod = part.modifiers.new("Trou", 'BOOLEAN')
    mod.object, mod.operation = cutter, 'DIFFERENCE'
    part.modifiers.new("Analyse", 'BOOLEAN').object = bone                     # anatomy used by a Boolean
    assert tidy.tidy(scene) == 0, "in use: nothing moves"
    bpy.context.view_layer.objects.active = part
    bpy.ops.object.modifier_apply(modifier="Trou")
    part.modifiers.remove(part.modifiers["Analyse"])
    assert tidy.tidy(scene) == 1
    used = bpy.data.collections[tidy.COLLECTION]
    assert used in cutter.users_collection and home not in cutter.users_collection, "applied: put away"
    assert used not in spare.users_collection and used not in bone.users_collection, "never anatomy, never unused"
    part.modifiers.new("Encore", 'BOOLEAN').object = cutter                    # needed again: back home
    assert tidy.tidy(scene) == 1 and home in cutter.users_collection and used not in cutter.users_collection
    for obj in (part, cutter, spare, bone):
        bpy.data.objects.remove(obj)


def test_planning_aids_are_put_away():
    scene = bpy.context.scene

    def away(obj):
        return tidy.COLLECTION in [c.name for c in obj.users_collection]

    frame = reference_frame.find_frame(scene) or reference_frame.build(scene, FRAME_POINTS)
    plane = frame.children[0]
    plane.hide_set(False)
    tidy.tidy(scene)
    assert not away(plane), "a shown plane stays"
    plane.hide_set(True)
    tidy.tidy(scene)
    assert away(plane) and not away(frame), "a hidden plane goes away, never the frame"
    plane.hide_set(False)
    tidy.tidy(scene)
    assert not away(plane) and plane.parent == frame, "shown again: back"

    curve = bpy.data.objects.new("Aids curve", bpy.data.curves.new("Aids curve", 'CURVE'))
    curve.omfs.role = 'ARCH'
    blank = bpy.data.objects.new("Aids blank", bpy.data.meshes.new("Aids blank"))
    blank.omfs.made_by = splint.BLANK_TAG
    solid = bpy.data.objects.new("Aids solid", bpy.data.meshes.new("Aids solid"))
    solid.omfs.made_by = splint.SOLID_TAG
    for obj in (curve, blank):
        scene.collection.objects.link(obj)
    blank.hide_set(True)
    tidy.tidy(scene)
    assert not away(curve), "no solid splint yet: the curve is needed"
    scene.collection.objects.link(solid)
    tidy.tidy(scene)
    assert away(curve), "solidified, blank hidden: the curve goes away"
    blank.hide_set(False)
    tidy.tidy(scene)
    assert not away(curve), "the blank shown again (to change it): the curve comes back"
    for obj in (curve, blank, solid):
        bpy.data.objects.remove(obj)


def test_bicortical_screws():
    scene = bpy.context.scene
    segment = box_object("Screw segment", 'SEGMENT', (0, 900, 0), (20, 10, 10))     # front face y = 895
    mandible = box_object("Screw mandible", 'BONE', (0, 915, 0), (20, 10, 10))      # back face y = 920
    guide = box_object("Screw guide", 'GUIDE', (0, 892, 0), (20, 2, 10))            # in front of the segment
    bpy.context.view_layer.update()
    entry = screws.first_bone(bpy.context, Vector((0, 850, 1)), Vector((0, 1, 0)))
    assert entry[1] == segment and abs(entry[0].y - 895) < 1e-4, "the guide in front is passed through"
    exit_ = screws.first_bone(bpy.context, Vector((0, 960, -1)), Vector((0, -1, 0)))
    assert exit_[1] == mandible and abs(exit_[0].y - 920) < 1e-4
    screw = screws.add_screw(scene, entry[0], entry[1].name, exit_[0], exit_[1].name)
    expected = (exit_[0] - entry[0]).length
    assert abs(screws.length(screw) - expected) < 1e-6
    ends = [screw.matrix_world @ v.co for v in screw.data.vertices]
    along = Vector(exit_[0] - entry[0]).normalized()
    heights = [(e - entry[0]).dot(along) for e in ends]
    assert abs(min(heights)) < 1e-4 and abs(max(heights) - expected) < 1e-4, "from the entry to the exit"
    radius = max((e - entry[0] - along * (e - entry[0]).dot(along)).length for e in ends)
    assert abs(radius - params.SCREW_DIAMETER / 2) < 1e-4
    assert params.SCREW_DIAMETER == 2.4, "MatrixMANDIBLE 2.4 mm screws (2026-12-07)"
    assert params.SLEEVE_OUTER_DIAMETER == 4.0 and params.SLEEVE_TUBE_DIAMETER == 7.5, "the sleeve chimney is unchanged"
    assert params.FIXATION_HOLE_DIAMETER == 2.05, "guide fixation hole for the 1.85 mm screws (2026-12-07)"
    scene.omfs_screws.diameter = 2.0                 # every screw follows
    radius = max((screw.matrix_world @ v.co - entry[0] - along * (screw.matrix_world @ v.co - entry[0]).dot(along)).length
                 for v in screw.data.vertices)
    assert abs(radius - 1.0) < 1e-4
    scene.omfs_screws.diameter = params.SCREW_DIAMETER
    second = screws.add_screw(scene, entry[0] + Vector((5, 0, 0)), segment.name, exit_[0], mandible.name)
    assert [o.name for o in screws.screws(scene)] == ["Vis 1", "Vis 2"]
    for obj in (screw, second):
        screws.remove_screw(obj)
    for obj in (segment, mandible, guide):
        bpy.data.objects.remove(obj)


def test_deleted_work_copy_is_gone():
    scene = bpy.context.scene
    verts, tris = make_test_case.box((0, 0, 0), (10, 10, 10))
    mesh = bpy.data.meshes.new("Bone box")
    mesh.from_pydata(verts, [], tris)
    bone = bpy.data.objects.new("Bone box", mesh)
    scene.collection.objects.link(bone)
    scene.omfs_guide.source = bone
    copy = guide_workshop.paint_copy(bpy.context)
    for coll in list(copy.users_collection):        # deleted in the viewport: the panel's pointer keeps it
        coll.objects.unlink(copy)
    assert guide_workshop.current_copy(bpy.context) is None
    again = guide_workshop.paint_copy(bpy.context)
    assert again is not None and again != copy, "a new copy, not the deleted one"
    scene.omfs_guide.work_copy = None
    for obj in (copy, again, bone):
        bpy.data.objects.remove(obj)


def test_boolean_order():
    guide = box_object("Order guide", 'GUIDE', (0, 0, 0), (10, 10, 2))
    tool_obj = box_object("Order tool", 'OTHER', (0, 0, 0), (2, 2, 6))
    guide.modifiers.new("Dégagement", 'DISPLACE')
    for name, operation in (("Trou a", 'DIFFERENCE'), (guide_workshop.CUT_EDGE_MODIFIER, 'DIFFERENCE'),
                            ("Union b", 'UNION'), ("Trou c", 'DIFFERENCE'), ("Union d", 'UNION')):
        mod = guide.modifiers.new(name, 'BOOLEAN')
        mod.operation, mod.object = operation, tool_obj
    guide_workshop.order_booleans(guide)
    assert [m.name for m in guide.modifiers] == ["Dégagement", "Union b", "Union d", "Trou a", "Trou c",
                                                  guide_workshop.CUT_EDGE_MODIFIER], "tubes, holes, cut edge"
    for obj in (guide, tool_obj):
        bpy.data.objects.remove(obj)


def test_pins():
    # Pure geometry: a closed conical pin of the right volume; an arm leaving at 90 degrees and
    # arriving along the pin's axis.
    scene = bpy.context.scene
    d = pins.dims(scene)
    verts, faces = pins.revolve(d["male"], (0, 0, 0), (0, 0, 1))
    mesh = bpy.data.meshes.new("pin test")
    mesh.from_pydata(verts.tolist(), [], faces)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    assert all(e.is_manifold for e in bm.edges)
    (z0, r0), (_z, r1), (_s, rs), (z3, _rs) = d["male"]
    expected = np.pi * (-z0) / 3 * (r0 * r0 + r0 * r1 + r1 * r1) + np.pi * rs * rs * z3
    assert abs(bm.calc_volume() - expected) / expected < 0.01, (bm.calc_volume(), expected)
    bm.free()
    bpy.data.meshes.remove(mesh)
    path = pins.arm_path((0, 0, 0), (0, -1, 0), (10, -8, 12), (0, 0, 1))
    start, end = path[1] - path[0], path[-1] - path[-2]
    assert np.dot(start / np.linalg.norm(start), (0, -1, 0)) > 0.99, "leaves the cap at 90 degrees"
    assert np.dot(end / np.linalg.norm(end), (0, 0, -1)) > 0.99, "arrives down the pin's axis"

    # On a guide under an osteotomy plane: the female's top lies in the plane, the pin plugs in.
    reference_frame.build(scene, FRAME_POINTS)
    bone = box_object("Pin bone", 'BONE', (0, 0, -50), (60, 40, 30))
    landmarks.place(scene, 'MF_R', (-20, 0, -40), bone)
    landmarks.place(scene, 'MF_L', (20, 0, -40), bone)
    landmarks.place(scene, 'POG', (0, -20, -55), bone)
    bpy.context.view_layer.update()
    for old in [o for o in scene.objects if o.omfs.role == 'CUT']:
        bpy.data.objects.remove(old)
    cut = osteotomy.add_cut(scene)
    cut.omfs_cut.source = bone
    bpy.context.view_layer.update()
    guide = box_object("Pin guide", 'GUIDE', (0, -22, -50), (30, 4, 20))   # crosses the plane (z = -45), like a real guide
    cap = box_object("Pin cap", 'GUIDE', (0, -15, -30), (30, 10, 4))
    point, normal = pins.osteotomy_plane(scene, guide)
    click = Vector((0, -24, -50))                    # on the guide's front face
    site = pins.add_site(scene, guide, pins.guide_start(scene, guide, click, Vector((0, -1, 0))))
    assert not isinstance(site, str), site
    assert not site.omfs_pin.has_stem, "against the guide: no bridge"
    stop = site.matrix_world.translation
    assert abs((stop - point).dot(normal)) < 1e-4, "the stop is on the osteotomy plane"
    axis = site.matrix_world.to_3x3() @ Vector((0, 0, 1))
    assert axis.dot(normal) > 0.9999, "the pin is perpendicular to the plane"
    boss = bpy.data.objects[pins.part_name(site, "bossage")]
    tops = [boss.matrix_world @ v.co for v in boss.data.vertices]
    assert max((t - point).dot(normal) for t in tops) < 1e-4, "the boss stops at the plane"
    assert [m.operation for m in guide.modifiers] == ['UNION', 'DIFFERENCE'], "boss, then bore"

    scene.omfs_pins.cap = cap
    assert guide_workshop.TOOLS['PIN_MALES'].run(bpy.context) is None
    assert pins.set_arm(scene, site, cap, Vector((0, -20, -30)), Vector((0, 0, -1))) is None
    assert sorted(m.object.name for m in cap.modifiers) == sorted(
        [pins.part_name(site, "mâle"), pins.part_name(site, "bras")])
    male = bpy.data.objects[pins.part_name(site, "mâle")]
    heights = [(male.matrix_world @ v.co - point).dot(normal) for v in male.data.vertices]
    p = scene.omfs_pins
    assert abs(min(heights) - (-p.cone_length + p.tip_gap)) < 1e-4, "the tip stays short of the bottom"

    # Bone rest: a click on the bone above the cut; the block joins the closest arm to the bone, its
    # foot on the bone surface, and is united to the cap. Below the cut: refused.
    bone_point = Vector((6, -20, -40))               # bone front face, 5 mm above the plane (z = -45)
    assert pins.nearest_arm(scene, bone_point) == site
    assert "ostéotomie" in pins.set_rest(scene, site, bone, Vector((6, -20, -44.5))), "below the margin: refused"
    assert not site.omfs_pin.has_rest
    assert pins.set_rest(scene, site, bone, bone_point) is None
    rest = bpy.data.objects[pins.part_name(site, "appui osseux")]
    assert any(m.object == rest and m.operation == 'UNION' for m in cap.modifiers), "united to the cap"
    _v, _f, feet = pins.rest_shape(scene, site)
    assert np.allclose(feet[:, 1], -20, atol=1e-4), "the foot lies on the bone's face"
    assert feet[:, 2].min() > -45 + params.BONE_REST_CUT_MARGIN - 1e-6
    p.rest_thickness = 6.0                            # settings rebuild the rest too
    assert len(rest.data.vertices) > len(_v)
    p.rest_thickness = params.BONE_REST_THICKNESS

    p.clearance = 0.2                                # settings rebuild every part
    bore = bpy.data.objects[pins.part_name(site, "logement")]
    radius = max((bore.matrix_world @ v.co - stop).cross(axis).length for v in bore.data.vertices)
    assert abs(radius - (p.base_diameter / 2 + 0.2)) < 1e-3
    p.clearance = params.PIN_CLEARANCE
    pins.remove_site(site)
    assert not guide.modifiers and not cap.modifiers and not pins.sites(scene)

    # Slid 12 mm away from the guide's front: the stop stays in the plane, a bridge joins it to the
    # guide, as wide as the boss, its top flush with the plane.
    away = pins.add_site(scene, guide, pins.guide_start(scene, guide, click, Vector((0, -1, 0))) + Vector((0, -12, 0)))
    stop = away.matrix_world.translation
    assert abs((stop - point).dot(normal)) < 1e-4, "slid: the stop is still on the osteotomy plane"
    assert away.omfs_pin.has_stem
    bridge = bpy.data.objects[pins.part_name(away, "pont")]
    corners = [bridge.matrix_world @ v.co for v in bridge.data.vertices]
    tops = sorted((c - point).dot(normal) for c in corners)
    assert abs(tops[-1]) < 1e-4 and abs(tops[-4]) < 1e-4, "the bridge's top is in the plane"
    p = scene.omfs_pins
    assert abs((corners[0] - corners[3]).length - (p.base_diameter + 2 * p.wall)) < 1e-3, "as wide as the boss"
    dg = bpy.context.evaluated_depsgraph_get()
    bm = bmesh.new()
    bm.from_mesh(guide.evaluated_get(dg).to_mesh())
    assert len(model_base.bmesh_pieces(bm)) == 1, "guide, bridge and boss: one solid"
    bm.free()

    # The guide follows the segment after the pins were placed: the Empty moves with it, the parts
    # are rebuilt there (not moved twice) and the arm reaches the pin where it is now.
    scene.omfs_pins.cap = cap
    pins.set_arm(scene, away, cap, Vector((0, -20, -30)), Vector((0, 0, -1)))
    assert away in movement.companions(guide) and bridge not in movement.companions(guide)
    shift = Matrix.Translation((2, -3, 4))
    before = [bridge.matrix_world @ v.co for v in bridge.data.vertices]
    for obj in movement.companions(guide):
        obj[movement.GUIDE_PREOP] = [v for row in obj.matrix_world for v in row]
        obj.matrix_world = shift @ obj.matrix_world
    movement.rebuild_pins(scene)
    after = [bridge.matrix_world @ v.co for v in bridge.data.vertices]
    assert all((a - shift @ b).length < 1e-4 for a, b in zip(after, before)), "the bridge went with the guide"
    arm = bpy.data.objects[pins.part_name(away, "bras")]
    back = away.matrix_world.translation + axis * p.back_length
    assert min((arm.matrix_world @ v.co - back).length for v in arm.data.vertices) < p.arm_diameter, \
        "the arm reaches the pin where it is now"
    movement.guide_back(guide)
    again = [bridge.matrix_world @ v.co for v in bridge.data.vertices]
    assert all((a - b).length < 1e-4 for a, b in zip(again, before)), "back with the guide"
    pins.remove_site(away)
    assert not guide.modifiers

    # A pin right over the guide's body: its male overlaps the guide itself, so the Mega Boolean
    # hollows the guide for it (shoulder + clearance, open along the axis); a pin beside it does not.
    from omfs_planner import sleeves
    over = pins.add_site(scene, guide, Vector((0, -22, -45)))
    beside = pins.add_site(scene, guide, Vector((0, -40, -45)))
    pins.add_males(scene, cap)
    assert sleeves.hollow_for_males(bpy.context, guide) == [over.name], "only the male inside the guide"
    channel = bpy.data.objects[pins.part_name(over, "passage du mâle")]
    mod = next(m for m in guide.modifiers if m.object == channel)
    assert mod.operation == 'DIFFERENCE'
    heights = [(channel.matrix_world @ v.co - point).dot(normal) for v in channel.data.vertices]
    assert abs(min(heights)) < 1e-4 and abs(max(heights) - params.PIN_MALE_CHANNEL) < 1e-4, "from the plane, up the axis"
    for site in (over, beside):
        pins.remove_site(site)
    assert not guide.modifiers and not cap.modifiers
    for obj in (guide, cap, bone, cut):
        bpy.data.objects.remove(obj)
    for lm in ('MF_R', 'MF_L', 'POG'):
        bpy.data.objects.remove(landmarks.find(scene, lm))



def test_pin_braces():
    """"Relier les bras" (surgeon, 2026-12-14): each arm tied to its neighbour, left to right, by a tube at the same
    fraction along both arms, united to the cap; rebuilt when a setting changes or a pin goes; removed on request."""
    scene = bpy.context.scene
    reference_frame.build(scene, FRAME_POINTS)
    bone = box_object("Brace bone", 'BONE', (0, 0, -50), (60, 40, 30))
    for lm, at in (('MF_R', (-20, 0, -40)), ('MF_L', (20, 0, -40)), ('POG', (0, -20, -55))):
        landmarks.place(scene, lm, at, bone)
    bpy.context.view_layer.update()
    for old in [o for o in scene.objects if o.omfs.role == 'CUT']:
        bpy.data.objects.remove(old)
    cut = osteotomy.add_cut(scene)
    cut.omfs_cut.source = bone
    bpy.context.view_layer.update()
    guide = box_object("Brace guide", 'GUIDE', (0, -22, -50), (40, 4, 20))
    cap = box_object("Brace cap", 'GUIDE', (0, -15, -30), (40, 10, 4))
    scene.omfs_pins.cap = cap
    made = []
    for x in (10, -10, 0):                                       # placed out of order: braces go left to right
        click = Vector((x, -24, -50))
        site = pins.add_site(scene, guide, pins.guide_start(scene, guide, click, Vector((0, -1, 0))))
        made.append(site)
    pins.add_males(scene, cap)
    for site in made:
        x = site.matrix_world.translation.x
        pins.set_arm(scene, site, cap, Vector((x, -20, -30)), Vector((0, 0, -1)))
    assert bpy.ops.omfs.pin_braces() == {'FINISHED'}
    braces = sorted(o.name for o in scene.objects if o.name.startswith(pins.BRACE_PREFIX))
    assert len(braces) == 2, braces
    pairs = pins.brace_pairs(scene)
    assert [round(l.matrix_world.translation.x) for l, _r in pairs] == [-10, 0], "left to right"
    for name in braces:
        brace = bpy.data.objects[name]
        assert any(m.object == brace and m.operation == 'UNION' for m in cap.modifiers), "united to the cap"
    left, right = pairs[0]
    p = scene.omfs_pins
    a = pins.point_along(pins.arm_centre(scene, left), p.brace_at)
    brace = bpy.data.objects[f"{pins.BRACE_PREFIX}{left.omfs_pin.number}-{right.omfs_pin.number}"]
    co = np.array([tuple(brace.matrix_world @ v.co) for v in brace.data.vertices])
    assert np.linalg.norm(co - a, axis=1).min() < p.brace_diameter, "it meets the arm where asked"
    before = co.copy()
    p.brace_at = 0.3                                             # settings rebuild the braces
    co = np.array([tuple(brace.matrix_world @ v.co) for v in brace.data.vertices])
    assert np.abs(co - before).max() > 0.1
    pins.remove_site(made[2])                                    # the middle pin goes: its neighbours tied
    pins.build_braces(scene)
    braces = [o.name for o in scene.objects if o.name.startswith(pins.BRACE_PREFIX)]
    assert len(braces) == 1, braces
    assert bpy.ops.omfs.pin_braces(remove=True) == {'FINISHED'}
    assert not [o for o in scene.objects if o.name.startswith(pins.BRACE_PREFIX)]
    assert not any(m.object and m.object.name.startswith(pins.BRACE_PREFIX) for m in cap.modifiers)
    p.brace_at = params.PIN_BRACE_AT
    for site in made[:2]:
        pins.remove_site(site)
    for obj in (guide, cap, bone, cut):
        bpy.data.objects.remove(obj)
    for lm in ('MF_R', 'MF_L', 'POG'):
        bpy.data.objects.remove(landmarks.find(scene, lm))



def test_reinforcement_between_two_points():
    """"Renfort entre deux points" (surgeon, 2026-12-17): a tube between two clicked points of any object, Ø 8 mm by
    default; its ends flare and lie on the surface (no rim), closed, united to the object into one piece; follows
    the object and the diameter setting."""
    scene = bpy.context.scene
    left = dense_box("Renfort cible", 'OTHER', (-20, 900, 0), (20, 20, 20))     # two blocks, 20 mm apart, one object
    right = dense_box("Renfort droite", 'OTHER', (20, 900, 0), (20, 20, 20))
    for obj in scene.objects:
        obj.select_set(False)
    left.select_set(True)
    right.select_set(True)
    bpy.context.view_layer.objects.active = left
    bpy.ops.object.join()
    target = bpy.context.active_object
    assert params.REINFORCE_DIAMETER == 8.0 and scene.omfs_pins.reinforce_diameter == 8.0
    a, b = Vector((-10, 900, 0)), Vector((10, 900, 0))                        # facing walls
    part = pins.add_reinforcement(scene, target, a, b, Vector((1, 0, 0)), Vector((-1, 0, 0)))
    assert part in pins.reinforcements(scene) and not part["omfs_warning"], part["omfs_warning"]
    mod = next(m for m in target.modifiers if m.object == part)
    assert mod.operation == 'UNION'
    bm = bmesh.new()
    bm.from_mesh(part.data)
    assert all(e.is_manifold for e in bm.edges), "closed"
    bm.free()
    co = np.array([tuple(v.co) for v in part.data.vertices])
    n = pins.SEGMENTS
    first, last = co[:n], co[-2 - n:-2]
    assert np.abs(first[:, 0] + 10).max() < 1e-3 and np.abs(last[:, 0] - 10).max() < 1e-3, "end rings on the walls"
    spread = np.linalg.norm(first[:, 1:] - (900, 0), axis=1).min()
    assert spread > 4.0 + 1.5, f"flared wider than the tube ({spread})"
    middle = co[np.abs(co[:, 0]) < 1.0]
    assert abs(np.linalg.norm(middle[:, 1:] - (900, 0), axis=1).max() - 4.0) < 0.05, "Ø 8 mm in the middle"
    dg = bpy.context.evaluated_depsgraph_get()
    bm = bmesh.new()
    bm.from_mesh(target.evaluated_get(dg).to_mesh())
    assert len(model_base.bmesh_pieces(bm)) == 1, "the two blocks and the tube: one piece"
    bm.free()
    target.evaluated_get(dg).to_mesh_clear()
    scene.omfs_pins.reinforce_diameter = 10.0                                   # the setting rebuilds it
    co = np.array([tuple(v.co) for v in part.data.vertices])
    middle = co[np.abs(co[:, 0]) < 1.0]
    assert abs(np.linalg.norm(middle[:, 1:] - (900, 0), axis=1).max() - 5.0) < 0.05
    scene.omfs_pins.reinforce_diameter = params.REINFORCE_DIAMETER
    target.location.z += 7.0                                                    # moved: rebuilt where it is
    bpy.context.view_layer.update()
    pins.build_all(scene)
    co = np.array([tuple(v.co) for v in part.data.vertices])
    assert abs(co[:, 2].mean() - 7.0) < 0.5, "it follows its object"
    bpy.ops.omfs.remove_reinforcement(part_name=part.name)
    assert not pins.reinforcements(scene) and not target.modifiers
    bpy.data.objects.remove(target)

    # A thin ramus (3 mm), clicked 2 mm from its rim (surgeon, 2026-12-17): the flare stays on the clicked face,
    # nothing wraps round the rim onto the other side, the end does not come out of the far face.
    plate = dense_box("Branche mince", 'OTHER', (0, 950, 0), (30, 30, 3))        # top face z = 1.5, bottom -1.5
    other = dense_box("Autre bloc", 'OTHER', (0, 950, 40), (30, 30, 3))
    part = pins.add_reinforcement(scene, plate, Vector((13, 950, 1.5)), Vector((13, 950, 38.5)),
                                  Vector((0, 0, 1)), Vector((0, 0, -1)))
    co = np.array([tuple(v.co) for v in part.data.vertices])
    low = co[co[:, 2] < 20]
    assert low[:, 2].min() > 1.5 - 0.4 * 3 - 1e-3, f"the end stays inside the 3 mm plate ({low[:, 2].min()})"
    past = low[low[:, 0] > 15.0]                                                # beyond the rim at x = 15
    assert (past[:, 2] > 1.5 - 1e-3).all(), "nothing wraps round the rim below the clicked face"
    assert "dépasse le rebord" in part["omfs_warning"], "the 8 mm tube is wider than the 2 mm left to the rim"
    bpy.ops.omfs.remove_reinforcement(part_name=part.name)
    for obj in (plate, other):
        bpy.data.objects.remove(obj)


def test_bone_rest_block():
    # Pure geometry: an arm along X 10 mm above a sphere of bone; the block is as wide as the tube,
    # closed, facing out, and every point of its foot lies on the bone surface.
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=5, radius=10.0)
    bmesh.ops.translate(bm, vec=(0, 0, -10), verts=bm.verts)
    mesh = bpy.data.meshes.new("rest bone")
    bm.to_mesh(mesh)
    bm.free()
    bone = bpy.data.objects.new("rest bone", mesh)
    bpy.context.scene.collection.objects.link(bone)
    bone.location = (3, 0, 0)                         # world vs local: the cast must handle both
    bpy.context.view_layer.update()
    path = np.linspace((-10, 0, 10), (10, 0, 10), 41) + np.array((3, 0, 0))
    shape = pins.rest_block(path, 2.0, 4.0, (3, 0, 0), pins.bone_cast(bone, 0.0))
    assert not isinstance(shape, str), shape
    verts, faces, feet = shape
    tree = BVHTree.FromObject(bone, bpy.context.evaluated_depsgraph_get())
    to_local = bone.matrix_world.inverted()
    assert max(tree.find_nearest(to_local @ Vector(f))[3] for f in feet) < 1e-4, "the foot fits the bone"
    assert np.ptp(feet[:, 1]) > 3.99 and np.ptp(feet[:, 0]) > 3.99, "as wide as the tube, 4 mm along it"
    assert feet[:, 2].max() < 1e-4 and feet[:, 2].min() < -0.3, "the foot follows the curve, not a plane"
    block = bpy.data.meshes.new("rest block")
    block.from_pydata(verts.tolist(), [], faces)
    bm = bmesh.new()
    bm.from_mesh(block)
    assert all(e.is_manifold for e in bm.edges), "closed"
    vol = bm.calc_volume(signed=True)
    assert 16 * 10.6 < vol < 16 * 11.6, f"faces out, from the arm to the bone ({vol})"
    bm.free()
    bpy.data.meshes.remove(block)
    with_gap = pins.rest_block(path, 2.0, 4.0, (3, 0, 0), pins.bone_cast(bone, 0.2))[2]
    assert abs(with_gap[:, 2].max() - 0.2) < 1e-4, "the gap lifts the foot off the bone"
    assert isinstance(pins.rest_block(path, 2.0, 4.0, (3, 0, 9), pins.bone_cast(bone, 0.0)), str), "arm on the bone"
    bpy.data.objects.remove(bone)
    bpy.data.meshes.remove(mesh)


def test_empty_folder_is_an_error():
    with tempfile.TemporaryDirectory() as folder:
        try:
            bpy.ops.omfs.import_case(directory=folder)
        except RuntimeError as error:   # operators report errors as RuntimeError in scripts
            assert "No STL, OBJ or PLY" in str(error)
        else:
            raise AssertionError("expected an error for an empty folder")


def remove_print_scene():
    scene = print_scene.print_scene()
    if scene is not None:
        for part in print_scene.parts(scene):
            print_scene.remove_part(scene, part)
        for obj in list(scene.objects):
            bpy.data.objects.remove(obj)
        bpy.data.scenes.remove(scene)


def test_print_profiles_and_settings():
    """Printer and resin profiles are data; the PrusaSlicer settings and the expected .goo values come from them."""
    printers, resins = print_profiles.profiles("printers"), print_profiles.profiles("resins")
    printer = printers["elegoo_mars_4_ultra"]
    assert (printer["pixels_x"], printer["pixels_y"], printer["goo_version"]) == (8520, 4320, 30) and printer["mirror_x"]
    assert len(resins) >= 2 and resins[print_profiles.favourite_resin()]["favourite"]
    resin = resins["elegoo_abs_like_v3_translucent"]
    supports = {"enable": True, "pad": False, "lift": 5.0, "density": 120, "tip": 0.5}
    config = print_chain.slicer_config(printer, resin, supports)
    assert config["display_pixels_x"] == 8520 and config["layer_height"] == 0.03 and config["pad_enable"] == 0
    assert config["material_ow_faded_layers"] == 6 and config["material_ow_support_points_density_relative"] == 120, \
        "the per-material overrides must be set too, or PrusaSlicer keeps its defaults"
    assert "FILEFORMAT_GOO" in config["printer_notes"] and "LiftHeight2_4" in config["printer_notes"]
    preview = print_chain.slicer_config(printer, resin, supports, preview=True)
    assert preview["display_pixels_x"] == 1065 and preview["display_width"] == config["display_width"], "same plate, coarse pixels"
    expected = print_chain.expected_goo(printer, resin)
    assert expected["Version"] == 30 and expected["BottomExposureTime"] == 40 and expected["RetractSpeed2"] == 60
    assert print_chain.settings_differences({k: str(v) for k, v in expected.items()}, expected) == []
    assert print_chain.settings_differences(dict({k: str(v) for k, v in expected.items()}, ExposureTime="9"), expected)[0][0] == "ExposureTime"
    assert 60 < print_chain.print_time(800, resin) / 60 < 300


def test_print_3mf_shares_vertices():
    """The 3MF given to PrusaSlicer: welded vertices (a triangle soup crashed it), blockers and per-object options."""
    import zipfile
    soup = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], float)     # 2 triangles, 6 vertices
    tris = np.arange(6).reshape(2, 3)
    parts = [print_chain.Part("a", soup, tris, [(soup + (0, 0, 1), tris)], (30.0, 20.0)),
             print_chain.Part("raft", soup, tris, [], (50.0, 20.0), {"supports_enable": 0})]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "plate.3mf"
        print_chain.write_3mf(path, parts)
        with zipfile.ZipFile(path) as z:
            model, config = z.read("3D/3dmodel.model").decode(), z.read("Metadata/Slic3r_PE_model.config").decode()
    assert model.count("<vertex ") == 4 + 4 + 4, "4 shared vertices per volume, not 6"
    assert model.count("<triangle ") == 6 and model.count("<item ") == 2 and "30.00000 20.00000" in model
    assert config.count("SupportBlocker") == 1 and config.count("ModelPart") == 2 and 'key="supports_enable" value="0"' in config



def test_print_blocker_slab_stays_on_its_faces():
    """The no-support slab is exactly ±PRINT_BLOCKER_HALF around its faces and closed, even on a sharp fold and a
    zero-area sliver (surgeon, 2026-12-17: on a CBCT mandible the old Solidify sent it metres away)."""
    bm = bmesh.new()
    rows = [[bm.verts.new((x, y, 0.0)) for x in range(6)] for y in range(6)]
    for x in range(6):
        rows[3][x].co.z = 0.0
        rows[4][x].co.z = 0.3                     # a fold almost back on itself: z goes up, then back over
        rows[4][x].co.y = 2.9
        rows[5][x].co.z = 0.35
        rows[5][x].co.y = 2.0
    for y in range(5):
        for x in range(5):
            bm.faces.new((rows[y][x], rows[y][x + 1], rows[y + 1][x + 1], rows[y + 1][x]))
    a, b = rows[0][0], rows[0][1]
    sliver = bm.verts.new(((a.co.x + b.co.x) / 2, -1e-9, 0.0))        # zero-area triangle on the rim
    bm.faces.new((a, sliver, b))
    mesh = bpy.data.meshes.new("Pli")
    bm.to_mesh(mesh)
    bm.free()
    print_scene.set_bearing(mesh, np.ones(len(mesh.polygons), bool))
    slab = print_scene.blocker_mesh(mesh)
    co = np.array([tuple(v.co) for v in slab.vertices])
    src = np.array([tuple(v.co) for v in mesh.vertices])
    h = params.PRINT_BLOCKER_HALF + 1e-4
    assert (co.min(0) >= src.min(0) - h).all() and (co.max(0) <= src.max(0) + h).all(), (co.min(0), co.max(0))
    assert print_scene.open_edges(slab) == 0, "closed"
    for m in (mesh, slab):
        bpy.data.meshes.remove(m)


def test_print_scene_copies_and_checks():
    """Parts are copied to the print scene (the plan is untouched); the face that fits the bone is a bearing
    surface, turned up and tilted, with its no-support slab; raft, build volume and file name."""
    scene = bpy.context.scene
    bone = dense_box("Print bone", 'BONE', (0, 0, -5), (40, 30, 10))            # top at z = 0
    guide = dense_box("Print guide", 'GUIDE', (0, 0, 1.25), (20, 12, 2.5))      # sits on the bone
    locking.set_locked(bone, True)
    before = (tuple(guide.matrix_world.translation), len(guide.data.vertices), volume(guide))
    assert guide in print_scene.printable(scene) and bone not in print_scene.printable(scene)
    guide.omfs_print.pick = True
    bpy.ops.omfs.print_prepare()
    assert (tuple(guide.matrix_world.translation), len(guide.data.vertices), volume(guide)) == before, "the plan is untouched"
    plate = print_scene.print_scene()
    assert plate is not None and plate is not scene and guide.name in scene.objects and guide.name not in plate.objects
    part = print_scene.parts(plate)[0]
    assert part.omfs_print.source == guide.name and part.data is not guide.data
    flagged = print_scene.get_bearing(part.data)
    normals = np.array([p.normal for p in part.data.polygons])
    assert flagged.any() and (normals[flagged][:, 2] < -0.99).all(), "only the face on the bone"
    assert abs(sum(p.area for p in part.data.polygons if flagged[p.index]) - 20 * 12) < 1.0
    blockers = [c for c in part.children if c.omfs_print.kind == 'BLOCKER']
    assert len(blockers) == 1 and print_scene.open_edges(blockers[0].data) == 0, "one closed slab"
    up = print_scene.rotation_of(part) @ np.array((0.0, 0.0, -1.0))             # where the bearing normal points now
    assert abs(up[2] - np.cos(np.radians(params.PRINT_TILT_DEFAULT))) < 1e-3, f"bearing up, tilted ({up})"
    assert part.lock_location[2] and all(part.lock_scale)

    plate.omfs_print.supports = False                                            # no external tool in this test
    print_scene.update_all_now(plate)
    low, _high = print_scene.world_box(part)
    assert abs(low[2]) < 1e-4 and not part.omfs_print.outside, "without supports the part sits on the plate"
    assert not print_scene.of_kind(plate, 'RAFT'), "the raft needs supports"
    plate.omfs_print.supports = True
    vertices, triangles = print_scene.raft_arrays(plate)
    n = len(vertices) // 2
    foot, top = vertices[:n], vertices[n:]
    assert np.allclose(foot[:, 2], 0) and np.allclose(top[:, 2], plate.omfs_print.raft_thickness)
    assert (np.linalg.norm(top[:, :2], axis=1) > np.linalg.norm(foot[:, :2], axis=1)).all(), "the top overhangs: bevelled edge"
    edges = np.sort(np.vstack((triangles[:, (0, 1)], triangles[:, (1, 2)], triangles[:, (2, 0)])), axis=1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all(), "raft closed"
    half = print_scene.printer_of(plate)["height"] / 2
    for gap, colour in ((1.0, print_scene.OUTSIDE_COLOUR), (5.0, print_scene.RAFT_COLOUR)):      # raft: 3 mm past the part
        part.location.y += half - gap - print_scene.world_box(part)[1][1]
        print_scene.update_raft(plate, force=True)
        print_scene.check_volume(plate)
        raft = print_scene.of_kind(plate, 'RAFT')[0]
        assert not part.omfs_print.outside and np.allclose(raft.color, colour, atol=1e-3), f"raft colour, part {gap} mm from the edge"
    part.location.y = 0.0
    plate.omfs_print.supports = False

    part.location.x = 200.0                                                      # off the plate
    print_scene.check_volume(plate)
    assert part.omfs_print.outside and np.allclose(part.color, print_scene.OUTSIDE_COLOUR, atol=1e-3)
    assert any(not ok and "Hors du volume" in text for ok, text in print_scene.checks(plate))
    part.location.x = 0.0
    print_scene.check_volume(plate)
    assert not part.omfs_print.outside
    name = print_scene.file_name(plate)
    assert name.startswith("CAS01_Print_guide_") and name.endswith(".goo")

    remove_print_scene()
    guide.omfs_print.pick = False
    for obj in (guide, bone):
        bpy.data.objects.remove(obj)


def test_print_recalculate_button_without_auto():
    """With "Auto" off, a turned part waits, and "Recalculer les supports" starts one run, once (it started none:
    surgeon, 2026-12-28, "en attente" for ever)."""
    started = []

    class FakeJob:
        def __init__(self, scene, part):
            started.append(part.name)
            self.made_for, self.error, self.cancel = print_scene.signature(scene, part), None, threading.Event()
            self.result = print_chain.SupportPreview(np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 4), int), 5.0, 1.0, 10, [])
            self.thread = threading.Thread(target=lambda: None)      # never started: not alive, so finished

    def ticks(start):
        for i in range(5):
            print_scene.tick_part(plate, part, start + i)
    real, print_scene.Job = print_scene.Job, FakeJob
    try:
        bpy.ops.omfs.print_test_piece()
        plate = print_scene.print_scene()
        part = print_scene.parts(plate)[0]
        plate.omfs_print.live = False
        ticks(100.0)
        assert not started and part.omfs_print.state == 'WAIT', "Auto off: nothing starts by itself"
        with bpy.context.temp_override(scene=plate):
            bpy.ops.omfs.print_refresh()
        ticks(200.0)
        assert started == [part.name] and part.omfs_print.state == 'OK', (started, part.omfs_print.state)
        part.rotation_euler.x += 0.2
        ticks(300.0)
        assert len(started) == 1 and part.omfs_print.state == 'WAIT', "turned again: waits for the button again"
    finally:
        print_scene.Job = real
        remove_print_scene()


def test_print_test_piece_to_goo():
    """Integration, only when PrusaSlicer and UVtools are installed: the synthetic test piece gets supports that
    stay off its bearing face, and exports to a .goo whose settings match the profiles, with nothing floating."""
    mesh = print_scene.test_piece_mesh()
    assert print_scene.open_edges(mesh) == 0 and 1300 < print_scene.mesh_volume(mesh) < 1700
    flagged = print_scene.get_bearing(mesh)
    assert flagged.any() and all(p.normal.z < -0.9 for p in mesh.polygons if flagged[p.index])
    bpy.data.meshes.remove(mesh)
    try:
        print_scene.tools()
    except print_chain.ToolMissing:
        print("  (PrusaSlicer / UVtools not installed: export not tested)")
        return
    bpy.ops.omfs.print_test_piece()
    plate = print_scene.print_scene()
    part = print_scene.parts(plate)[0]
    print_scene.update_all_now(plate)
    supports = part.omfs_print.supports
    assert part.omfs_print.state == 'OK' and supports is not None and len(supports.data.vertices) > 1000
    assert 4.0 < part.omfs_print.lift < 6.0 and abs(print_scene.world_box(part)[0][2] - part.omfs_print.lift) < 1e-3
    # no support above the bearing face (it is on top): nothing of the preview reaches the part's upper half
    low, high = print_scene.world_box(part)
    assert print_scene.world_box(supports)[1][2] < high[2] - 1.0, "supports stay under the part"
    assert all(ok for ok, _text in print_scene.checks(plate)), print_scene.checks(plate)
    assert len(print_scene.of_kind(plate, 'RAFT')) == 1
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / print_scene.file_name(plate)
        result = print_scene.export_now(plate, path)
        assert result.problems == [], result.problems
        assert path.exists() and path.with_suffix(".json").exists()
        found = print_chain.goo_properties(path, print_scene.tools()[1])
        assert found["Version"] == "30" and found["MachineName"] == "Elegoo Mars 4 Ultra" and found["LayerHeight"] == "0.03"
        assert abs(result.layers - print_scene.estimates(plate)["layers"]) < 30, "the estimate before export is close"
    remove_print_scene()



def test_print_supports_under_an_asymmetric_part():
    """Integration (PrusaSlicer installed): an asymmetric part, turned, gets its supports under itself, not beside
    it (surgeon, 2026-12-20: PrusaSlicer centres a part on its turned box, the part turns about its own origin);
    the support preview is off by default (it slowed orienting)."""
    try:
        print_scene.tools()
    except print_chain.ToolMissing:
        print("  (PrusaSlicer not installed: not tested)")
        return
    scene = bpy.context.scene
    bm = bmesh.new()
    for size, offset in (((30, 6, 4), (0, 0, 0)), ((6, 6, 24), (12, 0, 14))):   # an L: a bar, a tower at one end
        made = bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=size, verts=made["verts"])
        bmesh.ops.translate(bm, vec=offset, verts=made["verts"])
    mesh = bpy.data.meshes.new("L")
    bm.to_mesh(mesh)
    bm.free()
    piece = bpy.data.objects.new("Pièce en L", mesh)
    scene.collection.objects.link(piece)
    piece.omfs.role = 'GUIDE'
    piece.omfs_print.pick = True
    bpy.ops.omfs.print_prepare()
    plate = print_scene.print_scene()
    assert plate.omfs_print.live is False, "support preview off by default"
    part = next(p for p in print_scene.parts(plate) if p.omfs_print.source == piece.name)
    part.rotation_euler = (radians(35), radians(25), 0.0)
    plate.view_layers[0].update()
    print_scene.update_supports_now(plate, part)
    supports = part.omfs_print.supports
    assert supports is not None and len(supports.data.vertices)
    low, high = print_scene.world_box(part)
    s_low, s_high = print_scene.world_box(supports)
    assert (s_low[:2] > low[:2] - 2.5).all() and (s_high[:2] < high[:2] + 2.5).all(), (low, high, s_low, s_high)
    remove_print_scene()
    bpy.data.objects.remove(piece)


def synthetic_segmentation(folder):
    """A small DentalSeg-like probabilities file (no patient data): a "mandible" bar with a piece of "maxilla"
    stuck to its end (the error seen on a real scan), a separate "vertebra" piece of mandible, and an axis order
    and sign like a real CBCT (voxel axes permuted and flipped, 0.4 x 0.4 x 0.6 mm)."""
    shape = (40, 30, 24)
    data = np.zeros((5,) + shape, np.uint8)
    x, y, z = np.meshgrid(*[np.arange(n) for n in shape], indexing='ij')

    def blob(k, low, high):
        inside = (x >= low[0]) & (x < high[0]) & (y >= low[1]) & (y < high[1]) & (z >= low[2]) & (z < high[2])
        data[k][inside] = 255
    blob(1, (4, 10, 8), (26, 18, 14))          # mandible bar
    blob(0, (26, 10, 8), (32, 18, 14))         # "maxilla" glued to its end: really mandible
    blob(1, (4, 22, 16), (10, 27, 21))         # a separate piece labelled mandible
    blob(0, (14, 2, 2), (36, 8, 20))           # the real maxilla, apart
    blob(4, (8, 13, 10), (22, 15, 12))         # a canal inside the mandible
    data[4][(x >= 8) & (x < 22) & (y >= 13) & (y < 15) & (z >= 10) & (z < 12)] = 255
    data[1][data[4] > 127] = 0
    for k in range(5):                         # soft edges, like probabilities
        soft = data[k].astype(float)
        for axis in range(3):
            soft = (np.roll(soft, 1, axis) + 2 * soft + np.roll(soft, -1, axis)) / 4
        data[k] = np.clip(soft, 0, 255).astype(np.uint8)
    directions = np.array(((0.0, 0.4, 0.0), (0.0, 0.0, -0.4), (-0.6, 0.0, 0.0)))   # i -> +Y, j -> -Z, k -> -X
    origin = np.array((50.0, -100.0, 20.0))
    path = Path(folder) / "synthetic_probabilites.nrrd"
    volume_scene.write_nrrd(path, volume_scene.Volume(data, directions, origin))
    return path, data, directions, origin


def test_volume_segmentation_workspace():
    """A probabilities .nrrd opens as one surface per structure in the patient's coordinates; pieces are counted;
    a mislabelled piece is given to the right structure (and undone); the result is imported with its roles."""
    plan = bpy.context.scene
    with tempfile.TemporaryDirectory() as folder:
        path, data, directions, origin = synthetic_segmentation(folder)
        volume = volume_scene.read_nrrd(path)
        assert volume.probabilities and volume.data.shape == data.shape and (volume.data == data).all()
        assert np.allclose(volume.directions, directions) and np.allclose(volume.origin, origin)
        bpy.ops.omfs.volume_open(filepath=str(path))
    scene = volume_scene.volume_scene()
    assert scene is not None and scene is not plan and scene.omfs_volume.source_scene == plan
    mandible, maxilla = volume_scene.structure(scene, 1), volume_scene.structure(scene, 0)
    assert mandible.name.startswith(volume_scene.PREFIX) and volume_scene.structure_name(mandible) == "Mandibule"
    assert np.allclose(mandible.color, volume_scene.STRUCTURES[1][2], atol=1e-3), "its own colour, not the role's"
    co = np.empty(len(mandible.data.vertices) * 3)
    mandible.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    voxels = volume.to_world(np.argwhere(data[1] > 127))
    assert (co.min(axis=0) > voxels.min(axis=0) - 0.7).all() and (co.max(axis=0) < voxels.max(axis=0) + 0.7).all(), \
        "the surface wraps the voxels, in patient coordinates"
    mandible.omfs_vol.min_piece = maxilla.omfs_vol.min_piece = 0.0     # count every piece (these are small)
    bpy.context.view_layer.update()
    sizes = volume_scene.count_pieces(scene, mandible)
    assert len(sizes) == 2 and sizes[0] > sizes[1] > 0, sizes
    assert len(volume_scene.count_pieces(scene, maxilla)) == 2

    glued = volume.to_world((28.0, 14.0, 11.0))            # inside the "maxilla" piece glued to the mandible
    message = volume_scene.correct(scene, maxilla, Vector(glued), 1)
    assert "donné à « Mandibule »" in message, message
    bpy.context.view_layer.update()
    assert len(volume_scene.count_pieces(scene, maxilla)) == 1, "the glued piece left the maxilla"
    after = volume_scene.count_pieces(scene, mandible)
    assert len(after) == 2 and after[0] > sizes[0] + 15, "the mandible grew by that piece, still two pieces"
    separate = volume.to_world((7.0, 24.0, 18.0))
    assert "supprimé" in volume_scene.correct(scene, mandible, Vector(separate), None)
    bpy.context.view_layer.update()
    assert len(volume_scene.count_pieces(scene, mandible)) == 1, "one mandible"
    bpy.ops.omfs.volume_undo()
    bpy.context.view_layer.update()
    assert len(volume_scene.count_pieces(scene, mandible)) == 2, "undo puts the piece back"

    mandible.omfs_vol.min_piece = 50.0                      # hides the small piece without touching the voxels
    bpy.context.view_layer.update()
    assert len(volume_scene.count_pieces(scene, mandible)) == 1
    bpy.ops.omfs.volume_import()
    made = {o.name: o for o in plan.objects if o.omfs.made_by == "Segmentation"}
    assert {"Maxillaire", "Mandibule", "Canal mandibulaire"} <= set(made), sorted(made)
    assert made["Mandibule"].omfs.role == 'BONE' and made["Canal mandibulaire"].omfs.role == 'NERVE'
    assert locking.is_locked(made["Mandibule"]) and made["Mandibule"].data.attributes.get(volume_scene.ISLAND) is None
    bpy.ops.omfs.volume_import()                            # again: replaces, never duplicates
    assert sum(1 for o in plan.objects if o.omfs.made_by == "Segmentation" and o.name.startswith("Mandibule")) == 1
    for obj in [o for o in plan.objects if o.omfs.made_by == "Segmentation"]:
        bpy.data.objects.remove(obj)
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj)
    bpy.data.scenes.remove(scene)


def test_mandible_from_hounsfield():
    """Segmentation workspace: the mandible redrawn from the CBCT (a stand-in mandible_hu.py here; its own rules:
    tests/test_mandible_hu.py). Started only for the segmentation's own CBCT, on the voxels as corrected, one
    correction to undo; again with another threshold, it starts from the AI's mandible; a piece corrected
    meanwhile restarts it; an error leaves everything as it was."""
    plan = bpy.context.scene
    case = plan.omfs_case
    saved = new_case.segmentation_python, new_case.segmentation_folder
    kept = case.cbct, case.segmentation_file, case.result
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        path, data, _directions, _origin = synthetic_segmentation(folder)
        cbct, other, tools = folder / "synthetic", folder / "someone_else", folder / "tools"
        for made in (cbct, other, tools):
            made.mkdir()
        (tools / "mandible_hu.py").write_text(             # map 1 gets the first voxels of the volume (HU / 100)
            "import json, sys\n"
            "given, out = sys.argv[2], sys.argv[4]\n"
            "hu = float(sys.argv[6]) if len(sys.argv) > 6 else 400.0\n"
            "if hu > 2000: sys.exit('Le CBCT et la segmentation ne vont pas ensemble')\n"
            "raw = open(given, 'rb').read()\n"
            "end = raw.index(b'\\n\\n') + 2\n"
            "body = bytearray(raw[end:])\n"
            "for i in range(int(hu / 100)): body[5 * i + 1] = 255\n"
            "open(out, 'wb').write(raw[:end] + body)\n"
            "print('lecture du CBCT')\n"
            "print(json.dumps(dict(seuil=hu, volume_ia=1, volume=2, ajoute=1, retire=0, repris_au_maxillaire=0)))\n")
        new_case.segmentation_python = lambda: Path(sys.executable)
        new_case.segmentation_folder = lambda: tools

        def finish():
            while mandible_fusion.running():
                mandible_fusion._Job.thread.join(timeout=60)
                mandible_fusion.poll()

        try:
            case.cbct, case.segmentation_file, case.result = "", "", ""
            bpy.ops.omfs.volume_open(filepath=str(path))
            scene = volume_scene.volume_scene()
            volume = volume_scene.volume_of(scene)
            assert "CBCT introuvable" in mandible_fusion.problem(scene)
            case.cbct = str(other)
            assert not mandible_fusion.start_if_ready(scene), "another CBCT: never by itself"
            case.cbct = str(cbct)
            assert mandible_fusion.start_if_ready(scene) and mandible_fusion.running(volume)
            finish()
            assert mandible_fusion.applied(volume) and volume.message == "", volume.message
            assert (volume.data[1, :4, 0, 0] == 255).all() and volume.data[1, 4, 0, 0] == data[1, 4, 0, 0]
            assert (volume.data[[0, 2, 3, 4]] == data[[0, 2, 3, 4]]).all()
            assert scene.omfs_volume.mandible_hu == 400.0 and len(volume.undo) == 1

            scene.omfs_volume.mandible_hu = 200.0                # less bone: what 400 HU added goes away
            with bpy.context.temp_override(scene=scene):
                bpy.ops.omfs.mandible_fusion()
            finish()
            assert (volume.data[1, :2, 0, 0] == 255).all() and volume.data[1, 2, 0, 0] == data[1, 2, 0, 0]
            assert len(volume.undo) == 1, "replaced, not piled up"

            volume_scene.undo(volume)
            assert (volume.data == data).all() and not mandible_fusion.applied(volume), "the AI's mandible is back"

            mandible_fusion.start(scene, 300.0)                  # a piece corrected while it computes
            glued = volume.to_world((28.0, 14.0, 11.0))
            assert "donné" in volume_scene.correct(scene, volume_scene.structure(scene, 0), Vector(glued), 1)
            finish()
            assert mandible_fusion.applied(volume) and len(volume.undo) == 2
            assert volume.data[1, 28, 14, 11] > 127 and volume.data[1, 2, 0, 0] == 255, "both are there"

            before = volume.data.copy()
            mandible_fusion.start(scene, 3000.0)
            finish()
            assert "ne vont pas ensemble" in volume.message and (volume.data == before).all()

            mandible_fusion.start(scene, 300.0)                  # closed meanwhile: the result is dropped
            bpy.ops.omfs.volume_open(filepath=str(path))
            finish()
            assert (volume_scene.volume_of(scene).data == data).all()
            mandible_fusion.start(scene)
            mandible_fusion.cancel()
            assert not mandible_fusion.running() and (volume_scene.volume_of(scene).data == data).all()
        finally:
            mandible_fusion.cancel()
            new_case.segmentation_python, new_case.segmentation_folder = saved
            case.cbct, case.segmentation_file, case.result = kept
    scene = volume_scene.volume_scene()
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj)
    bpy.data.scenes.remove(scene)


def test_new_case_streamlined():
    """Nouveau cas: a CBCT + two scans. The scans come in with their role and names; a segmentation already next
    to the CBCT is reused (Segmentation workspace), its import gives each scan its partners; a fresh one runs in
    the background (a stand-in segment.py here) and opens when its file appears."""
    plan = bpy.context.scene
    case = plan.omfs_case
    saved = new_case.segmentation_python, new_case.segmentation_folder
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        make_test_case.main(folder / "meshes")
        scans = sorted((folder / "meshes").glob("*scan*.*"))
        assert len(scans) >= 1, sorted(p.name for p in (folder / "meshes").iterdir())
        cbct = folder / "synthetic"                  # a DICOM folder: its result is synthetic_probabilites.nrrd
        cbct.mkdir()
        result, _data, _d, _o = synthetic_segmentation(folder)
        assert new_case.segmentation_result(cbct) == result
        assert new_case.input_problems(case), "empty fields are refused"
        case.cbct, case.upper_file, case.lower_file = str(cbct), str(scans[0]), str(scans[-1])
        case.open_slices, case.reuse = False, True
        case.ai_landmarks = False                    # the AI landmarks have their own test
        bpy.context.scene.omfs_anatomy.enabled = False   # so has the AI anatomy
        assert not new_case.input_problems(case)
        bpy.ops.omfs.new_case()
        upper, lower = plan.objects.get("Empreinte du haut"), plan.objects.get("Empreinte du bas")
        assert upper is not None and lower is not None and upper.omfs.role == lower.omfs.role == 'SCAN'
        assert case.upper == upper and case.lower == lower and not locking.is_locked(upper)
        assert case.status == 'READY' and volume_scene.volume_scene() is not None, "the existing result is reused"
        bpy.ops.omfs.volume_import()
        assert case.status == 'IMPORTED'
        assert upper.omfs_reg.bone.name == "Maxillaire" and lower.omfs_reg.bone.name == "Mandibule"
        steps = new_case.next_steps(plan)
        assert steps[0][0] and steps[1][0] and not steps[2][0], steps
        bpy.ops.omfs.case_arches()
        assert plan.omfs_occlusion.upper == upper and plan.omfs_occlusion.lower == lower
        plan.omfs_occlusion.upper = plan.omfs_occlusion.lower = None

        bpy.ops.omfs.new_case()                      # again: replaces the scans, never duplicates
        assert sum(1 for o in plan.objects if o.name.startswith("Empreinte du haut")) == 1

        tools = folder / "tools"                     # a fresh segmentation, in the background
        (tools / "model" / "Dataset111_453CT").mkdir(parents=True)
        (tools / "segment.py").write_text(
            "import shutil, sys, time\n"
            "print('[00:00:00] Segmentation nnUNet sur le GPU', flush=True)\n"
            f"time.sleep(0.5); shutil.copy({str(result)!r}, sys.argv[-1].rstrip('/') + '_probabilites.nrrd')\n")
        moved = folder / "synthetic_probabilites_saved.nrrd"
        result.rename(moved)
        case.segmentation_file = ""                  # no segmentation given: Démarrer computes one
        new_case.segmentation_python = lambda: Path(sys.executable)
        new_case.segmentation_folder = lambda: tools
        try:
            (tools / "segment.py").write_text((tools / "segment.py").read_text().replace(str(result), str(moved)))
            assert new_case.tool_problem() is None
            with bpy.context.temp_override(scene=plan):       # the reuse above left the Segmentation scene current
                bpy.ops.omfs.new_case()
            assert case.status == 'RUNNING' and new_case.running()
            try:
                with bpy.context.temp_override(scene=plan):
                    bpy.ops.omfs.new_case()
                raise AssertionError("one job at a time")
            except RuntimeError as error:
                assert "déjà en cours" in str(error)
            new_case._Job.process.wait(timeout=30)
            new_case.poll()
            assert case.status == 'READY' and result.exists(), (case.status, case.message)
        finally:
            new_case.segmentation_python, new_case.segmentation_folder = saved
    for obj in [o for o in plan.objects if o.omfs.made_by == "Segmentation" or o.name.startswith("Empreinte du")]:
        bpy.data.objects.remove(obj)
    scene = volume_scene.volume_scene()
    if scene is not None:
        for obj in list(scene.objects):
            bpy.data.objects.remove(obj)
        bpy.data.scenes.remove(scene)
    case.upper = case.lower = None
    case.status, case.ai_landmarks = 'NONE', True


def test_new_case_cbct_alone():
    """Nouveau cas with the CBCT alone (a file, no folder needed, no scans): Démarrer works; a scan added later
    with "Importer les scans" gets its partners without restarting the segmentation, and never replaces a scan
    already there. A wrong scan path is refused."""
    plan = bpy.context.scene
    case = plan.omfs_case
    case.cbct = case.upper_file = case.lower_file = ""
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        make_test_case.main(folder / "meshes")
        scans = sorted((folder / "meshes").glob("*scan*.*"))
        (folder / "synthetic").mkdir()
        cbct = folder / "synthetic" / "IM0001.dcm"          # one DICOM file chosen, not the folder
        cbct.write_bytes(b"")
        result, _data, _d, _o = synthetic_segmentation(folder)
        assert new_case.segmentation_result(cbct) == result, "a file of the series: same result as its folder"
        case.cbct = str(cbct)
        case.open_slices, case.reuse = False, True
        case.ai_landmarks = False                    # the AI landmarks have their own test
        bpy.context.scene.omfs_anatomy.enabled = False   # so has the AI anatomy
        assert not new_case.input_problems(case), new_case.input_problems(case)
        case.upper_file = str(folder / "absent.stl")
        assert any("introuvable" in p for p in new_case.input_problems(case)), "a wrong scan path is refused"
        case.upper_file = ""
        bpy.ops.omfs.new_case()
        assert not any(o.name.startswith("Empreinte du") for o in plan.objects), "CBCT alone: no scan"
        assert case.status == 'READY'
        with bpy.context.temp_override(scene=plan):
            bpy.ops.omfs.volume_import()
        assert case.status == 'IMPORTED'
        steps = new_case.next_steps(plan)
        assert not steps[0][0] and steps[1][0] and len(steps) == 3, steps      # no registration step yet

        assert not bpy.types.OMFS_OT_case_import_scans.poll(bpy.context), "nothing to import"
        case.upper_file = str(scans[0])
        with bpy.context.temp_override(scene=plan):
            bpy.ops.omfs.case_import_scans()
        upper = plan.objects.get("Empreinte du haut")
        assert upper is not None and case.upper == upper and upper.omfs.role == 'SCAN'
        assert upper.omfs_reg.bone.name == "Maxillaire"        # (the synthetic segmentation has no teeth)
        assert case.status == 'IMPORTED', "the segmentation was not restarted"
        assert not new_case.missing_scans(plan), "the upper scan is there: not imported twice"
        assert len(new_case.next_steps(plan)) == 4
    for obj in [o for o in plan.objects if o.omfs.made_by == "Segmentation" or o.name.startswith("Empreinte du")]:
        bpy.data.objects.remove(obj)
    scene = volume_scene.volume_scene()
    if scene is not None:
        for obj in list(scene.objects):
            bpy.data.objects.remove(obj)
        bpy.data.scenes.remove(scene)
    case.upper = case.lower = None
    case.cbct = case.upper_file = case.lower_file = ""
    case.status, case.ai_landmarks = 'NONE', True


def test_ai_landmarks_job_and_display():
    """AI landmarks: queued by Démarrer, started when the segmentation ends (a stand-in landmarks_ai.py here), nothing placed
    when ready; "Afficher les repères IA" places them tagged AI (orange) on the nearest bone, never over a landmark
    placed by hand; the result next to the CBCT is reused by the next Démarrer; the checkbox off = no job."""
    plan = bpy.context.scene
    case = plan.omfs_case
    saved = new_case.segmentation_python, new_case.segmentation_folder
    for obj in landmarks.all_landmarks(plan):            # earlier tests' landmarks would count as hand-placed
        bpy.data.objects.remove(obj)
    bone = box_object("AI jaw", 'BONE', (0, 0, -50), (60, 40, 30))
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        cbct = folder / "cas"                              # a DICOM folder: results named cas_*
        cbct.mkdir()
        tools = folder / "tools"
        (tools / "model" / "Dataset111_453CT").mkdir(parents=True)
        (tools / "model" / "ALI" / "Lower_Bones_2").mkdir(parents=True)
        (tools / "ali" / "ALI_CBCT").mkdir(parents=True)
        (tools / "ali" / "ALI_CBCT" / "ALI_CBCT.py").write_text("")
        (tools / "segment.py").write_text("import time; time.sleep(30)\n")      # stays busy: not under test
        points = {"POG": [0.0, -20.0, -60.0], "ME": [0.0, -15.0, -65.0], "N": [0.0, -5.0, 25.0]}
        (tools / "landmarks_ai.py").write_text(
            "import json, sys, time\n"
            "print('[00:00:00] Repères 1/1 : Lower_Bones_2', flush=True)\n"
            "out = sys.argv[sys.argv.index('--sortie') + 1]\n"
            "name = sys.argv[-1].rstrip('/').split('/')[-1]\n"
            f"time.sleep(0.5); json.dump({{'omfs': {points!r}}}, open(out + '/' + name + '_reperes_ia.json', 'w'))\n")
        new_case.segmentation_python = lambda: Path(sys.executable)
        new_case.segmentation_folder = lambda: tools
        try:
            assert new_case.landmark_tool_problem() is None
            case.cbct, case.upper_file, case.lower_file = str(cbct), "", ""
            case.open_slices, case.reuse, case.ai_landmarks = False, False, True
            plan.omfs_anatomy.enabled = False
            with bpy.context.temp_override(scene=plan):
                bpy.ops.omfs.new_case()
            assert new_case.running() and not new_case.landmarks_running(), "the segmentation first, alone"
            assert case.lm_status == 'WAITING'
            new_case.cancel_segmentation()              # its end (ready or not) starts the landmarks
            new_case._Job.process.wait(timeout=10)
            new_case.poll()
            assert new_case.landmarks_running() and case.lm_status == 'RUNNING'
            new_case._LmJob.process.wait(timeout=30)
            new_case.poll_landmarks()
            assert case.lm_status == 'READY' and new_case.landmarks_ready(plan) == folder / "cas_reperes_ia.json"
            assert landmarks.find(plan, 'POG') is None, "nothing placed when the job ends"

            manual = landmarks.place(plan, 'ME', (1, -15, -64), bone)          # the surgeon's: kept
            with bpy.context.temp_override(scene=plan):
                bpy.ops.omfs.show_ai_landmarks()
            pog = landmarks.find(plan, 'POG')
            assert pog.omfs.made_by == landmarks.AI_TAG
            assert pog.omfs.surface == landmarks.nearest_surface(plan, pog.location).name != ""
            assert point_balls.ball_colour(pog) == params.LANDMARK_AI_COLOUR
            assert landmarks.find(plan, 'ME') == manual and manual.omfs.made_by == "", "a hand-placed one is kept"
            assert tuple(manual.location) == (1, -15, -64)
            assert {o.omfs.landmark for o in landmarks.ai_to_check(plan)} == {'POG', 'N'}
            # A result carrying the raw ALI points is mapped again with today's table (here: sella, not in "omfs").
            shutil.copy(Path(__file__).resolve().parents[1] / "segmentation" / "ali_coords.py", tools)
            older = folder / "older_reperes_ia.json"
            older.write_text(json.dumps({"omfs": {}, "ali": {"S": [0.0, 30.0, 10.0], "RMCo": [-40.0, 60.0, 0.0],
                                                    "RLCo": [-60.0, 62.0, 2.0], "Gn": [0.0, -18.0, -64.0]}}))
            placed, _kept = landmarks.show_ai(plan, older)
            assert set(placed) == {'S', 'HA_R'} and landmarks.find(plan, 'S').omfs.made_by == landmarks.AI_TAG
            assert tuple(landmarks.find(plan, 'HA_R').location) == (-50, 61, 1), "hinge axis: between the poles"
            pog.omfs.surface = ""                       # shown before the bone was imported:
            new_case.structures_imported(plan, [])      # the import gives it its bone
            assert pog.omfs.surface == landmarks.nearest_surface(plan, pog.location).name

            case.reuse = True                                  # next Démarrer: the result next to the CBCT
            assert new_case.start_case_landmarks(plan, cbct) == "repères IA existants"
            assert not new_case.landmarks_running()
            case.ai_landmarks = False
            assert new_case.start_case_landmarks(plan, cbct) == "", "switched off: no job"
        finally:
            new_case.cancel_segmentation()
            new_case.cancel_landmarks()
            new_case.segmentation_python, new_case.segmentation_folder = saved
    for obj in [o for o in plan.objects if o.omfs.role == 'LANDMARK' or o == bone or o.name.startswith("Empreinte du")]:
        bpy.data.objects.remove(obj)
    case.cbct = ""
    case.status, case.lm_status, case.lm_result, case.ai_landmarks = 'NONE', 'NONE', "", True


def test_anatomy_job_and_import():
    """Skin and airway by AI (AMASSS, a stand-in anatomy_ai.py here): waits for the segmentation, starts when
    it ends; "Importer" brings the surfaces in (roles, locked, tagged AI so no tool takes them for the jaw bone); an
    older result's vertebrae and landmarks are skipped (dropped 2026-12-04); a second import replaces, not duplicates."""
    from omfs_planner import anatomy
    plan = bpy.context.scene
    case, props = plan.omfs_case, plan.omfs_anatomy
    saved = new_case.segmentation_python, new_case.segmentation_folder
    for obj in landmarks.all_landmarks(plan):
        bpy.data.objects.remove(obj)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        cbct = folder / "cas"
        cbct.mkdir()
        tools = folder / "tools"
        (tools / "model" / "Dataset111_453CT").mkdir(parents=True)
        (tools / "model" / "AMASSS" / "SKIN").mkdir(parents=True)
        (tools / "ali" / "AMASSS_CLI").mkdir(parents=True)
        (tools / "ali" / "AMASSS_CLI" / "AMASSS_CLI.py").write_text("")
        (tools / "segment.py").write_text("import time; time.sleep(30)\n")
        stl = ("solid t\n" + "".join(f"facet normal 0 0 0\nouter loop\n" + "".join(f"vertex {v}\n" for v in tri)
                                    + "endloop\nendfacet\n"
                                    for tri in (("1000 0 0", "1010 0 0", "1000 10 0"), ("1000 0 0", "1000 10 0", "1000 0 10"),
                                                ("1000 0 0", "1000 0 10", "1010 0 0"), ("1010 0 0", "1000 0 10", "1000 10 0")))
               + "endsolid t\n")
        result = {"surfaces": {"SKIN": "cas_peau.stl", "UAW": "cas_voies_aeriennes.stl", "CV": "cas_vertebres.stl"},
                  "volumes_cm3": {"SKIN": 2284.0, "UAW": 35.7, "CV": 33.5},
                  "omfs": {"OD": [1002.0, 3.0, 9.0], "ATL_S": [1001.0, 1.0, 8.0]}, "peau_coupee": True}
        (tools / "anatomy_ai.py").write_text(
            "import json, sys, time\n"
            "out = sys.argv[sys.argv.index('--sortie') + 1]\n"
            f"for name in {list(result['surfaces'].values())!r}: open(out + '/' + name, 'w').write({stl!r})\n"
            f"time.sleep(0.3); json.dump({result!r}, open(out + '/cas_anatomie_ia.json', 'w'))\n")
        new_case.segmentation_python = lambda: Path(sys.executable)
        new_case.segmentation_folder = lambda: tools
        try:
            assert anatomy.tool_problem() is None
            case.cbct, case.upper_file, case.lower_file = str(cbct), "", ""
            case.open_slices, case.reuse, case.ai_landmarks, props.enabled = False, False, False, True
            case.lm_status = 'NONE'
            with bpy.context.temp_override(scene=plan):
                bpy.ops.omfs.new_case()
            assert new_case.running() and not anatomy.running() and props.status == 'WAITING', "after the segmentation"
            new_case.cancel_segmentation()
            new_case._Job.process.wait(timeout=10)
            new_case.poll()
            assert anatomy.running() and props.status == 'RUNNING'
            anatomy._Job.process.wait(timeout=30)
            anatomy.poll()
            assert props.status == 'READY' and anatomy.ready(plan) == folder / "cas_anatomie_ia.json"
            assert not anatomy.imported(plan), "nothing enters the plan when the job ends"

            with bpy.context.temp_override(scene=plan):
                bpy.ops.omfs.anatomy_import()
            done = anatomy.imported(plan)
            assert set(done) == {"SKIN", "UAW"}, "an older result's vertebrae are skipped"
            assert done["SKIN"].omfs.role == 'SKIN' and done["UAW"].omfs.role == 'AIRWAY'
            assert all(o.hide_select and o.omfs.made_by == anatomy.MADE_BY for o in done.values()), "locked, tagged"
            assert osteotomy._is_bone(None, done["SKIN"]), "any surface can be chosen (surgeon, 2026-12-17)"
            assert anatomy.airway_volume(plan) == 35.7
            assert landmarks.find(plan, 'OD') is None, "no landmark from AMASSS any more"
            count = len(bpy.data.objects)
            with bpy.context.temp_override(scene=plan):
                bpy.ops.omfs.anatomy_import()
            assert len(bpy.data.objects) == count, "a second import replaces"

            case.reuse = True
            assert anatomy.start_case(plan, cbct) == "anatomie IA existante" and not anatomy.running()
            props.enabled = False
            assert anatomy.start_case(plan, cbct) == "", "switched off: no job"
        finally:
            new_case.cancel_segmentation()
            anatomy.cancel()
            new_case.segmentation_python, new_case.segmentation_folder = saved
            for obj in list(anatomy.imported(plan).values()) + landmarks.all_landmarks(plan):
                bpy.data.objects.remove(obj)
            props.enabled, props.status, props.result = False, 'NONE', ""
            case.reuse = True


def test_soft_tissue_follows_the_bone():
    """Soft tissue: bound to a moving chin segment, the skin in front of it moves with it by the ratio, the skin
    in front of the fixed bone doesn't; unticked = pre-op skin; the skin's mesh data never changes; the pre-op
    profile is a linked, see-through copy."""
    scene = bpy.context.scene
    for obj in landmarks.all_landmarks(scene):                 # no landmarks: the default ratio applies
        bpy.data.objects.remove(obj)
    x0 = 1000.0                                                # away from the other tests' objects
    fixed = box_object("ST upper jaw", 'BONE', (x0, 0, -20), (60, 40, 30))     # z -35..-5
    chin = box_object("ST chin", 'SEGMENT', (x0, 0, -55), (60, 40, 30))        # z -70..-40
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=30, y_subdivisions=60, size=1)
    skin = bpy.context.active_object
    skin.name = "ST skin"
    skin.scale = (60, 1, 1)
    skin.rotation_euler = (radians(90), 0, 0)                  # a vertical sheet ...
    skin.location = (x0, -32, -40)                             # ... 12 mm in front of both blocks, z -70..-10
    skin.scale = (60, 60, 1)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    skin.omfs.role = 'SKIN'
    before = [tuple(v.co) for v in skin.data.vertices]
    movement.init_segment(scene, chin, kind='GENIO')
    assert chin in [s for s, _m in soft_tissue.movers(scene)]
    soft_tissue.bind(scene, skin)
    assert soft_tissue.is_bound(skin) and soft_tissue.skin_of(scene) == skin, "the bound skin is the one"

    chin.matrix_world = Matrix.Translation((0, -5, 0)) @ Matrix(chin.omfs_move.preop)   # 5 mm forward
    bpy.context.view_layer.update()
    evaluated = skin.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    moved = np.array([v.co.y for v in evaluated.vertices]) - np.array([v[1] for v in before])
    z = np.array([v[2] for v in before]) + skin.location.z
    front = moved[z < -55]                                     # in front of the chin
    upper = moved[z > -25]                                     # in front of the fixed bone
    expected = -5 * params.SOFT_DEFAULT_RATIO
    assert abs(front.mean() - expected) < 0.3, (front.mean(), expected)
    assert abs(upper).max() < 0.2, abs(upper).max()
    assert [tuple(v.co) for v in skin.data.vertices] == before, "the skin's mesh data never changes"

    scene.omfs_soft.predicted = False
    evaluated = skin.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    assert np.allclose([v.co.y for v in evaluated.vertices], [v[1] for v in before]), "unticked: pre-op skin"
    scene.omfs_soft.predicted = True
    scene.omfs_soft.preop = True
    ghost = soft_tissue.preop_copy(scene, skin)
    assert ghost is not None and ghost.data == skin.data and ghost.omfs.role == 'SKIN' and not ghost.modifiers
    assert soft_tissue.skin_of(scene) == skin, "the pre-op copy is never the skin to deform"
    scene.omfs_soft.preop = False
    assert soft_tissue.preop_copy(scene, skin) is None
    for obj in (fixed, chin, skin):
        bpy.data.objects.remove(obj)


def test_installation_checklist_and_job():
    """The checklist lists every component; the segmentation Python found in order (preferences, the installer's
    .venv, the conda default); "Installer ce qui manque" runs install.py in the background and reads its steps."""
    keys = [c[0] for c in installation.components()]
    assert keys == ["blender", "computer", "python", "model", "landmarks", "anatomy", "git", "prusaslicer", "uvtools"], keys
    saved = new_case.segmentation_folder
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        new_case.segmentation_folder = lambda: folder
        try:
            assert new_case.segmentation_python() == Path(os.path.expanduser(params.DICOM_PYTHON))
            (folder / ".venv" / "bin").mkdir(parents=True)
            (folder / ".venv" / "bin" / "python").write_text("")
            assert new_case.segmentation_python() == folder / ".venv" / "bin" / "python", "the installer's env first"
            assert installation.segmentation_missing(), "no weights yet"
            (folder / "install.py").write_text(
                "import time\nprint('ÉTAPE 5/6 : poids', flush=True)\nprint('AVANCE 40', flush=True)\n"
                "time.sleep(0.6)\nprint('TERMINÉ', flush=True)\n")
            installation.start_install()
            assert installation.installing()
            time.sleep(0.3)
            text, percent, _last = installation.install_progress()
            assert text.startswith("ÉTAPE 5/6") and percent == 40, (text, percent)
            installation._Install.process.wait(timeout=20)
            installation._watch()
            assert installation._Install.result == "TERMINÉ" and not installation.installing()
        finally:
            new_case.segmentation_folder = saved
    assert (REPO / "segmentation" / "install.py").exists() and (REPO / "segmentation" / "requirements.lock.txt").exists()


def test_ortho_osteotomies():
    """Le Fort I: a line of points across the front of a "maxilla", pushed back, separates the lower part (distal)
    from the rest; a bone already apart (a "vertebra") stays fixed. BSSO: a cut each side of a "mandible" bar gives
    the distal body and two proximal parts. The bones' own meshes are never changed."""
    scene = bpy.context.scene
    maxilla = dense_box("Maxillaire", 'BONE', (0, 0, 0), (60, 50, 40))               # front face at y = -25
    vertebra = dense_box("Vertebre", 'BONE', (0, 60, -15), (10, 10, 10))
    joined = bpy.data.meshes.new("Maxillaire")                                         # one object, two bones apart
    bm = bmesh.new()
    for obj in (maxilla, vertebra):
        part = obj.data.copy()
        part.transform(obj.matrix_world)
        bm.from_mesh(part)
        bpy.data.meshes.remove(part)
    bm.to_mesh(joined)
    bm.free()
    bpy.data.objects.remove(vertebra)
    old = maxilla.data
    maxilla.data = joined
    bpy.data.meshes.remove(old)
    maxilla.location = (0, 0, 0)
    bpy.context.view_layer.update()
    faces_before = len(maxilla.data.polygons)
    assert ortho_osteotomy.bone(scene, 'MAXILLA') == maxilla, "found by its name"
    points = [Vector((x, -25.0, -5.0)) for x in (-28, -10, 10, 28)]                   # across the front, 5 mm below centre
    cut = ortho_osteotomy.make_cut(scene, 'LEFORT', maxilla, points, Vector((0, 1, 0)))
    assert len(cut.data.polygons) == 0 and len(cut.data.edges) > 3, "before the stops: the line alone"
    pieces, warning = ortho_osteotomy.separate(bpy.context, maxilla)
    assert not pieces and "stops" in warning, "no separation without the two posterior stops"
    for side, x in (('R', -30.0), ('L', 30.0)):                                       # pterygomaxillary junctions
        ortho_osteotomy.set_stop(scene, cut, side, Vector((x, 15.0, -5.0)))
    stop = ortho_osteotomy.stop_point(cut, 'R')
    assert np.allclose(stop.color, ortho_osteotomy.STOP_COLOUR), "stop blue (not the role's colour)"
    assert np.allclose(ortho_osteotomy.front_points(cut)[0].color, ortho_osteotomy.FRONT_COLOUR)
    verts = np.array([v.co for v in cut.data.vertices])
    assert abs(verts[:, 1].max() - 15.0) < 1e-4, "the first plane stops at the stop plane"
    assert abs(verts[:, 2].min() - (-5.0 - params.ORTHO_PTM_DROP)) < 1e-4, "then down at 90 degrees"
    assert verts[:, 0].max() > 30 + params.ORTHO_END_EXTENSION_LEFORT - 3, "wide laterally"
    cut = ortho_osteotomy.make_cut(scene, 'LEFORT', maxilla, points, Vector((0, 1, 0)))   # redrawn: stops kept
    assert ortho_osteotomy.stops_ready(cut)
    pieces, warning = ortho_osteotomy.separate(bpy.context, maxilla)
    assert warning is None, warning
    named = {p.name: p for p in pieces}
    distal, proximal = named["Maxillaire distal (Le Fort I)"], named["Maxillaire proximal"]
    assert distal.omfs.role == 'SEGMENT' and proximal.omfs.role == 'BONE' and locking.is_locked(proximal)
    vd, cd = ortho_osteotomy.mesh_volume(distal.data)
    vp, _cp = ortho_osteotomy.mesh_volume(proximal.data)
    k = params.ORTHO_KERF / 2
    expected = 60 * (40 - k) * (15 - k)                       # below the plane, in front of the stop, minus half kerfs
    assert abs(vd - expected) < 300, (vd, expected, cd)
    assert vp > 60 * 50 * 24 and cd[2] < -10, "behind the stop (pterygoids) and the vertebra stay with the fixed part"
    assert maxilla.hide_get() and len(maxilla.data.polygons) == faces_before, "source hidden, never changed"
    cut = ortho_osteotomy.find_cut(scene, 'LEFORT')
    assert cut.hide_get() and all(p.hide_get() for p in cut.children), "separated: the cut and its points hidden"
    bpy.ops.omfs.ortho_rejoin(which='MAXILLA')
    assert not ortho_osteotomy.pieces_of(scene, maxilla) and not maxilla.hide_get()
    assert not cut.hide_get() and not any(p.hide_get() for p in cut.children), "rejoined: shown again to adjust"

    # a line clicked round the front and back along the lateral walls, past the stops: still one clean cut
    # (the surface goes through the line but covers the whole width, up to the stops; it never folds back)
    around = [Vector(p) for p in ((-30, 22, -5), (-30, 0, -5), (-28, -25, -5), (0, -25, -5), (28, -25, -5),
                                  (30, 0, -5), (30, 22, -5))]
    cut = ortho_osteotomy.make_cut(scene, 'LEFORT', maxilla, around, Vector((0, 1, 0)))
    assert max(v.co.y for v in cut.data.vertices) < 15.0 + 1e-4, "never past the stops"
    pieces, warning = ortho_osteotomy.separate(bpy.context, maxilla)
    assert warning is None and abs(ortho_osteotomy.mesh_volume(pieces[0].data)[0] - expected) < 300, warning
    ortho_osteotomy.rejoin(scene, maxilla)

    # stops in front of the bone's back but the line too short laterally: the cut stops inside, and says so
    short = ortho_osteotomy.make_cut(scene, 'LEFORT', maxilla, [Vector((x, -25.0, -5.0)) for x in (-5, 5)], Vector((0, 1, 0)))
    params.ORTHO_END_EXTENSION_LEFORT, wide = 4.0, params.ORTHO_END_EXTENSION_LEFORT
    ortho_osteotomy.rebuild_sheet(short)
    pieces, warning = ortho_osteotomy.separate(bpy.context, maxilla)
    params.ORTHO_END_EXTENSION_LEFORT = wide
    assert warning is not None and "incomplète" in warning and len(pieces) == 1
    ortho_osteotomy.rejoin(scene, maxilla)

    mandible = dense_box("Mandibule", 'BONE', (0, 0, -60), (100, 14, 24))              # a bar across, y -7..7, z -72..-48
    canal = dense_box("Canal mandibulaire", 'NERVE', (0, 0, -62), (100, 2, 2))      # the nerve, mid-thickness (y = 0)
    bpy.context.view_layer.update()
    for kind, sign in (('BSSO_R', -1.0), ('BSSO_L', 1.0)):
        cut = ortho_osteotomy.make_split(scene, kind, mandible)                       # clicked one by one, live
        for z in (-50.0, -70.0):                                                      # blue: buccal face (y = -7)
            ortho_osteotomy.add_split_point(scene, cut, Vector((sign * 25, -7.0, z)), Vector((0, 1, 0)))
        props = cut.omfs_ortho
        assert props.stop == 'NERVE' and abs(props.depth - 7.0) < 0.3, (props.stop, props.depth)
        verts = np.array([v.co for v in cut.data.vertices])
        assert abs(verts[:, 1].min() - (-7 - params.ORTHO_BSSO_OUTSIDE)) < 1e-3, "starts 10 mm outside the bone"
        assert abs(verts[:, 1].max() - 0.0) < 0.3, "the buccal cut stops at the nerve"
        assert verts[:, 2].min() < -72 - 3 and verts[:, 2].max() > -48 + 3, "the whole height of the bone"
        ortho_osteotomy.add_split_point(scene, cut, Vector((sign * 30, 7.0, -40)))     # a wrong click...
        ortho_osteotomy.remove_last_point(cut)                                         # ...Backspace
        for x, y in ((35, 2.0), (42, 7.0)):                                            # orange: back, to the lingual face
            ortho_osteotomy.add_split_point(scene, cut, Vector((sign * x, y, -60)))
        assert len(ortho_osteotomy.vertical_points(cut)) == 2 and len(ortho_osteotomy.front_points(cut)) == 2
        verts = np.array([v.co for v in cut.data.vertices])
        assert verts[:, 1].max() > 7 + 2, "past the lingual cortex"
    # The buccal cut stops 2 mm lateral to the lower teeth, in its plane, when they come before the nerve (surgeon,
    # 2026-12-21); the upper teeth don't count, and the pre-op position does.
    settings = scene.omfs_ortho_scene
    right_cut = ortho_osteotomy.find_cut(scene, 'BSSO_R')
    props = right_cut.omfs_ortho
    tooth = dense_box("Dents du bas", 'TEETH', (-25, 1, -52), (8, 8, 16))                  # its lateral face at y = -3
    upper = dense_box("Dents du haut", 'TEETH', (-25, 0, -46), (8, 12, 6))                 # further out: ignored
    bpy.context.view_layer.update()
    ortho_osteotomy.rebuild_sheet(right_cut)
    assert props.stop == 'TEETH' and abs(props.depth - 2.0) < 1e-3, (props.stop, props.depth)
    assert 0 <= props.teeth_gap <= 2.0 + 1e-3
    settings.teeth_distance = 3.0                                                          # redrawn at once
    assert abs(props.depth - 1.0) < 1e-3
    settings.teeth_distance = 5.0
    assert props.stop == 'CLOSE' and abs(props.depth - params.ORTHO_BSSO_MIN_DEPTH) < 1e-6
    settings.teeth_distance = params.ORTHO_BSSO_TEETH_DISTANCE
    settings.split_stop = 'NERVE'
    assert props.stop == 'NERVE' and abs(props.depth - 7.0) < 0.3
    settings.split_stop = 'TEETH'
    tooth.location.y += 8.0                                                                # teeth deeper than the nerve
    bpy.context.view_layer.update()
    ortho_osteotomy.rebuild_sheet(right_cut)
    assert props.stop == 'NERVE', "the first met going in"
    for obj in (tooth, upper):
        bpy.data.objects.remove(obj)
    ortho_osteotomy.rebuild_sheet(right_cut)
    pieces, warning = ortho_osteotomy.separate(bpy.context, mandible)
    assert warning is None, warning
    names = sorted(p.name for p in pieces)
    assert names == ["Mandibule distale", "Mandibule proximal droit", "Mandibule proximal gauche"], names
    body = next(p for p in pieces if p.omfs.role == 'SEGMENT')
    assert abs(ortho_osteotomy.mesh_volume(body.data)[1][0]) < 1.0, "the body is the middle piece"
    right = next(p for p in pieces if p.name.endswith("droit"))
    assert ortho_osteotomy.mesh_volume(right.data)[1][0] < -30, "right = patient's right (-X)"
    # a proximal turned about its condyle survives re-separating
    reference_frame.build(scene, FRAME_POINTS)
    landmarks.place(scene, 'HA_R', Vector((-45, 0, -50)))
    bpy.context.view_layer.update()
    movement.init_segment(scene, right, kind='PROX_R')
    right.omfs_move.yaw = 0.1
    pieces, _warning = ortho_osteotomy.separate(bpy.context, mandible)
    again = {p.name: p for p in pieces}
    assert abs(again["Mandibule proximal droit"].omfs_move.yaw - 0.1) < 1e-6
    assert again["Mandibule proximal droit"].omfs.role == 'BONE'
    assert not again["Mandibule proximal gauche"].omfs_move.has_preop
    bpy.data.objects.remove(landmarks.find(scene, 'HA_R'))
    for which in ('MAXILLA', 'MANDIBLE'):
        bpy.ops.omfs.ortho_rejoin(which=which)
    # The PTM landmarks, when placed, are the stops at once: the surgeon clicks the front line only (2026-12-04).
    for side, x in (('R', -30.0), ('L', 30.0)):
        landmarks.place(scene, f'PTM_{side}', Vector((x, 15.0, -12.0)))       # lower than the line: height ignored
    ptm_cut = ortho_osteotomy.make_cut(scene, 'LEFORT', maxilla, points, Vector((0, 1, 0)))
    assert ortho_osteotomy.stops_ready(ptm_cut) and ortho_osteotomy.stop_from_ptm(ptm_cut, 'L')
    verts = np.array([v.co for v in ptm_cut.data.vertices])
    assert abs(verts[:, 1].max() - 15.0) < 1e-4 and abs(verts[:, 2].min() - (-5.0 - params.ORTHO_PTM_DROP)) < 1e-4
    for side in ('R', 'L'):
        bpy.data.objects.remove(landmarks.find(scene, f'PTM_{side}'))
    for kind in ('LEFORT', 'BSSO_R', 'BSSO_L'):
        ortho_osteotomy.remove_cut(ortho_osteotomy.find_cut(scene, kind))
    bpy.data.objects.remove(canal)
    assert not [o for o in scene.objects if o.omfs.made_by == ortho_osteotomy.MADE_BY], "points and sheets removed"
    for obj in (maxilla, mandible):
        bpy.data.objects.remove(obj)



def write_tetra_stl(path):
    """A closed tetrahedron, ASCII STL (stands in for Segmentator's skin)."""
    v = ((0, 0, 0), (10, 0, 0), (0, 10, 0), (0, 0, 10))
    faces = ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))
    lines = ["solid t"]
    for f in faces:
        lines += ["facet normal 0 0 0", "outer loop"] + [f"vertex {v[i][0]} {v[i][1]} {v[i][2]}" for i in f]
        lines += ["endloop", "endfacet"]
    Path(path).write_text("\n".join(lines + ["endsolid t"]) + "\n")


def test_new_case_segmentator_results():
    """Nouveau cas with Segmentator's results (surgeon, 2026-12-11): a CBCT fills the segmentation, skin and
    landmarks fields from the files next to it; another CBCT replaces or empties them, a file chosen by hand stays;
    the folder buttons find the file inside or next to the folder; a segmentation alone is enough; Importer opens
    the segmentation, brings the skin in locked and takes the landmarks as ready, without any AI job."""
    plan = bpy.context.scene
    case = plan.omfs_case
    from omfs_planner import anatomy
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        cbct = folder / "cas"                              # a DICOM export folder, Segmentator's files beside it
        cbct.mkdir()
        result, _data, _d, _o = synthetic_segmentation(folder)
        result.rename(folder / "cas_probabilites.nrrd")
        write_tetra_stl(folder / "cas_peau.stl")
        (folder / "cas_reperes_ia.json").write_text(json.dumps({"omfs": {"POG": [0.0, -20.0, -60.0]}}))
        other = folder / "autre"
        other.mkdir()

        case.cbct = str(cbct)
        assert case.segmentation_file == str(folder / "cas_probabilites.nrrd")
        assert case.skin_file == str(folder / "cas_peau.stl") and case.landmarks_file.endswith("cas_reperes_ia.json")
        case.cbct = str(other)                             # another patient: nothing of this one is kept
        assert not case.segmentation_file and not case.skin_file and not case.landmarks_file
        case.cbct = str(cbct)
        assert case.segmentation_file
        assert new_case.found_in_folder('segmentation_file', cbct) == folder / "cas_probabilites.nrrd", "beside it"
        assert new_case.found_in_folder('skin_file', folder) == folder / "cas_peau.stl", "inside it"
        assert new_case.found_in_folder('landmarks_file', other) is None
        bpy.ops.omfs.case_pick('EXEC_DEFAULT', field='skin_file', filepath=str(folder / "cas_peau.stl"))
        case.cbct = str(other)
        assert case.skin_file and not case.segmentation_file, "the skin chosen by hand stays"
        case.cbct = ""
        case.segmentation_file = str(folder / "cas_probabilites.nrrd")
        case.landmarks_file = str(folder / "cas_reperes_ia.json")
        case.open_slices = False
        assert not new_case.input_problems(case), "a segmentation alone is enough"
        bpy.ops.omfs.new_case()
        assert case.status == 'READY' and volume_scene.volume_scene() is not None and not new_case.running()
        skin = plan.objects.get("Peau")
        assert skin is not None and skin.omfs.role == 'SKIN' and locking.is_locked(skin)
        assert case.lm_status == 'READY' and new_case.landmarks_ready(plan) == folder / "cas_reperes_ia.json"
        assert not anatomy.running() and not new_case.landmarks_running(), "no AI job for files given"
        bpy.data.objects.remove(skin)
    scene = volume_scene.volume_scene()
    if scene is not None:
        for obj in list(scene.objects):
            bpy.data.objects.remove(obj)
        bpy.data.scenes.remove(scene)
    case.cbct = case.segmentation_file = case.skin_file = case.landmarks_file = case.autofilled = ""
    case.status, case.lm_status, case.lm_result = 'NONE', 'NONE', ""


def test_hounsfield_wins_over_a_segmentation_found():
    """"Trier par unités Hounsfield" ticked while Segmentator's result next to the CBCT filled the segmentation field
    (surgeon, 2026-12-22): Démarrer opens the CBCT's gray values, not the segmentation; "Mettre à jour la scène"
    doesn't open it either; unticked, the segmentation opens. Without a CBCT the box is ignored."""
    plan = bpy.context.scene
    case = plan.omfs_case
    opened = []
    saved = volume_scene.open_hounsfield, new_case.open_segmentation
    volume_scene.open_hounsfield = lambda _context, cbct: opened.append(("HU", Path(cbct).name))
    new_case.open_segmentation = lambda _scene, _context: opened.append(("IA", Path(case.result).name))
    options = case.open_slices, case.ai_landmarks, plan.omfs_anatomy.enabled
    try:
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "cas").mkdir()
            (folder / "cas_probabilites.nrrd").write_bytes(b"NRRD0004\n")
            case.open_slices = case.ai_landmarks = plan.omfs_anatomy.enabled = False
            case.cbct = str(folder / "cas")
            assert case.segmentation_file, "found next to the CBCT"
            case.hounsfield = True
            bpy.ops.omfs.new_case()
            bpy.ops.omfs.case_refresh()
            assert opened == [("HU", "cas")], opened
            case.hounsfield = False
            bpy.ops.omfs.new_case()
            assert opened[1:] == [("IA", "cas_probabilites.nrrd")], opened
            case.hounsfield, case.cbct = True, ""
            case.segmentation_file = str(folder / "cas_probabilites.nrrd")
            assert not new_case.by_hounsfield(case), "no gray values without a CBCT"
    finally:
        volume_scene.open_hounsfield, new_case.open_segmentation = saved
        case.open_slices, case.ai_landmarks, plan.omfs_anatomy.enabled = options
        case.hounsfield = False
        case.cbct = case.segmentation_file = case.autofilled = case.result = ""
        case.status = 'NONE'


def test_hounsfield_solid():
    """"Trier par unités Hounsfield": the CBCT's gray values give one solid, role bone, whose surface follows a
    threshold in HU; a negative threshold (soft tissue) still gives a closed surface away from the volume's border;
    no correction tool; imported locked into the plan like the segmentation."""
    plan = bpy.context.scene
    shape = (40, 36, 30)
    x, y, z = np.meshgrid(*[np.arange(n) for n in shape], indexing='ij')
    r = np.sqrt((x - 20.0) ** 2 + (y - 18.0) ** 2 + (z - 15.0) ** 2)
    data = np.full(shape, -1000, np.int16)                 # air
    data[r < 12] = 40                                      # soft tissue
    data[r < 7] = 1200                                     # bone
    directions = np.diag((0.5, 0.5, 0.5))
    volume = volume_scene.Volume(data, directions, np.zeros(3), "cas", grayscale=True)
    scene = volume_scene.make_scene(bpy.context, volume)
    try:
        assert scene.omfs_volume.hounsfield
        solids = volume_scene.structures(scene)
        assert len(solids) == 1 and volume_scene.structure_name(solids[0]) == "Seuil HU"
        obj = solids[0]
        assert obj.omfs_vol.hu == params.VOL_HU_THRESHOLD and obj.omfs.role == 'BONE'

        def radius():
            co = np.array([v.co[:] for v in obj.data.vertices])
            return np.linalg.norm(co - np.array((10.0, 9.0, 7.5)), axis=1).max()
        assert len(obj.data.polygons) and abs(radius() - 3.5) < 0.6, radius()     # the bone: 7 voxels
        obj.omfs_vol.hu = -500.0                                                  # soft tissue too
        volume_scene.rebuild(scene, obj)
        assert abs(radius() - 6.0) < 0.6, radius()                                # 12 voxels, not the border
        with bpy.context.temp_override(scene=scene):
            assert not bpy.types.OMFS_OT_volume_reassign.poll(bpy.context), "one solid: nothing to give a piece to"
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            made = volume_scene.import_structures(bpy.context, scene)
        assert [o.name for o in made] == ["Seuil HU"] and made[0].omfs.role == 'BONE' and locking.is_locked(made[0])
        bpy.data.objects.remove(made[0])
    finally:
        for o in list(scene.objects):
            bpy.data.objects.remove(o)
        bpy.data.scenes.remove(scene)



def test_case_refresh_reads_the_scene():
    """"Mettre à jour la scène" (surgeon, 2026-12-14: impressions dropped by hand were not usable, the landmarks
    JSON never showed): a segmentation put in the CBCT field moves to its own field; optical impressions dropped by
    hand take the role Empreinte (SCAN, even when set to Teeth), become the upper (by name) and lower (the other)
    with their teeth and bone; the landmarks JSON is placed on the bone, also as soon as it is chosen with its
    button; a JSON from another patient (far from the bone) is flagged."""
    plan = bpy.context.scene
    case = plan.omfs_case
    made = []
    for name, role, center in (("Maxillaire", 'BONE', (0, 0, 20)), ("Mandibule", 'BONE', (0, 0, -20)),
                               ("Dents du haut", 'TEETH', (0, -10, 8)), ("Dents du bas", 'TEETH', (0, -10, -8))):
        obj = box_object(name, role, center, (40, 30, 10))
        obj.omfs.made_by = "Segmentation"
        made.append(obj)
    upper = box_object("Upper scan STL", 'TEETH', (0, -10, 8), (38, 28, 6))     # set to Teeth by mistake
    lower = box_object("ArchB", 'OTHER', (0, -10, -8), (38, 28, 6))            # no hint in its name
    lower.name = "LowerScanSTL"
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        nrrd = folder / "cas_probabilites.nrrd"
        nrrd.write_bytes(b"NRRD0004\n")
        (folder / "cas_reperes_ia.json").write_text(json.dumps({"omfs": {"POG": [0.0, -15.0, -25.0]}}))
        case.cbct = str(nrrd)
        assert case.segmentation_file == str(nrrd) and not case.cbct, "a segmentation is not a CBCT"
        assert case.landmarks_file == str(folder / "cas_reperes_ia.json"), "found next to the segmentation"
        case.status = 'IMPORTED'
        bpy.ops.omfs.case_refresh()
        assert upper.omfs.role == lower.omfs.role == 'SCAN'
        assert case.upper == upper and case.lower == lower
        assert upper.omfs_reg.target.name == "Dents du haut" and upper.omfs_reg.bone.name == "Maxillaire"
        assert lower.omfs_reg.bone.name == "Mandibule"
        pog = landmarks.find(plan, 'POG')
        assert pog is not None and pog.omfs.made_by == landmarks.AI_TAG and case.lm_status == 'READY'
        assert new_case.landmarks_off_bone(plan, ['POG']) < params.CASE_LANDMARKS_FAR
        bpy.data.objects.remove(pog)                  # chosen with the button: placed at once, no Démarrer
        bpy.ops.omfs.case_pick('EXEC_DEFAULT', field='landmarks_file', filepath=str(folder / "cas_reperes_ia.json"))
        assert landmarks.find(plan, 'POG') is not None
        (folder / "cas_reperes_ia.json").write_text(json.dumps({"omfs": {"POG": [5000.0, 0.0, 0.0]}}))
        _done, warnings = new_case.recognize_scene(bpy.context)
        assert any("autre patient" in w for w in warnings), warnings
    for obj in made + [upper, lower] + landmarks.all_landmarks(plan):
        bpy.data.objects.remove(obj)
    case.upper = case.lower = None
    case.cbct = case.segmentation_file = case.skin_file = case.landmarks_file = case.autofilled = ""
    case.status, case.lm_status, case.lm_result = 'NONE', 'NONE', ""



def test_point_pairs_any_numbers():
    """Point pairs are listed whatever their numbers (surgeon, 2026-12-14: pairs 4 to 7 never showed because the
    list counted from 1); a point left without its partner is reported, not counted."""
    scan = box_object("Pairs scan", 'SCAN', (0, 0, 0), (10, 10, 10))
    plan = bpy.context.scene
    for number in (4, 5, 7):
        registration.add_point(plan, scan, f"REG_S{number}", f"Scan pt {number}", Vector((number, 0, 0)), parent=scan)
        registration.add_point(plan, scan, f"REG_T{number}", f"CBCT pt {number}", Vector((number, 1, 0)))
    registration.add_point(plan, scan, "REG_S3", "Scan pt 3", Vector((3, 0, 0)), parent=scan)
    pairs = registration.point_pairs(plan, scan)
    assert [p[0].omfs.landmark for p in pairs] == ["REG_S4", "REG_S5", "REG_S7"], pairs
    assert registration.lone_points(plan, scan) == [3]
    assert registration.next_pair_number(plan, scan) == 8
    for obj in registration.registration_points(plan, scan) + [scan]:
        bpy.data.objects.remove(obj)




def test_visible_zone_ignores_hidden_faces():
    """"Zone visible" (surgeon, 2026-12-20): seen from above, the top of a block is taken; a defect inside it
    (a small closed pocket, like a crack in a CBCT bone) and the block's underside are not."""
    bm = bmesh.new()
    for size, offset in ((20.0, (0, 0, 0)), (4.0, (0, 0, 2))):           # the block, and a hidden pocket
        made = bmesh.ops.create_cube(bm, size=size)
        bmesh.ops.translate(bm, vec=offset, verts=made["verts"])
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=6, use_grid_fill=True)
    tree = BVHTree.FromBMesh(bm)
    bm.faces.ensure_lookup_table()
    centres = np.array([tuple(f.calc_center_median()) for f in bm.faces])
    normals = np.array([tuple(f.normal) for f in bm.faces])
    big = np.abs(centres).max(axis=1) > 5                                    # the block's own faces
    flat = np.abs(normals[:, 2]) > 0.9
    faces = np.flatnonzero(flat)
    origins = centres[faces] + np.array((0.0, 0.0, 100.0))                  # looking straight down
    seen = guide_workshop.visible_faces(tree, Matrix.Identity(4), origins, centres[faces], faces)
    top = faces[(centres[faces, 2] > 9) & big[faces]]
    pocket = faces[~big[faces]]
    bottom = faces[centres[faces, 2] < -9]
    lookup = dict(zip(faces, seen))
    assert all(lookup[f] for f in top), "the top of the block is seen"
    assert not any(lookup[f] for f in pocket), "the hidden pocket is not"
    assert not any(lookup[f] for f in bottom), "nor the underside"
    bm.free()


def test_creation_mode_any_object():
    """"Mode création" (surgeon, 2026-12-17): the tools modify any object, whatever its role (an unnamed
    imported object here), the active one by default; CBCT anatomy is never modified: refused with a pointer to
    "Copie modifiable", whose free copy the tools then modify."""
    scene = bpy.context.scene
    guide_workshop.props(bpy.context).guide = None
    thing = box_object("Objet importé", 'OTHER', (200, 0, 0), (10, 10, 10))
    bone = box_object("Os test", 'BONE', (230, 0, 0), (10, 10, 10))
    locking.set_locked(bone, True)
    for obj in scene.objects:
        obj.select_set(False)
    bpy.context.view_layer.objects.active = thing
    assert guide_workshop.target_guide(bpy.context) == thing, "the active object, whatever its role"
    assert guide_workshop.TOOLS['ADD_THICKNESS'].run(bpy.context) is None
    assert any(m.type == 'SOLIDIFY' for m in thing.modifiers)
    assert guide_workshop.is_guide(thing) and not guide_workshop.is_guide(bone)
    bpy.context.view_layer.objects.active = bone
    guides = [o for o in scene.objects if o.omfs.role == 'GUIDE']
    if not guides:                                   # nothing else to fall back on: the bone is refused
        error = guide_workshop.TOOLS['ADD_THICKNESS'].run(bpy.context)
        assert error and "Copie modifiable" in error, error
    assert not bone.modifiers, "the CBCT bone is never modified"
    assert bpy.ops.omfs.workshop_copy() == {'FINISHED'}
    copy = bpy.context.active_object
    assert copy != bone and copy.omfs.role == 'OTHER' and not locking.is_locked(copy)
    assert guide_workshop.target_guide(bpy.context) == copy and copy.data != bone.data
    assert guide_workshop.TOOLS['ADD_THICKNESS'].run(bpy.context) is None and copy.modifiers and not bone.modifiers
    guide_workshop.props(bpy.context).guide = None
    for obj in (thing, bone, copy):
        bpy.data.objects.remove(obj)



def test_drop_files_on_the_sidebar():
    """Files dropped from the Finder on the sidebar (surgeon, 2026-12-20) go each into its Nouveau cas field by
    kind; a CBCT mesh is not taken for an impression; the landmarks are placed at once."""
    plan = bpy.context.scene
    case = plan.omfs_case
    case.cbct = case.segmentation_file = case.upper_file = case.lower_file = case.skin_file = case.landmarks_file = ""
    case.autofilled = ""
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        names = ["cas_probabilites.nrrd", "cas_peau.stl", "cas_reperes_ia.json", "UpperJaw_export.stl",
                 "arcade_bas.ply", "Mandibule.stl", "notes.txt"]
        for name in names:
            (folder / name).write_text("{}" if name.endswith(".json") else "x")
        result = bpy.ops.omfs.case_drop_files(directory=str(folder), files=[{"name": n} for n in names])
        assert result == {'FINISHED'}
        assert case.segmentation_file.endswith("cas_probabilites.nrrd") and case.skin_file.endswith("cas_peau.stl")
        assert case.landmarks_file.endswith("cas_reperes_ia.json")
        assert case.upper_file.endswith("UpperJaw_export.stl") and case.lower_file.endswith("arcade_bas.ply")
        assert new_case.field_for(folder / "Mandibule.stl", case) is None, "a CBCT mesh is not an impression"
        assert not case.cbct
    case.segmentation_file = case.upper_file = case.lower_file = case.skin_file = case.landmarks_file = ""
    case.autofilled, case.lm_status, case.lm_result = "", 'NONE', ""


SKIPPED = set()

failures = 0
for name, test in list(globals().items()):
    if name in SKIPPED:
        print(f"SKIP {name}")
    elif name.startswith("test_") and callable(test) and os.environ.get("OMFS_ONLY", name) in name:
        try:
            test()
            print(f"PASS {name}")
        except Exception:
            failures += 1
            print(f"FAIL {name}")
            traceback.print_exc()

print(f"{failures} failure(s)")
sys.exit(1 if failures else 0)
