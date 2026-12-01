"""Spike: put the ALI-CBCT landmarks into the current Blender scene as planning landmarks tagged AI (orange ball).

Run inside Blender (MCP or Text Editor):
    exec(open(".../show_in_blender.py").read()); show(".../omfs_landmarks.json", [".../Mandible.stl", ...])
Each landmark is a real planning landmark (landmarks.place, made_by=landmarks.AI_TAG): its name tag is shown, its
ball is orange; re-placing it by hand (Place / Redo) makes it the surgeon's (green). Its surface is the nearest
imported mesh. The meshes are imported once, raw coordinates, with their role.
"""

import json
from pathlib import Path

import bpy
from mathutils import Vector


def _role(name):
    name = name.lower()
    return 'TEETH' if "teeth" in name else 'NERVE' if "canal" in name else 'BONE'


def show(result, meshes=()):
    from bl_ext.user_default.omfs_planner import landmarks, locking, mesh_io, roles, scene_setup
    scene = bpy.context.scene
    for path in meshes:
        if Path(path).stem in scene.objects:
            continue
        for obj in mesh_io.import_mesh(path):
            obj.omfs.role = _role(obj.name)
            roles.apply_role_color(obj)
            locking.set_locked(obj, obj.omfs.role == 'BONE')
    scene_setup.setup_scene(bpy.context)
    surfaces = [o for o in scene.objects if o.type == 'MESH' and o.omfs.role in ('BONE', 'TEETH')]
    placed = []
    for lm_id, point in json.loads(Path(result).read_text())["omfs"].items():
        point = Vector(point)
        best, surface = None, None
        for obj in surfaces:
            ok, loc, _n, _i = obj.closest_point_on_mesh(obj.matrix_world.inverted() @ point)
            if ok:
                d = (obj.matrix_world @ loc - point).length
                if best is None or d < best:
                    best, surface = d, obj
        landmarks.place(scene, lm_id, point, surface, made_by=landmarks.AI_TAG)
        placed.append((lm_id, surface.name if surface else None, round(best, 2) if best is not None else None))
    return placed
