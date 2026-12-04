"""Skin, airway, cervical vertebrae and cranial base by AI (AMASSS, segmentation/anatomy_ai.py), in the background.

Third job of "Démarrer", after the segmentation and the AI landmarks (one model at a time on the GPU): it waits
until neither runs. The result lies next to the CBCT (<base>_anatomie_ia.json + one STL per structure) and is
reused by the next "Démarrer". Nothing enters the plan when it ends: "Importer peau, voies aériennes, vertèbres"
imports the surfaces (raw coordinates, locked, CBCT data never modified) and places the two vertebra landmarks
it found (Od, superior atlas arch) as AI landmarks, never over one placed by hand.
"""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import bpy

from . import landmarks, locking, mesh_io, params

MADE_BY = "IA AMASSS"          # obj.omfs.made_by of the imported surfaces (not picked as osteotomy / registration bone)
# AMASSS code -> (object name, role)
OBJECTS = {"SKIN": ("Peau", 'SKIN'), "UAW": ("Voies aériennes", 'AIRWAY'),
           "CV": ("Vertèbres cervicales", 'BONE'), "CB": ("Base du crâne", 'BONE')}


def result_path(cbct):
    from . import new_case
    return new_case._result(cbct, "_anatomie_ia.json")


# --- Job ------------------------------------------------------------------------------------------

class _Job:
    process = None
    log = None
    scene = ""
    result = None


def running():
    return _Job.process is not None and _Job.process.poll() is None


def tool_problem():
    """Why AMASSS can't run on this machine, or None."""
    from . import new_case
    python, folder = new_case.segmentation_python(), new_case.segmentation_folder()
    if not python.exists():
        return "Environnement de segmentation absent : Installer ce qui manque"
    if not (folder / "anatomy_ai.py").exists():
        return f"anatomy_ai.py introuvable dans {folder}"
    if not (folder / "ali" / "AMASSS_CLI" / "AMASSS_CLI.py").exists():
        return "Code d'AMASSS absent : Installer ce qui manque"
    models = folder / "model" / "AMASSS"
    if not models.is_dir() or not any(p.is_dir() for p in models.iterdir()):
        return "Poids d'AMASSS absents : Installer ce qui manque"
    return None


def start(scene, cbct):
    from . import new_case
    result = result_path(cbct)
    command = [str(new_case.segmentation_python()), str(new_case.segmentation_folder() / "anatomy_ai.py"),
               "--sortie", str(result.parent), "--device", params.AI_LANDMARKS_DEVICE, str(cbct)]
    log = Path(tempfile.gettempdir()) / f"omfs_anatomie_{os.getpid()}.log"
    with open(log, "w") as out:
        _Job.process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                        cwd=str(new_case.segmentation_folder()), start_new_session=True)
    _Job.log, _Job.scene, _Job.result = str(log), scene.name, result
    props = scene.omfs_anatomy
    props.status, props.started, props.result, props.message = 'RUNNING', time.time(), str(result), ""
    if not bpy.app.timers.is_registered(poll):
        bpy.app.timers.register(poll, first_interval=1.0, persistent=True)


def cancel():
    if running():
        _Job.process.terminate()


def poll():
    from . import new_case
    scene = bpy.data.scenes.get(_Job.scene)
    if _Job.process is None or scene is None:
        return None
    props = scene.omfs_anatomy
    if _Job.process.poll() is None:
        props.message = new_case.last_log_line(_Job.log)
        new_case._redraw_panels()
        return params.CASE_POLL_INTERVAL
    code = _Job.process.returncode
    if code == 0 and _Job.result is not None and Path(_Job.result).exists():
        props.status, props.message = 'READY', ""
        new_case._notify("Peau, voies aériennes et vertèbres prêtes : panneau Nouveau cas > Importer")
    else:
        props.status = 'FAILED'
        props.message = new_case.last_log_line(_Job.log) or f"anatomy_ai.py s'est arrêté (code {code})"
    _Job.process = None
    new_case._redraw_panels()
    return None


def ready(scene):
    """This case's result when it exists (also after a Blender restart), else None."""
    props = scene.omfs_anatomy
    if props.result and Path(props.result).exists() and not running():
        return Path(props.result)
    return None


def start_case(scene, cbct, force=False):
    """The anatomy job of "Démarrer": an existing result is reused; else it waits for the segmentation and the
    AI landmarks (they share the GPU) and starts when both are done (start_when_free). Returns what happened."""
    from . import new_case
    props = scene.omfs_anatomy
    if not props.enabled and not force:
        return ""
    if running():
        return "anatomie IA déjà en cours"
    existing = result_path(cbct)
    if existing.exists() and scene.omfs_case.reuse and not force:
        props.status, props.result, props.message = 'READY', str(existing), ""
        return "anatomie IA existante"
    problem = tool_problem()
    if problem:
        props.status, props.message = 'FAILED', problem
        return "anatomie IA non installée"
    props.status, props.message = 'WAITING', ""
    if new_case.running() or new_case.landmarks_running() or scene.omfs_case.lm_status == 'WAITING':
        return "peau et vertèbres après les repères"
    start(scene, cbct)
    return "peau et vertèbres lancées"


def start_when_free(scene):
    """Called when the segmentation or the AI landmarks end: the anatomy's turn if it waits and the GPU is free."""
    from . import new_case
    props = scene.omfs_anatomy
    cbct = new_case.clean(scene.omfs_case.cbct)
    if props.status != 'WAITING' or cbct is None or not cbct.exists():
        return
    if new_case.running() or new_case.landmarks_running() or scene.omfs_case.lm_status == 'WAITING':
        return
    start(scene, cbct)


# --- Into the plan --------------------------------------------------------------------------------

def read(result):
    return json.loads(Path(result).read_text())


def imported(scene):
    return {code: obj for code in OBJECTS for obj in scene.objects
            if obj.omfs.made_by == MADE_BY and obj.get("omfs_amasss") == code}


def import_result(scene, result):
    """The surfaces into the plan (each replaces the one imported before) and the vertebra landmarks.
    Returns (names imported, landmark ids placed)."""
    data = read(result)
    folder = Path(result).parent
    done = imported(scene)
    names = []
    for code, filename in data.get("surfaces", {}).items():
        path = folder / filename
        if code not in OBJECTS or not path.exists():
            continue
        old = done.get(code)
        if old is not None:
            mesh = old.data
            bpy.data.objects.remove(old)
            if mesh is not None and mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        objects = mesh_io.import_mesh(path)
        if not objects:
            continue
        obj = objects[0]
        for extra in objects[1:]:
            bpy.data.objects.remove(extra)
        name, role = OBJECTS[code]
        obj.name = obj.data.name = name
        obj.omfs.role = role                       # its colour comes with the role
        obj.omfs.made_by = MADE_BY
        obj["omfs_amasss"] = code
        if code in data.get("volumes_cm3", {}):
            obj["omfs_volume_cm3"] = data["volumes_cm3"][code]
        if role == 'AIRWAY':
            obj.show_transparent = True
        locking.set_locked(obj, True)
        names.append(name)
    placed = []
    for landmark_id, point in data.get("omfs", {}).items():
        if landmark_id not in landmarks.BY_ID:
            continue
        existing = landmarks.find(scene, landmark_id)
        if existing is not None and existing.omfs.made_by != landmarks.AI_TAG:
            continue                                # placed by hand: kept
        from mathutils import Vector
        point = Vector(point)
        landmarks.place(scene, landmark_id, point, landmarks.nearest_surface(scene, point),
                        made_by=landmarks.AI_TAG)
        placed.append(landmark_id)
    return names, placed


def airway_volume(scene):
    obj = imported(scene).get("UAW")
    return obj.get("omfs_volume_cm3") if obj is not None else None


# --- Operators ------------------------------------------------------------------------------------

class OMFS_OT_anatomy_import(bpy.types.Operator):
    """Importer la peau, les voies aériennes (le pharynx, sans l'air de la bouche), les vertèbres cervicales et la
    base du crâne trouvées par l'IA, verrouillées ; Od et l'arc de l'atlas deviennent des repères IA (orange)"""
    bl_idname = "omfs.anatomy_import"
    bl_label = "Importer peau, voies aériennes, vertèbres"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return ready(context.scene) is not None

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        names, placed = import_result(context.scene, ready(context.scene))
        if not names:
            self.report({'ERROR'}, "Aucune surface dans le résultat")
            return {'CANCELLED'}
        text = ", ".join(names) + " importé(s)"
        if placed:
            text += " ; repères IA : " + ", ".join(landmarks.BY_ID[k][1] for k in placed)
        self.report({'INFO'}, text)
        return {'FINISHED'}


class OMFS_OT_anatomy_run(bpy.types.Operator):
    """Calculer (de nouveau) la peau, les voies aériennes et les vertèbres par IA sur le CBCT du cas"""
    bl_idname = "omfs.anatomy_run"
    bl_label = "Calculer peau et vertèbres (IA)"

    def execute(self, context):
        from . import new_case
        cbct = new_case.clean(context.scene.omfs_case.cbct)
        if cbct is None or not cbct.exists():
            self.report({'ERROR'}, "Choisissez d'abord le CBCT (Nouveau cas)")
            return {'CANCELLED'}
        what = start_case(context.scene, cbct, force=True)
        if context.scene.omfs_anatomy.status == 'FAILED':
            self.report({'ERROR'}, context.scene.omfs_anatomy.message)
            return {'CANCELLED'}
        self.report({'INFO'}, what)
        return {'FINISHED'}


class OMFS_OT_anatomy_cancel(bpy.types.Operator):
    """Arrêter le calcul de la peau et des vertèbres"""
    bl_idname = "omfs.anatomy_cancel"
    bl_label = "Arrêter"

    def execute(self, context):
        cancel()
        return {'FINISHED'}


class OMFS_AnatomyProperties(bpy.types.PropertyGroup):
    enabled: bpy.props.BoolProperty(
        name="Peau, voies aériennes, vertèbres par IA", default=True,
        description="AMASSS en arrière-plan après les repères IA (~8 min) : peau (profil), voies aériennes, "
                    "vertèbres cervicales (Od, arc de l'atlas) et base du crâne. Rien n'entre dans le plan avant "
                    "« Importer »")
    status: bpy.props.EnumProperty(items=(('NONE', "", ""), ('WAITING', "Après les repères", ""),
                                          ('RUNNING', "En cours", ""), ('READY', "Prête", ""),
                                          ('FAILED', "Échec", "")))
    started: bpy.props.FloatProperty()
    result: bpy.props.StringProperty()
    message: bpy.props.StringProperty()


classes = (OMFS_AnatomyProperties, OMFS_OT_anatomy_import, OMFS_OT_anatomy_run, OMFS_OT_anatomy_cancel)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.omfs_anatomy = bpy.props.PointerProperty(type=OMFS_AnatomyProperties)


def unregister():
    if bpy.app.timers.is_registered(poll):
        bpy.app.timers.unregister(poll)
    del bpy.types.Scene.omfs_anatomy
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
