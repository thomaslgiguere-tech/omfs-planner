"""Skin and airway by AI (AMASSS, segmentation/anatomy_ai.py), in the background.

Third job of "Démarrer", after the segmentation and the AI landmarks (one model at a time on the GPU): it waits
until neither runs. The result lies next to the CBCT (<base>_anatomie_ia.json + one STL per structure) and is
reused by the next "Démarrer". Nothing enters the plan when it ends: "Importer peau et voies aériennes" imports
the surfaces (raw coordinates, locked, CBCT data never modified). Vertebrae and cranial base were dropped
(2026-12-04): their landmarks are clicked on the CBCT slices; older results listing them are read, those skipped.
"""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import bpy

from . import locking, mesh_io, params

MADE_BY = "IA AMASSS"          # obj.omfs.made_by of the imported surfaces (not picked as osteotomy / registration bone)
# AMASSS code -> (object name, role)
OBJECTS = {"SKIN": ("Peau", 'SKIN'), "UAW": ("Voies aériennes", 'AIRWAY')}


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
        new_case._notify("Peau et voies aériennes prêtes : panneau Nouveau cas > Importer")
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
        return "peau et voies aériennes après les repères"
    start(scene, cbct)
    return "peau et voies aériennes lancées"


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


def import_surface(scene, path, code, volume_cm3=None):
    """One surface (SKIN or UAW) into the plan, locked, replacing the one imported before. Also for a skin STL
    given directly in Nouveau cas (e.g. Segmentator's <case>_peau.stl). Returns its name, or None."""
    old = imported(scene).get(code)
    if old is not None:
        mesh = old.data
        bpy.data.objects.remove(old)
        if mesh is not None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    objects = mesh_io.import_mesh(path)
    if not objects:
        return None
    obj = objects[0]
    for extra in objects[1:]:
        bpy.data.objects.remove(extra)
    name, role = OBJECTS[code]
    obj.name = obj.data.name = name
    obj.omfs.role = role                       # its colour comes with the role
    obj.omfs.made_by = MADE_BY
    obj["omfs_amasss"] = code
    if volume_cm3 is not None:
        obj["omfs_volume_cm3"] = volume_cm3
    if role == 'AIRWAY':
        obj.show_transparent = True
    locking.set_locked(obj, True)
    return name


def import_result(scene, result):
    """The surfaces into the plan (each replaces the one imported before). Returns the names imported."""
    data = read(result)
    folder = Path(result).parent
    names = []
    for code, filename in data.get("surfaces", {}).items():
        path = folder / filename
        if code not in OBJECTS or not path.exists():
            continue
        name = import_surface(scene, path, code, data.get("volumes_cm3", {}).get(code))
        if name:
            names.append(name)
    return names


def airway_volume(scene):
    obj = imported(scene).get("UAW")
    return obj.get("omfs_volume_cm3") if obj is not None else None


# --- Operators ------------------------------------------------------------------------------------

class OMFS_OT_anatomy_import(bpy.types.Operator):
    """Importer la peau et les voies aériennes (le pharynx, sans l'air de la bouche) trouvées par l'IA, verrouillées"""
    bl_idname = "omfs.anatomy_import"
    bl_label = "Importer peau et voies aériennes"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return ready(context.scene) is not None

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        names = import_result(context.scene, ready(context.scene))
        if not names:
            self.report({'ERROR'}, "Aucune surface dans le résultat")
            return {'CANCELLED'}
        self.report({'INFO'}, ", ".join(names) + " importé(s)")
        return {'FINISHED'}


class OMFS_OT_anatomy_run(bpy.types.Operator):
    """Calculer (de nouveau) la peau et les voies aériennes par IA sur le CBCT du cas"""
    bl_idname = "omfs.anatomy_run"
    bl_label = "Calculer peau et voies aériennes (IA)"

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
    """Arrêter le calcul de la peau et des voies aériennes"""
    bl_idname = "omfs.anatomy_cancel"
    bl_label = "Arrêter"

    def execute(self, context):
        cancel()
        return {'FINISHED'}


class OMFS_AnatomyProperties(bpy.types.PropertyGroup):
    enabled: bpy.props.BoolProperty(
        name="Peau et voies aériennes par IA", default=True,
        description="AMASSS en arrière-plan après les repères IA (~4 min) : peau (profil) et voies aériennes "
                    "(pharynx). Rien n'entre dans le plan avant « Importer »")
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
