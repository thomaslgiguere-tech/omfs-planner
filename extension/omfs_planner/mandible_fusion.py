"""Mandible of the Segmentation workspace redrawn from the CBCT (surgeon, 2026-12-22): the AI knows what is mandible,
the gray values know where its surface is. segmentation/mandible_hu.py does the computation (its docstring has the
rules), with the segmentation's Python (Blender has no scipy), in a worker thread: Blender stays usable.

Started by itself when a segmentation opens with its own CBCT, or by its button. It works on the voxels as they are
in memory (corrections included) and changes only two structures, the mandible and the maxilla (what the mandible
took back from it). The result is one more correction: "Annuler" gives the AI's mandible back, and the .nrrd is never
written. Recomputed with another threshold, it starts again from the AI's mandible.
"""

import json
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import bpy
import numpy as np

from . import new_case, params, volume_scene

MAXILLA, MANDIBLE = 0, 1


class _Job:
    thread = None
    process = None
    volume = None         # the Volume it was started for
    changes = 0           # volume.changes at the start
    cbct = None
    threshold = None      # HU, None: found in the image
    result = None         # (Volume, report)
    error = ""
    cancelled = False


def running(volume=None):
    """Is a computation going on (for this volume)?"""
    return _Job.thread is not None and (volume is None or _Job.volume is volume)


def cbct_of(scene):
    """The CBCT of the plan the segmentation was opened from, or None."""
    plan = volume_scene.plan_scene(scene)
    cbct = new_case.clean(plan.omfs_case.cbct) if plan is not None else None
    return cbct if cbct is not None and cbct.exists() else None


def is_own_cbct(scene, cbct):
    """Was the open segmentation made from this CBCT? (A file dropped in the view can be another patient's.)"""
    case, path = volume_scene.plan_scene(scene).omfs_case, Path(scene.omfs_volume.path)
    known = [new_case.segmentation_result(cbct), new_case.clean(case.segmentation_file), new_case.clean(case.result)]
    return path in [k for k in known if k is not None]


def problem(scene):
    """Why the mandible can't be redrawn, or None."""
    volume = volume_scene.volume_of(scene)
    if volume is None:
        return "Les voxels ne sont plus en mémoire : rouvrez la segmentation"
    if not volume.probabilities:
        return "Il faut le fichier de probabilités (_probabilites.nrrd), pas les étiquettes (.seg.nrrd)"
    if cbct_of(scene) is None:
        return "CBCT introuvable : indiquez-le dans Nouveau cas"
    if not new_case.segmentation_python().exists():
        return "Segmentation non installée : panneau Installation et mises à jour"
    return None


def applied(volume):
    """Is the redrawn mandible in the voxels (not undone)?"""
    return volume.fusion is not None and any(entry is volume.fusion for entry in volume.undo)


def source_data(volume):
    """The voxels to start from: a copy, with the AI's mandible put back if the last change was this computation."""
    data = volume.data.copy()
    if applied(volume) and volume.undo[-1] is volume.fusion:
        slices, saved = volume.fusion
        for k, voxels in saved:
            data[(k,) + slices] = voxels
    return data


def compute(source, cbct, threshold, python, script):
    """(Volume, report) from mandible_hu.py. Raises RuntimeError with its French message."""
    work = Path(tempfile.mkdtemp(prefix="omfs_mandibule_"))
    try:
        given, out = work / "ia.nrrd", work / "mandibule.nrrd"
        volume_scene.write_nrrd(given, source, compress=False)
        command = [str(python), str(script), str(cbct), str(given), "--sortie", str(out)]
        if threshold is not None:
            command += ["--seuil", str(threshold)]
        _Job.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if _Job.cancelled:
            _Job.process.kill()
        try:
            said, errors = _Job.process.communicate(timeout=params.VOL_FUSION_TIMEOUT)
        except subprocess.TimeoutExpired:
            _Job.process.kill()
            _Job.process.communicate()
            raise RuntimeError("Calcul trop long, arrêté") from None
        if _Job.process.returncode != 0 or not out.exists():
            lines = [line.strip() for line in errors.splitlines() if line.strip()]
            raise RuntimeError(lines[-1] if lines else "mandible_hu.py s'est arrêté")
        return volume_scene.read_nrrd(out), json.loads(said.strip().splitlines()[-1])
    finally:
        shutil.rmtree(work, ignore_errors=True)


def apply(scene, volume, result, report):
    """Put the new mandible and maxilla in the voxels, as one correction that Annuler takes back."""
    if applied(volume) and volume.undo[-1] is volume.fusion:
        volume_scene.undo(volume)
    pair = [MAXILLA, MANDIBLE]
    changed = np.zeros(volume.shape, bool)
    for k in pair:
        changed |= result.data[k] != volume.data[k]
    if changed.any():
        slices = []
        for axis in range(3):
            on = np.flatnonzero(changed.any(axis=tuple(a for a in range(3) if a != axis)))
            slices.append(slice(int(on[0]), int(on[-1]) + 1))
        slices = tuple(slices)
        volume.fusion = (slices, [(k, volume.data[(k,) + slices].copy()) for k in pair])
        volume.undo.append(volume.fusion)
        for k in pair:
            volume.data[(k,) + slices] = result.data[(k,) + slices]
    volume.changes += 1
    volume.report = report
    scene.omfs_volume.mandible_hu = report["seuil"]
    for k in pair:
        volume_scene.rebuild(scene, volume_scene.structure(scene, k))


def start(scene, threshold=None):
    """Launch the computation for the open segmentation (its problem() must be None)."""
    volume = volume_scene.volume_of(scene)
    cancel()
    source = volume_scene.Volume(source_data(volume), volume.directions, volume.origin)
    python, script = new_case.segmentation_python(), new_case.segmentation_folder() / "mandible_hu.py"
    cbct = cbct_of(scene)
    _Job.volume, _Job.changes, _Job.cbct, _Job.threshold = volume, volume.changes, cbct, threshold
    _Job.result, _Job.error, _Job.cancelled, _Job.process = None, "", False, None
    volume.message = ""

    def work():
        try:
            _Job.result = compute(source, cbct, threshold, python, script)
        except Exception as error:          # shown in the panel; the AI's mandible stays
            _Job.error = str(error)

    _Job.thread = threading.Thread(target=work, daemon=True)
    _Job.thread.start()
    if not bpy.app.background and not bpy.app.timers.is_registered(poll):
        bpy.app.timers.register(poll, first_interval=0.5, persistent=True)


def start_if_ready(scene):
    """On opening a segmentation: start by itself when its own CBCT is known. False when it can't."""
    if problem(scene) is not None or not is_own_cbct(scene, cbct_of(scene)):
        return False
    start(scene)
    return True


def cancel():
    """Stop the computation and wait for its thread (a moment: the process is killed)."""
    if _Job.thread is None:
        return
    _Job.cancelled = True
    if _Job.process is not None and _Job.process.poll() is None:
        _Job.process.kill()
    _Job.thread.join()
    _Job.thread = _Job.volume = _Job.result = None


def poll():
    """Timer while it runs, then the result goes in the voxels, unless the segmentation was closed or replaced. If
    a piece was corrected meanwhile, it starts again from the corrected voxels."""
    if _Job.thread is None:
        return None
    if _Job.thread.is_alive():
        return 0.5
    scene, volume, result = volume_scene.volume_scene(), _Job.volume, _Job.result
    _Job.thread = _Job.volume = _Job.result = None
    if scene is None or volume_scene.volume_of(scene) is not volume:
        return None
    if result is None:
        volume.message = _Job.error
    elif volume.changes != _Job.changes and problem(scene) is None:
        start(scene, _Job.threshold)
        return 0.5
    else:
        apply(scene, volume, *result)
        new_case._notify("Mandibule ajustée au CBCT : vérifiez-la puis importez")
    new_case._redraw_panels()
    return None


class OMFS_OT_mandible_fusion(bpy.types.Operator):
    """Redessiner la mandibule d'après les unités Hounsfield du CBCT : l'IA dit quel os est la mandibule, le CBCT donne
    sa surface (branches montantes, condyles, bord basilaire). Près des dents, l'IA reste. Maxillaire : seulement ce
    que la mandibule lui reprend. Dents et canal : inchangés"""
    bl_idname = "omfs.mandible_fusion"
    bl_label = "Ajuster la mandibule au CBCT"

    @classmethod
    def poll(cls, context):
        return context.scene.omfs_volume.is_volume_scene and not running() and problem(context.scene) is None

    def execute(self, context):
        scene = context.scene
        known = volume_scene.volume_of(scene).report is not None        # else the threshold is found in the image
        start(scene, scene.omfs_volume.mandible_hu if known else None)
        return {'FINISHED'}


class OMFS_OT_mandible_fusion_cancel(bpy.types.Operator):
    """Arrêter le calcul : la mandibule reste comme elle est"""
    bl_idname = "omfs.mandible_fusion_cancel"
    bl_label = "Arrêter"

    def execute(self, context):
        cancel()
        return {'FINISHED'}


classes = (OMFS_OT_mandible_fusion, OMFS_OT_mandible_fusion_cancel)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    cancel()
    if bpy.app.timers.is_registered(poll):
        bpy.app.timers.unregister(poll)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
