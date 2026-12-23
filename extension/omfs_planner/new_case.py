"""Nouveau cas: one CBCT is enough to start; the intraoral scans are optional and can come later.

The CBCT is a single file (one slice of a DICOM series, a whole volume in one DICOM file, a .nrrd / .nii) or a
DICOM folder (surgeon, 2026-11-30: no folder required, no scans required).

What "Démarrer" does, in order (surgeon, 2026-11-21: a streamlined start instead of three separate entries):
1. The scan STLs given, if any, are imported (raw coordinates, role Scan), named "Empreinte du haut" / "Empreinte du bas" (optical impressions, surgeon 2026-12-14).
   "Importer les scans" adds them later without restarting the segmentation.
2. The AI segmentation (segmentation/segment.py, DentalSegmentator) starts in the background on the CBCT: Blender
   stays usable, the panel shows the elapsed time and the last line of its log. A segmentation already made for
   this CBCT (<folder>_probabilites.nrrd next to it) is reused instead (20-30 min saved in precise mode).
3. Meanwhile, optionally, the CBCT opens in the slice viewer (Coupes: axial / sagittal / coronal), read in a
   worker thread so the interface never freezes.
4. When the segmentation is ready, the Segmentation workspace opens on it (check, correct a piece, "Valider et
   importer"). The slices then show the AI surfaces as coloured contours on the gray image: the check.
5. On import, each scan gets its registration partners (upper scan -> "Dents du haut" + "Maxillaire", lower ->
   "Dents du bas" + "Mandibule"), and the Case panel points to the next step (Teeth Registration, then the
   reference frame...).

Patient data stays where it is: the segmentation is written next to the CBCT (as the Segmentator app does), the
volume shown in the slices lives in memory only. The external tools (Python environment with SimpleITK /
nnU-Net, the segmentation folder with the model weights) are set in the extension's preferences; empty = this
machine's defaults (params.DICOM_PYTHON, the repo's segmentation folder).

Blender concepts: a timer (bpy.app.timers) runs a function every second without blocking the interface, which
is how the background job is watched; a worker thread reads the CBCT while you keep working. No Meshmixer
equivalent (Meshmixer imports meshes only, it has no CT or segmentation step).
"""

import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import bpy
from mathutils import Vector

from . import locking, mesh_io, params, registration, roles, scene_setup, view

SCAN_NAMES = {'UPPER': "Empreinte du haut", 'LOWER': "Empreinte du bas"}
# Structures of the Segmentation workspace (volume_scene.STRUCTURES) each scan registers onto: (teeth, bone).
PARTNERS = {'UPPER': ("Dents du haut", "Maxillaire"), 'LOWER': ("Dents du bas", "Mandibule")}
VOLUME_EXTS = (".nrrd", ".nii", ".nii.gz", ".mha", ".mhd")


# --- External tools -------------------------------------------------------------------------------

def _preferences():
    addon = bpy.context.preferences.addons.get(__package__)
    return addon.preferences if addon is not None else None


def segmentation_python():
    """The preferences' choice, else the environment made by "Installer ce qui manque" (segmentation/.venv),
    else params.DICOM_PYTHON (a conda environment made by hand)."""
    prefs = _preferences()
    chosen = prefs.segmentation_python if prefs is not None else ""
    if chosen:
        return Path(os.path.expanduser(chosen))
    installed = segmentation_folder() / ".venv" / "bin" / "python"
    return installed if installed.exists() else Path(os.path.expanduser(params.DICOM_PYTHON))


def segmentation_folder():
    prefs = _preferences()
    chosen = prefs.segmentation_folder if prefs is not None else ""
    if chosen:
        return Path(os.path.expanduser(chosen))
    return Path(__file__).resolve().parents[2] / "segmentation"    # repo/extension/omfs_planner -> repo/segmentation


def tool_problem():
    """Why the segmentation can't run on this machine, or None."""
    python, folder = segmentation_python(), segmentation_folder()
    if not python.exists():
        return "Segmentation non installée : panneau Installation et mises à jour > Installer ce qui manque"
    if not (folder / "segment.py").exists():
        return f"segment.py introuvable dans {folder} (Préférences de l'extension)"
    if not (folder / "model" / "Dataset111_453CT").exists():
        return "Poids du modèle absents : panneau Installation et mises à jour > Installer ce qui manque"
    return None


# --- Inputs ---------------------------------------------------------------------------------------

def clean(path):
    return Path(bpy.path.abspath(path)).expanduser() if path else None


def _result(cbct, suffix):
    """A result written next to this CBCT (same naming as segment.read_input: a volume file by its name, a DICOM
    series by its folder, next to that folder)."""
    cbct = Path(cbct)
    name = cbct.name.lower()
    if cbct.is_file() and name.endswith(VOLUME_EXTS):
        base = cbct.name[:-7] if name.endswith(".nii.gz") else cbct.stem
        return cbct.parent / f"{base}{suffix}"
    folder = cbct if cbct.is_dir() else cbct.parent
    return folder.parent / f"{folder.name}{suffix}"


def segmentation_result(cbct):
    """Where segment.py writes the probabilities for this CBCT."""
    return _result(cbct, "_probabilites.nrrd")


def landmarks_result(cbct):
    """Where landmarks_ai.py writes the AI landmarks for this CBCT."""
    return _result(cbct, "_reperes_ia.json")


def scan_problems(case):
    """The scans are optional (surgeon, 2026-11-30): an empty field is fine, a wrong path or format is not."""
    problems = []
    for label, path in (("du haut", case.upper_file), ("du bas", case.lower_file)):
        path = clean(path)
        if path is None:
            continue
        if not path.is_file():
            problems.append(f"Scan {label} introuvable : {path.name}")
        elif path.suffix.lower() not in mesh_io.IMPORTERS:
            problems.append(f"Scan {label} : format non pris en charge ({path.suffix})")
    return problems


def by_hounsfield(case):
    """"Trier par unités Hounsfield" ticked: it wins over a segmentation, often filled by prefill without being
    asked for (surgeon, 2026-12-22). A segmentation without a CBCT has no gray values: the box is hidden, ignored."""
    return case.hounsfield and (clean(case.cbct) is not None or clean(case.segmentation_file) is None)


def input_problems(case):
    """A CBCT or a segmentation is needed (surgeon, 2026-12-11: Segmentator's results imported directly); every
    field filled must point to a file that is there."""
    problems = []
    cbct, segmentation = clean(case.cbct), clean(case.segmentation_file)
    if cbct is None and segmentation is None:
        problems.append("Choisissez le CBCT (un fichier DICOM, un dossier DICOM ou un .nrrd / .nii), ou une "
                        "segmentation (.nrrd)")
    for label, path in (("CBCT", cbct), ("Segmentation", segmentation), ("Peau", clean(case.skin_file)),
                        ("Repères", clean(case.landmarks_file))):
        if path is not None and not path.exists():
            problems.append(f"{label} introuvable : {path.name}")
    if case.hounsfield and segmentation is None and cbct is None:
        problems.append("Le tri par unités Hounsfield demande le CBCT")
    return problems + scan_problems(case)


# --- Segmentator's results next to the CBCT, and the file / folder pickers -------------------------

SKIN_SUFFIX = "_peau.stl"
# field -> (file filter, names looked for in a chosen folder, suffix of the result next to the CBCT)
FIELDS = {
    'cbct': ("", (), None),
    'segmentation_file': ("*.nrrd", ("*_probabilites.nrrd", "*.seg.nrrd", "*.nrrd"), "_probabilites.nrrd"),
    'upper_file': ("*.stl;*.obj;*.ply", (), None),
    'lower_file': ("*.stl;*.obj;*.ply", (), None),
    'skin_file': ("*.stl", ("*" + SKIN_SUFFIX,), SKIN_SUFFIX),
    'landmarks_file': ("*.json", ("*_reperes_ia.json",), "_reperes_ia.json"),
}


def found_in_folder(field, folder):
    """The file of this kind in a chosen folder: inside it, else the result written next to it (Segmentator and
    segment.py write next to a DICOM folder, not inside it). None if there is none."""
    folder = Path(folder)
    _glob, patterns, suffix = FIELDS[field]
    for pattern in patterns:
        hits = sorted(folder.glob(pattern))
        if hits:
            return hits[0]
    if suffix:
        beside = _result(folder, suffix)
        if beside.exists():
            return beside
    return None


SEGMENTATION_SUFFIXES = ("_probabilites.nrrd", ".seg.nrrd", "_segmentation.seg.nrrd")


def is_segmentation(path):
    name = Path(path).name.lower()
    return name.endswith(SEGMENTATION_SUFFIXES[0]) or name.endswith(SEGMENTATION_SUFFIXES[1])


def neighbour(case, suffix):
    """Where a result with this suffix sits for this case: next to the CBCT, else next to the segmentation given
    (<case>_probabilites.nrrd -> <case>_peau.stl, <case>_reperes_ia.json). None without either."""
    cbct, segmentation = clean(case.cbct), clean(case.segmentation_file)
    if cbct is not None and cbct.exists():
        return _result(cbct, suffix)
    if segmentation is not None:
        name = segmentation.name
        for ending in (SEGMENTATION_SUFFIXES[2], SEGMENTATION_SUFFIXES[0], SEGMENTATION_SUFFIXES[1]):
            if name.lower().endswith(ending):
                return segmentation.with_name(name[:-len(ending)] + suffix)
    return None


def prefill(case, _context=None):
    """A CBCT chosen: the results Segmentator (or an earlier Démarrer) wrote next to it fill the fields, so the
    whole case comes in with one click. Fields filled this way follow the CBCT (another patient's CBCT: replaced,
    or emptied when nothing is next to it); a file chosen with the buttons is kept. A segmentation put in the CBCT
    field moves to its own field. Only exists() checks: runs on every edit of the field. The fields it sets run it
    again (their own update): a guard keeps it to one pass, else Blender crashes (stack overflow)."""
    if _prefilling[0]:
        return
    _prefilling[0] = True
    try:
        _prefill(case)
    finally:
        _prefilling[0] = False


_prefilling = [False]


def _prefill(case):
    cbct = clean(case.cbct)
    if cbct is not None and cbct.is_file() and is_segmentation(cbct):
        case.segmentation_file, case.cbct = str(cbct), ""
        case.autofilled = ",".join(f for f in case.autofilled.split(",") if f and f != 'segmentation_file')
        cbct = None
    auto = set(filter(None, case.autofilled.split(",")))
    for field in ('segmentation_file', 'skin_file', 'landmarks_file'):
        if getattr(case, field) and field not in auto:
            continue
        if field == 'segmentation_file' and (cbct is None or not cbct.exists()):
            path = None
        else:
            path = neighbour(case, FIELDS[field][2])
        found = path is not None and path.exists()
        setattr(case, field, str(path) if found else "")
        (auto.add if found else auto.discard)(field)
    case.autofilled = ",".join(sorted(auto))


def scans_to_import(case):
    """[(arch_id, path)] of the scan fields that are filled."""
    return [(arch_id, clean(path)) for arch_id, path in (('UPPER', case.upper_file), ('LOWER', case.lower_file))
            if clean(path) is not None]


def missing_scans(scene):
    """The filled scan fields whose arch has no scan in the plan yet ("Importer les scans" never replaces a scan
    already there, which may be registered: delete it first, or use Démarrer)."""
    case = scene.omfs_case
    present = {arch_id for arch_id, obj in (('UPPER', case.upper), ('LOWER', case.lower))
               if obj is not None and obj.name in scene.objects}
    return [(arch_id, path) for arch_id, path in scans_to_import(case) if arch_id not in present]


def import_scan(scene, path, arch_id):
    """One intraoral scan, raw coordinates, role Scan, clear name. Replaces the previous one of this new case."""
    old = scene.omfs_case.upper if arch_id == 'UPPER' else scene.omfs_case.lower
    if old is not None and old.name in scene.objects and not old.omfs_reg.frozen:
        mesh = old.data
        bpy.data.objects.remove(old)
        if mesh is not None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    objects = mesh_io.import_mesh(path)
    if not objects:
        raise RuntimeError(f"Rien d'importé depuis {Path(path).name}")
    obj = objects[0]
    for extra in objects[1:]:            # a scan file holds one mesh; anything else is not the arch
        bpy.data.objects.remove(extra)
    obj.name = SCAN_NAMES[arch_id]
    obj.data.name = obj.name
    obj.omfs.role = 'SCAN'
    roles.apply_role_color(obj)
    locking.set_locked(obj, False)
    obj.select_set(False)
    setattr(scene.omfs_case, "upper" if arch_id == 'UPPER' else "lower", obj)
    return obj


# --- "Mettre à jour la scène": read what is in the plan and in the fields, no AI job ----------------

ARCH_WORDS = {'UPPER': ("upper", "haut", "sup", "maxil"), 'LOWER': ("lower", "bas", "inf", "mand")}


def _arch_of(obj):
    name = obj.name.lower()
    for arch_id, words in ARCH_WORDS.items():
        if any(word in name for word in words):
            return arch_id
    return None


def recognize_scans(scene):
    """Meshes brought in by hand (drag and drop, File > Import) take their role from their name, a scan's name
    winning over "teeth" ("Upper scan STL" is a scan); then the scans become the case's upper and lower (by name,
    else the higher one is the upper) and get their registration partners. Returns the scans found."""
    for obj in scene.objects:
        if obj.type != 'MESH' or obj.omfs.made_by:
            continue
        guess = roles.role_from_filename(obj.name)
        if guess == 'SCAN' or (obj.omfs.role == 'OTHER' and guess != 'OTHER'):
            if obj.omfs.role != guess:
                obj.omfs.role = guess
                roles.apply_role_color(obj)
                locking.set_locked(obj, guess in roles.LOCKED_BY_DEFAULT)
    case = scene.omfs_case
    scans = [o for o in scene.objects if o.type == 'MESH' and o.omfs.role == 'SCAN'
             and (not o.omfs.made_by or o in (case.upper, case.lower))]   # not the set-up's copies and segments
    arches = {}
    for obj in scans:
        arch_id = _arch_of(obj)
        if arch_id is not None and arch_id not in arches:
            arches[arch_id] = obj
    rest = sorted((o for o in scans if o not in arches.values()),
                  key=lambda o: sum((o.matrix_world @ Vector(c)).z for c in o.bound_box), reverse=True)
    for arch_id in ('UPPER', 'LOWER'):
        if arch_id not in arches and rest:
            arches[arch_id] = rest.pop(0)              # the higher one first: the upper
    structures = [o for o in scene.objects if o.type == 'MESH']
    for arch_id, obj in arches.items():
        setattr(case, "upper" if arch_id == 'UPPER' else "lower", obj)
        if obj.omfs_reg.target is None or obj.omfs_reg.bone is None:
            assign_partners(scene, obj, arch_id, structures)
    return list(arches.values())


def landmarks_off_bone(scene, placed):
    """Median distance (mm) from the AI landmarks just placed to the bone: large means another patient's file."""
    from . import landmarks
    distances = []
    for landmark_id in placed:
        obj = landmarks.find(scene, landmark_id)
        surface = landmarks.nearest_surface(scene, obj.matrix_world.translation) if obj else None
        if surface is not None:
            point = obj.matrix_world.translation
            ok, location, _n, _i = surface.closest_point_on_mesh(surface.matrix_world.inverted() @ point)
            if ok:
                distances.append((surface.matrix_world @ location - point).length)
    return sorted(distances)[len(distances) // 2] if distances else None


def place_landmarks_file(scene, path):
    """A landmarks JSON (Segmentator's <case>_reperes_ia.json) placed in the plan at once, orange, on the nearest
    bone; landmarks placed by hand stay. Returns (placed, warnings)."""
    from . import landmarks
    case = scene.omfs_case
    case.lm_status, case.lm_result, case.lm_message = 'READY', str(path), ""
    placed, _kept = landmarks.show_ai(scene, path)
    warnings = []
    far = landmarks_off_bone(scene, placed) if placed else None
    if far is not None and far > params.CASE_LANDMARKS_FAR:
        warnings.append(f"repères à {far:.0f} mm de l'os en moyenne : fichier d'un autre patient ?")
    if placed and not any(o.type == 'MESH' and o.omfs.role in ('BONE', 'TEETH') for o in scene.objects):
        warnings.append("pas encore d'os dans le plan : les repères y seront rattachés à l'import de la segmentation")
    return placed, warnings


def recognize_scene(context):
    """Everything given or already in the plan, taken in without starting any AI: scan fields imported, scans
    dropped by hand recognised and paired with their teeth and bone, the skin STL, the landmarks JSON placed
    (orange, on the bone), the segmentation opened if not imported yet; then units and view. Returns
    (what was done, warnings)."""
    from . import anatomy
    scene = context.scene
    case = scene.omfs_case
    done, warnings = [], []
    for arch_id, path in missing_scans(scene):
        if path.exists():
            done.append(import_scan(scene, path, arch_id).name)
    scans = recognize_scans(scene)
    if scans:
        done.append("scans reconnus : " + ", ".join(o.name for o in scans))
    skin = clean(case.skin_file)
    if skin is not None and skin.exists() and "SKIN" not in anatomy.imported(scene):
        if anatomy.import_surface(scene, skin, "SKIN"):
            done.append("peau importée")
    marks = clean(case.landmarks_file)
    if marks is not None and marks.exists() and not landmarks_running():
        placed, more = place_landmarks_file(scene, marks)
        if placed:
            done.append(f"{len(placed)} repères placés")
        warnings += more
    segmentation = clean(case.segmentation_file)
    has_bone = any(o.omfs.made_by == "Segmentation" for o in scene.objects)
    if segmentation is not None and segmentation.exists() and not has_bone and not by_hounsfield(case):
        case.status, case.result, case.message = 'READY', str(segmentation), ""
        done.append("segmentation ouverte")
    scene_setup.setup_scene(context)
    if done and done[-1] == "segmentation ouverte":
        open_segmentation(scene, context)
    return done, warnings


def field_for(path, case):
    """Which Nouveau cas field a file dropped from the Finder goes into, by its kind (None: not one of ours)."""
    name = path.name.lower()
    if is_segmentation(path):
        return 'segmentation_file'
    if name.endswith(".json"):
        return 'landmarks_file'
    if name.endswith((".stl", ".obj", ".ply")):
        guess = roles.role_from_filename(path.name)
        if guess == 'SKIN' or name.endswith(SKIN_SUFFIX):
            return 'skin_file'
        if guess in ('BONE', 'TEETH', 'NERVE', 'AIRWAY'):     # CBCT meshes: Import Case, not an impression
            return None
        for arch_id, words in ARCH_WORDS.items():
            if any(word in name for word in words):
                return 'upper_file' if arch_id == 'UPPER' else 'lower_file'
        return next((f for f in ('upper_file', 'lower_file') if not getattr(case, f)), 'upper_file')
    if name.endswith((".dcm", ".nrrd", ".nii", ".nii.gz", ".mha", ".mhd")):
        return 'cbct'
    return None


def drop(case, paths):
    """Files dropped on the sidebar, each into its field. Returns [(field, file name)] placed."""
    placed = []
    for path in sorted(paths, key=lambda p: field_for(p, case) != 'cbct'):   # the CBCT first: it prefills
        field = field_for(path, case)
        if field is None:
            continue
        setattr(case, field, str(path))
        if field != 'cbct':                       # chosen by hand: no longer follows the CBCT
            case.autofilled = ",".join(f for f in case.autofilled.split(",") if f and f != field)
        placed.append((field, path.name))
    return placed


FIELD_LABELS = {'cbct': "CBCT", 'segmentation_file': "Segmentation", 'upper_file': "Empreinte du haut",
                'lower_file': "Empreinte du bas", 'skin_file': "Peau", 'landmarks_file': "Repères"}


class OMFS_OT_case_drop_files(bpy.types.Operator):
    """Fichiers glissés du Finder sur la barre latérale: chacun va dans sa case de Nouveau cas selon son type
    (segmentation, peau, repères, empreinte du haut ou du bas, CBCT); les repères sont placés aussitôt"""
    bl_idname = "omfs.case_drop_files"
    bl_label = "Ranger dans Nouveau cas"
    bl_options = {'REGISTER', 'UNDO'}

    directory: bpy.props.StringProperty(subtype='DIR_PATH', options={'SKIP_SAVE', 'HIDDEN'})
    files: bpy.props.CollectionProperty(type=bpy.types.OperatorFileListElement, options={'SKIP_SAVE', 'HIDDEN'})
    filepath: bpy.props.StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE', 'HIDDEN'})

    def execute(self, context):
        case = context.scene.omfs_case
        if self.files and self.directory:
            paths = [Path(self.directory) / f.name for f in self.files if f.name]
        else:
            paths = [Path(self.filepath)] if self.filepath else []
        placed = drop(case, paths)
        if not placed:
            self.report({'WARNING'}, "Aucun fichier reconnu (segmentation, peau, repères, empreinte, CBCT)")
            return {'CANCELLED'}
        text = " ; ".join(f"{FIELD_LABELS[field]} ← {name}" for field, name in placed)
        landmarks = clean(case.landmarks_file)
        if any(field == 'landmarks_file' for field, _ in placed) and landmarks is not None and landmarks.exists():
            placed_marks, warnings = place_landmarks_file(context.scene, landmarks)
            text += f" ; {len(placed_marks)} repères placés"
            if warnings:
                self.report({'WARNING'}, text + " ; " + " ; ".join(warnings))
                return {'FINISHED'}
        self.report({'INFO'}, text)
        return {'FINISHED'}


class OMFS_FH_case(bpy.types.FileHandler):
    """Drop onto the 3D view's sidebar (OMFS tab): the files fill the Nouveau cas fields."""
    bl_idname = "OMFS_FH_case"
    bl_label = "Nouveau cas (cases à droite)"
    bl_import_operator = "omfs.case_drop_files"
    bl_file_extensions = ".stl;.obj;.ply;.nrrd;.json;.dcm;.nii;.gz;.mha;.mhd"

    @classmethod
    def poll_drop(cls, context):
        return (context.area is not None and context.area.type == 'VIEW_3D'
                and context.region is not None and context.region.type == 'UI')


class OMFS_OT_case_refresh(bpy.types.Operator):
    """Relire la scène et les champs, sans lancer d'IA : scans glissés dans la vue reconnus (rôle Scan, haut ou
    bas, dents et os pour Teeth Registration), scans, peau et repères des champs importés (repères placés en
    orange), segmentation ouverte si elle n'est pas encore importée ; puis millimètres et vue (Set Up Scene)"""
    bl_idname = "omfs.case_refresh"
    bl_label = "Mettre à jour la scène"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        done, warnings = recognize_scene(context)
        text = " ; ".join(done) or "scène à jour : rien de nouveau"
        if warnings:
            self.report({'WARNING'}, text + " ; " + " ; ".join(warnings))
        else:
            self.report({'INFO'}, text)
        return {'FINISHED'}


# --- Background segmentation ----------------------------------------------------------------------

class _Job:
    process = None        # subprocess.Popen of segment.py
    log = None            # its log file (temporary folder)
    scene = ""            # name of the planning scene that started it
    result = None         # expected probabilities .nrrd


class _Slices:
    thread = None
    volume = None
    error = ""
    area = 0              # as_pointer() of the 3D viewport the slices go in
    scene = ""


def running():
    return _Job.process is not None and _Job.process.poll() is None


def last_log_line(log=None):
    log = log or _Job.log
    if log is None or not Path(log).exists():
        return ""
    try:
        lines = [line.strip() for line in Path(log).read_text(errors="replace").splitlines() if line.strip()]
    except OSError:
        return ""
    if not lines:
        return ""
    line = lines[-1]
    return line.split("] ", 1)[-1] if line.startswith("[") else line


def start_segmentation(scene, cbct, precise):
    """Launch segment.py in the background (Blender stays usable). Its own process: it survives if Blender closes,
    and the result is then found next to the CBCT on the next "Démarrer"."""
    result = segmentation_result(cbct)
    command = [str(segmentation_python()), str(segmentation_folder() / "segment.py"), "--sans-ouvrir",
               "--sortie", str(result.parent), str(cbct)]
    if not precise:
        command.insert(2, "--rapide")
    log = Path(tempfile.gettempdir()) / f"omfs_segmentation_{os.getpid()}.log"
    with open(log, "w") as out:
        _Job.process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                        cwd=str(segmentation_folder()), start_new_session=True)
    _Job.log, _Job.scene, _Job.result = str(log), scene.name, result
    case = scene.omfs_case
    case.status, case.started, case.result, case.message = 'RUNNING', time.time(), str(result), ""
    if not bpy.app.timers.is_registered(poll):
        bpy.app.timers.register(poll, first_interval=1.0, persistent=True)


def cancel_segmentation():
    if running():
        _Job.process.terminate()


def _notify(message):
    if sys.platform == "darwin" and not bpy.app.background:
        script = f'display notification "{message}" with title "OMFS Planner" sound name "Glass"'
        subprocess.Popen(["osascript", "-e", script], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _redraw_panels():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def finish(scene):
    """The job ended: ready (open the Segmentation workspace) or failed (keep the log's last line)."""
    case = scene.omfs_case
    code = _Job.process.returncode if _Job.process is not None else None
    if code == 0 and _Job.result is not None and Path(_Job.result).exists():
        case.status, case.message = 'READY', ""
        _notify("Segmentation prête : vérifiez-la puis importez")
        open_segmentation(scene)
    else:
        case.status = 'FAILED'
        case.message = last_log_line() or f"segment.py s'est arrêté (code {code})"
        _notify("Segmentation interrompue")
    _Job.process = None
    cbct = clean(case.cbct)
    if case.lm_status == 'WAITING' and cbct is not None and cbct.exists():   # the AI landmarks' turn
        start_case_landmarks(scene, cbct)
    from . import anatomy
    anatomy.start_when_free(scene)                                             # then skin and vertebrae


def poll():
    """Timer, every second while the segmentation runs: progress in the panel, then finish."""
    scene = bpy.data.scenes.get(_Job.scene)
    if _Job.process is None or scene is None:
        return None
    if _Job.process.poll() is None:
        scene.omfs_case.message = last_log_line()
        _redraw_panels()
        return params.CASE_POLL_INTERVAL
    finish(scene)
    _redraw_panels()
    return None


# --- AI landmarks in the background (ALI-CBCT, segmentation/landmarks_ai.py) ---------------------------
# Works on the CBCT's gray image, not on the segmentation: starts at "Démarrer" beside it (surgeon, 2026-11-30).
# Nothing is placed when it ends: "Afficher les repères IA" (Landmarks panel) puts them in the plan.

class _LmJob:
    process = None
    log = None
    scene = ""
    result = None


def landmarks_running():
    return _LmJob.process is not None and _LmJob.process.poll() is None


def landmark_tool_problem():
    """Why the AI landmarks can't run on this machine, or None."""
    python, folder = segmentation_python(), segmentation_folder()
    if not python.exists():
        return "Environnement de segmentation absent : Installer ce qui manque"
    if not (folder / "landmarks_ai.py").exists():
        return f"landmarks_ai.py introuvable dans {folder}"
    if not (folder / "ali" / "ALI_CBCT" / "ALI_CBCT.py").exists():
        return "Code des repères IA absent : Installer ce qui manque"
    models = folder / "model" / "ALI"
    if not models.is_dir() or not any(p.is_dir() for p in models.iterdir()):
        return "Poids des repères IA absents : Installer ce qui manque"
    return None


def start_landmarks(scene, cbct):
    """Launch landmarks_ai.py in the background, its own process (survives Blender closing; the result next to
    the CBCT is reused by the next "Démarrer")."""
    result = landmarks_result(cbct)
    command = [str(segmentation_python()), str(segmentation_folder() / "landmarks_ai.py"),
               "--sortie", str(result.parent), "--device", params.AI_LANDMARKS_DEVICE, str(cbct)]
    log = Path(tempfile.gettempdir()) / f"omfs_reperes_{os.getpid()}.log"
    with open(log, "w") as out:
        _LmJob.process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                          cwd=str(segmentation_folder()), start_new_session=True)
    _LmJob.log, _LmJob.scene, _LmJob.result = str(log), scene.name, result
    case = scene.omfs_case
    case.lm_status, case.lm_started, case.lm_result, case.lm_message = 'RUNNING', time.time(), str(result), ""
    if not bpy.app.timers.is_registered(poll_landmarks):
        bpy.app.timers.register(poll_landmarks, first_interval=1.0, persistent=True)


def cancel_landmarks():
    if landmarks_running():
        _LmJob.process.terminate()


def poll_landmarks():
    """Timer while the landmarks run: last log line in the panels, then ready / failed (nothing placed)."""
    scene = bpy.data.scenes.get(_LmJob.scene)
    if _LmJob.process is None or scene is None:
        return None
    case = scene.omfs_case
    if _LmJob.process.poll() is None:
        case.lm_message = last_log_line(_LmJob.log)
        _redraw_panels()
        return params.CASE_POLL_INTERVAL
    code = _LmJob.process.returncode
    if code == 0 and _LmJob.result is not None and Path(_LmJob.result).exists():
        case.lm_status, case.lm_message = 'READY', ""
        _notify("Repères IA prêts : panneau Landmarks > Afficher les repères IA")
    else:
        case.lm_status = 'FAILED'
        case.lm_message = last_log_line(_LmJob.log) or f"landmarks_ai.py s'est arrêté (code {code})"
    _LmJob.process = None
    from . import anatomy
    anatomy.start_when_free(scene)          # skin, airway, vertebrae: the GPU is free
    _redraw_panels()
    return None


def landmarks_ready(scene):
    """Path of this case's AI landmarks result when it exists (also after a Blender restart), else None."""
    case = scene.omfs_case
    if case.lm_result and Path(case.lm_result).exists() and not landmarks_running():
        return Path(case.lm_result)
    return None


def _view3d():
    """(window, area, region) of a 3D viewport, for operators run from a timer."""
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                region = next(r for r in area.regions if r.type == 'WINDOW')
                return window, area, region
    return None


def open_segmentation(scene, context=None):
    """Open the result in the Segmentation workspace (volume_scene). From a timer too (no button context)."""
    path = scene.omfs_case.result
    if not path or not Path(path).exists():
        return False
    hit = _view3d()
    if hit is None:               # background (tests): no window, the operator still builds the scene
        bpy.ops.omfs.volume_open('EXEC_DEFAULT', filepath=path)
        return True
    window, area, region = hit
    window.scene = scene              # the plan becomes the Segmentation scene's source
    with bpy.context.temp_override(window=window, screen=window.screen, area=area, region=region):
        bpy.ops.omfs.volume_open('EXEC_DEFAULT', filepath=path)
    return True


# --- Slices, read in a worker thread --------------------------------------------------------------

def start_slices(context, cbct):
    from . import slice_viewer
    if context.area is None or context.area.type != 'VIEW_3D' or bpy.app.background:
        return False
    _Slices.volume, _Slices.error = None, ""
    _Slices.area, _Slices.scene = context.area.as_pointer(), context.scene.name

    def read():
        try:
            _Slices.volume = slice_viewer.load_volume(cbct)
        except Exception as error:          # shown in the panel; the rest of the case goes on
            _Slices.error = str(error)

    _Slices.thread = threading.Thread(target=read, daemon=True)
    _Slices.thread.start()
    bpy.app.timers.register(_slices_ready, first_interval=0.5)
    return True


def slices_loading():
    return _Slices.thread is not None and _Slices.thread.is_alive()


def _slices_ready():
    from . import slice_viewer
    if slices_loading():
        return 0.5
    _Slices.thread = None
    scene = bpy.data.scenes.get(_Slices.scene)
    if _Slices.error or _Slices.volume is None:
        if scene is not None:
            scene.omfs_case.slices_message = (_Slices.error or "lecture impossible")[:300]
        _redraw_panels()
        return None
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.as_pointer() == _Slices.area:
                with bpy.context.temp_override(window=window, screen=window.screen, area=area):
                    slice_viewer.show_volume(bpy.context, window, area, _Slices.volume)
    _Slices.volume = None              # the viewer holds it now (memory only)
    _redraw_panels()
    return None


# --- After the Segmentation workspace's import ----------------------------------------------------

def assign_partners(scene, scan, arch_id, objects):
    """A scan's registration partners: the CBCT teeth and bone of its arch (by structure name), then whatever
    registration.default_partners finds for the fields still empty."""
    by_name = {}
    for obj in objects:
        by_name.setdefault(obj.name.split(".")[0], obj)
    teeth, bone = (by_name.get(name) for name in PARTNERS[arch_id])
    props = scan.omfs_reg
    if teeth is not None:
        props.target = teeth
    if bone is not None:
        props.bone = bone
    # From the Segmentation scene the plan must be the context scene for the role checks.
    with bpy.context.temp_override(scene=scene):
        registration.default_partners(scene, scan)


def structures_imported(scene, made):
    """Called by "Valider et importer": each scan of the new case gets its CBCT teeth and bone."""
    case = scene.omfs_case
    for arch_id, scan in (('UPPER', case.upper), ('LOWER', case.lower)):
        if scan is not None and scan.name in scene.objects:
            assign_partners(scene, scan, arch_id, made)
    from . import landmarks                    # AI landmarks shown before the bone was there: give them their bone
    with bpy.context.temp_override(scene=scene):
        for obj in landmarks.ai_to_check(scene):
            if not obj.omfs.surface or obj.omfs.surface not in scene.objects:
                surface = landmarks.nearest_surface(scene, obj.matrix_world.translation)
                obj.omfs.surface = surface.name if surface else ""
    if case.status in {'READY', 'RUNNING', 'NONE'}:
        case.status = 'IMPORTED'


# --- Steps shown in the Case panel ----------------------------------------------------------------

def next_steps(scene):
    """[(done, text)] of the first planning steps after a new case."""
    from . import reference_frame
    case = scene.omfs_case
    scans = [s for s in (case.upper, case.lower) if s is not None and s.name in scene.objects]
    has_bone = any(o.type == 'MESH' and o.omfs.role == 'BONE' for o in scene.objects)
    steps = [(bool(scans), f"Scans importés : {len(scans)} sur 2 (facultatifs, ajoutables plus tard)"),
             (has_bone, "Segmentation vérifiée et importée (os, dents, canal)")]
    if scans:
        steps.append((all(s.omfs_reg.frozen for s in scans), "Recalage des scans : panneau Teeth Registration"))
    steps.append((reference_frame.find_frame(scene) is not None,
                  "Repères et référentiel : panneaux Landmarks, Reference Frame"))
    return steps


def queue_case_landmarks(scene, cbct):
    """The AI landmarks of a "Démarrer" whose segmentation runs: an existing result is taken at once, else they
    wait for the segmentation to end (finish starts them)."""
    case = scene.omfs_case
    if not case.ai_landmarks:
        return ""
    if landmarks_result(cbct).exists() and case.reuse:
        return start_case_landmarks(scene, cbct)
    problem = landmark_tool_problem()
    if problem:
        case.lm_status, case.lm_message = 'FAILED', problem
        return "repères IA non installés"
    case.lm_status, case.lm_message = 'WAITING', ""
    return "repères IA après la segmentation"


def start_case_landmarks(scene, cbct, force=False):
    """The AI landmarks of "Démarrer" (or "Relancer"): an existing result next to the CBCT is reused, else the
    job starts when installed. Returns what happened, for the report ("" when switched off)."""
    case = scene.omfs_case
    if not case.ai_landmarks and not force:
        return ""
    if landmarks_running():
        return "repères IA déjà en cours"
    existing = landmarks_result(cbct)
    if existing.exists() and case.reuse and not force:
        case.lm_status, case.lm_result, case.lm_message = 'READY', str(existing), ""
        return "repères IA existants"
    problem = landmark_tool_problem()
    if problem:
        case.lm_status, case.lm_message = 'FAILED', problem
        return "repères IA non installés"
    start_landmarks(scene, cbct)
    return "repères IA lancés"


# --- Operators and properties ---------------------------------------------------------------------

class OMFS_OT_new_case(bpy.types.Operator):
    """Démarrer le cas : importe les scans donnés (facultatifs), lance la segmentation du CBCT en arrière-plan (ou
    reprend celle déjà faite à côté du CBCT) et ouvre le CBCT en coupes. Blender reste utilisable pendant la
    segmentation"""
    bl_idname = "omfs.new_case"
    bl_label = "Démarrer"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene = context.scene
        case = scene.omfs_case
        problems = input_problems(case)
        if problems:
            self.report({'ERROR'}, " ; ".join(problems))
            return {'CANCELLED'}
        if running():
            self.report({'ERROR'}, "Une segmentation est déjà en cours (Annuler d'abord)")
            return {'CANCELLED'}
        hounsfield = by_hounsfield(case)
        cbct, given = clean(case.cbct), None if hounsfield else clean(case.segmentation_file)
        problem = None if given is not None or hounsfield else tool_problem()
        if problem:
            self.report({'ERROR'}, problem)
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        imported = [import_scan(scene, path, arch_id) for arch_id, path in scans_to_import(case)]
        from . import anatomy
        skin = clean(case.skin_file)
        if skin is not None and anatomy.import_surface(scene, skin, "SKIN"):
            imported.append(scene.objects[anatomy.OBJECTS["SKIN"][0]])
        scene_setup.setup_scene(context)
        scene_setup.frame_all(context)
        if not bpy.app.background:
            view.activate_navigate_tool(context)
        case.slices_message = ""
        if case.open_slices and cbct is not None:
            start_slices(context, cbct)
        landmarks = clean(case.landmarks_file)
        if landmarks is not None:
            case.lm_status, case.lm_result, case.lm_message = 'READY', str(landmarks), ""
        if given is not None:
            case.status, case.result, case.message = 'READY', str(given), ""
            open_segmentation(scene, context)
            what = "segmentation ouverte"
            landmarks_what = "" if landmarks is not None or cbct is None else start_case_landmarks(scene, cbct)
        elif hounsfield:
            from . import volume_scene
            try:
                volume_scene.open_hounsfield(context, cbct)
            except (OSError, RuntimeError, ValueError) as error:
                self.report({'ERROR'}, str(error))
                return {'CANCELLED'}
            what = "CBCT ouvert en unités Hounsfield"
            landmarks_what = "" if landmarks is not None else start_case_landmarks(scene, cbct)
        else:
            # The segmentation first, alone on the GPU, so the workflow can start sooner; the AI landmarks follow
            # when it ends (finish), while the surgeon checks it (surgeon, 2026-11-30).
            start_segmentation(scene, cbct, case.mode == 'PRECISE')
            what = f"segmentation lancée ({'précis' if case.mode == 'PRECISE' else 'rapide'})"
            landmarks_what = "" if landmarks is not None else queue_case_landmarks(scene, cbct)
        anatomy_what = "" if skin is not None or cbct is None else anatomy.start_case(scene, cbct)
        for more in (landmarks_what, anatomy_what):
            if more:
                what += f" ; {more}"
        scans = " et ".join(obj.name for obj in imported) + " importé(s)" if imported else "aucun scan"
        self.report({'INFO'}, f"{scans} ; {what}")
        return {'FINISHED'}


class OMFS_OT_case_import_scans(bpy.types.Operator):
    """Importer les scans remplis sans relancer la segmentation. Si la segmentation est déjà importée, chaque scan
    reçoit aussitôt ses partenaires de recalage (dents et os de son arcade)"""
    bl_idname = "omfs.case_import_scans"
    bl_label = "Importer les empreintes"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return bool(missing_scans(context.scene))

    def execute(self, context):
        scene = context.scene
        problems = scan_problems(scene.omfs_case)
        if problems:
            self.report({'ERROR'}, " ; ".join(problems))
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        imported = []
        for arch_id, path in missing_scans(scene):
            scan = import_scan(scene, path, arch_id)
            assign_partners(scene, scan, arch_id, scene.objects)
            imported.append(scan.name)
        scene_setup.setup_scene(context)
        self.report({'INFO'}, " et ".join(imported) + " importé(s)")
        return {'FINISHED'}


class OMFS_OT_case_pick(bpy.types.Operator):
    """Choisir le fichier (feuilles) ou le dossier qui le contient (dossier)"""
    bl_idname = "omfs.case_pick"
    bl_label = "Choisir"

    field: bpy.props.EnumProperty(items=[(f, f, "") for f in FIELDS], options={'HIDDEN'})
    folder: bpy.props.BoolProperty(options={'HIDDEN'})
    filepath: bpy.props.StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})
    directory: bpy.props.StringProperty(subtype='DIR_PATH', options={'SKIP_SAVE'})
    filter_glob: bpy.props.StringProperty(default="", options={'HIDDEN', 'SKIP_SAVE'})
    filter_folder: bpy.props.BoolProperty(default=True, options={'HIDDEN'})

    @classmethod
    def description(cls, context, properties):
        what = {'cbct': "le CBCT (DICOM : une coupe, le DICOMDIR ou un fichier sans extension ; ou .nrrd / .nii)",
                'segmentation_file': "la segmentation (.nrrd de Segmentator ou de 3D Slicer)",
                'upper_file': "l'empreinte optique du haut (STL, OBJ, PLY)", 'lower_file': "l'empreinte optique du bas (STL, OBJ, PLY)",
                'skin_file': "la peau (STL)", 'landmarks_file': "les repères céphalométriques (JSON)"}[properties.field]
        if properties.folder:
            return f"Choisir le dossier qui contient {what}"
        return f"Choisir directement le fichier : {what}"

    def invoke(self, context, event):
        self.filter_glob = "" if self.folder else FIELDS[self.field][0]
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        case = context.scene.omfs_case
        if self.folder:
            if not self.directory:
                return {'CANCELLED'}
            if self.field == 'cbct':
                path = Path(self.directory)
            else:
                path = found_in_folder(self.field, self.directory)
                if path is None:
                    self.report({'ERROR'}, f"Rien de ce type dans {Path(self.directory).name} ni à côté")
                    return {'CANCELLED'}
        else:
            if not self.filepath or self.filepath.endswith(("/", "\\")):
                return {'CANCELLED'}
            path = Path(self.filepath)
        setattr(case, self.field, str(path))
        if self.field != 'cbct':                     # chosen by hand: no longer follows the CBCT
            case.autofilled = ",".join(f for f in case.autofilled.split(",") if f and f != self.field)
        if self.field == 'landmarks_file':            # seen at once on the model (surgeon, 2026-12-14)
            placed, warnings = place_landmarks_file(context.scene, path)
            text = f"{len(placed)} repères placés (orange) : Redo pour corriger ceux qui ne conviennent pas"
            self.report({'WARNING'} if warnings else {'INFO'}, " ; ".join([text] + warnings))
        return {'FINISHED'}


class OMFS_OT_case_cancel(bpy.types.Operator):
    """Arrêter la segmentation en cours"""
    bl_idname = "omfs.case_cancel"
    bl_label = "Annuler la segmentation"

    def execute(self, context):
        cancel_segmentation()
        return {'FINISHED'}


class OMFS_OT_case_open_segmentation(bpy.types.Operator):
    """Ouvrir la segmentation de ce cas pour la vérifier, la corriger et l'importer"""
    bl_idname = "omfs.case_open_segmentation"
    bl_label = "Vérifier et importer la segmentation"

    def execute(self, context):
        if not open_segmentation(context.scene, context):
            self.report({'ERROR'}, "Fichier de segmentation introuvable")
            return {'CANCELLED'}
        return {'FINISHED'}


class OMFS_OT_case_arches(bpy.types.Operator):
    """Prendre les deux scans du nouveau cas comme arcades du haut et du bas"""
    bl_idname = "omfs.case_arches"
    bl_label = "Arcades du cas (empreintes du haut et du bas)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        case = context.scene.omfs_case
        return case.upper is not None and case.lower is not None

    def execute(self, context):
        case, props = context.scene.omfs_case, context.scene.omfs_occlusion
        props.upper, props.lower = case.upper, case.lower
        return {'FINISHED'}


def _poll_scan(props, obj):
    return obj.type == 'MESH' and obj.omfs.role == 'SCAN'


class OMFS_CaseProperties(bpy.types.PropertyGroup):
    # Plain strings, no FILE_PATH subtype: its own browse button would come first, with a folder icon; the two
    # buttons drawn next to each field (ui.file_row) say "file" (sheets) and "folder" (surgeon, 2026-12-11).
    cbct: bpy.props.StringProperty(name="CBCT", update=prefill,
                                   description="Un fichier DICOM du CBCT (une coupe de la série, le DICOMDIR, un "
                                               "fichier sans extension de l'hôpital, ou le volume entier), un .nrrd / "
                                               ".nii, ou un dossier DICOM. Les résultats de Segmentator à côté "
                                               "remplissent les champs suivants")
    segmentation_file: bpy.props.StringProperty(
        name="Segmentation", update=prefill,
        description="Facultatif : la segmentation déjà faite (…_probabilites.nrrd de Segmentator, ou un .seg.nrrd). "
                    "Donnée, elle est ouverte au lieu d'être recalculée")
    upper_file: bpy.props.StringProperty(name="Empreinte du haut",
                                         description="Facultatif : empreinte optique de l'arcade du haut (STL, OBJ, "
                                                     "PLY). Peut être ajoutée plus tard (Importer les scans)")
    lower_file: bpy.props.StringProperty(name="Empreinte du bas",
                                         description="Facultatif : empreinte optique de l'arcade du bas (STL, OBJ, "
                                                     "PLY). Peut être ajoutée plus tard (Importer les scans)")
    skin_file: bpy.props.StringProperty(
        name="Peau", description="Facultatif : la peau en STL (…_peau.stl de Segmentator), importée verrouillée")
    landmarks_file: bpy.props.StringProperty(
        name="Repères", description="Facultatif : les repères céphalométriques par IA (…_reperes_ia.json de "
                                    "Segmentator). Panneau Landmarks > Afficher les repères IA")
    autofilled: bpy.props.StringProperty()          # fields filled by prefill (they follow the CBCT)
    hounsfield: bpy.props.BoolProperty(
        name="Trier par unités Hounsfield",
        description="Sans segmentation par IA (celle du champ Segmentation est ignorée) : un seul solide, là où le CBCT dépasse un seuil d'intensité (unités "
                    "Hounsfield) que vous réglez en direct. Rapide, sans étiquettes (os, dents et canal ensemble)")
    mode: bpy.props.EnumProperty(
        name="Segmentation", default=params.CASE_SEGMENTATION_MODE,
        items=(('PRECISE', "Précis", "Le volume vu 8 fois en miroir : ~20-30 min (M5 Pro). Le plus sûr sur un "
                                     "CBCT grossier ou à coupes épaisses"),
               ('FAST', "Rapide", "Un seul passage : ~3-5 min (M5 Pro). Quelques centièmes de mm de différence "
                                  "sur un CBCT fin et isotrope")))
    reuse: bpy.props.BoolProperty(name="Réutiliser la segmentation déjà faite", default=True,
                                  description="Une segmentation de ce CBCT existe à côté de lui : l'ouvrir au lieu "
                                              "de la refaire")
    open_slices: bpy.props.BoolProperty(name="Ouvrir le CBCT en coupes", default=True,
                                        description="Axiale, sagittale, coronale et 3D (lecture en arrière-plan). "
                                                    "Les surfaces apparaissent en contours sur les coupes")
    upper: bpy.props.PointerProperty(name="Empreinte du haut", type=bpy.types.Object, poll=roles.poll_pickable)
    lower: bpy.props.PointerProperty(name="Empreinte du bas", type=bpy.types.Object, poll=roles.poll_pickable)
    status: bpy.props.EnumProperty(items=(('NONE', "", ""), ('RUNNING', "En cours", ""), ('READY', "Prête", ""),
                                          ('FAILED', "Échec", ""), ('IMPORTED', "Importée", "")))
    started: bpy.props.FloatProperty()
    result: bpy.props.StringProperty()
    message: bpy.props.StringProperty()
    ai_landmarks: bpy.props.BoolProperty(
        name="Repères par IA", default=True,
        description="Calculer les repères céphalométriques par IA (ALI-CBCT) en arrière-plan, juste après la "
                    "segmentation (~10 min), pendant que vous la vérifiez. Rien n'est placé : panneau Landmarks > "
                    "Afficher les repères IA")
    lm_status: bpy.props.EnumProperty(items=(('NONE', "", ""), ('WAITING', "Après la segmentation", ""),
                                             ('RUNNING', "En cours", ""), ('READY', "Prêts", ""),
                                             ('FAILED', "Échec", "")))
    lm_started: bpy.props.FloatProperty()
    lm_result: bpy.props.StringProperty()
    lm_message: bpy.props.StringProperty()
    slices_message: bpy.props.StringProperty()


classes = (OMFS_CaseProperties, OMFS_OT_new_case, OMFS_OT_case_import_scans, OMFS_OT_case_pick, OMFS_OT_case_refresh, OMFS_OT_case_drop_files, OMFS_FH_case,
           OMFS_OT_case_cancel, OMFS_OT_case_open_segmentation, OMFS_OT_case_arches)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.omfs_case = bpy.props.PointerProperty(type=OMFS_CaseProperties)


def unregister():
    for timer in (poll, poll_landmarks, _slices_ready):
        if bpy.app.timers.is_registered(timer):
            bpy.app.timers.unregister(timer)
    del bpy.types.Scene.omfs_case
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
