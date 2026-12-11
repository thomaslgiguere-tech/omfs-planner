"""Repères céphalométriques par IA (ALI-CBCT, DCBIA / SlicerAutomatedDentalTools), hors de 3D Slicer.

    python landmarks_ai.py [--sortie DOSSIER] [--device mps|cpu] [--serie UID] <dossier DICOM | .dcm | .nrrd | .nii.gz>

Travaille sur l'image grise du CBCT (pas sur la segmentation) : peut tourner dès « Démarrer », en même temps que
segment.py. Pour chaque groupe de poids présent dans model/ALI/ (un modèle par repère), lance ALI_CBCT.py (code
installé dans ali/ par install.py) sur une copie orientée LPS du volume, dans un dossier temporaire effacé à la fin.

Résultat : <nom>_reperes_ia.json à côté du CBCT (même règle de nom que <nom>_probabilites.nrrd) :
{"omfs": {id de repère OMFS: [x, y, z] mm LPS = monde Blender}, "ali": {étiquette ALI: [x, y, z]}, "manquants": [...],
 "duree_s": ..., "device": ...}. Les coordonnées écrites par ALI sont corrigées (ali_coords.from_ali).
Journal : lignes « [hh:mm:ss] ... » sur stdout (lues par le panneau, comme segment.py). Code de sortie 1 si aucun
repère n'a été trouvé.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import SimpleITK as sitk

HERE = Path(__file__).resolve().parent
ALI_CODE = HERE / "ali"                    # ALI_CBCT/ + ADT/ADTLib/ (install.py, commit épinglé)
ALI_MODELS = HERE / "model" / "ALI"        # un dossier par zip de poids
GROUPS = ("Cranial_Base", "Upper_Bones_v2", "Lower_Bones_1", "Lower_Bones_2", "Lower_Left_Teeth", "Lower_Right_Teeth",
          "Upper_Left_Teeth_v2", "Upper_Right_Teeth_v2")
# Paramètres du module Slicer (ALI/ALI_Method/CBCT.py)
SPACING, SPEED, FOV, SPAWN_RADIUS = "[1,0.3]", "[1,1]", "[64,64,64]", "10"

sys.path.insert(0, str(HERE))
import ali_coords  # noqa: E402
from dicom_input import read_input  # noqa: E402

# ALI_CBCT.py ne connaît que cuda ou cpu : le lanceur impose le device choisi avant qu'il ne le lise.
LAUNCHER = r"""
import sys, runpy, torch
sys.path.insert(0, sys.argv[1] + "/ADT")
import ADTLib.env.cuda as cuda
device = torch.device(sys.argv[2])
cuda.preferred_device = lambda: device
script = sys.argv[1] + "/ALI_CBCT/ALI_CBCT.py"
sys.argv = [script] + sys.argv[3:]
runpy.run_path(script, run_name="__main__")
"""


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def result_path(base, out_folder):
    return Path(out_folder) / f"{base}_reperes_ia.json"


def installed_groups():
    return [ALI_MODELS / g for g in GROUPS if (ALI_MODELS / g).is_dir()]


def run_group(python, scan, models, work, device):
    """One weights folder -> {ALI label: corrected LPS point}."""
    labels = sorted(p.name for p in models.iterdir() if p.is_dir())
    out_dir, temp = work / f"pred_{models.name}", work / f"temp_{models.name}"
    out_dir.mkdir(parents=True, exist_ok=True)          # ALI écrit son .mrk.json sans créer le dossier
    command = [python, "-I", "-c", LAUNCHER, str(ALI_CODE), device, str(scan), str(models),
               ",".join(f"'{lb}'" for lb in labels), str(out_dir), str(temp), "false", SPACING, SPEED, FOV,
               SPAWN_RADIUS]
    done = subprocess.run(command, capture_output=True, text=True)
    (work / f"log_{models.name}.txt").write_text(done.stdout + done.stderr)
    resampled = next(temp.glob("*_sp0-3*"), None)
    if resampled is None:
        tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["?"]
        raise RuntimeError(f"{models.name} : ALI s'est arrêté ({tail[0][-200:]})")
    origin = sitk.DICOMOrient(sitk.ReadImage(str(resampled)), "LPS").GetOrigin()
    points = {}
    for mrk in out_dir.glob("*.mrk.json"):
        for label, p in ali_coords.read_mrk(mrk).items():
            points[label] = ali_coords.from_ali(p, origin)
    return labels, points


def main():
    parser = argparse.ArgumentParser(description="Repères céphalométriques par IA (ALI-CBCT)")
    parser.add_argument("entree", type=Path)
    parser.add_argument("--sortie", type=Path, default=None, help="dossier du résultat (défaut : à côté du CBCT)")
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--serie", default=None, help="identifiant de la série DICOM à prendre (dicom_input.py)")
    args = parser.parse_args()

    if not (ALI_CODE / "ALI_CBCT" / "ALI_CBCT.py").exists():
        raise SystemExit("Code ALI-CBCT absent : panneau Installation et mises à jour > Installer ce qui manque")
    groups = installed_groups()
    if not groups:
        raise SystemExit("Poids des repères IA absents : Installer ce qui manque")

    start = time.time()
    image, base, out_folder = read_input(args.entree.expanduser().resolve(), args.serie)
    out = result_path(base, args.sortie.expanduser().resolve() if args.sortie else out_folder)
    work = Path(tempfile.mkdtemp(prefix="omfs_reperes_"))
    try:
        scan = work / "volume.nii.gz"
        sitk.WriteImage(sitk.Cast(sitk.DICOMOrient(image, "LPS"), sitk.sitkInt16), str(scan))
        log(f"Volume {image.GetSize()} voxels ; {len(groups)} groupe(s) de repères sur {args.device}")
        asked, found = [], {}
        for i, models in enumerate(groups, 1):
            t = time.time()
            labels, points = run_group(sys.executable, scan, models, work, args.device)
            asked += labels
            found.update(points)
            log(f"Repères {i}/{len(groups)} : {models.name}, {len(points)}/{len(labels)} en {time.time() - t:.0f} s")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    ours = ali_coords.to_omfs(found, (0.0, 0.0, 0.0))       # déjà corrigés : origine nulle = identité
    result = {"omfs": {k: [float(c) for c in v] for k, v in ours.items()},
              "ali": {k: [float(c) for c in v] for k, v in found.items()},
              "manquants": sorted(set(asked) - set(found)),
              "duree_s": round(time.time() - start, 1), "device": args.device}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    log(f"Terminé : {len(ours)} repères OMFS ({len(found)}/{len(asked)} ALI) -> {out.name}")
    if not found:
        sys.exit(1)


if __name__ == "__main__":
    main()
