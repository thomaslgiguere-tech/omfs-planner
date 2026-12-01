"""Spike: ALI-CBCT (SlicerAutomatedDentalTools, run outside Slicer) on one CBCT -> our landmarks, LPS mm.

    tools/landmark_spike/.venv/bin/python -I tools/landmark_spike/run_ali.py <DICOM folder | .dcm | .nrrd | .nii.gz>
        [--groupes CB,U,L] [--device cpu|mps] [--sortie DIR]

The CBCT stays where it is: a copy oriented LPS (.nii.gz) is written in the work folder (out/, gitignored), then
ALI_CBCT.py runs on it with the Slicer module's parameters (spacing [1, 0.3], FOV 64, spawn radius 10). The result
`omfs_landmarks.json` holds {our landmark id: [x, y, z]} in LPS mm (= Blender world), corrected by coords.from_ali.
Patient data: nothing here is ever committed (out/ and *.nii* are ignored).
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import SimpleITK as sitk

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SADT = OUT / "SADT"
WEIGHTS = HERE.parents[1] / "segmentation" / "model" / "ALI"   # moved there by the integration
sys.path.insert(0, str(HERE.parents[1] / "segmentation"))
import ali_coords as coords  # noqa: E402

PARAMS = {"spacing": "[1,0.3]", "speed_per_scale": "[1,1]", "agent_fov": "[64,64,64]", "spawn_radius": "10"}
GROUPS = {"CB": "Cranial_Base", "U": "Upper_Bones_v2", "L": "Lower_Bones_2"}

# Launches ALI_CBCT.py with the torch device forced (the module itself knows only cuda or cpu).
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


def read_volume(path):
    path = Path(path)
    if path.is_dir() or path.suffix.lower() == ".dcm":
        folder = path if path.is_dir() else path.parent
        reader = sitk.ImageSeriesReader()
        ids = reader.GetGDCMSeriesIDs(str(folder))
        if not ids:
            raise SystemExit(f"Aucune série DICOM dans {folder}")
        files = max((reader.GetGDCMSeriesFileNames(str(folder), i) for i in ids), key=len)
        reader.SetFileNames(files)
        return reader.Execute(), folder.name
    name = path.name[:-7] if path.name.endswith(".nii.gz") else path.stem
    return sitk.ReadImage(str(path)), name


def model_dirs(groups):
    dirs = []
    for g in groups:
        folder = WEIGHTS / GROUPS[g]
        if not folder.exists():
            raise SystemExit(f"Poids absents : {folder} (dézipper {GROUPS[g]}.zip)")
        dirs.append(folder)
    return dirs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("entree")
    parser.add_argument("--groupes", default="CB,U,L")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sortie", type=Path, default=None)
    args = parser.parse_args()
    groups = [g.strip() for g in args.groupes.split(",") if g.strip()]

    image, name = read_volume(args.entree)
    image = sitk.DICOMOrient(image, "LPS")
    work = args.sortie or OUT / "runs" / name
    (work / "input").mkdir(parents=True, exist_ok=True)
    scan = work / "input" / f"{name}.nii.gz"
    sitk.WriteImage(sitk.Cast(image, sitk.sitkInt16), str(scan))
    print(f"Volume {image.GetSize()} voxels, espacement {tuple(round(s, 3) for s in image.GetSpacing())} mm")

    timings, ali_points = {}, {}
    for g, models in zip(groups, model_dirs(groups)):
        labels = sorted(p.name for p in models.iterdir() if p.is_dir())
        print(f"[{g}] {len(labels)} modèles : {', '.join(labels)}")
        out_dir, temp = work / f"pred_{g}", work / f"temp_{g}"
        out_dir.mkdir(parents=True, exist_ok=True)      # ALI writes its .mrk.json without creating the folder
        start = time.time()
        command = [sys.executable, "-I", "-c", LAUNCHER, str(SADT), args.device,
                   str(scan), str(models), ",".join(f"'{lb}'" for lb in labels), str(out_dir), str(temp), "false",
                   PARAMS["spacing"], PARAMS["speed_per_scale"], PARAMS["agent_fov"], PARAMS["spawn_radius"]]
        done = subprocess.run(command, capture_output=True, text=True)
        timings[g] = round(time.time() - start, 1)
        (work / f"log_{g}.txt").write_text(done.stdout + done.stderr)
        print(f"[{g}] {timings[g]} s, code {done.returncode}")
        resampled = next(temp.glob("*_sp0-3*"), None)
        if resampled is None:
            print(f"[{g}] pas de volume rééchantillonné : voir log_{g}.txt")
            continue
        origin = sitk.DICOMOrient(sitk.ReadImage(str(resampled)), "LPS").GetOrigin()
        for mrk in out_dir.glob("*.mrk.json"):
            for label, p in coords.read_mrk(mrk).items():
                ali_points[label] = coords.from_ali(p, origin)

    ours = coords.to_omfs(ali_points, (0.0, 0.0, 0.0))      # already corrected above: origin 0 = identity
    result = {"temps_s": timings, "device": args.device, "ali": {k: list(map(float, v)) for k, v in ali_points.items()},
              "omfs": {k: list(map(float, v)) for k, v in ours.items()}}
    (work / "omfs_landmarks.json").write_text(json.dumps(result, indent=1))
    print(f"{len(ali_points)} points ALI, {len(ours)} repères OMFS -> {work / 'omfs_landmarks.json'}")


if __name__ == "__main__":
    main()
