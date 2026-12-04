"""Peau, voies aériennes, vertèbres cervicales et base du crâne par IA (AMASSS, DCBIA / SlicerAutomatedDentalTools),
hors de 3D Slicer.

    python anatomy_ai.py [--sortie DOSSIER] [--device mps|cpu] <dossier DICOM | .dcm | .nrrd | .nii.gz>

Travaille sur l'image grise du CBCT. AMASSS_CLI.py (code installé dans ali/ par install.py) segmente chaque
structure avec son modèle nnU-Net (model/AMASSS/<CODE>) ; ce script garde les bons morceaux, en fait des surfaces
et trouve deux repères sur les vertèbres. Résultats à côté du CBCT (même règle de nom que <nom>_reperes_ia.json) :
  <nom>_peau.stl, <nom>_voies_aeriennes.stl, <nom>_vertebres.stl, <nom>_base_crane.stl  (mm LPS = monde Blender)
  <nom>_anatomie_ia.json : {"surfaces": {code: nom de fichier}, "volumes_cm3": {code: ...},
      "omfs": {"OD": [x, y, z], "ATL_S": [x, y, z]}, "peau_coupee": bool, "duree_s": ..., "device": ...}
Choix du chirurgien (2026-11-30) : l'air de la bouche n'est pas gardé ; seules les voies aériennes (le pharynx)
le sont, et leur volume est celui montré. Journal : lignes « [hh:mm:ss] ... » sur stdout, comme segment.py.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

HERE = Path(__file__).resolve().parent
AMASSS_CODE = HERE / "ali" / "AMASSS_CLI" / "AMASSS_CLI.py"
AMASSS_MODELS = HERE / "model" / "AMASSS"
# code AMASSS -> (suffixe du fichier, nom)
STRUCTURES = {"SKIN": ("_peau.stl", "Peau"), "UAW": ("_voies_aeriennes.stl", "Voies aériennes"),
              "CV": ("_vertebres.stl", "Vertèbres cervicales"), "CB": ("_base_crane.stl", "Base du crâne")}
MIN_PIECE_CM3 = 1.0          # plus petit : miettes
SMOOTH_ITERATIONS = 30       # lissage des surfaces (marches de 0,3 mm visibles sinon)
KEEP_TRIANGLES = {"SKIN": 0.05, "UAW": 0.3, "CV": 0.4, "CB": 0.15}  # part gardée : ~150-250 k triangles chacune
MIDLINE_HALF_MM = 4.0        # tranche médiane pour Od et l'arc de l'atlas
DENS_DEPTH_MM = 8.0          # hauteur du sommet de la dent de C2 où elle est cherchée
OD_ANGLE_DEG = 30.0          # Od : versant postéro-supérieur, « vers 11 h » (30° en arrière de la verticale)

sys.path.insert(0, str(HERE))
from segment import read_input  # noqa: E402


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def result_path(base, out_folder):
    return Path(out_folder) / f"{base}_anatomie_ia.json"


def installed():
    return [code for code in STRUCTURES if (AMASSS_MODELS / code).is_dir()]


def run_amasss(python, scan, codes, work, device):
    """AMASSS_CLI on the LPS volume -> {code: label image}. AMASSS only knows cuda / cpu: a copy of its script
    with ResolveDevice() returning our device runs as a plain file (nnU-Net's worker processes re-run the main
    script, so no launcher that execs it)."""
    source = AMASSS_CODE.read_text()
    if "def ResolveDevice():" not in source:
        raise RuntimeError("AMASSS_CLI.py inattendu (ResolveDevice introuvable)")
    script = AMASSS_CODE.parent / f"AMASSS_CLI_{device}.py"     # next to the original: it finds ADT/ by walking up
    script.write_text(source.replace("def ResolveDevice():",
                                     f'def ResolveDevice():\n    return "{device}"\ndef _OldResolveDevice():', 1))
    out, temp = work / "out", work / "tmp"
    out.mkdir()
    command = [python, str(script), str(scan), str(AMASSS_MODELS), ",".join(codes), "SEPARATE", "false", "true",
               str(out), "5", "Pred", str(temp), "false", "false"]
    done = subprocess.run(command, capture_output=True, text=True, env=dict(os.environ, PYTHONNOUSERSITE="1"))
    (work / "log_amasss.txt").write_text(done.stdout + done.stderr)
    found = {}
    for code in codes:
        path = next(out.rglob(f"*_Pred_{code}.nii.gz"), None)
        if path is not None:
            found[code] = sitk.ReadImage(str(path))
    if not found:
        tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["?"]
        raise RuntimeError(f"AMASSS s'est arrêté ({tail[0][-200:]})")
    return found


# --- Pieces ---------------------------------------------------------------------------------------

def pieces(mask, voxel_cm3):
    """[(label array of one piece, its volume cm3, its centroid ijk (z, y, x))], largest first."""
    labels = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(mask.astype(np.uint8))))
    counts = np.bincount(labels.ravel())
    out = []
    for lab in np.argsort(counts[1:])[::-1] + 1:
        if counts[lab] * voxel_cm3 < MIN_PIECE_CM3 and out:
            break
        piece = labels == lab
        out.append((piece, counts[lab] * voxel_cm3, np.argwhere(piece).mean(axis=0)))
    return out


def keep(code, mask, voxel_cm3, posterior):
    """The useful part of one structure. posterior: +1 if the volume's y index grows backwards (LPS)."""
    found = pieces(mask, voxel_cm3)
    if not found:
        return mask
    if code == "UAW":        # the pharynx, not the air in the mouth: the most posterior large piece
        return max(found, key=lambda p: posterior * p[2][1])[0]
    if code == "CV":         # the cervical column; the hyoid (in front, separate) is left out
        column = found[0][0]
        ys = np.nonzero(column.any(axis=(0, 2)))[0]
        kept = column.copy()
        for piece, _volume, centroid in found[1:]:
            if ys.min() <= centroid[1] <= ys.max():
                kept |= piece
        return kept
    return found[0][0]


def skin_cut(mask, posterior):
    """The skin reaches the front face of the volume: the profile is cut by the CBCT's field of view."""
    front = mask[:, 0, :] if posterior > 0 else mask[:, -1, :]
    return int(front.sum()) > 50


# --- Landmarks on the vertebrae -------------------------------------------------------------------

def runs(row):
    """[(first, last)] of the True runs of a 1D array."""
    idx = np.nonzero(row)[0]
    if not len(idx):
        return []
    cuts = np.nonzero(np.diff(idx) > 1)[0]
    starts, ends = np.r_[idx[0], idx[cuts + 1]], np.r_[idx[cuts], idx[-1]]
    return list(zip(starts, ends))


def vertebra_points(column, image):
    """Od and the superior point of the anterior arch of the atlas, from the vertebra mask, on the midline:
    the dens stands above the atlas arch, the arch in front of it (2026-12-04, Case 1). LPS points, or None."""
    spacing = np.array(image.GetSpacing())
    zs = np.nonzero(column.any(axis=(1, 2)))[0]
    if not len(zs):
        return {}
    up = 1 if image.TransformIndexToPhysicalPoint((0, 0, 1))[2] > image.GetOrigin()[2] else -1
    top = zs.max() if up > 0 else zs.min()
    depth = int(DENS_DEPTH_MM / spacing[2])
    rows = range(top, top - up * depth, -up)
    near_top = column[min(rows):max(rows) + 1]
    x_mid = int(round(np.argwhere(near_top)[:, 2].mean()))
    half = int(MIDLINE_HALF_MM / spacing[0])
    slab = column[:, :, max(0, x_mid - half):x_mid + half + 1].any(axis=2)        # (z, y), midline
    posterior = 1 if image.TransformIndexToPhysicalPoint((0, 1, 0))[1] > image.GetOrigin()[1] else -1

    def physical(z, y):
        return [float(c) for c in image.TransformContinuousIndexToPhysicalPoint((float(x_mid), float(y), float(z)))]

    dens, arch = [], []
    for z in rows:
        segments = sorted(runs(slab[z]), key=lambda r: posterior * r[0])          # front to back
        if not segments:
            continue
        dens += [(z, y) for y in range(segments[-1][0], segments[-1][1] + 1)]
        if len(segments) > 1:
            arch += [(z, y) for s in segments[:-1] for y in range(s[0], s[1] + 1)]
    points = {}
    if dens:            # furthest towards 11 o'clock: up and 30° backwards
        a = np.radians(OD_ANGLE_DEG)
        z, y = max(dens, key=lambda p: up * p[0] * spacing[2] * np.cos(a) + posterior * p[1] * spacing[1] * np.sin(a))
        points["OD"] = physical(z, y)
    if arch:            # top of the anterior arch, its most anterior voxel at that height
        z_top = max(arch, key=lambda p: up * p[0])[0]
        y = min((p[1] for p in arch if p[0] == z_top), key=lambda v: posterior * v)
        points["ATL_S"] = physical(z_top, y)
    return points


# --- Surfaces -------------------------------------------------------------------------------------

def write_surface(mask, image, code, path):
    """Mask -> smoothed, decimated surface in LPS millimetres (binary STL). Built in voxel indices, then every
    point taken to physical space with the image's own origin, spacing and direction."""
    import vtk
    from vtk.util import numpy_support
    padded = np.pad(mask.astype(np.uint8), 1)                    # closed where the mask touches the border
    data = vtk.vtkImageData()
    data.SetDimensions(padded.shape[2], padded.shape[1], padded.shape[0])
    data.GetPointData().SetScalars(numpy_support.numpy_to_vtk(padded.ravel(), deep=True))
    surface = vtk.vtkDiscreteFlyingEdges3D()
    surface.SetInputData(data)
    surface.SetValue(0, 1)
    smooth = vtk.vtkWindowedSincPolyDataFilter()
    smooth.SetInputConnection(surface.GetOutputPort())
    smooth.SetNumberOfIterations(SMOOTH_ITERATIONS)
    smooth.SetPassBand(0.01)
    smooth.NormalizeCoordinatesOn()
    decimate = vtk.vtkQuadricDecimation()
    decimate.SetInputConnection(smooth.GetOutputPort())
    decimate.SetTargetReduction(1.0 - KEEP_TRIANGLES[code])
    decimate.Update()
    poly = decimate.GetOutput()
    ijk = numpy_support.vtk_to_numpy(poly.GetPoints().GetData()).astype(float) - 1.0      # undo the padding
    origin, spacing = np.array(image.GetOrigin()), np.array(image.GetSpacing())
    direction = np.array(image.GetDirection()).reshape(3, 3)
    poly.GetPoints().SetData(numpy_support.numpy_to_vtk(origin + (ijk * spacing) @ direction.T, deep=True))
    writer = vtk.vtkSTLWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(poly)
    writer.SetFileTypeToBinary()
    writer.Write()
    return poly.GetNumberOfPolys()


def main():
    parser = argparse.ArgumentParser(description="Peau, voies aériennes, vertèbres, base du crâne par IA (AMASSS)")
    parser.add_argument("entree", type=Path)
    parser.add_argument("--sortie", type=Path, default=None, help="dossier des résultats (défaut : à côté du CBCT)")
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    args = parser.parse_args()

    if not AMASSS_CODE.exists():
        raise SystemExit("Code AMASSS absent : panneau Installation et mises à jour > Installer ce qui manque")
    codes = installed()
    if not codes:
        raise SystemExit("Poids d'AMASSS absents : Installer ce qui manque")

    start = time.time()
    image, base, out_folder = read_input(args.entree.expanduser().resolve())
    folder = args.sortie.expanduser().resolve() if args.sortie else out_folder
    folder.mkdir(parents=True, exist_ok=True)
    image = sitk.DICOMOrient(image, "LPS")
    work = Path(tempfile.mkdtemp(prefix="omfs_anatomie_"))
    try:
        scan = work / "volume.nii.gz"
        sitk.WriteImage(sitk.Cast(image, sitk.sitkInt16), str(scan))
        log(f"Volume {image.GetSize()} voxels ; AMASSS ({', '.join(codes)}) sur {args.device}")
        masks = run_amasss(sys.executable, scan, codes, work, args.device)
        log(f"Segmentation AMASSS en {time.time() - start:.0f} s")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    voxel_cm3 = float(np.prod(image.GetSpacing())) / 1000.0
    posterior = 1 if image.TransformIndexToPhysicalPoint((0, 1, 0))[1] > image.GetOrigin()[1] else -1
    result = {"surfaces": {}, "volumes_cm3": {}, "omfs": {}, "peau_coupee": False}
    for code, label_image in masks.items():
        label_image = sitk.Resample(label_image, image, sitk.Transform(), sitk.sitkNearestNeighbor)   # same grid
        mask = keep(code, sitk.GetArrayFromImage(label_image) > 0, voxel_cm3, posterior)
        if not mask.any():
            log(f"{STRUCTURES[code][1]} : rien trouvé")
            continue
        suffix, name = STRUCTURES[code]
        triangles = write_surface(mask, image, code, folder / f"{base}{suffix}")
        result["surfaces"][code] = f"{base}{suffix}"
        result["volumes_cm3"][code] = round(float(mask.sum()) * voxel_cm3, 1)
        if code == "SKIN":
            result["peau_coupee"] = skin_cut(mask, posterior)
        if code == "CV":
            result["omfs"].update(vertebra_points(mask, image))
        log(f"{name} : {result['volumes_cm3'][code]} cm³, {triangles} triangles")
    result.update(duree_s=round(time.time() - start, 1), device=args.device)
    out = result_path(base, folder)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    log(f"Terminé : {len(result['surfaces'])} surfaces, {len(result['omfs'])} repères -> {out.name}")
    if not result["surfaces"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
