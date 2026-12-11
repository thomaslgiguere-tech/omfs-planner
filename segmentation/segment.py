"""
DentalSeg : segmente un CBCT avec le modèle DentalSegmentator (nnUNet, Dataset111_453CT)
sur le GPU de la puce Apple (MPS), puis écrit un .seg.nrrd importable dans 3D Slicer.

Mode précis (par défaut, plus long) : augmentation au moment de l'inférence (le volume vu 8 fois en
miroir, probabilités moyennées), fenêtres glissantes plus chevauchées (step 0,35 au lieu de 0,5), et
les probabilités de chaque structure gardées. Mode --rapide : l'ancien réglage (sans augmentation, step 0,5).
Dans les deux modes, les probabilités sont écrites (<nom>_probabilites.nrrd) pour des surfaces sous le voxel
(surfaces.py).

Accélérations sur la puce Apple (2026-11-16), actives par défaut :
  1. demi-précision (fp16) sur le GPU (MPS) : nnU-Net ne l'active que sur CUDA ;
  2. les 8 versions en miroir d'une fenêtre passées au réseau en un seul lot, au lieu d'une à la fois ;
  et le cumul des fenêtres gardé sur le GPU (nnU-Net le renvoie au CPU dès que ce n'est pas CUDA).
--classique relance nnU-Net tel quel (l'ancien comportement, pour comparer) ; --fp32 garde le lot de miroirs
mais coupe la demi-précision.

Usage : python segment.py [--rapide] [--step 0.35] [--classique | --fp32] [--lot-miroirs 8] [--sortie DOSSIER]
        [--serie UID] [--progres]
        <dossier DICOM | .dcm | .nrrd | .nii(.gz) | .mha> [...]
"""
import argparse
import itertools
import json
import os
import sys
import time
import shutil
import tempfile
import subprocess
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import nrrd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dicom_input import log, read_input  # noqa: E402

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "model"
DATASET = "Dataset111_453CT"
MODEL_FOLDER = MODEL_DIR / DATASET / "nnUNetTrainer__nnUNetPlans__3d_fullres"
MIRROR_BATCH = 8  # versions en miroir passées ensemble au réseau (8 = toutes)

# Avant tout import de torch / nnunetv2 (nnU-Net lit ses dossiers à l'import)
for _var in ("nnUNet_results", "nnUNet_raw", "nnUNet_preprocessed"):
    os.environ.setdefault(_var, str(MODEL_DIR))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
MIN_ISLAND_MM3 = 60  # même seuil que DentalSegmentator dans Slicer
PRECISE_STEP = 0.35  # chevauchement des fenêtres en mode précis (0,5 = réglage nnU-Net par défaut)
# --progres : part de chaque étape dans la barre d'avancement, et durée estimée de ce qui suit les fenêtres
PROGRESS_STEPS = {"lecture": 0.03, "preparation": 0.05, "segmentation": 0.85, "ecriture": 0.07}
AFTER_TILES_S = 90   # export nnU-Net, nettoyage, écriture des .nrrd (M5 Pro, CT 512 x 512 x 285 : 1 min 25)

# Mêmes noms, couleurs et étiquettes que DentalSegmentator dans Slicer
SEGMENTS = [
    (1, "Maxilla & Upper Skull", "#E3DD90"),
    (2, "Mandible", "#D4A1E6"),
    (3, "Upper Teeth", "#DC9565"),
    (4, "Lower Teeth", "#EBDFB4"),
    (5, "Mandibular canal", "#D8654F"),
]
REMOVE_ISLANDS = {1, 2, 3, 4}  # pas le canal mandibulaire, comme dans Slicer


def run_nnunet(in_file: Path, out_dir: Path, tta: bool, step: float, probabilities: bool):
    env = dict(os.environ,
               nnUNet_results=str(MODEL_DIR), nnUNet_raw=str(MODEL_DIR), nnUNet_preprocessed=str(MODEL_DIR),
               PYTORCH_ENABLE_MPS_FALLBACK="1")
    predict = Path(sys.executable).parent / "nnUNetv2_predict"
    cmd = [str(predict), "-i", str(in_file.parent), "-o", str(out_dir),
           "-d", DATASET, "-tr", "nnUNetTrainer", "-p", "nnUNetPlans", "-c", "3d_fullres",
           "-f", "0", "-chk", "checkpoint_final.pth", "-step_size", str(step),
           "-npp", "1", "-nps", "1", "-device", "mps"]
    if not tta:
        cmd.append("--disable_tta")
    if probabilities:
        cmd.append("--save_probabilities")
    subprocess.run(cmd, env=env, check=True)


class Progress:
    """--progres : une ligne « PROGRES {json} » par changement d'étape et au plus une par seconde pendant les fenêtres
    (étape, fraction totale de 0 à 1, secondes restantes si connues), lue par l'application Segmentator.
    Pendant les fenêtres, la fraction vient du temps (écoulé / écoulé + restant) ; sinon des parts PROGRESS_STEPS.
    Elle ne recule jamais."""
    on = False

    def __init__(self):
        self.total = self.done = 0
        self.t0 = self.last = self.overall = 0.0
        self.start = time.time()

    def step(self, name, fraction=0.0, remaining=None, overall=None, **extra):
        if not self.on:
            return
        if overall is None:
            names = list(PROGRESS_STEPS)
            before = sum(PROGRESS_STEPS[n] for n in names[:names.index(name)]) if name in PROGRESS_STEPS else 1.0
            overall = before + PROGRESS_STEPS.get(name, 0) * fraction
        self.overall = max(self.overall, min(overall, 1.0))
        line = {"etape": name, "fraction": round(self.overall, 4),
                "restant_s": None if remaining is None else int(remaining), **extra}
        print("PROGRES " + json.dumps(line, ensure_ascii=False), flush=True)

    def start_tiles(self, total):
        self.total, self.done, self.t0, self.last = total, 0, time.time(), 0.0
        self.step("segmentation", 0.0)

    def tile(self):
        self.done += 1
        now = time.time()
        if now - self.last < 1 and self.done < self.total:
            return
        self.last = now
        per_tile = (now - self.t0) / self.done
        remaining = per_tile * (self.total - self.done) + AFTER_TILES_S
        elapsed = now - self.start
        self.step("segmentation", remaining=remaining, overall=elapsed / (elapsed + remaining))


PROGRESS = Progress()


def pick_device():
    import torch
    wanted = os.environ.get("DENTALSEG_DEVICE")  # pour les tests ; sinon le GPU Apple
    if wanted:
        return torch.device(wanted)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def make_fast_predictor(step: float, tta: bool, half: bool, mirror_batch: int):
    """nnU-Net avec les accélérations pour la puce Apple. Mêmes poids, même découpage en fenêtres, même
    pondération gaussienne, même moyenne des miroirs : seuls la précision du calcul (fp16) et l'ordre des
    opérations changent."""
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    class FastPredictor(nnUNetPredictor):
        def __init__(self, *args, half=True, mirror_batch=MIRROR_BATCH, **kwargs):
            super().__init__(*args, **kwargs)
            # nnU-Net coupe le travail sur le GPU hors CUDA ; la mémoire est partagée sur la puce Apple
            if self.device.type == "mps":
                self.perform_everything_on_device = True
            self.half = half and self.device.type == "mps"
            self.mirror_batch = max(1, int(mirror_batch))

        def _forward(self, batch):
            if self.half:
                try:
                    with torch.autocast("mps", dtype=torch.float16):
                        return self.network(batch).float()
                except RuntimeError as e:
                    log(f"Demi-précision refusée par MPS ({e}) : retour en fp32")
                    self.half = False
            return self.network(batch).float()

        def _internal_predict_sliding_window_return_logits(self, data, slicers, do_on_device=True):
            PROGRESS.start_tiles(len(slicers))          # recommence si nnU-Net reprend sur le CPU (mémoire)
            return super()._internal_predict_sliding_window_return_logits(data, slicers, do_on_device)

        @torch.inference_mode()
        def _internal_maybe_mirror_and_predict(self, x):
            flips = [()]
            if self.use_mirroring and self.allowed_mirroring_axes is not None:
                axes = [a + 2 for a in self.allowed_mirroring_axes]
                flips += [c for i in range(len(axes)) for c in itertools.combinations(axes, i + 1)]
            total = None
            for start in range(0, len(flips), self.mirror_batch):
                chunk = flips[start:start + self.mirror_batch]
                out = self._forward(torch.cat([torch.flip(x, f) if f else x for f in chunk]))
                for i, f in enumerate(chunk):
                    o = out[i:i + 1]
                    o = torch.flip(o, f) if f else o.clone()
                    total = o if total is None else total.add_(o)
            PROGRESS.tile()
            return total / len(flips)

    device = pick_device()
    predictor = FastPredictor(tile_step_size=step, use_gaussian=True, use_mirroring=tta,
                              perform_everything_on_device=True, device=device, verbose=False,
                              allow_tqdm=True, half=half, mirror_batch=mirror_batch)
    predictor.initialize_from_trained_model_folder(str(MODEL_FOLDER), use_folds=(0,),
                                                   checkpoint_name="checkpoint_final.pth")
    log(f"Appareil {device.type}, {'fp16' if predictor.half else 'fp32'}, "
        f"miroirs par lot : {min(predictor.mirror_batch, 8) if tta else '-'}, cumul sur le GPU : "
        f"{predictor.perform_everything_on_device}")
    return predictor


def run_nnunet_fast(in_file: Path, out_dir: Path, tta: bool, step: float, probabilities: bool,
                    half: bool, mirror_batch: int):
    predictor = make_fast_predictor(step, tta, half, mirror_batch)
    predictor.predict_from_files(str(in_file.parent), str(out_dir), save_probabilities=probabilities,
                                 overwrite=True, num_processes_preprocessing=1,
                                 num_processes_segmentation_export=1)


def write_probabilities(npz: Path, reference: sitk.Image, out_path: Path):
    """Probabilités des 5 structures (sans le fond) dans un .nrrd 4D, 0-255, même géométrie que le scan :
    la surface d'une structure passe là où sa probabilité vaut 50 %, entre les voxels (surfaces.py)."""
    probs = np.load(npz)["probabilities"]                     # (classes, z, y, x), classe 0 = fond
    data = np.clip(np.rint(probs[1:].astype(np.float32) * 255), 0, 255).astype(np.uint8)
    data = np.transpose(data, (0, 3, 2, 1))                   # (structure, x, y, z) pour NRRD
    direction = np.array(reference.GetDirection()).reshape(3, 3)
    spacing = np.array(reference.GetSpacing())
    header = {
        "type": "uint8", "dimension": 4, "space": "left-posterior-superior",
        "space directions": np.vstack(([np.nan] * 3, (direction * spacing).T)),   # NaN : l'axe des structures
        "space origin": np.array(reference.GetOrigin()),
        "kinds": ["list", "domain", "domain", "domain"], "encoding": "gzip",
        "labels": ['"structure"', '""', '""', '""'],
    }
    for value, name, _hex in SEGMENTS:
        header[f"structure_{value - 1}"] = name
    nrrd.write(str(out_path), data, header)


def remove_small_islands(labels: np.ndarray, voxel_mm3: float):
    min_voxels = int(np.ceil(MIN_ISLAND_MM3 / voxel_mm3))
    for value in REMOVE_ISLANDS:
        mask = labels == value
        if not mask.any():
            continue
        comps, n = ndimage.label(mask)
        if n <= 1:
            continue
        sizes = np.bincount(comps.ravel())
        small = np.where(sizes < min_voxels)[0]
        small = small[small != 0]
        if small.size:
            labels[np.isin(comps, small)] = 0


def write_seg_nrrd(seg: sitk.Image, out_path: Path):
    """Écrit un .seg.nrrd (une couche, une valeur par segment) lisible directement par Slicer."""
    arr = sitk.GetArrayFromImage(seg).astype(np.uint8)  # (z, y, x)
    remove_small_islands(arr, float(np.prod(seg.GetSpacing())))
    data = np.transpose(arr, (2, 1, 0))  # (x, y, z) pour NRRD

    direction = np.array(seg.GetDirection()).reshape(3, 3)
    spacing = np.array(seg.GetSpacing())
    header = {
        "type": "uint8",
        "dimension": 3,
        "space": "left-posterior-superior",  # SimpleITK travaille en LPS, comme les fichiers de Slicer
        "space directions": (direction * spacing).T,  # une ligne par axe i, j, k
        "space origin": np.array(seg.GetOrigin()),
        "kinds": ["domain", "domain", "domain"],
        "encoding": "gzip",
        "Segmentation_MasterRepresentation": "Binary labelmap",
        "Segmentation_ContainedRepresentationNames": "Binary labelmap|",
        "Segmentation_ReferenceImageExtentOffset": "0 0 0",
    }

    i = 0
    for value, name, hex_color in SEGMENTS:
        idx = np.argwhere(data == value)
        if idx.size == 0:
            continue
        lo, hi = idx.min(axis=0), idx.max(axis=0)
        rgb = [int(hex_color[k:k + 2], 16) / 255 for k in (1, 3, 5)]
        header.update({
            f"Segment{i}_ID": f"Segment_{value}",
            f"Segment{i}_Name": name,
            f"Segment{i}_NameAutoGenerated": "0",
            f"Segment{i}_Color": " ".join(f"{c:.6f}" for c in rgb),
            f"Segment{i}_ColorAutoGenerated": "0",
            f"Segment{i}_LabelValue": str(value),
            f"Segment{i}_Layer": "0",
            f"Segment{i}_Extent": f"{lo[0]} {hi[0]} {lo[1]} {hi[1]} {lo[2]} {hi[2]}",
            f"Segment{i}_Tags": "|",
        })
        i += 1
    nrrd.write(str(out_path), data, header)
    return i


def process(path: Path, fast: bool = False, step: float = PRECISE_STEP, out_dir: Path = None,
            classic: bool = False, half: bool = True, mirror_batch: int = MIRROR_BATCH, series: str = None):
    start = time.time()
    tta, probabilities = not fast, True
    step = 0.5 if fast else step
    log(f"Lecture de {path}")
    PROGRESS.start = start
    PROGRESS.step("lecture")
    image, base, out_folder = read_input(path, series)
    out_folder = out_dir or out_folder
    log(f"Volume {image.GetSize()} voxels, espacement {tuple(round(s, 3) for s in image.GetSpacing())} mm")

    PROGRESS.step("preparation")
    work = Path(tempfile.mkdtemp(prefix="dentalseg_"))
    try:
        (work / "in").mkdir()
        in_file = work / "in" / "volume_0000.nii.gz"
        sitk.WriteImage(image, str(in_file))

        mode = "rapide" if fast else f"précis (augmentation x8, step {step})"
        engine = "nnU-Net classique" if classic else "accéléré"
        log(f"Segmentation nnUNet sur le GPU (MPS), mode {mode}, {engine}…")
        t0 = time.time()
        if classic:
            run_nnunet(in_file, work / "out", tta, step, probabilities)
        else:
            run_nnunet_fast(in_file, work / "out", tta, step, probabilities, half, mirror_batch)
        minutes, seconds = divmod(int(time.time() - t0), 60)
        log(f"nnU-Net : {minutes} min {seconds} s")

        PROGRESS.step("ecriture")
        seg = sitk.ReadImage(str(work / "out" / "volume.nii.gz"))
        out_path = out_folder / f"{base}_segmentation.seg.nrrd"
        log("Nettoyage des petits îlots et écriture du .seg.nrrd…")
        n = write_seg_nrrd(seg, out_path)
        if probabilities:
            log("Écriture des probabilités (surfaces sous le voxel)…")
            try:
                write_probabilities(work / "out" / "volume.npz", seg, out_folder / f"{base}_probabilites.nrrd")
            except Exception:
                kept = out_folder / f"{base}_probabilites_brutes.npz"   # le calcul est long : ne jamais le perdre
                shutil.copy(work / "out" / "volume.npz", kept)
                log(f"Probabilités gardées telles quelles : {kept}")
                raise
    finally:
        shutil.rmtree(work, ignore_errors=True)

    minutes, seconds = divmod(int(time.time() - start), 60)
    log(f"Terminé en {minutes} min {seconds} s : {n} segments → {out_path}")
    PROGRESS.step("termine", remaining=0, sortie=str(out_path))
    return out_path


def notify(title, message):
    script = f'display notification {message!r} with title {title!r} sound name "Glass"'
    subprocess.run(["osascript", "-e", script.replace("'", '"')], check=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="*")
    parser.add_argument("--rapide", action="store_true", help="ancien réglage : sans augmentation, step 0,5")
    parser.add_argument("--step", type=float, default=PRECISE_STEP, help="chevauchement des fenêtres (mode précis)")
    parser.add_argument("--sortie", type=Path, default=None, help="dossier de sortie (par défaut : à côté du scan)")
    parser.add_argument("--classique", action="store_true",
                        help="nnU-Net tel quel (fp32, miroirs un par un, cumul sur le CPU), pour comparer")
    parser.add_argument("--fp32", action="store_true", help="garder le lot de miroirs, sans demi-précision")
    parser.add_argument("--lot-miroirs", type=int, default=MIRROR_BATCH,
                        help="versions en miroir passées ensemble au réseau (1 à 8)")
    parser.add_argument("--serie", default=None, help="identifiant de la série DICOM à prendre (dicom_input.py)")
    parser.add_argument("--progres", action="store_true", help="lignes PROGRES {json} pour l'application Segmentator")
    parser.add_argument("--sans-ouvrir", action="store_true", help="ne pas montrer le résultat dans le Finder")
    args = parser.parse_args()
    if not args.inputs:
        print(__doc__)
        sys.exit(1)
    PROGRESS.on = args.progres
    failures = 0
    for arg in args.inputs:
        try:
            out = process(Path(arg).expanduser().resolve(), args.rapide, args.step,
                          args.sortie.expanduser().resolve() if args.sortie else None,
                          classic=args.classique, half=not args.fp32, mirror_batch=args.lot_miroirs, series=args.serie)
            if not args.sans_ouvrir:
                notify("DentalSeg", f"Segmentation prête : {out.name}")
                subprocess.run(["open", "-R", str(out)], check=False)
        except Exception as e:
            failures += 1
            log(f"ERREUR pour {arg} : {e}")
            PROGRESS.step("erreur", message=str(e))
            notify("DentalSeg", f"Échec : {Path(arg).name}")
    sys.exit(1 if failures else 0)
