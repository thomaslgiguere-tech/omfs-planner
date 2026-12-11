"""
Lecture du CBCT ou du CT, quelle que soit la forme de l'export : un volume (.nrrd, .nii(.gz), .mha), un dossier
DICOM, une coupe de la série, un DICOM qui contient tout le volume, ou un export de PACS (ex. Sectra : DICOMDIR,
README.TXT, fichiers sans extension rangés dans des sous-dossiers, plusieurs séries).

Un DICOM se reconnaît à son contenu (« DICM » à l'octet 128), pas à son nom : les exports de l'hôpital n'ont pas
d'extension, et macOS les montre comme des « exécutables UNIX ».

Plusieurs séries (2026-12-11, CT Siemens exporté par Sectra : localisateur, protocole, axiales originales et MPR
inclinées, noyau os H60s et tissus mous J40s) : le localisateur, les images secondaires et les séries de moins de
MIN_SLICES coupes sont écartés, puis on préfère une acquisition originale, axiale, les coupes les plus fines, puis le
plus de coupes. Une coupe choisie à la main, ou une série nommée (--serie), impose son choix.

En ligne de commande (pour l'application Segmentator) : les séries trouvées en JSON, avec une vignette par série
(la coupe du milieu en fenêtre osseuse) pour reconnaître la bonne d'un coup d'œil.
    python dicom_input.py <dossier | fichier> --apercus DOSSIER
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

VOLUME_EXTS = (".nrrd", ".nii", ".nii.gz", ".mha", ".mhd")
MIN_SLICES = 20  # moins : localisateur, page de protocole, rapport de dose
DICM_OFFSET = 128
PREVIEW_SIZE = 256           # côté de la vignette, en pixels
BONE_WINDOW = (-600, 1400)   # unités Hounsfield (niveau 400, largeur 2000) ; CBCT non calibré : percentiles


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def is_dicom(path: Path) -> bool:
    """Un fichier DICOM « Part 10 » : 128 octets de préambule puis DICM, quel que soit son nom."""
    try:
        with open(path, "rb") as f:
            f.seek(DICM_OFFSET)
            return f.read(4) == b"DICM"
    except OSError:
        return False


def is_image_file(path: Path) -> bool:
    """Un fichier qui peut être une coupe : pas le DICOMDIR (sommaire de l'export), ni un README ou un XML."""
    return path.name.upper() != "DICOMDIR" and is_dicom(path)


def series_info(files) -> dict:
    """Ce qui sert à choisir la série, lu dans l'en-tête de sa première coupe (pas les pixels)."""
    reader = sitk.ImageFileReader()
    reader.SetFileName(files[0])
    reader.LoadPrivateTagsOff()
    try:
        reader.ReadImageInformation()
    except RuntimeError:
        return {"count": len(files), "type": "", "thickness": None, "kernel": "", "description": "", "plane": ""}

    def tag(key):
        return reader.GetMetaData(key).strip() if reader.HasMetaDataKey(key) else ""
    try:
        thickness = float(tag("0018|0050"))
    except ValueError:
        thickness = None
    return {"count": len(files), "type": tag("0008|0008").upper(), "thickness": thickness,
            "kernel": tag("0018|1210").split("\\")[0], "description": tag("0008|103e"),
            "plane": plane(tag("0020|0037"))}


def plane(orientation: str) -> str:
    """Le plan réel des coupes, d'après leur normale (l'ImageType dit AXIAL même pour une MPR sagittale)."""
    try:
        row, col = np.array([float(v) for v in orientation.split("\\")]).reshape(2, 3)
    except ValueError:
        return ""
    return ("sagittale", "coronale", "axiale")[int(np.argmax(np.abs(np.cross(row, col))))]


def usable(info) -> bool:
    return (info["count"] >= MIN_SLICES and "LOCALIZER" not in info["type"]
            and "SECONDARY" not in info["type"])


def rank(info):
    """Plus petit = meilleur : originale, axiale, coupes fines, nombreuses."""
    original = info["type"].startswith("ORIGINAL")
    thickness = info["thickness"] if info["thickness"] else float("inf")
    return (not original, info["plane"] not in ("axiale", ""), thickness, -info["count"])


def describe(info) -> str:
    parts = [f"{info['count']} coupes"]
    if info["type"]:
        parts.append("originale" if info["type"].startswith("ORIGINAL") else "reconstruite")
    if info["plane"]:
        parts.append(info["plane"])
    if info["thickness"]:
        parts.append(f"{info['thickness']:g} mm")
    if info["kernel"]:
        parts.append(f"noyau {info['kernel']}")
    if info["description"]:
        parts.append(info["description"])
    return ", ".join(parts)


def find_series(folder: Path, stop_at_top: bool) -> dict:
    """{identifiant de série: [fichiers]} dans le dossier puis ses sous-dossiers (scène 3D Slicer, export de PACS)."""
    reader = sitk.ImageSeriesReader()
    files_by_series = {}
    for sub in [folder] + sorted(p for p in folder.rglob("*") if p.is_dir()):
        for sid in reader.GetGDCMSeriesIDs(str(sub)) or []:
            files = reader.GetGDCMSeriesFileNames(str(sub), sid)
            if len(files) > len(files_by_series.get(sid, ())):
                files_by_series[sid] = files
        if files_by_series and stop_at_top and sub == folder:
            break
    return files_by_series


def choose_series(files_by_series: dict, picked: Path = None, series: str = None):
    """(identifiant, infos de toutes les séries). La série nommée ou celle de la coupe choisie à la main ; sinon le
    classement."""
    infos = {sid: series_info(files) for sid, files in files_by_series.items()}
    if series is not None:
        if series not in files_by_series:
            raise RuntimeError(f"Série {series} introuvable dans l'export")
        return series, infos
    if picked is not None:
        chosen = next((sid for sid, files in files_by_series.items() if str(picked) in files), None)
        if chosen is not None:
            return chosen, infos
    candidates = [sid for sid in infos if usable(infos[sid])] or list(infos)
    return min(candidates, key=lambda sid: rank(infos[sid])), infos


def read_single_file(path: Path):
    """Un fichier DICOM qui contient tout le volume. Sortie nommée comme pour une série (d'après son dossier, à côté
    de ce dossier) : l'extension (new_case.segmentation_result) la retrouve sans avoir à lire le fichier."""
    try:
        image = sitk.ReadImage(str(path))
    except RuntimeError as error:
        raise RuntimeError(f"{path.name} : fichier illisible comme DICOM ({error})") from None
    if image.GetDimension() < 3 or image.GetSize()[2] < 2:
        raise RuntimeError(f"{path.name} est une seule coupe et ses voisines ne sont pas dans son dossier : "
                           "choisissez le dossier de la série DICOM")
    log(f"DICOM en un seul fichier : {image.GetSize()[2]} coupes")
    return image, path.parent.name, path.parent.parent


def read_input(path: Path, series: str = None):
    """Retourne (image SimpleITK, nom de base, dossier de sortie).

    Nommage (le même que new_case._result dans Blender) : un volume d'après son nom ; une série d'après son dossier,
    à côté de ce dossier. Un DICOMDIR ou un autre fichier de l'export (README...) vaut pour l'export entier."""
    name = path.name
    if path.is_file() and name.lower().endswith(VOLUME_EXTS):
        base = name[:-7] if name.lower().endswith(".nii.gz") else path.stem
        return sitk.ReadImage(str(path)), base, path.parent

    picked = path if path.is_file() and is_image_file(path) else None
    folder = path if path.is_dir() else path.parent
    files_by_series = find_series(folder, stop_at_top=picked is None)
    if picked is not None and series is None:
        mine = next((files for files in files_by_series.values() if str(picked) in files), None)
        if mine is None or len(mine) == 1:
            # Seul de sa série : tout le volume dans un seul fichier (DICOM multiframe, export de certains CBCT)
            return read_single_file(picked)
    if not files_by_series:
        raise RuntimeError(f"Aucune série DICOM trouvée dans {folder} ni ses sous-dossiers")
    chosen, infos = choose_series(files_by_series, picked, series)
    log(f"Série DICOM : {describe(infos[chosen])} ({len(infos)} série(s) dans le dossier)")
    for sid, info in sorted(infos.items(), key=lambda item: rank(item[1])):
        if sid != chosen:
            log(f"  autre série : {describe(info)}")
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files_by_series[chosen])
    image = reader.Execute()
    return image, folder.name, folder.parent


def preview(files, out: Path):
    """La coupe du milieu de la série, en PNG gris de PREVIEW_SIZE pixels au plus."""
    image = sitk.ReadImage(files[len(files) // 2])
    array = np.squeeze(sitk.GetArrayFromImage(image).astype(np.float32))
    if array.ndim == 3:                              # couleur (page de protocole, rapport de dose)
        array = array[..., :3].mean(axis=-1)
    low, high = BONE_WINDOW if array.min() < -500 else np.percentile(array, (1, 99.5))
    gray = (np.clip((array - low) / max(high - low, 1), 0, 1) * 255).astype(np.uint8)
    step = max(1, int(np.ceil(max(gray.shape) / PREVIEW_SIZE)))
    sitk.WriteImage(sitk.GetImageFromArray(gray[::step, ::step]), str(out))


def inspect(path: Path, previews: Path) -> dict:
    """Les séries de l'export (les utilisables d'abord, la recommandée en tête), chacune avec sa vignette."""
    picked = path if path.is_file() and is_image_file(path) else None
    folder = path if path.is_dir() else path.parent
    files_by_series = find_series(folder, stop_at_top=picked is None)
    if not files_by_series:
        raise RuntimeError(f"Aucune série DICOM trouvée dans {folder} ni ses sous-dossiers")
    chosen, infos = choose_series(files_by_series, picked)
    previews.mkdir(parents=True, exist_ok=True)
    found = []
    for n, (sid, info) in enumerate(sorted(infos.items(), key=lambda item: (not usable(item[1]), rank(item[1])))):
        png = previews / f"serie_{n + 1}.png"
        try:
            preview(files_by_series[sid], png)
        except RuntimeError:
            png = None
        found.append({"id": sid, "label": describe(info), "count": info["count"], "usable": usable(info),
                      "recommended": sid == chosen, "preview": str(png) if png else None})
    found.sort(key=lambda item: not item["recommended"])
    return {"folder": str(folder), "series": found}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("entree", type=Path)
    parser.add_argument("--apercus", type=Path, required=True, help="dossier où écrire les vignettes")
    args = parser.parse_args()
    print(json.dumps(inspect(args.entree.expanduser().resolve(), args.apercus), ensure_ascii=False, indent=1))
