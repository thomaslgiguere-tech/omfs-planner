"""dicom_input.py on a synthetic PACS export (no patient data): files without extension in nested folders, a
DICOMDIR, a README, a localizer, original and reformatted series.

    segmentation/.venv/bin/python -I tests/test_dicom_input.py
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "segmentation"))
import dicom_input  # noqa: E402

UID_ROOT = "1.2.826.0.1.3680043.10.999."


def write_series(folder, uid, count, image_type, thickness, value):
    """count 8 x 8 axial slices, named like a Sectra export (hex, no extension, executable bit)."""
    folder.mkdir(parents=True)
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for i in range(count):
        image = sitk.GetImageFromArray(np.full((8, 8), value, np.int16))
        image.SetSpacing((0.4, 0.4))
        tags = {"0008|0060": "CT", "0008|0008": image_type, "0018|0050": str(thickness),
                "0020|000d": UID_ROOT + "1", "0020|000e": UID_ROOT + uid,
                "0008|0018": f"{UID_ROOT}{uid}.{i + 1}", "0020|0013": str(i + 1),
                "0020|0032": f"0\\0\\{i * thickness}", "0020|0037": "1\\0\\0\\0\\1\\0"}
        for key, val in tags.items():
            image.SetMetaData(key, val)
        path = folder / f"{0xA000 + i:08X}"
        writer.SetFileName(str(path))
        writer.SetImageIO("GDCMImageIO")
        writer.Execute(image)
        os.chmod(path, 0o700)


def write_dicomdir(path):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.1.3.10"
    meta.MediaStorageSOPInstanceUID = UID_ROOT + "9"
    meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.FileSetID = "TEST"
    ds.DirectoryRecordSequence = []
    ds.save_as(path, enforce_file_format=True)


def make_export(root):
    series = root / "DICOM" / "00001E51" / "AAA8F6FC"
    write_series(series / "0000963E", "2", 1, "ORIGINAL\\PRIMARY\\LOCALIZER", 1, 0)
    write_series(series / "00008744", "3", 24, "ORIGINAL\\PRIMARY\\AXIAL", 2, 300)
    write_series(series / "000099E9", "4", 30, "ORIGINAL\\PRIMARY\\AXIAL", 1, 1000)
    write_series(series / "0000FDDE", "5", 36, "DERIVED\\PRIMARY\\AXIAL\\MPR", 1, 500)
    write_series(series / "00005F6C", "6", 1, "DERIVED\\SECONDARY\\OTHER", 1, 0)
    write_dicomdir(root / "DICOMDIR")
    (root / "README.TXT").write_text("Media Organization")
    return series


def check(path, expected_value, expected_slices, expected_base):
    image, base, _ = dicom_input.read_input(path)
    array = sitk.GetArrayViewFromImage(image)
    assert array.shape[0] == expected_slices and array.flat[0] == expected_value, (path.name, array.shape)
    assert base == expected_base, base


def test_pacs_export():
    root = Path(tempfile.mkdtemp(prefix="omfs_dicom_test_")) / "Scan2"
    try:
        series = make_export(root)
        thin = series / "000099E9"
        assert dicom_input.is_dicom(next(thin.iterdir())) and dicom_input.is_dicom(root / "DICOMDIR")
        assert not dicom_input.is_image_file(root / "DICOMDIR")
        # the export folder, its DICOMDIR or its README: the thin original series, not the larger MPR
        for picked in (root, root / "DICOMDIR", root / "README.TXT", root / "DICOM"):
            check(picked, 1000, 30, picked.name if picked.is_dir() else "Scan2")
        # a slice picked by hand imposes its series, even a reformatted one
        check(next((series / "0000FDDE").iterdir()), 500, 36, "0000FDDE")
        # the series listed with their previews (Segmentator app), the recommended one first, unusable ones last
        found = dicom_input.inspect(root, root.parent / "apercus")["series"]
        assert found[0]["recommended"] and found[0]["count"] == 30 and Path(found[0]["preview"]).exists()
        assert [s["usable"] for s in found] == [True] * 3 + [False] * 2
        # a series picked from that list
        image, _, _ = dicom_input.read_input(root, series=found[1]["id"])
        assert image.GetSize()[2] == 24
    finally:
        shutil.rmtree(root.parent, ignore_errors=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
