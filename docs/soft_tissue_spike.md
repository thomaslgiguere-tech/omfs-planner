# Spike: skin and airway by AI (AMASSS) outside 3D Slicer

Date: 2026-11-30. Case: Case 1 (anonymised CBCT, 601 x 601 x 534 voxels, 0.3 mm). Never committed: the
outputs stay in `tools/landmark_spike/out/` (ignored by git).

## What was run

- AMASSS (DCBIA SlicerAutomatedDentalTools, same pinned commit as ALI-CBCT), nnU-Net v2 models `SKIN` and
  `UAW` from the SADT release `AMASSS_CBCT` (`AMASSS_Models.zip`, 2.08 GB, SHA-256 `5efb7ad3…fa61`).
  The 1.72 GB zip of lucanchling/AMASSS_CBCT v1.0.2 holds the older UNETR models: not this one.
- Segmentation environment (`segmentation/.venv`, Python 3.12, torch 2.14.1) + `vtk` 9.7.2.
- `AMASSS_CLI.py` run directly, with a **patched copy** whose `ResolveDevice()` returns `"mps"` (the original
  only knows cuda / cpu). A launcher that `exec`s the script does **not** work: nnU-Net spawns worker
  processes that re-run the launcher with other arguments and crash, and the main process waits forever.
- Input: the CBCT as NIfTI in LPS (`segment.read_input` + `DICOMOrient`).

## Results

| | |
|---|---|
| Time (M5 Pro, MPS) | **4 min** for both structures (238 s) |
| Output grid | identical to the CBCT (size, spacing, origin, direction): same coordinates as the DentalSeg structures, no registration |
| Skin | filled head mask (2284 cm³), 1 main piece + 173 crumbs |
| Airway | 49.1 cm³, 2 pieces: pharynx 35.7 cm³ + air in the mouth 13.5 cm³ |

**Skin.** The outer surface is the face. Lower face (lips, chin, cheeks, submental): clean and in the
right place. Along the midline it lies a median 0.6 mm outside a -500 HU threshold (p95 0.1 mm; p5 -7 mm,
locally anterior, e.g. between the lips).
- **The nose tip is cut off by this CBCT's field of view** (the skin touches the front edge of the volume
  at the nose level). This is a limit of the scan, not of AMASSS, but the predicted profile is not complete
  above the subnasale on such a case.
- Ragged patches at the edge of the field (left cheek, top of the head): same cause.
- Visible 0.3 mm terraces: needs more smoothing than the bone structures.

**Airway.** Oro- and hypopharynx as one clean column behind the mandible. The nasal cavity and the
nasopharynx are not included on this case. The second piece is the air between the teeth / tongue in the
mouth: it is not airway and must not be added to the volume.

## Decisions for the integration

- AMASSS kept (4 min, no extra coordinate work). The job runs after the landmarks in Nouveau cas.
- Skin: keep only the largest piece, smooth more, decimate. Warn in the panel when the skin touches the
  edge of the volume ("profil coupé par le champ du CBCT"), so the surgeon knows which part of the
  predicted profile is missing.
- Airway: the air in the mouth is **deleted automatically** (surgeon's decision, 2026-11-30): only the
  pharynx piece is kept, and its volume is the one shown.
- The worker (`segmentation/anatomy_ai.py`) writes the patched copy `AMASSS_CLI_<device>.py` next to the original at run time; the fetched file itself is never edited.
