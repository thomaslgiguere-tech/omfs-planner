# AI cephalometric landmarks: Phase 0 spike report (ALI-CBCT)

Date: 2026-11-30. Scripts in `tools/landmark_spike/`. Weights, the module's code, volumes and results in
`tools/landmark_spike/out/` (gitignored). One real anonymised CBCT of the surgeon (never committed); no images or
identifiers here. No extension UI was written; the only extension change is the AI tag on landmarks (below).

## Why
OrtogOnBlender XP (Gravalos et al., J Stomatol Oral Maxillofac Surg 2026;127:103035) places cephalometric
landmarks by AI but neither the article nor its documentation (ortogonline.com, OrtogOnLineMag 11 and 14) says
which model; it cites ALI-CBCT (Gillot et al., Orthod Craniofac Res 2023). ALI-CBCT is the only free 3D CBCT
landmark model with public weights found. No open model places soft-tissue landmarks in 3D.

## What was used
- **Code**: the ALI_CBCT module of 3D Slicer's SlicerAutomatedDentalTools (DCBIA-OrthoLab, Slicer BSD-style
  licence, shallow clone at commit 73bbecf of 2026-11-30), run **outside Slicer**: `ALI_CBCT/ALI_CBCT.py` is a
  plain CLI, the device is forced through a 10-line launcher (the module itself only knows CUDA or CPU).
  The 2022 standalone repo (Maxlo24/ALI_CBCT, Python 3.8, no licence file) was not needed.
- **Weights**: release `v0.1-v2.0_models` of SlicerAutomatedDentalTools (licence of the weights not stated).

| Zip | Size | SHA-256 | Landmarks (one model per landmark, scales 1 and 0.3 mm) |
|---|---|---|---|
| Cranial_Base.zip | 1.08 GB | `bf10426493f5b34b24b833b7c0f267b263c0d820c4390152a36d704d47e9e177` | Ba, S, N, RPo, LPo, RFZyg, LFZyg, C2, C3, C4 |
| Upper_Bones_v2.zip | 1.51 GB | `e045cd3456eb27c028ba0f356065f3f46adc8244857bb2622e426546f410df5a` | ROr, LOr, RInfOr, LInfOr, ANS, PNS, A, IF, R/LMZyg, R/LNC, R/LPF |
| Lower_Bones_2.zip | 0.65 GB | `d1fb4ea2b0e5c72abdc02e8fb480c32411313d6891d03f4d802ec3b38c2806a5` | Me, Gn, Pog, B, RMeF, LMeF |

Teeth zips (cusps, root apices, incisors: 1.7-2.1 GB each) not
downloaded.

- **Environment**: `uv venv --python 3.12` + `torch monai itk SimpleITK dicom2nifti numpy`, current versions
  installed at the first try on the M5 Pro: torch 2.15.0, monai 1.6.2, itk 5.4.8, SimpleITK 2.5.8. Separate from
  DentalSegmentator's `segmentation/.venv`.

## Results (real CBCT, 601 × 601 × 534 voxels, 0.3 mm)
- **30 / 30 landmarks found** (3 groups). Parameters of the Slicer module: spacing [1, 0.3], FOV 64³, spawn
  radius 10.
- **Time**: CPU 5 min 17 s (116 + 123 + 78 s); **MPS 3 min 07 s** (69 + 74 + 44 s). Same points on both devices
  (0.00 mm). Synthetic noise volume: runs, finds nothing (expected).
- **Coverage of our landmarks**: 14 of 20 (`coords.ALI_TO_OMFS`): PO R/L, OR R/L, N, BA (Frankfort complete),
  MF R/L, POG, ME, ANS, PNS, A, B. Missing without the teeth zips: CA R/L (LR3R, LL3R), UI / LI (midpoints of
  UR1O-UL1O, LR1O-LL1O), CUSP R/L (UR4O, UL4O).
- **Placement**: each landmark lands on the right bone, 0.02 to 1.3 mm from the segmented surface (nasion the
  farthest).
- **Surgeon's review (2026-11-30)**: "really good". 13 of 14 kept as proposed; **nasion re-placed 3.2 mm lower**
  (3.0 mm in z).

## Coordinates
- ALI reorients every volume to LPS (`sitk.DICOMOrient`) and writes `.mrk.json` in LPS, the scene's own system.
- **Bug in ALI**: it writes `index * spacing - abs(origin)`, the true point only when every origin component is
  ≤ 0. `coords.from_ali` undoes it for any origin, using the origin of the resampled 0.3 mm volume (resampling
  moves the origin). Tested (`test_coords.py`) with positive, negative and zero origins.
- No reorientation of the anatomy needed: ALI orients its own working copy; our volume and meshes are untouched.

## Extension change made during the spike
A landmark can be tagged as proposed by the AI (`landmarks.place(..., made_by=landmarks.AI_TAG)`): orange ball
(`params.LANDMARK_AI_COLOUR`), name tag shown; re-placing it by hand (Place / Redo) makes it the surgeon's
(green). It is a real planning landmark: frame, osteotomy and movement use it directly.

## Recommendation
Integrate ALI-CBCT, with landmarks proposed by AI or placed by hand (surgeon's choice, 2026-11-30):
1. Its own environment installed by `install.py` (or a second installer step): the four packages above, the
   SlicerAutomatedDentalTools ALI_CBCT + ADTLib folders pinned to a commit, the weights with SHA-256 (bones first;
   teeth zips optional, for the canine apices and incisors).
2. A background job after (or beside) the segmentation in `new_case.py`, MPS by default, ~3 min; result
   `<case>_landmarks.json` next to the CBCT, reused like the segmentation.
3. Landmarks placed tagged AI (orange), reviewed with the chained placement; the frame built after the review.
4. Our own LPS conversion (`coords.from_ali`), never ALI's coordinates as written.
Open: licence of the weights (ask DCBIA before distributing them in the public repo's installer); tests on more
CBCTs (small field of view, other machines).
