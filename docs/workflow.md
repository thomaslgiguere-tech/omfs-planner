# OMFS Planner: clinical workflow

Living document. Claude Code should read this before working on any feature.
Add clinical nuances under the step they belong to.
This document wins on clinical content; CLAUDE.md wins on architecture, code, hardware, units and
patient-data safety.

Naming used below (matches the object roles in code):
- **CBCT teeth** [TEETH]: whole teeth with roots, segmented from the CBCT. Dictate the teeth **position**. Mesh data never modified; in orthognathic planning they move only as a rigid block, pre-op position always recoverable.
- **Scan teeth** [SCAN]: open STL from the intra-oral scan (digital impression), crowns only. Dictate the true crown **shape**.

## Context

- Goal: plan maxillofacial surgery and design surgical guides in Blender, with free tools only.
- First target: genioplasty. Later: full orthognathic surgery.
- Author is a maxillofacial surgery resident. Knows Meshmixer, new to Blender.
- When explaining Blender, give the Meshmixer equivalent where one exists.
- Blender version: 5.2.2 LTS.
- Decision: Blender does not read DICOM. Imaging and segmentation happen outside Blender (3D Slicer or the DICOM-to-STL tool). The add-on starts from meshes (STL; OBJ and PLY also accepted).
- Code stays generic (segments, planes, movements, guides); genioplasty specifics such as pogonion or the chin techniques are presets, so the same tools later serve Le Fort I and BSSO.

## Pipeline overview

1. Import STL meshes
2. Superimpose the teeth (intra-oral scan) onto the bone (CBCT reconstruction)
3. Orient to a reference plane
4. Define the osteotomy
5. Simulate the movement
6. Check soft tissue
7. Plan the bicortical fixation screws
8. Design the guides
9. Export

## Step 1. Import STL meshes

### Nouveau cas: one CBCT, scans optional (surgeon, 2026-11-21; CBCT alone 2026-11-30)

The streamlined start (OMFS tab > Nouveau cas): the CBCT alone is enough, the rest follows.

- Panel, top to bottom (surgeon, 2026-12-11): CBCT, Segmentation (.nrrd), Scans des arcades (Haut, Bas),
  Résultats de Segmentator (Peau STL, Repères JSON). Each field has two buttons: **stacked sheets** = choose the
  file itself, **folder** = choose the folder that holds it (the file is found inside it, or next to it, where
  Segmentator writes). Choosing the CBCT fills Segmentation, Peau and Repères with Segmentator's files next to it
  (`<case>_probabilites.nrrd`, `_peau.stl`, `_reperes_ia.json`); another CBCT replaces or empties them, a file
  chosen with a button stays. Given files are used as they are, no AI job for them: the segmentation opens in
  the Segmentation workspace (button "Importer"), the skin comes in locked, the landmarks are ready for "Afficher
  les repères IA". A segmentation alone (no CBCT) is enough.
- "Mettre à jour la scène" (under Démarrer; surgeon, 2026-12-14): reads the plan and the fields without starting
  any AI. Meshes dropped by hand take their role from their name (an optical impression's name wins over
  "teeth"); the impressions (role **Empreinte**: optical intraoral impressions, never called "scan") become the
  upper (by name, else the higher) and lower, with their CBCT teeth and bone for Teeth Registration; scan, skin
  and landmark fields are imported; the segmentation opens if not imported yet; then units and view.
- Drag and drop from the Finder (surgeon, 2026-12-20): files dropped anywhere on the 3D view's sidebar go each
  into its Nouveau cas field by kind: _probabilites.nrrd / .seg.nrrd -> Segmentation, _peau.stl -> Peau, .json ->
  Repères (placed at once), .stl / .obj / .ply -> Empreinte du haut or du bas (upper / haut / maxil, lower / bas /
  mand in the name, else the first empty one; a CBCT mesh such as "Mandibule.stl" is left out), .dcm / .nii /
  another .nrrd -> CBCT. Several files at once. (Dropping on a single field is not possible without Blender's own
  browse button, removed for the sheets / folder buttons.) A .nrrd dropped on the view itself still opens it.
- A landmarks JSON chosen with its button (Nouveau cas, or "Importer des repères (JSON)…" in Landmarks) is placed
  at once, orange, on the nearest bone; the surgeon corrects the ones he disagrees with (Redo). A file whose
  landmarks lie far from the bone (median > 15 mm) is flagged: another patient's file?
- "Trier par unités Hounsfield" (checkbox above Démarrer, always there with a CBCT): no AI segmentation; ticked, it wins
  over the segmentation in the field, even one found next to the CBCT.
  The CBCT opens in the Segmentation workspace as **one solid** ("Seuil HU", role bone) whose surface passes where
  the CBCT equals a threshold in Hounsfield units, set live (default 400 HU: bone on a CT; an uncalibrated CBCT
  that never reaches it opens at its 95th percentile). Pieces, smoothing (17), simplification and "Valider et
  importer" as for a segmentation; no "Corriger un morceau" (one unlabelled solid: bone, teeth and canal
  together). Real CT 512 x 512 x 285: read 4 s, surface 0.2 s (~2 M faces).
- Inputs: the CBCT as **one file** (any .dcm of the series, the DICOMDIR or a file without extension of a hospital
  export, a whole volume exported as a single DICOM file, or a .nrrd / .nii) or as a DICOM folder. The upper and lower intraoral scans
  (STL, OBJ or PLY) are **optional**: the segmentation and the workflow start without them, and "Importer les
  scans" adds them later (without restarting the segmentation, never replacing a scan already there).
  Segmentation mode: Précis (default, ~20-30 min on the M5 Pro, safest on a coarse scan) or Rapide (~3-5 min).
- A DICOM file alone in its folder is read as a whole volume (multiframe); a single slice without its series
  is refused with a clear message ("choisissez le dossier de la série").
- "Démarrer":
  1. the scans given, if any, are imported (raw coordinates, role Scan), named "Scan du haut" and "Scan du bas";
  2. the AI segmentation (DentalSegmentator, segmentation/segment.py) runs in the background, Blender stays
     usable; the panel shows the elapsed time and the log's last line. If a segmentation of this CBCT already
     sits next to it (`<folder>_probabilites.nrrd`), it fills the Segmentation field and is opened, nothing
     recomputed (empty the field to compute again);
  3. the CBCT opens in the slice viewer (Coupes), read in a worker thread (checkbox);
  3b. the AI landmarks (ALI-CBCT, segmentation/landmarks_ai.py; checkbox "Repères par IA", on) run in the
     background beside the segmentation, on the CBCT's gray image (they don't need the segmentation): ~3-5 min,
     result `<folder>_reperes_ia.json` next to the CBCT, reused like the segmentation. Nothing is placed when
     they're ready (notification): at the landmark step, "Afficher les repères IA" (Landmarks panel) puts them in
     the plan (surgeon, 2026-11-30);
  3c. skin and airway by AI (AMASSS, segmentation/anatomy_ai.py; checkbox "Peau et voies aériennes par IA", on)
     run after the landmarks, one model at a time on the GPU (~4 min). Results next to the CBCT: one STL per
     structure + `<folder>_anatomie_ia.json`, reused. The air in the mouth is dropped, only the pharynx is kept and
     measured (surgeon, 2026-11-30). "Importer peau et voies aériennes" (Nouveau cas) brings them in, locked.
     No vertebrae or cranial base by AI (surgeon, 2026-12-04: surfaces too rough; their points are clicked on the
     CBCT slices). A warning says when the skin is cut by the CBCT's field of view
     (often the nose). Spike: docs/soft_tissue_spike.md;
  4. when the segmentation is ready (macOS notification), the Segmentation workspace opens: check the pieces,
     correct, "Valider et importer". The slices then show the AI surfaces as contours on the gray image.
     The mandible is adjusted to the CBCT by itself (surgeon, 2026-12-22; ~1 min in the background, panel
     "Mandibule par unités Hounsfield"): the AI says which bone is mandible, the Hounsfield units give its surface, and
     they win where the two disagree away from the teeth (rami, condyles, lower border). Within 1 mm of the teeth the
     AI's surface stays, with a transition up to 3 mm. The maxilla loses only what the mandible takes back; teeth and
     canal are unchanged. The threshold is found in the image; change it, then "Recalculer". "Revenir à la mandibule
     de l'IA" undoes it. It needs the probabilities file and the CBCT it was made from; for a segmentation dropped in
     the view, whose CBCT is not known to be the right one, it waits for the button (another grid is refused);
  5. on import, each scan gets its registration partners (upper scan: "Dents du haut" + "Maxillaire"; lower:
     "Dents du bas" + "Mandibule"). A scan imported later gets them at once.
- The Case panel then ticks the next steps: scans imported (n of 2, optional), segmentation imported, scans
  registered (Teeth Registration, shown once there is a scan), landmarks and reference frame. In Assise de l'occlusion, one button takes the two scans of
  the case as the upper and lower arches.
- The segmentation keeps running if Blender closes (own process); its result is picked up by the next
  "Démarrer". Paths of the external tools (Python with SimpleITK / nnU-Net, segmentation folder with the model)
  are in the extension's preferences; empty = this machine's defaults.
- On a computer without the segmentation, the Nouveau cas box says so and offers "Installer ce qui manque"
  (panel Installation et mises à jour: environment ~1 GB + model weights, once, in the background).
- The former entries stay under "Autres imports": a folder of already segmented STLs (Import Case), Set up
  scene; below, each object of the plan with its role and lock. The separate "Segmentation (.nrrd)" entry is gone
  (2026-12-11): the .nrrd is the Segmentation field of Nouveau cas (dropping a .nrrd on the 3D view still opens it).

### Import Case: a folder of segmented meshes

- Inputs: bone reconstruction STL (from DICOM), skin surface STL (from the same CBCT, for Step 6), scan teeth STL (from the digital impression / intra-oral scan, crowns only), CBCT teeth STL (separate segmentation from the DICOM, whole teeth with roots), inferior alveolar nerve canal STL (segmented from the same CBCT, same coordinates, for Step 7), clinical photos
- Coordinate system: STL must leave the segmentation tool with correct orientation and scale, so everything stays faithful to the patient. Verify on import. The add-on keeps the raw file coordinates and never moves the CBCT meshes.
- What I need to see:
- Nuances: (add here)

## Step 2. Superimpose teeth onto bone

- First step after import.
- Goal: bring the accurate crown shape of the scan teeth onto the CBCT, by registering the scan teeth onto the CBCT teeth. Nothing is deleted: the CBCT teeth (with roots) stay for Step 7.
- What moves: only the scan teeth. Bone and CBCT teeth stay fixed.
- Rigid transform only (rotation + translation, no scale): the scan's shape is never changed, only its position.
- Method (two stages, standard approach in the literature):
  1. Coarse alignment by point matching: click 3+ matching points on both meshes (e.g. incisor tips, molar cusps). Gets close, not precise.
  2. Refinement by surface matching (ICP, iterative closest point), using ONLY the tooth crowns: never the gingiva, palate or other soft tissue captured by the intra-oral scan.
- Selecting the region: the user paints or selects the crowns to use on each mesh. Allow excluding teeth with metal restorations or crowns, since CBCT scatter artifacts distort them on the bone model.
- Blender implementation: point-to-plane ICP in numpy with mathutils.kdtree (built into Blender), no external library needed. Meshmixer equivalent: Align tool (manual points, then surface align).
- How I judge that the alignment is good: show a colour distance map on the crowns plus the mean / RMS error in mm. Working target: mean / RMS error on crowns of about 0.3 mm, flag above 0.5 mm (literature reports ~0.3 mm for IOS-to-CBCT registration; 0.5 mm is a self-chosen safety margin, not a published standard). Overall planning tolerance in the literature: under 2 mm and under 4° between plan and outcome, so registration error must stay a small fraction of that.
- Restorations: more restorations means lower registration accuracy, whatever the method. Show a warning when many teeth are excluded.
- **Freeze the teeth position ("Canner la position dentaire initiale", surgeon's wording)**, last button of the step: the registered
  pose becomes the scan's **position zero** for the rest of the plan. The CBCT sits in the CBCT
  machine's coordinates; registration has just brought the accurate scan teeth into those same
  coordinates, so this is the true pre-op teeth position. Freezing bakes that rigid pose into the scan
  (same motion on every vertex, shape unchanged) and resets the scan's transform to zero: the
  scanner's file coordinates are forgotten (only kept as a stored matrix). From then on, whatever
  later steps do (occlusion seating, osteotomy movements...), "back to position zero" / "Retour
  préop" always means this frozen pose: it prevails over everything that follows. A frozen upper
  arch is not pre-positioned (flip / hand adjustment refused): only its block moves.
  "Décanner" re-opens the registration; canning again makes the new registered pose the zero.
- **"Modifier la géométrie des dents CBCT"** (surgeon, 2026-11-18), last button of the step, once canned:
  the crowns of the CBCT teeth are brought exactly onto the scan's crowns; the roots never move. Then
  the scan (gingiva, imperfect borders) is set aside (hidden): the teeth carry the true crown shape.
  - A "magnet" that knows the parts: scan side, only the "Crowns" selection (gingiva excluded, small
    holes filled); CBCT side, a vertex is crown when the scan crowns are within 1 mm, facing the same
    way (60 degrees) and not at the gum line (0.3 mm from the patch edge).
  - The crown areas are subdivided to 0.25 mm edges, each crown vertex goes onto the scan surface,
    a reverse pull brings vertices into the grooves and pits the CBCT could not see, and a sliding
    relaxation along the surface unfolds the triangles. A 1 mm band below the crown blends; beyond it
    the CBCT positions are exact.
  - Report: gap from the scan's crown points to the new crowns, away from the gum line. Real case
    (lower / upper): every crown vertex lies on the scan; mean 0.03 / 0.04 mm, 90 % under 0.06 / 0.09 mm,
    0.1 % folded triangles, about 5 s per arch. What remains: the bottom of the narrowest grooves
    (chords between vertices) and the interproximal areas, where the scan bridges the embrasure at the
    contact point (a limit of the scan, not of the teeth).
  - **Exact crowns** (surgeon, 2026-11-19: "littéralement le même STL" on the occlusal and incisal
    anatomy, the priority; the projection above smoothed the incisal mamelons and serrated the incisal
    edges): on the crown proper, the scan's **own triangles** replace the projected crown (same
    vertices, same triangles), joined to the CBCT tooth by a seam in the 0.5 mm band above the gum line.
    The crown is the "Crowns" selection completed by every scan point lying on the CBCT teeth (0.5 mm,
    same side; gingiva lies over the root at a distance): the selection alone was patchy on the molars.
    Real case: 240 000 / 265 000 scan triangles transplanted per arch, incisal edges 100 % identical (top
    2 mm, max 0.000 mm), molar occlusal surfaces 98 % identical (the rest: spots the camera missed,
    closed), result closed (manifold), about 14 s per arch. Not identical: the band at the gum line
    (projected CBCT) and the interproximal areas (the scan bridges the embrasure there). Known cosmetic
    issues: the seam at the gum line is jagged, and a few long seam triangles in some embrasures.
  - Not done in place: the teeth object gets a new mesh, the CBCT mesh data-block is kept untouched
    (omfs_fusion.original); "Dents CBCT d'origine" puts it back. Defaults in params.py (FUSE_*).
  - Splints and the chape can be made on the scan or on these teeth (the arch pickers accept both).
    To test: with separate teeth and no gingiva, embrasures under the contact points are open; a splint
    imprint could lock into them.
- Possible later upgrade: ICP followed by a non-rigid refinement (Thin Shell Demons, open source in ITK), reported to tighten the fit compared to ICP alone. Note: non-rigid would change the scan's shape, which goes against the rigid-only rule above; only consider it as an explicit, optional step.
- Nuances: (add here)

## Step 3. Orient to a reference frame

- Goal: build a clinical reference frame around the anatomy, so every later movement is expressed in clinical terms, e.g. "5 mm straight advancement" or "6 mm forward, 2 mm down, 1 mm right".
- The anatomy is not moved or rotated: the frame is a separate object (an Empty in Blender) placed from the landmarks. Movements and measurements are expressed in that frame; meshes keep their original patient coordinates (needed for Step 9).
- A movement in 3D needs a full reference frame of three perpendicular planes, not one plane:
  - Horizontal: Frankfort horizontal (porion R + L, orbitale), default.
  - Midsagittal: perpendicular to FH, through nasion and a second midline point. Defines left / right.
  - Coronal: perpendicular to both, through nasion. Defines forward / back.
- Axes: X = left/right, Y = forward/back, Z = up/down. Positive directions to be fixed once and shown in the UI.
- Literature: FH is the most widely used reference, but it can deviate several degrees from the patient's natural head position. Some authors recommend natural head orientation (NHO / NHP) as the true horizontal.
- Plan for the add-on: start with FH as default, then allow an optional correction of pitch / roll / yaw to match natural head position (e.g. from a clinical profile photo).
- What I need to see: the landmarks I click, the three planes drawn on the model, and the axis directions.
- Clicking landmarks (surgeon, 2026-11-30): one click places a landmark and the next click places the next
  missing landmark of the same panel group, without going back to the sidebar (Esc / right-click stops, the
  landmarks placed stay; Ctrl+Z takes back the whole chain; "Redo" re-places a single landmark). Mandible order: mental foramen R, L, canine apex R, L, pogonion, menton.
  For the two canine apices the mandible is hidden automatically (the apices are on the CBCT tooth roots) and
  shown again right after. This step may later be replaced by AI landmarking.
- AI landmarks (spike, 2026-11-30, docs/landmark_spike_report.md): ALI-CBCT proposes them; a proposed landmark is
  drawn orange with its name tag, and re-placing it by hand (Place / Redo) makes it the surgeon's (green). The
  final workflow keeps both: landmarks by AI, or by hand.
- Landmarks panel, "Repères par IA" box: status of the background job, "Afficher les repères IA" (places the
  computed landmarks, orange, on the nearest bone; a landmark placed by hand is never replaced), "Calculer les
  repères IA" (rerun on the case's CBCT), and the number of AI landmarks still to check.
- The landmark list is the surgeon's cephalometric guide (docs/cephalometric_landmarks.md, 2026-12-04): ALI-CBCT
  places 48 of them (hinge axis computed between its condylar poles); the others are clicked, on a surface or on
  a slice of the Coupes (vertebrae and cranial base: on the slices, there is no surface for them).
- Coupes open: "Place" then a click on a slice puts the landmark at that point of the slice (its depth is the
  slice's; scroll to the right slice first, the wheel keeps working while placing). Landmarks within 1.5 mm of a
  slice are drawn on it (green, orange for the AI). The zoom icon next to a placed landmark brings the three slices
  through it, to check it on the gray image.
- Nuances: (add here)

## Step 4. Define the osteotomy

- Bone to cut (surgeon, 2026-12-17): the native mandible (default: the bone the pogonion is on) **or**, by choice,
  the distal segment of a BSSO already cut (ortho_osteotomy.py). "Apply Cut" makes only the chin segment; no
  "proximal" copy any more (it was never used): the bone cut stays intact and visible, and is the bone the other
  tools click (screw exits on the lingual cortex, bone rests).

- Version 1 target: standard horizontal sliding genioplasty, one planar cut.
- Osteotomy types to support later (each = one or more cutting planes):
  - Standard horizontal sliding: one plane below the mental foramina and canine roots.
  - Extended / long sliding (chin wing type): same plane extended posteriorly along the lower border.
  - Stepped / double-step: two stacked planes, for large advancements.
  - Reduction (vertical shortening): two parallel planes removing a horizontal wedge.
  - Lengthening: one plane + interpositional graft gap.
  - Narrowing / widening (T-shaped): horizontal plane + midline vertical cut(s), central wedge removed or segments spread.
  - Asymmetric / rotational: horizontal plane, segment rotated or shifted to correct asymmetry.
- Parameters the user sets for each cut: height of the cut below the mental foramina, height below canine root apices, posterior extent (left and right), cut angle in profile relative to FH.
- Key point: the cut angle defines the movement vector. A steeper cut gives more vertical change for the same advancement.
- Safety checks the add-on should display: distance from the cut to each mental foramen and to the canine / incisor root apices; warn under a threshold (threshold TO CONFIRM with supervisor).
- UI, part 1: choose the technique first.
  - A technique picker shows each technique as a small schematic mandible sketch (frontal or oblique view) with its osteotomy plane(s) drawn as yellow lines.
  - One click selects the technique. The add-on then knows how many cut planes are coming and what each one is (e.g. stepped = 2 horizontal planes; T-shaped = 1 horizontal + 1 vertical midline).
- UI, part 2: place the cuts interactively.
  - After the technique is chosen, the matching number of cut planes appear on the patient's bone, and the user moves / tilts each one to its final location.
- Visual landmark: a yellow star 5 mm inferior to each mental foramen (left and right), on the buccal surface of the mandible. Visualization only, not a constraint.
  - Requires the user to mark both mental foramina first (or detect them later).
  - "Inferior" = along the Z axis of the Step 3 reference frame. Star is snapped onto the buccal bone surface.
- What I need to see: mental foramina and root apices marked, the yellow stars, the cut plane(s) over the bone, the distances above.
- While the cut is placed the bone is slightly transparent (checkbox "See-through bone", on by default; opacity
  params.CUT_BONE_ALPHA) so the inferior alveolar nerve canal shows through; opaque again once the cut is applied
  (surgeon, 2026-11-30).
- Nuances: (add here)

## Step 5. Simulate the movement

- Movements: advancement / setback, up / down, left / right, plus rotations (pitch, roll, yaw), all in the Step 3 reference frame.
- Reference point for the numbers: a landmark on each mobile segment; for genioplasty, pogonion.
- Two ways to move the segment, always in sync:
  - Drag it directly in the viewport, for visualization, constrained to the Step 3 axes. An optional "Lock segment" toggle disables dragging.
  - A movement panel that stays visible at all times, showing the current values (mm and degrees). Clicking a value lets the user type a number, e.g. "6" for 6 mm advancement, and the segment moves to match.
- Dragging updates the numbers live; typing a number updates the segment.
- What I need to see: the segment moving, the bony gap / overlap at the cut, the live numbers.
- Soft tissue: not in version 1, but the design should leave room to show it later (see Step 6).
- Done: "Mouvement du segment" panel (movement.py, movement_gizmos.py).
  - Six values on the segment: advance / up / left (mm, net translation of the pivot) and pitch
    (+ front up), roll (+ left side up), yaw (+ front to the left).
  - Axes (surgeon's choice, 2026-10-31): by default the **osteotomy plane**, as in a sliding
    genioplasty: "up" = the cut's normal (+ opens the cut, - closes it), "advance" = along the cut
    where it meets the facial midsagittal plane (forward as on the face, never sideways),
    "left" completes them; the midline is perpendicular to the cut, through the pivot (pogonion or
    menton). Alternative: the reference frame (Frankfort / midsagittal / coronal). Changing the
    axes never moves the segment: the numbers are rewritten for the same pose.
  - With the osteotomy axes, the panel also gives each tracked point's movement in the reference
    frame (e.g. 6 mm along a 12° cut = 5.9 mm forward, 1.2 mm up on the face).
  - Pivot: pogonion (default), menton or segment centre, taken before the move. Changing the pivot
    never moves the segment; the translation is rewritten as the new pivot's displacement.
  - Drag: three arrows (left red, anterior green, up blue) and three rings at the pivot, on the
    movement axes (not the object's or the world's). Typing and dragging write the same values.
    "Lock segment" hides the handles. The segment's own transform is locked, so G / R can't desync.
  - Live boxes next to the pogonion and menton where the segment takes them, with their net
    translation in words (e.g. "6.0 mm avance, 2.0 mm bas, 0.0 mm gauche/droite") and the total;
    a magenta line from the pre-op point. Same numbers in the panel.
  - Pre-op pose stored when the cut is applied ("Retour préop" is exact); re-applying the cut keeps
    the planned movement.
  - Rotations are Euler angles applied X (pitch), then Y (roll), then Z (yaw): with several
    rotations at once, each number is that component, not an independent geometric angle.
  - Limitation: the numbers use the current axes; rebuilding the frame or changing the cut angles
    after moving the segment changes what the same numbers mean (the segment stays where it is until
    a value changes). Re-applying the cut keeps the six numbers, so the segment follows the new cut.
  - "Appliquer le même mouvement au guide de coupe" (surgeon, 2026-11-01): the cutting guide stays
    screwed to the chin segment after the cut (Step 8), so it moves by the segment's exact movement,
    rigidly, with the tools of its Boolean modifiers (sleeve cylinders, text, cut-edge box) so its
    holes go with it. Each keeps its pre-op pose; re-clicking after a new movement starts from it,
    and the back arrow puts the guide exactly back. One click, not a live link: the guide stays where
    it is until re-clicked.
- Nuances: (add here)

## Step 6. Check soft tissue

- Source: skin surface by AI (AMASSS, Nouveau cas 3c), same coordinates as the bone. No separate 3D face scan.
- The skin follows the moved segments with literature ratios (soft_tissue.py): "Tissus mous prédits" and "Profil
  préop" in the movement panels, "Profil" for the sagittal section.
- What I need to see:
- Nuances: (add here)

## Step 7. Plan the bicortical fixation screws

- Done in the post-movement state (segment at its planned position from Step 5).
- Hardware: bicortical screws DePuy Synthes MatrixMANDIBLE 2.4 mm, self-tapping, non-locking, 20 to 40 mm
  (04.503.423 to 04.503.433), the same screws Dr Giroux uses to fix the sagittal split with the 90° screwdriver
  (company rep, 2026-12-07; catalogue capture in docs/sources/vis-2.4mm/); 1.4 mm drill 03.511.340
  (Stryker J-Latch 1.4 mm drills 80 to 125 mm, 03.511.310 to 03.511.343, for information); MatrixMANDIBLE
  drill sleeve 03.503.045. Before 2026-12-07 the screw cylinders were 1.85 mm.
- Each screw is simulated as a cylinder, about 4 mm in diameter: it enters the buccal cortex of the genial (chin) segment, crosses the osteotomy, and engages the lingual cortex of the mandible (proximal segment).
- The cylinder is the drill-sleeve channel, not the screw itself: it becomes the inner diameter of a tube on the cutting guide (see Step 8). Its diameter is a parameter = measured sleeve outer diameter (just under 4 mm, TO MEASURE) + fit clearance. 4 mm is a provisional default.
- User places each cylinder (entry point + direction), adjustable like the cut planes.
- Collision checks, shown live:
  - Teeth: distance from each cylinder to the tooth roots, using the separate CBCT teeth STL (whole teeth with roots). The intra-oral scan only has crowns.
  - Nerve: distance from each cylinder to the nerve canal STL and to the mental foramina.
  - Warn under a threshold (TO CONFIRM).
- Also display: whether each cylinder actually engages both cortices (buccal of segment, lingual of mandible), and the resulting screw length from entry to lingual exit.
- What I need to see: the cylinders through the bone, the nerve canal and roots, the distances and warnings.
- Nuances: (add here)
- First tool (surgeon, 2026-11-04), guide workshop section 4, "Positionnement de vis bicorticale"
  (screws.py): the screw itself as a cylinder (MatrixMANDIBLE 2.4 mm since 2026-12-07, SCREW_DIAMETER), not the sleeve
  channel. Click the entry on the bone (usually the buccal cortex of the genial segment), the screw
  then follows the mouse with its live length, click the exit (usually the lingual cortex of the
  proximal segment); the two clicks may land on two different objects (roles bone / segment;
  guide, teeth, scans in front are passed through). Several in a row. The panel lists "Vis 1:
  14.32 mm" with the objects of entry and exit. Each end can be moved: it slides on the bone surface
  under the mouse (the surface is the absolute reference), a click fixes it, the length follows.
  Still to come: collision checks (roots, nerve), both cortices engaged. The sleeve cylinders now take
  their axis from these screws (Step 8, cutting guide).

## Step 8. Design the guides

- Two separate devices, each its own object in Blender: a cutting guide and a positioning guide.
- Designs will vary a lot between cases, so version 1 focuses on generic building tools, not fixed templates.

### Trimming tools (surgeon, 2026-11-05)

- **Plane cut** (as Meshmixer's Edit > Plane Cut): drag a line across the part; the plane goes
  through it, edge-on to the view, and the smaller side is removed (live preview). Move / turn the plane
  with the gizmo, flip the side, apply or cancel. The part stays closed (Boolean Difference with a
  half-space box). The cut waits before the other Booleans: applying it applies the modifiers above it
  (thickness) and leaves tubes, pins, holes live. A trim is never redone like a hole.
- **Erase & Fill** (as Meshmixer's Erase & Fill): the faces selected in Edit Mode are deleted and each
  hole is filled with a smooth patch (membrane on the hole's rim, refined to the rim's edge length).
  The rest of the mesh, rim included, is not modified; the part stays closed.

### Order of operations (surgeon, 2026-11-04)

1. Simulate the osteotomy (Step 4).
2. Create the cutting guide: shape and extent (zones painted on the bone, extracted; cut edge).
3. Hide the guide and simulate the segment's movement (Step 5).
4. Place the final bicortical screws (Step 7), segment in its planned position.
5. Back to the guide: place the pins' females (usually a little away from the screws so the Booleans
   miss them, but crossing is acceptable).
6. Move the guide with the genioplasty ("Appliquer le même mouvement au guide de coupe"): the pins
   follow it (their Empties move, every part is rebuilt there).
7. Create the arms from the cap to the pins, where the pins are now.
8. Create and adjust the drill-sleeve cylinders (tube and bore): their axis is the final screw's,
   their position along it is chosen by the surgeon (click near the screw, slide, click); arrows and
   diameter stay adjustable until the Booleans are applied.
9. Mega Boolean, in order: unions (bosses, bridges, tubes), then differences (pin bores, sleeve
   bores), the cut edge, and last the small holes that fix the guide to the bone. A sleeve tube or
   hole crossing a male pin or arm of the cap is subtracted from the cap too. Then the cap's own stack.
   Pins may be placed right over the guide's body: where a male overlaps the guide itself (its own
   volume, before any Boolean), the guide is hollowed for it (shoulder diameter + clearance, from the
   osteotomy plane out along the pin axis, PIN_MALE_CHANNEL long, so the male can go in), with the
   other differences.
   Holes always win (surgeon, 2026-11-05): a difference applied earlier (e.g. by "Appliquer les
   modificateurs" before polishing) is remembered on the part and dug again after any later union that
   reaches its cutter (a pin boss over a sleeve bore must never close the sleeve's passage).

### Teeth and bone in one model (surgeon, 2026-12-28)

- The segmentation gives the bone and its teeth as two meshes; a printed model needs one closed volume.
- "Mode création" > "Modèle: dents + os en un seul volume" > **Fusionner dents + os**: bone and teeth (by default the
  mandible and the lower teeth), as displayed, become a new object. The space around the roots thinner than the gap
  (1.0 mm, adjustable) is filled, then everything is united and checked (one piece, closed, expected volume).
- The crowns are unchanged, except a small fillet at the neck, never higher than the gap above the bone. Inner
  cavities (pulp, voids in the bone) and crumbs are left out: the model is solid.
- The originals are hidden, never modified. The model is a snapshot: after a new movement, merge again.

### Tool 1: surface-to-shell

- User selects (paints) the bone surface to be covered.
- Add-on creates a closed 3D object from it: offset x mm from the surface (clearance gap), then thickened, with smooth boundaries.
- Offset and thickness are adjustable. Default clearance offset: 0.10 mm.
- "Mode création" (formerly "Confection de guide"; surgeon, 2026-12-17): every tool of the panel (zones, mask,
  Edit Mode, thickness, screws and sleeves, cut edge, tubes and pins, Mega Boolean) works on **any object**, not
  only one whose role is Guide: the object chosen at the top ("Objet à modifier"), else the active one. Zones can
  be painted on any surface (always on a copy). Locked CBCT anatomy (bone, teeth, nerve, skin, airway, segment)
  is protected: "Copie modifiable" makes a free copy; once the surgeon opens its padlock, the tools modify the
  object itself (2026-12-17: e.g. the "Seuil HU" solid, alone in the scene). Every object picker of the add-on
  offers any surface of the plan, whatever its role (only the helpers drawn in the view are left out).
- "Zone visible (pinceau)" (surgeon, 2026-12-20), section 1: a brush that takes only the faces the surgeon sees:
  a ray from the eye (or the orthographic view) towards each face under the brush must meet that face first, so
  cracks, the floor of defects and the back of the bone are left out (Blender's "Front Faces Only" still takes a
  crack's floor facing the viewer). One stroke = one new zone, on the painting copy as the other zone tools;
  [ and ] change the brush size; right-click or Enter ends and shows the zones (Sculpt Mode).
- Painting the zones (Mode création, section 1, surgeon's choice 2026-10-31): Face Sets, not the
  mask. Several zones at once (guide contact, cut window, sleeves, areas to avoid), sharp borders,
  kept with the working copy; pick a zone by clicking it, grow / shrink / isolate it, then extract it
  as a shell. The mask stays as an option (1b) to smooth a zone's border before extracting.
- Which object the tools act on (surgeon's feedback 2026-10-31: a global "Départ" picker was
  counter-productive, modifiers landed on the working copy): the object to copy is asked only when
  creating the working copy; a "Guide à modifier" picker (default: the last extracted guide) is what
  sections 2 to 6 modify. With the working copy or locked anatomy active, the tools go to the guide;
  another free mesh that is active (e.g. a sleeve cylinder) is used as is.
- Polishing the outside of a guide by hand: "Polir l'extérieur au pinceau" applies the modifiers,
  masks the intrados (guide vertices closer than 1 mm to the bone: params.GUIDE_PROTECT_DISTANCE) and
  opens Sculpt Mode with the Smooth brush; any brush is then safe for the fit. "Lisser tout
  l'extérieur" smooths the whole unmasked surface one pass per click.
- Sculpt section, workshop section 7 (surgeon, 2026-11-02: sculpt almost any object, mainly the
  guide, to soften it, with the intrados masked; mask from a sharp-angle control and from a precise
  selection): any free mesh (guide, cap, arm; never anatomy), modifiers applied first. Brushes
  Smooth / Flatten / Clay Strips / Inflate (surgeon, 2026-12-28: thicken in place what is too thin to print) /
  Grab, "smooth all unmasked" filter, the usual mask tools. Three ways
  to protect the intrados:
  - distance to the bone (former "Polir l'extérieur", moved here);
  - "Découper en zones par angle aigu": face sets split wherever neighbouring faces fold more than the
    angle (default 20 degrees, params.SCULPT_SHARP_ANGLE; on case1's cap 20 splits intrados / outside,
    30 merges them through a rounded rim), then click zones to mask (Ctrl: unmask). Blender's own
    "Initialize Face Sets > Sharp Edges" only reads edges marked sharp by hand, so the angle is computed;
  - "Masque = sélection": the Edit Mode selection becomes the mask exactly.
- Sleeve cylinders are adjustable (surgeon, 2026-11-01: moving and turning worked well, size should
  be as quick): each cylinder keeps its diameter and length (cylinders.py) and its mesh is rebuilt
  from them, so a typed 4.10 mm is exact. Drag handles on the active cylinder: blue arrows at both
  ends change the length while the other end stays put (the end in the bone does not move), an
  orange side arrow changes the diameter; typing in section 4 changes the length about the centre.
  A new cylinder becomes the Boolean tool ("Avec") automatically.
- Boolean order (found on case1, 2026-11-01: holes dug before the tubes were unioned, so the tubes
  filled them): the Booleans are kept sorted, tubes (Union) first, then holes (Difference), then the
  cut edge last, in the slots they occupy (Displace / Solidify stay first). "Appliquer les
  modificateurs" sorts once more, applies, then hides (never deletes) the cylinders and boxes used.
- Tubes and pins, workshop section 6 (surgeon, 2026-11-01; replaces a hand-made 544k-vertex pin
  model with generated parts): the cutting guide and the cap plug into each other, usually 3
  connections. Surgeon's choices: pin axis perpendicular to the osteotomy plane (warned: if that
  plane is not perpendicular to the cap's insertion axis, cap-on-teeth and pins-in-females cannot
  seat in one gesture), conical pins like the surgeon's model, curved arm.
  - Placing a female, guide and models alike (surgeon, 2026-11-03): click, slide with the mouse,
    click to confirm. On the guide it first appears next to the clicked surface (below), then slides
    in the osteotomy plane: its stop stays exactly in the plane. Slid away from the guide, a bridge
    joins them: the boss's whole guide-side half (as wide as the boss, as deep), straight out to the
    guide (1.5 mm into it), its top flush with the plane, so it also adds cutting-plane surface for
    the blade (surgeon's correction: a bridge, not a rod).
  - Female: click on the guide; the axis runs `embed` mm inside the boss's edge from the clicked
    surface, perpendicular to the plane (osteotomy plane moved with the guide if it followed the
    segment). Boss (Union) and conical bore (Difference) below the plane; the boss's top is exactly
    in the plane: the male's shoulder rests on it, so the axial stop is the osteotomy plane (and the
    guide's cut edge, flush with the plane, trims nothing of it). The tip stays 0.3 mm short of the
    bore's bottom: one stop only.
  - Male: "Ajouter les pins mâles" puts a pin (bore minus 0.25 mm radial clearance) in every female,
    shoulder and back above the plane, unioned to the chosen cap (Manifold solver). 0.10 mm printed
    too tight on the models (surgeon, 2026-11-07); 0.25 mm is to be confirmed by a print.
  - Arm: one click on the cap per pin; a tube leaves the cap at 90 degrees to its surface and
    arrives on the pin's back along its axis, joined by a cubic Bezier (handles a third of the
    distance), "like plugging in a cable". Warns when the bend is tighter than the tube's radius.
  - Bone rest, "Appui osseux" (surgeon, 2026-11-08), beside "Bras depuis la chape": one click on the
    bone above the osteotomy; the closest arm gets a rectangular block as wide as the tube (Ø of the
    arm; 4 mm along it, BONE_REST_THICKNESS), from the arm straight down to the clicked point. Its foot
    is fitted to the bone surface ray by ray (every 0.25 mm), so the cap rests exactly on the bone
    that does not move (gap 0 by default, BONE_REST_GAP, TO TEST by printing). The whole footprint
    must stay 1 mm above the osteotomy plane (refused otherwise). United to the cap like the arm,
    rebuilt with it; the bone mesh is only read. One rest per arm: clicking again near it moves it.
  - Braces, "Relier les bras (renforts)" (surgeon, 2026-12-14), beside "Appui osseux": one click ties each
    arm to its neighbour (left to right along the reference frame) with a straight tube (Ø 4 mm,
    PIN_BRACE_DIAMETER, TO TEST by printing) at the same point along both arms (halfway from the cap by
    default, "Position sur les bras"). United to the cap like the arms, rebuilt with them (an arm added or
    a pin removed reties the neighbours); X in the pin settings removes them. A brace closer than 0.5 mm to
    the bone is reported (move it along the arms).
  - Reinforcement between two points, "Renfort entre deux points" (surgeon, 2026-12-17), in the same section:
    on the object being modified (any object), click the start, then the end; a straight tube joins them
    (Ø 8 mm by default, REINFORCE_DIAMETER, its own setting). Its ends flare out by 2 mm (REINFORCE_FILLET) and
    are pulled onto the surface like a magnet: the end ring lies on it, the rings before come closer smoothly, so
    the join is tangent, without a rim (like Meshmixer's Add Tube). United to the object (Boolean, Exact solver);
    the points are kept in the object's coordinates (it can be moved), rebuilt with the diameter; several in a
    row, right-click to finish; X in the pin settings removes one.
    Stays on the clicked surface (surgeon, 2026-12-17: it changed the lateral rim of both rami): the flare is
    projected along the clicked surface's normal onto the object's own mesh (not its closest point, which lay
    on the other side of a thin ramus), only onto faces turned like the clicked one (within 60°); past a rim a
    vertex keeps the tube's radius. The end closes at most 40 % of the thickness under the click deep (it went
    through a thin ramus at 4 mm). When the tube itself is wider than the surface left to a rim, a warning asks
    to click farther from the edge or reduce the diameter.
  - Every part is a generated closed mesh under a Boolean modifier: settings rebuild all parts;
    nothing is cut until Appliquer. Each connection is an Empty "Pin n" at its stop, trash to remove.
    Dimensions in params.py (PIN_*), all TO TEST by printing. Case1: build 0.14 s, cap Boolean 0.6 s.
- "Tourner autour de l'axe du curseur" (surgeon, 2026-11-01): rotates the active object about the 3D
  cursor's Z axis (the bone normal where the cursor was placed), through the cursor's point; X / Y
  switch to the cursor's other axes. E.g. turn a sleeve cylinder about its entry point on the bone.
- A working copy deleted from the viewport counts as gone (it used to crash the zone tools: the
  panel's pointer kept it in the file, outside the scene; surgeon, 2026-11-01).

### Cutting guide

- Bone-borne, built with Tool 1.
- Thickness about 10 mm along the saw's path, i.e. in the same plane as the osteotomy (Step 4), to guide the saw blade.
- About 3 mm thick elsewhere.
- The transition between the two thicknesses should be smooth.
- Drill-sleeve tubes: for each bicortical screw from Step 7, a tube is extruded from the cutting guide along the screw axis. Its inner diameter is the Step 7 cylinder (sleeve outer diameter + clearance), so it holds a drill sleeve. Tube length and outer diameter are adjustable per tube. Defaults: length 5 mm, outer diameter 7.5 mm (surgeon, 2026-11-04).
- Because the cutting guide moves with the chin segment, the tubes end up aligned with the planned screw paths once the positioning guide sets the segment in place.
- Done (2026-11-04, sleeves.py): the sleeve cylinders take the axis of a final screw (Step 7); click near
  the screw, the cylinder slides along its axis with the mouse, a click fixes it; the tube is united to
  the guide and the bore subtracted at once (live modifiers: arrows and diameter still adjust them).

### Tool 2: screw holes (to fix the guide itself)

- Separate from the bicortical screws of Step 7. These only hold the guide to the bone.
- Click a point on the guide to place a fixation screw hole.
- Holes accommodate the Synthes 1.85 mm screws. Hole diameter adjustable (default sized for 1.85 mm screws, exact clearance after test prints). Hole axis: TO DEFINE (perpendicular to the bone surface by default?).
- Hole diameter 2.05 mm (surgeon, 2026-12-07; was 2.0). The guide is held by Synthes 1.85 mm screws, not by the
  2.4 mm bicortical screws of Step 7 (confirmed by the surgeon, 2026-12-07).
- First version (2026-11-04): a click on the guide gives a hole of FIXATION_HOLE_DIAMETER (now 2.05 mm)
  through the guide along the surface normal there, subtracted last in the Mega Boolean.

### Tool 2b: irrigation holes (surgeon, 2026-11-08)

- On the finished guide: a channel so the irrigation water reaches the drill while the screw holes are
  drilled. Same gesture as the bicortical screws: click the start, click the end (any solid surface:
  guide, sleeve tube, bone; wireframe helpers are passed through), the cylinder follows the mouse
  between the clicks with its length. Esc takes the start back.
- Hole of IRRIGATION_DIAMETER (2.0 mm, TO TEST) reaching IRRIGATION_OVERSHOOT (1 mm) past both clicked
  ends, an adjustable workshop cylinder (arrows, typed diameter / length) subtracted last, with the
  fixation holes. Run the Mega Boolean again to apply it; crossing a pin or arm of the cap, it is
  subtracted from the cap too.

### Tool 3: text labels

- User draws a rectangle on the guide surface to define where a label goes.
- User types the text; the add-on scales it automatically to fit inside the rectangle (keeping proportions).
- Text follows the curved surface of the guide (projected / wrapped onto it), then is merged into the guide.
- Engraved (cut into the guide). Default depth 1 mm, adjustable.
- Safety check: engraving depth must leave enough wall underneath (e.g. 1 mm in a 3 mm area leaves 2 mm). Warn if the text would come too close to the inner (bone-facing) surface.
- Minimum letter height: warn if the rectangle forces very small letters (rule of thumb about 3 mm or more for legible prints; adjust after test prints).
- Blender building blocks: text object, converted to mesh, fitted to the rectangle's bounds, wrapped onto the surface (shrinkwrap), merged with a boolean.

### Positioning guide

- Separate object, tooth-borne (sits on the teeth from the intra-oral scan, Step 2).
- Has a "smart connection" that fits into the cutting guide.
- Role: positions the chin segment. The cutting guide stays screwed to the mobile chin segment and moves with it after the cut. The tooth-borne positioning guide then interlocks with the cutting guide and holds it, and therefore the segment, in the planned new position (from Step 5) until fixation.
- Design consequences:
  - The connection is designed with the cutting guide in its moved (post-movement) position, while the positioning guide sits on the teeth in their unchanged position.
  - The cutting guide needs fixation screws in the mobile segment (below the cut), so it travels with the chin.
  - Connection geometry should fit only one way (no ambiguity in position).

- Nuances: (add here)

## Step 9. Export

- Output: STL, one file per guide (cutting guide, positioning guide).
- Units: millimetres, in the patient's original coordinates (so the STL lines up with the source data in any other software).
- Pre-export checks, run automatically:
  - Mesh is closed and manifold (watertight), no holes or flipped faces, so it slices cleanly for printing.
  - All features are merged into each guide (drill-sleeve tubes, screw holes, engraved labels).
- File names: case ID + guide type (e.g. CASE01_cutting_guide.stl). Avoid patient names in file names.
- Print workspace (supports, slicing, .goo for the Elegoo printer): see docs/print_workspace.md (spec, not built yet).
- Nuances: (add here)

## Orthognathic extension: Le Fort I and mandibular osteotomies (done, 2026-11-18)

- Separate from the genioplasty plane. Panel "Ostéotomies orthognathiques" (ortho_osteotomy.py), like
  Dolphin 3D's osteotomy tool (surgeon's examples in "Photos exemples"):
  - Le Fort I: the surgeon clicks a few points on the bone where the cut passes, from the front (the view looks
    the way the saw goes: a line above the apices, from one zygomatic buttress to the other). Enter ends the line.
    It runs 30 mm past its end points laterally (surgeon, 2026-11-17: nothing lateral to the maxilla can be caught
    by accident; the buttress / zygoma often runs past the last point) and starts 15 mm in front of the line (the
    nasal spine sticks out). Points move with G; the sheet follows live.
  - Posterior stop (surgeon, 2026-11-17, replaces the blue back points and "Profondeur"): then one click each side
    at the pterygomaxillary junction ("Stop droit" / "Stop gauche", blue). The first plane (the line pushed along
    the saw's direction) is kept up to the plane through the two stops; there the cut goes down at 90 degrees
    (40 mm), so the segment comes without the pterygoid plates: a reliable posterior stop. "Séparer" is refused
    until both stops are placed; redrawing the line keeps them. Scan 1: distal maxilla 19.6 cm3 (20.5 with the
    old 65 mm depth, which brought pterygoid bone along), 3.6 s.
  - PTM as the stops (surgeon, 2026-12-04): when the PTM R / L landmarks (inferior tip of the pterygomaxillary
    fissure, cephalometric list) are placed, drawing the Le Fort line takes them as the two stops at once: the
    surgeon clicks the front line only. Only their position along the saw's direction counts, not their height.
    "Replacer" still moves a stop by hand. No AI tool finds the fissure yet (ALI's PF points are the greater
    palatine foramina; AMASSS has no pterygoid model): PTM is clicked, once, for the analysis and the cut.
  - BSSO (surgeon, 2026-11-17, second version; the closed curve was dropped). Side view: two blue clicks on the
    buccal cortex set the anterior vertical cut. A first plane goes from 10 mm outside the bone into it along the
    view, over the whole height of the bone, and stops automatically (surgeon, 2026-12-21: never into a tooth, as in
    surgery) 2 mm lateral to the lower teeth, measured in the cut's own plane (adjustable in the panel, value to be
    settled by tests), or at the nerve canal's depth if it comes first (the NERVE object: the first canal met going
    in, within 3 mm of the cut's plane). "Nerf" ignores the teeth. 6 mm if neither is found, flagged in the panel,
    which also gives the nearest tooth to the whole path. Then orange clicks posteriorly: the cut turns there (an acute angle to start with) and follows
    a smooth curve through them, keeping the same vertical direction, 6 mm past the last one so it exits the lingual
    cortex. At each point it spans the bone there + 5 mm above and below. Points move with G. Exact course not
    critical (surgeon): it must separate the segments, quickly. Scan 1 (blue points between the first and second
    molars, two orange points back into the ramus and out of its medial face): canal at 10.0 / 8.6 mm, body 24.4,
    proximal 13.5 and 12.1 cm3, 0.8 s.
  - "Séparer les segments": a copy of the bone minus the sheets (0.5 mm saw kerf) splits into the distal
    segment (Le Fort I maxilla; mandibular body, green, unlocked) and the proximal parts (skull; ramus +
    condyle each side, locked). Bones already apart in the segmentation (vertebrae) stay with the fixed part.
    "Coupe incomplète" when the sheet leaves a bridge of bone. The bone itself is only hidden ("Réunir").
  - Works on the closed shells of the Segmentation workspace (no inner cavities; fast Boolean) as well as
    on STL imports (exact Boolean if not closed).
  - Scan 1: Le Fort I distal 20.5 cm3, 3.7 s; mandible distal 29.9 cm3 + proximal 10.6 / 9.6 cm3, 0.5 s.

## Orthognathic extension: occlusion seating

- Goal: set the upper and lower arch scans (precise intra-oral STLs) against each other in the final
  post-operative occlusion, the most important goal of orthognathic surgery.
- Order: comes after the osteotomy design and separation tools for orthognathic surgery (Le Fort I,
  mandibular osteotomy such as BSSO). Without them, "bone that moves with the arch" can only be whole
  bones: the whole skull would follow the upper arch, and the condyles would follow the lower arch.
- Absolute constraint: the scans (and any CBCT mesh moving with them) are moved, never modified.
  Rigid displacement only; a shape check proves the mesh data is unchanged. Two deliberate,
  user-clicked exceptions on the scans only: "Canner la position dentaire initiale" (Step 2: rigid
  pose baked in, shape unchanged) and the border cleaning below (original borders kept).
- Typical bimaxillary order (surgeon, 2026-11-18): register each arch scan on the CBCT teeth, "Canner
  la position dentaire initiale", then this tab. The seating works on the dental STLs only and starts
  from that canned position zero, which every later "back to pre-op" returns to.
- One sequence for every case (surgeon, 2026-12-27): nobody has to know beforehand whether the case is segmental.
  1. Seat the upper arch **in one piece** (springs, "Asseoir l'occlusion", overlap map).
  2. Only if wanted: "Segmentaire : choisir les traits", on the arch where it was just seated. During the choice the
     lower arch turns see-through by itself (display only), the overlap map goes off and the springs are hidden;
     Enter / Esc gives the lower arch and the springs back. A button keeps it see-through by hand.
  3. "Séparer les segments": they start from the seated position ("Position de départ" returns there), so only the
     ones still off need placing (Asseoir, Selon la courbe, G / R).
  4. "Valider l'occlusion".
  The tools themselves are unchanged. Once split, the whole arch's springs are hidden and seating it is
  refused; "Recoller" goes back to it, springs included.
  Cuts can still be chosen before the seating (the panel advises against it): old cases open as before.
- First step (done, 2026-11-18), "Isoler et nettoyer les arcades", one button once both arches are chosen:
  - hides every other object in the scene, without exception (eye icon, nothing deleted; "Réafficher
    le reste" brings back exactly what was visible);
  - cleans both scans' borders: removes a 1 mm band along the open border, the sharp spikes left on
    it (tip under 60 degrees) and loose crumbs (under 2 % of the arch area). The scans stay open (open
    scans work well for the seating). Vertices kept never move; the teeth are far from the border. The
    original mesh is kept: "Bords d'origine" puts it back. Band, crumb size: redo panel, defaults in
    params.py. Real test arches: about 8 % of vertices removed, border edges 3000 -> 1900, 2.5 s each.
- Part 1 (done):
  - Top of the panel: choose which scan is the upper arch and which is the lower arch.
  - Each arch has a mobile block. Associating other objects with an arch (CBCT teeth, bone segment,
    nerve: "moves with the upper / lower arch") is kept in the code but removed from this panel: it
    belongs to a future tab, "Mouvement chx orthognathique".
  - Removing an object from a block puts it back at its pre-op position. "Back to pre-op" resets a block.
  - Pre-op ghost: semi-transparent linked duplicates (same mesh data) frozen at the pre-op position.
  - Warnings: an arch with associated objects but no teeth registration; a moved block when trying
    to register its scan.
- Pre-positioning the upper arch (done), before seating: "Flip and place above" turns the upper
  scan teeth down (about the front-back axis, incisors stay anterior) and places it 5 mm above the
  lower arch, centred; "Adjust by hand" unlocks it for G / R. This sets the scan's starting (pre-op)
  pose, not a surgical movement: "Back to pre-op" keeps it. Computed in the lower scan's frame, so it
  also works once the lower arch is registered onto the CBCT.
- Part 2 (done): virtual seating, modelled on IPS CaseDesigner (KLS Martin) virtual occlusion.
  - The final occlusion comes entirely from virtual seating in Blender (no scan of articulated models).
  - The upper arch (and its block) is seated onto the fixed lower arch (surgeon, 2026-11-09: always the
    upper onto the lower, segmental or not, it is more visual; it was the lower onto the upper before).
  - Gesture: click corresponding points on both arches, upper first (e.g. cusp tip), then lower (the
    fossa it sits in). 3 pairs or more, spread out (incisors + left and right molars). Each pair is a
    spring, drawn as a zig-zag (green < 0.6 mm, yellow < 2 mm, orange beyond) with its length listed.
  - "Seat": animated. Phase 1, the upper block glides to the best fit of the springs (works from any
    start, even a scan exported upside down). Phase 2, springs and magnet keep pulling and the teeth
    stop at the overlap limit of their zone. Last iterations on every vertex near the contacts, so a
    cusp tip is held too (within about 0.05 mm). Esc cancels and goes back. A warning says if it did
    not settle.
  - Overlap limits, two zones, set by the surgeon before seating (grinding is the surgeon's decision):
    - Anterior, canine to canine: 0 mm by default (no anterior grinding).
    - Posterior, premolars and molars: 0.2 mm by default. Less is better; usual grinding is around
      0.3-0.4 mm at most, rarely beyond 0.75 mm, on both arches.
    - The limits are real stops, not preferences: the guidance does not push past them. If springs ask
      for more, the spring stays longer instead. This includes the canine springs: the anterior limit
      wins over the Class I canine relation.
    - The number shown ignores lone spikes under 0.1 mm² (scan artefacts): the map can show a little more.
    - Zone: the two canine springs define it. Limit on the upper arch 3.5 mm behind the line of the
      canine tips (distal slope of the canine), on the lower arch the line of the canine / premolar
      embrasures. A contact is anterior if either of its two sides is. A white line shows the limit.
      Without both canine springs there is no anterior zone: the posterior limit applies to the whole
      arch, and the panel says so.
  - After any change to the occlusion, the final position stays exactly as it is, unless the surgeon
    clicks "Resume from here": the same seating without phase 1, from the current position, with
    sliding blocked (no translation across the arch or antero-posteriorly, no rotation about the
    occlusal axis: the midline and the Class stay where the surgeon put them, the arch only closes and
    tilts). Across the arch = the line of the lower canine points, else the block's X axis. Needs no
    minimum number of springs: fewer springs leave more to the occlusion and to the surgeon. Refused,
    with a message, when nothing can guide it (no active spring and the arches beyond the magnet's
    range).
  - Canine springs (right and left): the Class I canine relation matters more than the posterior
    relation. Upper canine cusp tip, then the lower canine / first premolar embrasure where it should
    rest. Each canine spring pulls "canine weight" times harder than another spring (3 by default),
    so the anterior contact is right antero-posteriorly, even if the posterior springs are then less
    well satisfied, within the anterior overlap limit (the limit wins). Drawn thicker; always listed first; redoing one replaces it.
  - Midline spring: one named spring, upper dental midline to lower dental midline, always listed after
    the canine springs. Ordinary weight (not the canine weight); redoing it replaces it.
  - "Springs" button at the top of the seating panel: one click hides (or shows) the points, the springs
    and the white lines that close the anterior zone, to see the teeth and the overlap map unobstructed.
    Display only: the springs stay active for the seating. Showing the overlap map (by hand or at the
    end of an animated seating) hides them automatically; hiding the map shows them again.
  - Magnet ("Seat the occlusion"): like pushing the two models together, it closes the gaps between
    the arches (within 3 mm) so stable contacts form, up to the overlap limits. Springs and magnet share the guidance: springs 70 % by default ("Springs' share"),
    magnet 30 %. The springs bring the key positions roughly; the occlusion itself finishes the seating.
  - Spring release (surgeon, 2026-11-09: "les ressorts, c'est juste pour les apporter macro au bon
    endroit"): a spring shorter than "Relâcher les ressorts sous" (3 mm by default, the magnet's range)
    pulls less and less, linearly down to 10 % at 0 mm, and what the springs lose goes to the magnet:
    the intercuspation sets the final position. 0 = springs always at full strength; no release with
    springs only (100 %). Test scans (truth = their raw occlusion), 6 springs all clicked 1 mm off in the
    same direction: error to the true occlusion 0.32 / 0.48 mm (+1 / -1 mm) without release, 0.24 / 0.25
    mm at 3 mm, and more contact (right / left 89 / 127 -> 123 / 180 mm²); seating about 26 s instead of 16.
  - Segmental surgery of the upper arch: removed (surgeon, 2026-11-17), to be redesigned from scratch. The whole-arch
    seating above is unchanged. New design direction (2026-11-19): seating on copies of the scans (occlusal
    set-up), see "segmental Le Fort, occlusal set-up and the maxillomandibular block" below.
  - Contacts may be as large as the dental anatomy allows: more contact area is better, no upper limit.
  - Stability: "stable tripod" when there is contact on the right, anterior and left (>= 1 mm² each).
    Anterior = the canine to canine zone above, so a premolar touching the distal slope of the upper
    canine counts as anterior; without both canine springs, a band of 15 mm each side of the midline.
  - Then fine-tune by hand (adjust the upper arch, G / R); the map refreshes when the movement stops.
  - What I need to see: overlap map on both arches, in bands: magenta > 1.0 mm, red 0.75-1.0, orange
    0.4-0.75, yellow 0-0.4 overlap; green contact (gap < 0.3 mm); light blue gap 0.3-1.0; grey > 1.0.
    Legend in the panel. Deepest overlap anterior and posterior in mm, each against its limit (warn
    > 0.4 mm "beyond usual grinding", alert > 0.75 mm "major grinding"), and contact area right /
    anterior / left (mm²).
- Next (to specify): movement of the maxillomandibular complex relative to the skull (Step 5), and
  intermediate / final splints.
- Future tab "Mouvement chx orthognathique", idea noted by the surgeon: control of the rotation point
  (pivot) of the maxillomandibular segment.
  - The pivot decides what stays put during a rotation: e.g. correct the pitch from the posterior or
    from the anterior (and vice versa).
  - A movable pivot with a gizmo in the viewport, repositioned at any time while working, before the
    transformation is locked. Example sequence: shift the maxilla laterally; put the pivot on the
    midline and work the yaw there; once the lateral centring is right, move the pivot posteriorly
    to control the pitch (superior / inferior) of the posterior maxilla.
  - Moving the pivot never moves the segment; the numbers stay expressed in the reference frame.
  - Ideas to confirm: snap the pivot to landmarks (upper incisor midpoint, PNS, molars, condyles),
    show the pivot's position in clinical terms.
- Troubleshooting:
  - Open scan meshes: faces on the open border are ignored by the contact test (the inside/outside
    sign means nothing there). Case1 scans checked: normals point outward (99.8 %).
  - Upper and lower scans may each come in the scanner's own frame (Case1: both sit on z = 0, one
    inside the other). The point-fit phase handles any start; register the upper arch first anyway,
    otherwise the lower arch (and its bone) is seated in scanner coordinates (warning in the panel).
  - Points nearly on one line are refused (rotation about that line undetermined).
  - Overlap > 3 mm usually means inverted normals or a scan border, not real overlap (hint shown).
  - Lone spiky vertices: max overlap is the depth reached over at least 0.1 mm², not a single vertex.
  - Points whose closest point is on an edge of the other mesh count as outside (the face normal
    says nothing about the sign there). Case1 had one such vertex reading 3.8 mm.
  - Orthodontic brackets and wires create false contacts; gingiva can overlap.
- Nuances: (add here)

## Orthognathic extension: Le Fort I movement (surgeon, 2026-11-19)

- Same principle as the genioplasty movement (kept exactly as it is), applied to the Le Fort I. The surgeon
  controls the Le Fort precisely; the mandible (BSSO distal segment) does **not** get its own controls: it
  will follow the occlusion. What the user will see move is the maxillomandibular block, all together:
  Le Fort, upper teeth, mandible distal segment, lower teeth (CBCT, crowns from the scan). First step (done):
  the Le Fort and the upper teeth only.
- New landmarks (Landmarks panel, group "Maxilla and occlusion"): ANS, PNS, point A, point B, upper incisor
  midline, lower incisor midline, upper premolar cusp right and left (buccal cusp tips, posterior points of
  the occlusal plane).
- Panel "Mouvement du Le Fort" (OMFS tab, after "Ostéotomies orthognathiques"; ortho_movement.py):
  - "Préparer le mouvement du Le Fort" once the Le Fort is separated and the reference frame built: the pre-op
    pose is stored; the upper teeth move with it (found automatically: TEETH objects with at least 15 % of their
    vertices within 2 mm of the Le Fort, i.e. roots in the maxilla; plus the scans registered on them). The
    list "Bougent ensemble" can be edited (add the selection, remove one: it goes back to pre-op). An object
    already in an occlusion block (parented) can't follow: one object, one mover.
  - Six numbers on the reference frame (Frankfort, midsagittal, coronal): advance / up / left (mm, net
    translation of the pivot), pitch / roll / yaw. Pivot: upper incisor midline (default), ANS, A, PNS or the
    segment centre. Same drag handles as the genioplasty ("Poignées sur ce segment" moves them here);
    typing and dragging stay in sync; "Retour préop" is exact for the segment and every follower.
  - Live table of each point's net movement (total, advance, up, left): ANS, A, upper incisor midline, PNS.
    In the view: magenta line from the pre-op point and a compact box per point. The premolar cusps are not
    followed (surgeon, 2026-11-19: their movement doesn't matter): they only make the occlusal plane.
  - Occlusal plane (upper incisor midline + both premolar cusps), drawn in cyan where the movement takes it
    (hidden with "Étiquettes dans la vue", or alone with its eye icon);
    its angle to Frankfort before -> after: sagittal (+ = down towards the front) and cant (+ = left side
    higher). With pitch and roll together the angles combine (Euler order X, Y, Z), as for the genioplasty.
  - Additive (surgeon, 2026-11-19): e.g. 10 mm advance and 2 degrees of pitch about point A, then pivot on PNS
    and correct the pitch: nothing restarts from zero. Changing the pivot never moves anything (the translation
    is rewritten as the new pivot's displacement, the rotations are kept); the next change turns about PNS where
    it is now (tested). Nuance: the three rotations are Euler angles (pitch first, then roll, then yaw), so with
    a yaw (or roll) already there, a pitch correction turns about the maxilla's own transverse axis, off the
    frame's by the yaw angle (5 degrees of yaw: axis 5 degrees off).
  - Panel "Céphalométrie du plan" (OMFS tab, after "Mouvement du Le Fort"; cephalometry.py; surgeon,
    2026-12-04, model: the "Surgical Plan: Cephalometric Analyses" page of a ProPlan CMF report). Short term the
    only analysis; more complex analyses in a later version. Live, from the landmarks placed before the movement:
    - SNA, SNB, ANB and the maxillary occlusal plane, pre-op / planned / delta. Angles in profile (projected on
      the midsagittal plane), as on a lateral cephalogram. ANB = SNA - SNB keeps its sign (surgeon, 2026-12-04; negative = class III;
      ProPlan prints it unsigned). Occlusal plane = the one above (upper incisor midline + premolar cusps) against
      Frankfort, + = down towards the front.
    - Displacement of each point placed, G / D, Ant / Post, Haut / Bas (mm, reference frame): maxilla A, ANS,
      upper incisor midline, first molars 16 / 26, PNS; mandible B, pogonion, menton, lower incisor midline,
      first molars 46 / 36, measured from its position at the time of the CT.
    - The maxilla's points follow the Le Fort distal segment, the mandible's the mandibular distal segment
      (BSSO), S and N never move. The movement is read from the segment itself (now against its pre-op matrix),
      so the numbers stay right when the maxillomandibular block moves the segments.
    - Live table at the bottom right of the 3D view (surgeon, 2026-12-20; cephalometry_table.py): SNA, SNB, ANB,
      occlusal plane and cant, pre-op / planned / delta, redrawn during the drag. "Tableau dans la vue" hides it.
    - Once the Le Fort is cut into bony segments, each maxillary landmark goes with its segment (surgeon,
      2026-12-20): the upper incisor midline with the anterior one, the teeth points with the nearest.
      ANS, A and PNS are tied to no piece (surgeon, 2026-12-21): 0 mm until the Le Fort moves, then exactly its
      movement. Occlusal plane and cant may differ at Le Fort 0 (the cusps follow the set-up): accepted. The movement
      handles stay those of the whole Le Fort, and of the block when the mandible is in occlusion.
    - To check with the surgeon: ProPlan's occlusal-plane reference (our 2.0-type values are against Frankfort).
  - Placeholder (inactive): "Générer le bloc maxillomandibulaire à partir de l'occlusion". To design with the
    surgeon: how the planned occlusion is made, then the mandible follows the maxilla in it.
    Surgeon's answers (2026-11-19):
    - Source of the final occlusion: most often the existing seating (springs, overlap map); importing an
      occlusion must also be possible. Expect adjustments once the segmentations are brought in.
    - The block: the upper / lower relation found on the scans by the seating gives the mandible's position
      relative to the maxilla; when the Le Fort moves, the mandible distal segment and the lower teeth follow
      it in that relation (confirmed as described). How: by the teeth, see the design section below.
    - Autorotation (done 2026-12-21, condyle.py; for mandible-first or maxilla-first surgery and the intermediate splint: one jaw
      back at its pre-op position, the other at its final one): opening / closing the vertical dimension (DVO)
      about a condylar hinge axis, through the posterior-superior points of both condyles.
- Code: the six-number movement is the genioplasty's (movement.py), with a preset per segment type (GENIO,
  LEFORT, BSSO: tracked points, pivots, axes) and followers (objects carried rigidly by a segment's movement,
  each with its own pre-op pose). "Réunir" / re-separating puts the followers back first; re-separating keeps
  the planned movement.

## Orthognathic extension: segmental Le Fort, occlusal set-up and the maxillomandibular block (design, surgeon 2026-11-19, not coded yet)

- Principle: as in real life, the occlusion is a relation between the **teeth** (the cusps together), not a
  movement remembered as a matrix. Each bony piece finds its position by bringing its own teeth onto their
  place in the occlusion. Works the same for 1 or N maxillary segments (most often 2 or 3, up to 5-7).
  (Supersedes the first proposal, one matrix S "upper onto lower": meaningless once the Le Fort is in pieces.)
- Why it can be exact: the CBCT teeth crowns are the scan's own triangles at position zero ("Modifier la
  géométrie des dents CBCT", exact crowns), so every crown vertex has an exact twin in a copy of the scan.
  Bringing a segment's teeth onto the set-up is a fit on thousands of known point pairs (Kabsch, like the
  registration's point pairs), not an ICP: error zero as long as the set-up only moved the copies.
- Order of the work:
  1. Teeth registration: register each arch scan, "Canner la position dentaire initiale", "Modifier la
     géométrie des dents CBCT".
  2. Occlusal set-up ("montage occlusal"): the occlusion seating (same tools as today: springs, overlap map)
     works on **copies** of the scans; the scans and the planning objects are never touched. Segmental case:
     the copy of the upper arch is cut into segments that seat separately onto the lower; **the seating
     decides** how many segments and where (upstream of drawing and mobilising the Le Fort).
     Other source: import an occlusion (two STL already articulated, e.g. models mounted by hand), each
     registered rigidly onto its arch: the same kind of set-up.
     Segmental, step 1 (done, 2026-11-19; occlusion_segments.py): "Segmentaire : choisir les traits" in the
     seating panel. A copy of the upper arch scan ("(montage)") takes its place in the upper block, where the arch
     was seated (since 2026-12-27 the cuts come after the seating in one piece); the scan is hidden, never cut. On it:
     - a palatal midline cut, always there (dark red): from behind the palate to just behind the central
       incisors (never between them), so every cut between two teeth ends on it;
     - between every two teeth, a candidate cut (black, dashed), found automatically: in thin slabs across the
       arch, the surface points facing along the arch (the proximal walls) peak at each contact, on the scan's
       crowns and on the CBCT teeth (crowns and root trunks, at their pre-op place). Patient's scan: one peak
       per contact, every 7-10.5 mm (plus one extra in a molar, simply not clicked). Each candidate is a plane
       through the contact, across the arch, **centred between the two roots** (surgeon): at levels 5-15 mm
       towards the apices, the middle of the gap between the two facing root surfaces (CBCT); the plane keeps
       through the crown contact and follows those middles (without readable roots: the bisector of the two
       teeth's long axes). Then a palatal piece, upright, to the midline cut. Drawn as its exact section of
       the scan;
     - hovering highlights a cut (yellow) with the narrowest gap between the roots along it (mm); clicking
       chooses it (orange), clicking again removes it; the segments are tinted and numbered live, from the
       patient's right to left. Between the centrals: the midline cut carried to the front (two halves).
     - Zero thickness (surgeon): the arch is split exactly at the junction, no kerf, so the dental dimensions
       stay. A kerf only comes when the cut is carried onto the bone.
     Next: the seating of the segments on the lower arch (surgeon's instructions to come).
     Noted for later (surgeon, 2026-11-19): draw automatically a curve through all the contact points of the arch
     (the contact curve). Its shape may change during the seating, but it can **never get shorter** after the
     final seating: a shorter contact curve would mean less tooth mass (teeth overlapping), which is impossible.
     A constraint / check for the segmental seating.
     Proposal, work in progress (surgeon, 2026-11-19): when only one segment is left to place and the others are
     roughly in place, a button places it both in a logical occlusal position and so that the contact curve
     stays as continuous as before: its shape may change, but no awkward break (e.g. a fragment much too high
     or too low against the rest of the occlusal plane): the soft tissues can't absorb such a step in the bone.
     Idea for the maths: each chosen cut splits a contact point in two copies, one on each neighbouring
     segment; continuity = the two copies stay together (above all along the occlusal axis), next to the
     occlusal magnet and the overlap limits; the curve's length can't shrink (the copies can't overlap).
     Segmental, step 2 (done, 2026-11-19; occlusion_segments.split, occlusion_segment_seat.py), surgeon's go:
     - "Séparer les segments": the copy is cut along the chosen cuts and the midline with **zero thickness** (each
       edge between two segments gets a vertex exactly on the cut's sheet, the faces are split there, nothing
       removed): one object per segment ("Segment 1"... from the patient's right), origin at its centre. Patient:
       3 segments, area 5552.12 mm² before and after, 0.7 s. "Recoller" goes back to the whole copy.
     - Each chosen cut's contact point is kept on both neighbouring segments (two copies): the contact curve.
     - Posterior segments first: "Sélectionner", G / R to bring it close, then "Asseoir": the whole-arch seating
       solver (magnet, overlap limit: anterior for the anterior segment, posterior otherwise) with the segment as
       its own block, the lower arch fixed.
     - "Tenue de l'angulation" per segment, a rotational spring towards the angle the surgeon gave it (surgeon:
       **70 %** by default, **100 %** for the anterior segment, the incisors' angulation): 100 % = translations
       only, the angle exactly as given; at 70 % the patient's posterior segments turned 0.8 degrees (stiffness
       calibrated on them; 4.9 degrees before calibration); 0 % = free. The degrees turned are shown.
     - Anterior segment, two options, usable one after the other (surgeon): "Selon la courbe" (springs from its
       contact copies to its neighbours' + magnet: a logical position along the curve, still in occlusion) and
       G / R by hand then "Asseoir" with its 100 % hold. Patient (posterior segments seated first): in occlusion
       after "Selon la courbe" (70 points within 0.1 mm of the lower arch, no overlap); its contact copies 2.5 /
       2.3 mm -> 2.2 / 1.6 mm from the neighbours': translation only at 100 %, while the two posterior segments
       went down unevenly (4.6 / 1.7 mm, the CBCT was taken slightly open): a little roll by hand (R) closes it.
     - Neighbouring segments are obstacles (surgeon, 2026-12-20: segment 1 drove 0.75 mm into the canine of its
       neighbour, the solver only knew the lower arch; "Selon la courbe" left a small overlap too): "Asseoir" and
       "Selon la courbe" let a segment touch its neighbours, enter them by 0.1 mm at most (SEG_NEIGHBOUR_OVERLAP:
       teeth cut at their contact slide on each other). A segment already inside a neighbour is first moved
       straight out (translation along the neighbour's normals), then seated; the seating is started again while
       it still moves (against neighbours a step can stop it early).
     - Not yet: the contact curve's length check; the overlap map per segment.
  Roadmap to the end of the bimaxillary plan (surgeon, 2026-11-19, in order):
  1. Test the segmental seating on the patient and work on the occlusion function.
  2. Carry the interdental cuts of the set-up onto the Le Fort bone (bony segments, with a kerf this time),
     so each bony segment moves with its teeth.
  3. Movements of the maxillomandibular block (the Le Fort as the anchor, the rest placed by the teeth).
  4. Proximal segments (ramus + condyle): all kinds of movements with the condyle as the axis of rotation, to
     check how the fragments fit; find the final maxillomandibular position this way. Second-to-last step.
  5. Last step: bring one of the two arches back to its pre-op position to make the intermediate surgical
     splint (with autorotation about the condylar axis, see above).
  3. Osteotomies: the Le Fort is drawn and separated; segmental case, bony cuts reproduce the segmentation of
     the set-up (a line between the same teeth), so each bony segment carries exactly the teeth of one set-up
     segment and bone and teeth move as one homogeneous piece (e.g. the posterior left segment: its bone and
     its teeth together).
  4. Le Fort movement: the **anchor** is the segment piloted in the panel, always the Le Fort. Segmental
     case: the segment closest to the midline (usually the anterior one) is the anchor and gives the point
     that doesn't move. Before moving, a first modification reproduces the set-up's segmentation on the bone:
     the other maxillary segments take, relative to the anchor, the place their teeth have in the set-up.
  5. Placement by the teeth, live: the whole set-up is placed onto the anchor (its teeth, in the set-up, onto
     the anchor's teeth where the movement takes them); every other piece goes where its teeth coincide with
     theirs in the set-up: the other maxillary segments, and the mandible distal segment with the lower teeth
     (the "maxillomandibular block"). Recomputed whenever the anchor moves; the matrices are never stored,
     always recomputed from the teeth.
  6. The mandible has no controls of its own: it follows the occlusion. The proximal segments (ramus +
     condyle) stay put.
  7. Done (2026-12-21, condyle.py): autorotation about the condylar hinge axis (posterior-superior points of both condyles), opening /
     closing the vertical dimension, for maxilla-first / mandible-first surgery and the intermediate splint.

## Next: "Snapper la mandibule sur le maxillaire en fonction de l'occlusion" (surgeon, 2026-12-17, to design)

Goal: once the Le Fort I has moved, one button places the mandible (BSSO distal segment + lower teeth / lower
impression) onto the maxilla in the planned occlusion, the proximal segments (ramus + condyle) staying put, and
lets the mandible rotate about the condyles. It builds on what exists, nothing is redone:
- Occlusion relation: the seating (occlusion.py / occlusion_seating.py: arches, springs, magnet, overlap map,
  pre-op ghost) already finds the upper / lower relation on the impressions; the final splint (splint.py) already
  sits between the two arches in that relation. Surgeon's idea: an object that is the **medium between upper and
  lower**, like the surgical splint in the operating room, carries the occlusion; how exactly is still open (see
  questions).
- Condylar rotation point: the AI hinge-axis landmarks HA_R / HA_L (between the condylar poles, landmarks.py)
  give the axis; clicked on the slices if the AI is off. Used for the mandible's rotation (autorotation, already
  noted above: opening / closing the vertical dimension) and to check where the condyles go.
- Pieces already there: the BSSO split into distal and proximal segments (ortho_osteotomy.py), the Le Fort
  movement and its followers (ortho_movement.py, movement.py), live cephalometry (cephalometry.py).
- Steps planned, in order:
  1. A rotation about the condylar hinge axis for the mandible (distal segment, its teeth and impression), in
     degrees, with the incisor opening shown; the proximal segments follow it only in this pure rotation.
     *(done 2026-12-21: panel "Rotation condylienne", condyle.py: the axis HA_R - HA_L is stored at "Préparer"
     (a landmark moved later changes nothing until "Reprendre l'axe"); opening (+) / closing from -15 to 30°,
     applied on top of the planned positions, so 0° gives them back exactly. Each proximal segment also turns
     about its own condyle (pitch / roll / yaw, rings only, no sliding). The table and the cephalometry show the
     opened mandible, and say so in the title.)*
  2. The occlusion record: the upper / lower relation saved from the seating (or carried by the medium object),
     kept relative to the upper teeth so it follows the Le Fort. *(done 2026-12-20: "Valider l'occlusion",
     occlusion_record.py: every relation taken relative to the anterior upper segment (mean of both halves when
     the centrals are split), which stays at its pre-op place at Le Fort position 0; the bony segments
     (bony_segments.py, children of the Le Fort) are placed around it as the set-up has them.)*
  3. The button: the mandible distal segment and the lower teeth go to where their teeth meet the upper teeth in
     that relation, wherever the Le Fort now is; recomputed when the Le Fort moves (as in "placement by the teeth"
     above), never a stored matrix. *(done 2026-12-20: "Mandibule en occlusion sur le Le Fort" in "Mouvement du
     Le Fort", mandible_snap.py: movement = Le Fort movement @ validated relation, redone after every Le Fort
     movement, the mandible's handles locked; "Détacher" releases it)*
  4. Checks after the snap: gap / overlap between distal and proximal segments at each BSSO, condyle displacement,
     cephalometry (SNB, ANB) and the intermediate splint (one jaw back at pre-op, autorotation).
- Surgeon's answers (2026-12-20):
  - Medium (decided 2026-12-20): "Valider l'occlusion" at the end of the seating saves the upper / lower relation
    as data on the upper impression (no new object, invisible like the pre-op poses); the snap uses it; the final
    splint is made from it (the splint materialises the validated occlusion, it is not the source of the
    computation: it is built from the occlusion and carries its clearance, holes, text...).
  - No hand adjustment of the mandible after the snap: only by moving the Le Fort by hand. But the proximal
    segments must be movable, rotating about an axis at the condyle (done 2026-12-21, condyle.py).
  - Default order: **mandible first**. Once both jaws are in their final position, the intermediate splint is
    made between the operated mandible and the Le Fort brought back to its pre-op position (the mandible is not
    touched). Before that, the mandible may be opened / closed about the condylar axis: its final position is
    exact in 3D but lies on an arc (rotation at the condyles), so the intermediate splint can be made from many
    positions along it; anatomically only a range of under ~30° is usable (no overlap between the arches, the
    cusps not too far apart at the intermediate occlusion).
    *(done 2026-12-21: "Splint intermédiaire", intermediate.py. "Préparer" shows the whole upper arch at pre-op
    and the lower arch on the operated mandible, from the impressions, another dental STL or the plan's teeth;
    the opening slider, "Fermer au premier contact" (closes from the maximum opening to the first tooth contact)
    and "Mesurer l'écart"; then the splint tool as usual; "Retour au plan" gives the plan back as it was. An
    impression that is not on the CBCT teeth is refused. Maxilla first and the grooves at the segmental
    osteotomy lines are not made yet.)*

## Object creator: Splint / Chape

- Goal: a thin occlusal splint (intermediate or final) between the two arch scans in their planned
  positions, or a cap (chape) on one arch. Example the surgeon showed: "Teeth impression: up to
  brackets", "Buccal contour: thin".
- Holes where the teeth touch are accepted (surgeon, 2026-10-31): no need to open the bite.
- Arches (surgeon, 2026-12-21: "soit des STL dentaire ou les dents utilisées dans la scène"), the same for the final
  splint, the intermediate splint and the chape *(done)*: any surface of the scene, a dental STL imported on the spot
  (raw coordinates: it must already be in place), or the plan's CBCT teeth ("Dents du haut / du bas de la scène").
  An arch cut into segments (upper teeth cut with the Le Fort, set-up segments) counts as one arch: all its pieces,
  where they are now. Coverage points belong to the arch they were clicked on.
- Method (chosen over extracting tooth zones, which follows undercuts and makes one shell per arch):
  a blank swept along an arch curve, then the tooth imprints by projection along the insertion axis
  (no undercuts by construction, open scans are fine), 0.10 mm clearance.
- Splint (Intermédiaire / Finale), reworked (surgeon, 2026-11-13, from photos of companies' splints:
  a smooth round U of nearly constant width, smooth walls, shallow imprints, 4.6 to 5 mm thick for a
  final; "the chape tool is basically perfect" and stays as below):
  1. Coverage points *(done)*: "Placer / glisser les points". One click on the **buccal surface** of the
     teeth where the splint must stop covering them, upper and lower (a few per side, one in front);
     click-drag a point to slide it on its tooth; Backspace removes the last. Each point is an Empty, child
     of its arch (it follows the arch's movement). At least one upper and one lower. Drawn as solid blue
     balls joined along the teeth by an olive tube, the buccal limit (surgeon, 2026-12-27, from a picture);
     what the teeth hide stays faintly visible. The tube stops at the last point, the splint goes further (3.).
  2. Two smooth surfaces, no thickness: the top one through the upper points, the bottom one through the
     lower points, interpolated along the arch (smoothed over 6 mm, flat past the end points), across
     the arch perpendicular to the insertion axis (one buccal point per spot decides both sides).
  3. Outline, automatic (no curve to click): the crowns between the two surfaces, seen along the
     insertion axis, give a centre line (median distance in 2-degree sectors from the middle of the
     crowns, smoothed, then moved station by station to the middle of the crowns across it, 3 passes).
     Ends (surgeon, 2026-11-13: "très flush avec la dernière surface dentaire, pas grave si c'est plus
     court"): each end stops flush with the last tooth of the shorter arch on that side, its crown
     points within 1.0 mm of the bite (wider bands took the tuberosity / retromolar gingiva: a flange
     past the last upper molar). It may trim a little of that molar's distal surface.
     The coverage points also set the length (surgeon, 2026-12-14): each end goes at least 4 mm past the most
     distal coverage point of its side (to that tooth's distal surface), never past the crowns. Needed when the
     bite at the molars sits above or below the bite in front (curve of Spee, tilted plane, teeth apart on the
     CBCT): the 1.0 mm band around one mean bite height then kept only the front teeth, and a final splint
     ended at the canines (37 mm; 104 mm with this rule, same case).
     Buccal / lingual: the crowns' envelope plus 0.9 mm buccal / 3.7 mm lingual (surgeon's defaults,
     2026-11-13; more buccal for a segmental splint, later), a running maximum then smoothing over 9 mm
     ("Rondeur du contour"): round like the companies', never inside the clearances. Rounded rim 0.4 mm
     (its own setting; the cap keeps 1 mm).
  4. Then the block between the surfaces, the cusps hollowed out by the same imprint, rounded rim, solid,
     wire holes and text as before. Where the teeth meet on the outline a 0.1 mm rim stays (a contact
     hole never cuts the wall); only real holes are welded (a contact one vertex wide used to leave
     edges shared by four faces), and where two holes come within one edge of each other the vertices
     there are kept apart and the holes opened again, until the mesh is closed.
  - Test scans in their final occlusion, 7 + 7 points at 3.5 mm from the bite, new defaults: blank 1.0 s,
    solid 1.3 s, closed; width 11.4 to 17.9 mm, 111 mm long, ends flush; contacts (holes) 116 mm².
  - Later (surgeon): vertical grooves on the buccal wall at the segmental osteotomy lines ("espaces pour
    segmentaire").
- Chape (cap), unchanged. Steps:
  1. Arch curve *(done)*: type (Intermédiaire / Finale / Chape) and arches (default: those of the
     occlusion seating). "Cliquer les points": 5 to 7 clicks on the occlusal surfaces, from the last
     molar on one side to the other through the incisors; Backspace removes the last one. For a
     splint, each click is moved halfway between the lower and upper occlusal surfaces on the vertical
     (reference frame up), so the curve runs through the middle of the bite. Bezier curve with
     automatic handles: passes through every point. Drawn like the splint's limit: blue balls, olive tube, lifted
     onto the cusps it goes through (display only).
     "Modifier": Edit Mode on the curve with snapping onto the surfaces (G, X, Tab).
  2. Parametric blank *(done)*: a closed slab along the curve, ending with it (no distal extension:
     surgeon, 2026-10-31; where the curve stops, the splint stops). Width measured on the scans every
     1 mm of curve (both arches together), only in the crown band the splint covers (no palate, no
     gingiva): the most lingual and most buccal crown points, smoothed over 3 mm, plus the margins
     (surgeon's defaults: 1.5 mm lingual, 1.5 mm buccal, separate so a segmental splint can get more
     buccal only). Height: depth above and below the middle of the bite (splint: 3 mm each, the "up
     to brackets" setting); a cap sits on the occlusal curve, 3 mm above and 0.8 mm down onto the
     teeth by default. Top and bottom are fine grids (0.1 mm by default, down to 0.05 mm: the scans have ~0.15 mm
     between vertices, so finer copies nothing more; case1 cap: 0.3 mm 0.05 s, 0.1 mm 0.2 s, 0.05 mm 0.8 s) in vertex groups Top / Bottom, for the
     projection. Margins update live; a changed curve or arch shows "mettre à jour". Case1 lower
     arch: 0.04 s.
  3. Tooth imprints by projection *(done)*: "Empreinte des dents" presses the top face onto the
     upper arch and the bottom face onto the lower arch (a cap: only the face on its arch; a cap on
     the upper arch hangs under it) along the insertion axis (reference frame up). Each vertex goes
     to the first tooth surface met coming from the other arch, so where a crown bulges the splint
     stops at its widest point: undercuts blocked out, the splint goes on and off. Where no tooth is
     met within the depth (margins), the face stays flat. Clearance 0.10 mm in every direction: a
     ball rolled over the tooth height field (dilation), sideways by max(clearance, resolution) so
     the step off a vertical wall lands outside the tooth. (A first version lifted vertices on
     steep walls by clearance / cos(slope): spikes, and faces cutting the incisors' labial corner;
     surgeon spotted it on case1, 2026-11-01.) Where the arches leave no
     room, top and bottom meet (zero thickness, shown as "Contacts (trous)" in mm2): real holes cut
     at step 4. Panel shows the thinnest point outside the contacts. Live with the other settings;
     case1 lower cap: 0.08 s, thinnest 0.73 mm over the highest cusps.
  4. Solid object *(done)*: "Solidifier en un objet" freezes the blank into its own object
     ("Chape (solide)", "Finale (solide)", ...): the settings no longer change it, so it can be
     sculpted, polished, engraved, exported. Where top and bottom met (contacts) the faces are removed
     and the top / bottom vertices welded: real holes, the mesh stays closed. Text already put on the
     blank comes along (its Boolean modifiers are copied). The blank stays, hidden ("Montrer le bloc
     paramétrique"); each solidify makes a new object, older ones are never deleted. Panel lists the
     solids, closed or with how many open edges. Case1 cap at 0.05 mm: 0.4 s, closed.
  5. Text and checks *(done)*, on the blank or on a solid (the active one, else the latest solid).
     Placement chosen over painting a region or drawing a curve (proposed to the surgeon,
     2026-11-01): two clicks on the surface, where the text starts and where it ends, give place,
     reading direction and length in one gesture; the letters fill the space between the clicks up
     to a maximum height (3 mm) and read from the outside, left to right from the first click.
     Engraved (default, 0.5 mm) or embossed. The letters are laid on the surface along the line of
     sight (they follow its curve) and made into a closed cutter shown as a wireframe; a Boolean
     modifier (Manifold solver) subtracts or adds it, so the splint mesh is untouched until export.
     Select a text's wireframe to change its words, mode, height or depth live; trash to remove.
     Text on the blank follows every rebuild and comes along when solidifying. Warnings: text
     running off the surface, letters under 2 mm. "Vérifier": closed mesh with the text applied,
     volume, thinnest point, material left under each engraving (>= 0.5 mm). "Exporter STL": the
     text applied, original patient coordinates, 1 unit = 1 mm. Case1 cap: placing 1.2 s,
     Boolean 0.6 s.
- Options (surgeon, 2026-11-08: "rebords arrondis et trous au niveau des segments interdentaires pour
  accommoder un fil d'ostéosynthèse"):
  - Rounded rim *(done)*: "Arrondi des bords" in the blank, 1 mm radius by default, 0 = sharp. Near the
    outline (both sides and both ends) the flat top comes down and the flat bottom comes up along a
    quarter circle, meeting the wall tangentially; imprints deeper than that are kept. Radius capped
    below half the thickness. Live, like the margins.
  - Wire holes *(done)*: "Placer des trous", on the blank or a solid. Click on the splint: a hole drops
    there; it follows the mouse; click again to fix it; again for the next. Esc removes the one moving,
    right-click / Enter ends. Diameter 1.5 mm by default ("Diamètre", all holes follow). Each hole is a
    cylinder along the insertion axis, through the whole splint (1 mm past each face). All holes sit in
    one collection subtracted by a single Boolean modifier ("Trous pour fil"), so the splint mesh is
    untouched until export, and a hole on the blank comes along when solidifying.
  - Constraint, the most important: a hole never touches the tooth imprints, upper or lower. Only in the
    buccal flange: buccal of the arch curve (a lingual click is refused), at least 0.5 mm of material
    from every tooth of either arch (across the insertion axis, over the splint's height), and 0.5 mm
    inside the outline. Dragged onto the teeth, the hole is pushed buccally until clear; if the flange
    is too narrow it turns red and cannot be fixed (widen the buccal margin). Green while it can be fixed.
  - Opening relief *(done 2026-12-21)*: "Alléger pour l'ouverture", on the solid splint, final or intermediate. Wired
    to the upper teeth, the splint must let the lower teeth out when the jaw opens; they go down and back along the
    condyles' arc and catch on the lingual walls of their imprints. The opening is simulated about the hinge axis
    (12° by steps of 0.1°) from where the lower teeth are, and the underside is raised only where they catch. Margin
    0.3 mm once open, adjustable; none in occlusion, reached at 2° of opening, so the closed imprint keeps its fit.
    At least 0.3 mm of splint is left; what becomes thinner than 0.8 mm is drawn in red with a warning (the rest of
    the relieved zone in orange). On a copy ("... allégée"), the original kept, hidden; run again, it starts from the
    original. Wire holes and texts are kept. Refused when the lower teeth are not in the splint's imprints.
    Limit: a pure hinge rotation, the condyles' forward glide is not simulated.
- Nuances: (add here)

## Model base: "Création de modèle (base)"

Surgeon's request (2026-11-03): reproduce, automated, what was done by hand on case1: open arch scans
closed into printable dental models. Most important: the teeth (the dental segment) stay untouched.

- What it does (model_base.py), on a copy, the scan itself is only read:
  - no vertex of the scan ever moves: faces are only removed (loose scraps, the ragged fringe along
    the open border, whatever lies beyond the base plane) and added (small hole patches, wall, base);
  - teeth zone, never trimmed: every vertex less than 8 mm (MODEL_TEETH_BAND) below the cusp tips
    within 6 mm around it (seen from above); only points within 6 mm of the highest one count as
    cusp tips, so the palate or the vestibule far from the teeth is not protected by itself;
  - if trimming the fringe would cut a protected part off (it would be thrown away as a scrap), the
    fringe joining it is put back; at a bow-tie (two runs of border touching at one vertex) the border
    is followed by turning around the vertex, nothing is removed or split;
  - a wall drops from the open border along the occlusal axis to a flat base; only the base outline
    is smoothed (its own new vertices).
  - the flat base is filled by a constrained Delaunay triangulation, its area checked against the
    outline (2026-12-09: Blender's own "Triangulate" could fold over and leave a sheet without
    thickness across the opening, in a mesh still closed); an outline that can't be filled gives an
    error, no model; if a changed setting causes it, the old model stays and the panel says
    "Modèle pas à jour" with the reason.
- Occlusal axis: the reference frame's if there is one, else the direction in which the arch is
  thinnest, pointing away from the open border; "Inverser l'axe" if wrong. (case1's scans: Y.)
- Two kinds, detected (is the middle of the teeth zone covered by the scan, seen from above?):
  - full palate (upper arch): the whole palate is kept, the base goes 3 mm under its deepest point
    (MODEL_UNDER_PALATE) whatever the height asked; full flat plate;
  - horseshoe (lower arch): base at "Hauteur du modèle" under the cusp tips (default 20 mm; case1 by
    hand: 15.9) and a bar across the opening (Ø 8 mm since 2026-11-09, 4 mm was too thin; at the base, Boolean union Manifold) so the
    model does not flex. It runs parallel to the opening (the longest edge of the outline's convex
    hull), just inside it, and each end sits in the middle of one branch, where that line crosses it
    (moved further in until it crosses both): sunk into the solid on both sides (surgeon, 2026-11-03:
    "la barre doit relier les deux côtés"; the first version only touched one side on case1). Exact
    Boolean solver (Manifold cut off a part pinched at one vertex). The report checks both ends are
    inside the model and the result is one piece; case1: heights 15.9 / 20 / 25 mm x bars 3 / 4 / 6 mm,
    all anchored, one piece.
  - "Inclure le palais" (surgeon, 2026-11-09; on by default): off, the upper model is a horseshoe like
    the lower one, open in the middle and closed by the bar. The palate is removed, whole or partial:
    the scan's vertices more than MODEL_PALATE_MARGIN (3 mm) beyond the teeth zone (seen from above)
    that are reached from the middle of the arch without crossing the teeth (the vestibule, beyond
    the teeth, stays). Upper arch = the one chosen as upper (here or in the occlusion panel) or named
    upper / haut; never applied to the lower. Test scans (partial palate): 3.9 s, one piece, closed,
    no tooth vertex lost; the rugae right behind the incisors stay (inside the protected teeth zone).
- Report in the panel: palate / horseshoe, scan vertices kept (identical), teeth zone and how many of
  its vertices were removed (must be 0), plus those at the very edge of the open border or in scraps
  already loose in the scan, holes patched, base outline crossings, closed (watertight).
- Case1: lower 0.5 s (66,415 vertices kept, 0 removed in the teeth zone, 13 in a scrap already loose
  in the scan), upper 0.9 s (117,398 kept, palate kept whole, base at 28.2 mm), both closed.
- Clean solids for Booleans (found adding pins, 2026-11-03): case1's upper model vanished under an
  Exact Boolean (only the pin parts were left) because its base outline crossed itself once, and a
  sliver of gingiva hanging by one vertex (bow-tie) was cut off by Manifold. Now the base outline is
  smoothed further until it no longer crosses itself (case1: +10 and +140 passes), and parts hanging
  by one vertex smaller than 300 vertices are removed (case1: 45 and 20 vertices, reported with the
  border slivers, never counted as teeth). Both models are then fully manifold, and the Manifold solver
  is used for the bar and the model pins (Exact left 252 non-manifold edges on the lower model).
- Repositioning pins between the models (surgeon, 2026-11-03): the same pins as the cutting guide
  (pins.py, kind 'MODEL'), so the two printed casts find the planned occlusion by plugging together.
  - Female: click on the lower model, then move the mouse: the pin slides on the lower model's base
    plane (the header shows its distance to the model), click to confirm. Its boss stands flat on
    the base plane (prints on the build plate), its axis along the occlusal axis, opening up.
  - Stem: a cylinder (Ø 5 mm, PIN_STEM_DIAMETER) flat on the base plane, from the boss to the closest
    point of the model, 1.5 mm into it.
  - Arm: one click on the upper model per pin, exactly as from the cap: leaves at 90 degrees, arrives
    along the pin axis; the male is unioned to the upper model.
  - Starting a pin tool ends the one still running (case1: the females tool, still waiting for a
    right-click, kept asking for the lower model when the surgeon pressed the arms button).
  - Case1 (separate Blender, copy of the case, 3 pins): 0.4 s; both models one piece, manifold; arms
    never touch the lower model; the only contact is the male's shoulder on the boss top (the stop):
    lifted 0.02 mm, nothing touches.
- Bite check (surgeon, 2026-11-03): the third STL ("bite" in its name) is a picture of the side of
  the intercuspation: a strip of upper teeth and a strip of lower teeth captured together. Its
  shape, not where the object sits, says whether the arches are in the right occlusion. The arches
  are never moved; the bite object is not moved either, its pose is only computed:
  1. global search: start poses at 60 points spread over both arches, 8 orientations each (bite's
     long axis along the arch, its height or thickness along the occlusal axis, both ways), short
     trimmed ICP, best 6 refined: the pose where the bite fits both arches at once;
  2. its upper part (points on the upper arch at that pose) fitted alone on the upper arch, its lower
     part alone on the lower arch;
  3. in the right occlusion both poses are the same: their gap (mm at the bite, degrees) is the error.
  Green check "L'occlusion correspond au STL Bite" when the common fit holds 60 % of the bite within
  0.3 mm, each arch holds 10 %, and the gap is under 0.5 mm and 1.5 degrees; else a red X. A wireframe
  ghost "(recalé, contrôle)" shows where the bite belongs (same mesh data). About 7 s.
  - Fitting the bite on one arch alone is ambiguous (only half of it matches: 23 % at best, poses
    170 degrees apart); on both arches the right pose stands out (case1: 78 %, next best 29 %).
  - "One rigid bite on both arches" residuals alone were too insensitive (3 mm shift: +0.08 mm).
  - Case1 as is: 78 %, gap 0.20 mm / 0.6 degrees: green. Lower arch moved on purpose (separate
    Blender, copy of the case): 0.2 mm -> 0.28 mm, 0.5 deg -> 0.39 mm / 1.3 deg, 1 mm front-back ->
    0.96 mm, 2 deg -> 0.94 mm / 2.8 deg, 3 mm -> 2.9 mm (46 %); 0.5-1 mm in the other axes: no common
    fit (30 %). Detection limit about 0.5 mm / 1 degree; thresholds TO CONFIRM on more cases.

### Occlusal axis without a reference frame

Surgeon, 2026-11-03: a final splint built without a reference frame "did not work at all": up was
assumed to be the file's Z, and case1's scans have their occlusal axis along Y, so the blank stood on
its side. Now, without a frame, up comes from the arches (splint.arch_up): the direction across which
each arch is thinnest, averaged over both, pointing from the lower arch to the upper; for a cap, the
arch's own axis pointing at its teeth (away from a scan's open border, or from a closed model's flat
base). The reference frame still wins when there is one. Case1: up found 0.99 along Y; blank and both
imprints right (1.2 s).

## Cross-cutting tool: Text (engraved / embossed)

Surgeon, 2026-11-03: one text tool for every printed part (model, splint, cap, guide, bone
reconstruction...), instead of a text step inside the splint panel only. Panel "Texte (gravure /
relief)" (text_labels.py), also drawn as step 5 of the splint panel:
- works on the active object (or the active text's part, or a part chosen in the panel); two clicks
  on its surface, letters fit between them; engraved or embossed, height and depth live;
- never on raw anatomy (roles bone, teeth, nerve, skin, scan, segment: CBCT and scanner data are
  never modified), nor on a locked object: write on a model, a guide or a working copy instead;
- the texts on the part are listed (click to edit, trash to remove); a text follows its part when it
  is rebuilt (splint blank, dental model made again);
- a part with small openings takes text too (surgeon, 2026-12-22): the Boolean solver is Manifold on a closed part,
  Exact on an open one (slower), chosen again each time the text or the part's surface changes. "Vérifier" still
  says "À corriger" for an open part, but counts the openings it had apart from those the text made, and flags a
  text that changed nothing;
- the letters lie on the part as shown (2026-12-22): a bar or any part joined by a modifier not applied yet, before the
  text in the stack, carries it. If the bar moves, the text follows at its next change; a part joined after the text
  doesn't carry it;
- generic print check (closed mesh with every modifier applied: text, pins, tubes, bar...; material
  left under each engraving >= 0.5 mm; letters >= 2 mm) and STL export with every modifier applied;
- case1 (separate Blender): "SC BAS" engraved under the lower model's base (6.6 mm left under the
  letters, closed), "SC HAUT" embossed on the upper model; a text running off the surface is warned.

## Cross-cutting: used tools put away

Surgeon, 2026-11-03: the helper objects (pin parts, texts, cylinders, bar, cut-edge box...) are of no
use once their modifiers are applied; they should gather in one folder by themselves. tidy.py: any
object that has been a Boolean operand is marked; when no modifier uses it any more (applied with
the OMFS buttons or Blender's own Ctrl+A, or removed), it moves to a hidden "Outils utilisés"
collection. Never deleted: if a modifier uses it again (Ctrl+Z, a new Boolean) it goes back to the
collection it came from. Anatomy, models, guides, splints and planning objects never move, nor an
object that has not been used yet. A timer checks once a second, in Object Mode only.
Planning aids too (surgeon, same day): the reference planes while hidden (back when shown; the
frame itself never moves), the arch curve once a splint is solidified and its blank hidden (back when
the blank is shown again to change it).

## Cross-cutting tool: Section & Analysis

Not a step: a panel usable at every planning step to inspect how objects (bone, teeth, scan,
moved segments, guide, screws, sleeves) interact, like scrolling through CT slices but for
meshes. Everything is non-destructive (no original mesh is ever modified) and must stay
responsive with CT meshes of several hundred thousand triangles.

1. Section plane *(done)*: axial / coronal / sagittal, in the reference frame when built (scanner
   axes otherwise), or the local XY plane of any object. Position slider along the normal
   (+ = up / anterior / left), thickness 0.2 to 10 mm for a slab centred on the plane, "Slab Only"
   hides everything outside the slab in every 3D viewport (Blender's clipping region, GPU-side,
   instant on large meshes), "Align View" looks perpendicular to the plane in orthographic, like a
   radiograph (axial from the feet, coronal from the front, sagittal from the patient's right;
   "Other Side" flips). Hook: a new plane (e.g. a user-defined occlusal plane) is a new orientation
   in `section.base_matrix`.
2. Section contours *(done)*: outline of every visible object on the plane, in its colour, drawn
   on top (always readable), live with the slider (about 2 ms per slider step for a
   900 000-triangle mandible: vertices and triangles are read once and cached). "Caps" fills the
   cut of closed objects, row by row every 0.05 mm with the even-odd rule (holes such as sinuses,
   canals and self-intersecting segmentations are handled); visible with Slab Only, since outside
   the slab the object covers its own cap. Open meshes (scans) give an outline only. A master
   checkbox in the panel header turns the whole tool on / off.
3. Overlap highlight *(done)*: red where two visible closed objects interpenetrate on the section
   (the two caps intersected row by row), with the area per pair in the panel (below 0.05 mm²
   ignored: sampling noise). Separate 3D tool: the exact common volume of two picked objects, in
   red, seen through the bone, with its volume in mm³. It is an overlay object (role Analysis) with
   a Boolean Intersect modifier; A and B are never modified, "Remove Intersection" deletes it.
   - Both meshes closed: Manifold solver, live (0.1 s), follows A and B when they move.
   - A few open edges (common in segmentations; Case1 mandible: 3 of 1.4 million): the Manifold
     solver refuses them, the Exact solver takes about 5 s on a CT mandible, too slow to follow a
     drag. So it is computed once (snapshot); "Moved: Refresh" appears when A or B has moved.
     The result is then not closed either: volume shown as approximate.
   - Open meshes (scans): no inside, refused.
   - Segmentations overlap where they touch (Case1: teeth roots inside the mandible, 1325 mm³):
     read the volume relative to what the two objects are.
4. Distance map *(done)*: source surface coloured by distance to a target (defaults red < 1 mm,
   yellow < 2 mm, green beyond; editable live), legend, minimum distance and a marker (line +
   label) between the closest points. Signed: negative = the source enters the target ("inside").
   A Geometry Nodes modifier on the source (attributes on the evaluated mesh only; one click
   removes it), live when either object moves (0.14 s for 100 000 vertices, 0.4 s for a whole CT
   mandible). The minimum is over the source vertices: on a coarse source it can be slightly
   larger than the true minimum. Display uses Solid shading "Attribute", so the other objects
   show white while the map is on (a viewport-wide setting). Generic: later used for
   screw-to-root clearance (target margin about 2 mm). Case1: a lower root at 0.86 mm from the
   canal segmentation.
5. Snapshot *(done)*: PNG of the section view with plane name, position, thickness and a scale
   bar, to a folder outside the repo (documentation, thesis). The caption and scale bar are also
   drawn live in the viewport corner ("Caption"); the scale bar needs an orthographic view
   (Align View), a perspective view has no single scale. The PNG is the viewport redrawn
   offscreen at its on-screen size, without Blender's interface, grid or 3D cursor. A folder
   inside the git repository is refused. File name:
   `section_<plane>_<position>mm_<thickness>mm_<date-time>.png`.
   Also with the section tool off (surgeon, 2026-11-18): a plain screenshot of the scene,
   `vue_<date-time>.png`, with the scale bar in an orthographic view, the measurements and the points.
6. Measurements *(done, 2026-11-18)*, with the section tool on or off: "Mesurer", then click a point
   on a surface and drag to the second (or click, release, click the second). The absolute 3D
   distance in mm is drawn on a yellow line between the two points, live while dragging, and stays
   (list in the panel, delete one or all, show / hide). Always drawn on top of the anatomy, and in the
   snapshot. Several measurements in a row; Esc ends. With the slab on, the hidden part can't be
   picked. Fixed points in space: they don't follow an object moved afterwards.

## Open questions

- Superimposition: confirm the 0.5 mm flag threshold with a supervisor or the program's usual practice.
- Screw holes: default hole axis (perpendicular to the bone surface?).
- Drill sleeve 03.503.045: measure the exact outer diameter, then set the fit clearance after test prints.
  - Test print 2026-11-23 (test piece, Elegoo Mars 4 Ultra): print successful, "R" fine; bore 4.10 mm
    (4.0 + 0.10) too loose for the sleeve -> clearance 0, bore 4.0 mm, kept (surgeon). Print orientation confirmed.
- Osteotomy: safety margins below the mental foramen and root apices.
- Bicortical screws: how many (2? 3?), minimum distance to nerve canal and roots.
