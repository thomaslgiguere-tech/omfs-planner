"""Clinical and hardware defaults, in one place. Lengths in mm, angles in degrees.

Each default can be changed in the panel for a given case. Values marked TO CONFIRM must be
checked with a supervisor before clinical use.
"""

# Registration of the intraoral scan onto the CBCT teeth
REG_CROWN_BONE_CLEARANCE = 1.5  # mm: CBCT teeth surface this far outside the bone counts as crown
REG_SUGGEST_DISTANCE = 1.0      # mm: scan vertices this close to the CBCT crowns are suggested
REG_TARGET_ERROR = 0.3          # mm, working target for mean / RMS on crowns (literature ~0.3 mm)
REG_WARN_ERROR = 0.5            # mm, warn above (self-chosen safety margin), TO CONFIRM
ICP_SAMPLES = 5000              # crown vertices used per ICP iteration
ICP_MAX_ITERATIONS = 60
ICP_MAX_PAIR_DISTANCE = 2.0     # mm: farther closest points are ignored (gingiva, artefacts)

# Osteotomy (genioplasty, version 1)
CUT_BELOW_FORAMINA = 5.0      # mm, cut below the midpoint of the mental foramina
CUT_PROFILE_ANGLE = 0.0       # deg relative to Frankfort, + = cut rises anteriorly
CUT_FRONTAL_ANGLE = 0.0       # deg, + = patient's left side higher
CUT_POSTERIOR_EXTENT = 30.0   # mm behind each mental foramen (surgeon 2026-11-18: far enough to cover the whole chin)

# Safety distances from the cut (warn below)
NERVE_SAFETY_MARGIN = 4.0     # mm to the inferior alveolar nerve canal, TO CONFIRM
ROOT_SAFETY_MARGIN = 3.0      # mm to the tooth roots, TO CONFIRM

# Visual landmark only, never a constraint
STAR_BELOW_FORAMEN = 5.0      # mm, yellow star below each mental foramen
CUT_BONE_ALPHA = 0.45         # opacity of the bone while the genioplasty cut is placed: the nerve canal shows through

# Guide design (workshop defaults)
GUIDE_THICKNESS = 3.0           # mm, guide body away from the saw path
GUIDE_CLEARANCE = 0.10          # mm gap between bone and guide (fit)
SELECT_FLAT_ANGLE = 40.0        # deg, "linked flat faces": stops at the rim of the guide
DENSIFY_CUTS = 1                # cuts per edge of "Densifier la sélection" (1 = each triangle into 4)
GUIDE_REMESH_VOXEL = 0.2        # mm, voxel size when remeshing a guide watertight
TOOTH_BONE_GAP = 1.0            # mm, teeth + bone in one model: thinner gaps around the roots are filled
TOOTH_BONE_VOXEL = 0.2          # mm, grid of the distances the filler is computed on
TOOTH_BONE_HOLE = 60            # edges: bigger holes of the bone or teeth are not closed (error instead)
TOOTH_BONE_MIN_PIECE = 5.0      # mm3: loose crumbs smaller than this are left out of the model
TOOTH_BONE_VOLUME_MIN = 0.98    # of the expected volume: under it, the Boolean union did not work
TRIM_PLANE_SIZE = 60.0          # mm, side of the plane cut's handle (the cut itself is unbounded)
TRIM_BOX_SIZE = 400.0           # mm, half-space box behind the plane cut (bigger than any jaw)
ERASE_FILL_EDGE_FACTOR = 1.5    # Erase & Fill: patch edges longer than this x the rim's mean edge are split
ERASE_FILL_REFINE_STEPS = 6     # Erase & Fill: rounds of splitting (each halves the long edges)
ERASE_FILL_SMOOTH_ITERATIONS = 200   # Erase & Fill: membrane smoothing of the patch (its rim never moves)
GUIDE_PROTECT_DISTANCE = 1.0    # mm: guide vertices closer than this to the bone are the intrados (protected when polishing)
SCULPT_SHARP_ANGLE = 20.0       # deg, "zones by sharp angle": faces folded more than this start a new zone (case1 cap: 20 splits intrados / outside, 30 merges them)
SLEEVE_OUTER_DIAMETER = 4.0     # mm, MatrixMANDIBLE sleeve 03.503.045: just under 4 mm, TO MEASURE
SLEEVE_FIT_CLEARANCE = 0.0      # mm added to the sleeve diameter for the tube bore. Test print 2026-11-23: bore 4.10
                                # too loose -> 4.0, kept by the surgeon
SLEEVE_TUBE_LENGTH = 5.0        # mm
SLEEVE_TUBE_DIAMETER = 7.5      # mm, outer diameter of the drill-sleeve tube (wall = (7.5 - bore) / 2)
SLEEVE_BORE_OVERSHOOT = 1.0     # mm the sleeve bore reaches past each end of its tube (opens it cleanly)
FIXATION_HOLE_DIAMETER = 2.05   # mm, hole holding the guide to the bone: Synthes 1.85 mm screw + clearance (surgeon 2026-12-07, was 2.0)
FIXATION_HOLE_OVERSHOOT = 1.0   # mm the fixation hole reaches past the guide on both sides
IRRIGATION_DIAMETER = 2.0       # mm, irrigation hole: water reaches the drill through the guide, TO TEST (print)
IRRIGATION_OVERSHOOT = 1.0      # mm the irrigation hole reaches past each clicked end (opens cleanly)
# Bicortical screw cylinders only (the screw itself, entry to lingual exit). NOT the drill-sleeve
# channel (SLEEVE_* above) nor the guide fixation holes (FIXATION_HOLE_DIAMETER): those stay as they are.
SCREW_DIAMETER = 2.4            # mm, DePuy Synthes MatrixMANDIBLE 2.4 mm self-tapping, non-locking, 20-40 mm
                                # (04.503.423-433); rep 2026-12-07 (docs/sources/vis-2.4mm/). Was 1.85 mm
SCREW_COLOUR = (0.85, 0.65, 0.15, 1.0)   # gold, like the titanium screws in the planning images
CYLINDER_MIN_SIZE = 0.5         # mm: smallest diameter or length a workshop cylinder can be dragged to

# Tubes and pins (cutting guide <-> cap): conical pins, axial stop on the osteotomy plane. TO TEST (print)
PIN_BASE_DIAMETER = 4.0         # mm: cone diameter at the osteotomy plane
PIN_TIP_DIAMETER = 3.0          # mm: cone diameter at the tip
PIN_CONE_LENGTH = 5.0           # mm the cone goes into the female, below the plane
PIN_CLEARANCE = 0.25            # mm radial between pin and bore (0.10 printed too tight, surgeon 2026-11-07), TO TEST (print)
PIN_TIP_GAP = 0.3               # mm left under the tip: the shoulder on the plane is the only stop
PIN_WALL = 2.0                  # mm of boss around the bore
PIN_FLOOR = 1.5                 # mm of boss under the bore
PIN_EMBED = 1.0                 # mm the boss sinks into the guide surface where clicked
PIN_SHOULDER_DIAMETER = 6.0     # mm: the pin above the plane, resting on the boss top
PIN_BACK_LENGTH = 2.0           # mm of pin above the plane, up to the arm
PIN_MALE_CHANNEL = 15.0         # mm: where a male sits in the guide's body, the guide is hollowed this far
                                # above the plane along the pin axis (the male goes in from there)
PIN_ARM_DIAMETER = 4.0          # mm: the tube from the cap to the pin's back
BONE_REST_THICKNESS = 4.0       # mm, bone rest (appui osseux): block length along the arm (its width = the arm's Ø)
BONE_REST_GAP = 0.0             # mm left between the bone rest and the bone (0 = exact contact), TO TEST (print)
BONE_REST_CUT_MARGIN = 1.0      # mm: the rest's whole footprint stays this far above the osteotomy plane (saw kerf)
VISIBLE_BRUSH_RADIUS = 30       # px: "Zone visible" brush radius on screen
REINFORCE_DIAMETER = 8.0        # mm: "Renfort entre deux points", a tube clicked between two points of any object (surgeon 2026-12-17)
REINFORCE_FILLET = 2.0          # mm: its ends flare out by this much and lie on the surface (a smooth join, like Meshmixer's Add Tube)
REINFORCE_SAME_FACE = 60.0      # deg: the flare only lies on surface facing like the clicked one (never wraps round a rim)
REINFORCE_CAP_DEPTH = 0.4       # the tube's end closes this fraction of the thickness under the click deep at most (never through a thin ramus)
REINFORCE_RING_STEP = 0.25      # mm between the rings of the flared ends
PIN_BRACE_DIAMETER = 4.0        # mm: the brace tying two neighbouring arms together (surgeon 2026-12-14), TO TEST (print)
PIN_BRACE_AT = 0.5              # where the brace meets each arm: 0 = at the cap, 1 = at the pin's back
PIN_BRACE_BONE_CLEARANCE = 0.5  # mm: a brace closer than this to the bone is reported (it would rest on or cut into it)
BONE_REST_GRID = 0.25           # mm between the rays that fit the rest's foot to the bone surface

# Occlusion seating (virtual, lower arch onto the fixed upper arch)
OCC_TRIM_BAND = 1.0              # mm removed along the open border of each arch scan (first step of the seating)
OCC_TRIM_SPIKE_ANGLE = 60.0      # degrees: a border tip sharper than this is a spike, removed
OCC_TRIM_MIN_ISLAND = 2.0        # %: loose pieces smaller than this share of the arch area are removed
OCC_TOLERATED_ANTERIOR = 0.0     # mm: overlap limit canine to canine (grinding there is avoided)
OCC_TOLERATED_POSTERIOR = 0.2    # mm: overlap limit on the premolars and molars (less is better)
OCC_CANINE_ZONE_MARGIN = 3.5     # mm behind the upper canine tip: the distal slope of the canine stays anterior
OCC_CACHE_SIZE = 12             # meshes whose BVH, distance grid and samples stay in memory
OCC_LIMIT_BAND = 0.5             # mm: points this close to their overlap limit are held by the solver
OCC_LIMIT_STIFFNESS = 1000.0     # how hard a held point resists, vs springs + magnet (1.0)
OCC_LIMIT_MARGIN = 0.05          # mm: overlap this close to its limit still reads as within it (sampling)
OCC_LIMIT_ROUNDS = 30            # rounds per iteration to catch every point that would pass its limit
OCC_CONTACT = 0.3               # mm: closer than this counts as an occlusal contact (green)
OCC_OVERLAP_STEPS = (0.4, 0.75, 1.0)  # mm: yellow / orange / red bands, magenta beyond the last
OCC_OVERLAP_RARE = 0.4          # mm: usual grinding stays around 0.3 - 0.4 mm: warn above
OCC_OVERLAP_MAX = 0.75          # mm: grinding rarely goes beyond this: alert above
OCC_GAP_FAR = 1.0               # mm: gaps beyond this are grey (no contact)
OCC_OVERLAP_MIN_AREA = 0.1      # mm²: max overlap is the depth reached over at least this area (ignores lone spikes)
OCC_SEARCH_DISTANCE = 4.0       # mm: farther surfaces are ignored by the contact search (= depth of the distance grid)
OCC_GRID_CELL = 0.75            # mm: cell of the distance grid built once per arch (read in one go, not point by point)
OCC_EXACT_BAND = 0.75           # mm: closer than this to the other arch, a distance is recomputed exactly (contacts, limits)
OCC_SAMPLES = 4000              # vertices per arch used by the spring solver
OCC_CANINE_WEIGHT = 3.0         # a canine spring pulls this many times harder than another spring
OCC_SPRING_SHARE = 70.0         # %: springs' share of the guidance; the rest is the magnet (closing the gaps)
OCC_SPRING_RELEASE = 3.0        # mm: a spring shorter than this pulls less and less, its share going to the magnet (= magnet range)
                                # (springs bring the arches "macro", the intercuspation finishes it; surgeon 2026-11-09)
OCC_SPRING_RESIDUAL = 0.1       # share of its pull a released spring keeps at length 0 (so nothing floats away)
OCC_MAGNET_RANGE = 3.0          # mm: gaps wider than this are not pulled by the magnet
OCC_TRIPOD_MIN_AREA = 1.0       # mm²: contact area right, anterior and left for a stable "tripod"
OCC_MAX_ITERATIONS = 100        # full steps (each aims at the equilibrium, shortened only if it does not improve)
OCC_MAX_STEP = 2.0              # mm and degrees: longest step, so the linearised contacts stay valid
OCC_LINE_SEARCH = 4             # times a step may be halved before the seating is considered settled
OCC_SETTLED = 0.1               # mm and degrees per iteration: below this the position is stable
OCC_FINISH_ITERATIONS = 30      # last iterations, on every vertex near the contacts
OCC_FINISH_BAND = 1.0           # mm: at the end, every vertex this close to the other arch is also held at its overlap limit
OCC_FINISH_SPACING = 0.2        # mm: one vertex per cube this size is enough for the overlap limits
OCC_PLAYBACK_FPS = 60           # the seating is computed first, then played back at this frame rate
OCC_PLAYBACK_MM = 0.1           # mm per frame (and OCC_PLAYBACK_DEG degrees): even speed of the playback
OCC_PLAYBACK_DEG = 0.2
OCC_ANTERIOR_HALF_WIDTH = 15.0  # mm each side of the midline: anterior contacts, beyond = left / right
OCC_PREPOSITION_GAP = 5.0       # mm between the arches after "flip and place above the lower arch"

# Object creator: Splint / Chape
SPLINT_BUCCAL_MARGIN = 1.5      # mm beyond the most buccal crown surface (more for a segmental splint)
SPLINT_LINGUAL_MARGIN = 1.5     # mm beyond the most lingual crown surface
SPLINT_DEPTH = 3.0              # mm the splint reaches onto the teeth, above and below the middle of the bite
SPLINT_CAP_DEPTH = 0.8          # mm a cap (chape) reaches down onto the teeth from the occlusal curve
SPLINT_RESOLUTION = 0.1         # mm between the blank's vertices (the imprint is only as fine as this; scans: ~0.15)
SPLINT_MEASURE_STEP = 1.0       # mm between the curve stations where the arch width is measured
SPLINT_SMOOTH = 3.0             # mm: the outline is smoothed over this length along the arch
SPLINT_BUCCAL_CLEARANCE = 0.9   # mm, splint (not the cap): beyond the most buccal crown surface (surgeon 2026-11-13; more for a segmental splint)
SPLINT_LINGUAL_CLEARANCE = 3.7  # mm, splint: beyond the most lingual crown surface (surgeon 2026-11-13)
SPLINT_OUTLINE_SMOOTH = 9.0     # mm, splint: the outline is an envelope smoothed over this length (round like the companies')
SPLINT_SURFACE_SMOOTH = 6.0     # mm, splint: the top / bottom surfaces through the coverage points are smoothed over this length
SPLINT_ARCH_BIN = 2.0           # deg: the automatic arch centre line is measured in sectors this wide, seen from the arch's middle
SPLINT_ARCH_SMOOTH = 12.0       # deg: and smoothed over this angle
SPLINT_CLEARANCE = 0.10         # mm between the imprint and the teeth, in every direction (walls too)
SPLINT_END_BAND = 1.0           # mm: the splint ends at the last crown point this close to the bite (not the gingiva behind the molars)
SPLINT_END_MARGIN = 0.0         # mm the splint's end goes past the last tooth of the shorter arch (flush)
SPLINT_POINT_END = 4.0          # mm the splint reaches past the most distal coverage point of each side (to that tooth's distal surface; surgeon 2026-12-14)
SPLINT_RIM_MIN = 0.1            # mm kept on the outline where the teeth meet: a contact hole never cuts the wall (closed mesh)
SPLINT_EDGE_ROUND = 1.0         # mm radius of the cap's rounded rim (top and bottom edges of the outline); 0 = sharp
SPLINT_SPLINT_EDGE_ROUND = 0.4  # mm, the splint's rounded rim (surgeon 2026-11-13)
RELIEF_MARGIN = 0.3             # mm around the lower teeth once open (surgeon 2026-12-21); none in occlusion
RELIEF_RAMP = 2.0               # degrees of opening over which that margin grows
RELIEF_STEP = 0.1               # degrees between two poses of the lower teeth while they touch the splint
RELIEF_COARSE_STEP = 0.5        # degrees, once they are clear
RELIEF_OPENING = 12.0           # degrees of opening checked
RELIEF_TOUCH = 0.02             # mm: less than this is not a conflict
RELIEF_KEEP = 0.3               # mm of splint the relief always leaves (where it was thinner: untouched)
RELIEF_THIN = 0.8               # mm: left thinner than this by the relief = warning
RELIEF_SEATED = 0.3             # mm: teeth this close under the splint are in their imprint
RELIEF_SEATED_MIN = 0.10        # share of the underside in its imprint below which these are not its teeth
RELIEF_OVERLAP_MAX = 0.02       # share of the underside inside the teeth above which they are not in place
RELIEF_COLOURS = ((1.0, 0.55, 0.1, 0.85), (0.9, 0.1, 0.1, 0.9))      # relieved, relieved and thin
SPLINT_WIRE_HOLE_DIAMETER = 1.5 # mm: holes for the osteosynthesis wire, through the buccal flange
SPLINT_WIRE_HOLE_TEETH_GAP = 0.5  # mm of material at least between a wire hole and the teeth (either arch)
SPLINT_WIRE_HOLE_WALL = 0.5     # mm of material at least between a wire hole and the splint's outer edge
SPLINT_WIRE_HOLE_OVERSHOOT = 1.0  # mm the hole cylinder sticks out above and below the splint

# Section & Analysis (cross-cutting viewing tool)
SECTION_THICKNESS = 2.0         # mm, default slab thickness
SECTION_THICKNESS_MIN = 0.2     # mm
SECTION_THICKNESS_MAX = 10.0    # mm
SECTION_PLANE_SIZE = 140.0      # mm, smallest square drawn for the plane
SECTION_LINE_WIDTH = 3.0        # px, contour lines
SECTION_FILL_STEP = 0.05        # mm between the rows that fill caps and measure overlap areas
SECTION_OVERLAP_MIN_AREA = 0.05 # mm²: smaller overlaps on the section are noise (row sampling)
ANALYSIS_MAX_OPEN_EDGES = 0.001 # fraction of edges: up to this many open edges, a mesh is "nearly closed"
DIST_RED = 1.0                  # mm: distance map red below this (and inside the target)
DIST_YELLOW = 2.0               # mm: yellow below this, green beyond (screw to root: target margin ~2 mm)

# Text labels (splint, later guides) and print checks
TEXT_HEIGHT = 3.0               # mm: maximum letter height (letters fit between the two clicks)
TEXT_DEPTH = 0.5                # mm engraved into the part, or embossed above it
TEXT_OVERLAP = 0.3              # mm the cutter reaches past the surface, for a clean Boolean
TEXT_MIN_HEIGHT = 2.0           # mm: smaller letters may not read once printed
PRINT_MIN_WALL = 0.5            # mm of material that must stay under an engraving

# Model base ("Création de modèle", model_base.py): an open arch scan closed into a printable model
MODEL_HEIGHT = 20.0             # mm from the highest cusp tip to the flat base (case1 by hand: lower 15.9, upper 34.4 with the palate)
MODEL_MIN_WALL = 1.0            # mm: the scan is cut at least this far above the base, so a wall always remains
MODEL_FRINGE = 1.0              # mm of ragged border removed along the scan's open edge (never in the teeth zone)
MODEL_TEETH_BAND = 8.0          # mm under the neighbouring cusp tips that is never trimmed (crowns + marginal gingiva)
MODEL_TEETH_RADIUS = 6.0        # mm, seen from above: how far to look for the neighbouring cusp tips
MODEL_OCCLUSAL_SPREAD = 6.0     # mm: points at most this far below the highest one count as cusp tips (curve of Spee, tilt)
MODEL_OUTLINE_SMOOTH = 30       # smoothing passes of the base outline (moves only the base's own vertices)
MODEL_OUTLINE_SMOOTH_MAX = 500  # extra passes allowed until the outline no longer crosses itself
MODEL_PINCH_MAX = 300           # vertices: a part hanging by one vertex and smaller than this is removed (a loose sliver)
MODEL_SCRAP_FRACTION = 0.01     # detached pieces smaller than this share of the scan are removed
MODEL_UNDER_PALATE = 3.0        # mm: with a full palate, the base goes this far under its deepest point (nothing of the palate is cut)
MODEL_BAR_DIAMETER = 8.0        # mm, the bar across a horseshoe's opening (stops it flexing; 4 was too thin, surgeon 2026-11-09)
MODEL_PALATE_MARGIN = 3.0       # mm of palatal gingiva kept beyond the teeth zone (seen from above) when the palate is left out
MODEL_BAR_INSET = 1.0           # mm the bar's line starts inside the opening (beyond its radius)
MODEL_BAR_MAX_INSET = 20.0      # mm: farther in than this, give up (the panel says there is no bar)
MODEL_REATTACH_RINGS = 30       # most face rings of fringe put back to keep a protected part attached

# Bite check (model_base.py): does the bite's shape say the arches are in the right occlusion?
# Case1 (2026-11-03, lower arch moved on purpose): none 0.20 mm / 0.6 deg, 0.2 mm -> 0.28 mm,
# 0.5 deg -> 0.39 mm / 1.3 deg, 2 deg -> 0.94 mm / 2.8 deg, 3 mm -> 2.9 mm; 0.5-1 mm in the other
# axes: no common fit (30 %). Detection limit about 0.5 mm / 1 deg. TO CONFIRM on more cases.
BITE_TOLERANCE = 0.5            # mm: gap between the bite fitted on the upper arch and on the lower arch
BITE_MAX_ANGLE = 1.5            # deg: same, in rotation
BITE_MIN_FIT = 0.6              # share of the bite within BITE_INLIER of the arches in the common fit (case1: 0.78)
BITE_MIN_SHARE = 0.10           # each arch must hold at least this share of the bite (else: not a bite of both)
BITE_INLIER = 0.3               # mm: a bite point this close to an arch fits it
BITE_SEARCH_SPOTS = 60          # start points of the global search, spread over the arches
BITE_NEIGHBOURHOOD = 8.0        # mm around a start point used for the arch's direction there
PIN_STEM_DIAMETER = 5.0         # mm, models: the stem from a female to the lower model, flat on the base plane
PIN_STEM_SINK = 1.5             # mm the stem goes into the lower model past its surface

# Print workspace ("Impression", print_scene.py / print_chain.py; measured in docs/print_spike_report.md)
PRINT_TOOL_TIMEOUT = 300.0      # s: an external tool (PrusaSlicer, UVtools) silent this long is stopped
PRINT_PREVIEW_PIXEL = 0.144     # mm: pixel of the fast slicing that brings the supports back (8 x the printer's 18 um)
PRINT_PREVIEW_ADAPTIVITY = 0.3  # 0 - 1: flat areas of the support preview are meshed with fewer faces
PRINT_UPDATE_DELAY = 0.4        # s without moving before the supports of a part are regenerated
PRINT_SUPPORT_LIFT = 5.0        # mm between the pad and the lowest point of a supported part
PRINT_SUPPORT_DENSITY = 100     # %: PrusaSlicer's relative density of support points
PRINT_SUPPORT_TIP = 0.4         # mm: diameter of a support tip where it touches the part, TO TEST (print)
PRINT_SUPPORT_PENETRATION = 0.2 # mm a support tip goes into the part (PrusaSlicer's default)
PRINT_SUPPORT_PAD = True        # a pad (raft) under the supports
PRINT_BEARING_DISTANCE = 0.5    # mm: faces of a part this close to the bone, teeth or scan it fits are bearing surfaces
PRINT_LIVE_DEFAULT = False      # supports recomputed when a part stops moving: off by default, it slows orienting (surgeon 2026-12-20)
PRINT_BLOCKER_HALF = 0.3        # mm each side of a bearing surface: the slab where no support may start
PRINT_ISLAND_MIN_AREA = 1.0     # mm2: an unsupported island smaller than this on one layer is a rasterisation sliver
PRINT_ISLAND_MIN_LAYERS = 5     # an island group counts when its volume exceeds that area over this many layers
PRINT_PART_GAP = 3.0            # mm left between parts (and to the plate's edge) by "Disposer"
PRINT_TILTS = (0, 30, 45, 90)   # degrees: the quick tilt presets
PRINT_RAFT_THICKNESS = 1.2      # mm: the raft, one rigid plate under every part, cured against the build plate
PRINT_RAFT_MARGIN = 2.0         # mm the raft extends past the parts and their supports
PRINT_RAFT_LIP = 1.0            # mm: the raft's top edge overhangs its foot by this much (bevel: the scraper slides under)
PRINT_TILT_DEFAULT = 30.0       # degrees: a part arrives bearing surface up and tilted (no flat face parallel to the plate)
PRINT_TEST_PLATE = (30.0, 20.0, 2.5)   # mm: the synthetic test piece's plate (asymmetric: one corner cut)

# Segmentation workspace ("Segmentation", volume_scene.py): a .nrrd from DentalSeg turned into surfaces, checked and
# corrected in Blender before planning
VOL_THRESHOLD = 50.0            # %: the surface passes where the structure's probability has this value
VOL_MIN_PIECE = 60.0            # mm3: smaller loose pieces are hidden (same as DentalSegmentator in 3D Slicer)
VOL_SMOOTH_LABELS = 8           # smoothing passes by default for a label file (staircase surface); 0 for probabilities
VOL_SMOOTH_FACTOR = 0.5         # strength of one smoothing pass
VOL_SMOOTH_BONE = 17            # smoothing passes by default for the maxilla and the mandible (surgeon, 2026-12-11)
VOL_HU_THRESHOLD = 400.0        # HU: default threshold of "Trier par unités Hounsfield" (bone on a CT; CBCT is uncalibrated)
CASE_LANDMARKS_FAR = 15.0       # mm: AI landmarks farther than this from the bone (median) -> "another patient?" warning
VOL_HU_SMOOTH = 17              # smoothing passes by default of that single solid (like the bone)
VOL_PICK_RADIUS = 4             # voxels: a click this close to a piece picks it
VOL_UPDATE_DELAY = 0.3          # s without touching a setting before the surface is recomputed
VOL_FUSION_TIMEOUT = 900        # s, the mandible redrawn from the CBCT (30-70 s on the M5 Pro)
VOL_EXPECTED_PIECES = {"Maxillaire": 1, "Mandibule": 1, "Canal mandibulaire": 2}   # more than this: a warning

# Orthognathic osteotomies (ortho_osteotomy.py): Le Fort I and mandibular (BSSO) cut lines, then separation
ORTHO_LEFORT_SPACING = 1.5      # mm between the grid lines of the Le Fort I cut surface
ORTHO_PTM_DROP = 40.0           # mm the Le Fort I's posterior stop goes down from the cut plane (past the tuberosities)
ORTHO_MARGIN = 15.0             # mm the Le Fort I surface starts in front of the clicked line (the nasal spine sticks out)
ORTHO_END_EXTENSION_LEFORT = 30.0   # mm, Le Fort I: wide laterally (the buttress / zygoma runs past the last point)
ORTHO_BSSO_OUTSIDE = 10.0       # mm the BSSO's buccal vertical cut starts outside the bone (towards the surgeon)
ORTHO_BSSO_NERVE_BAND = 3.0     # mm: nerve canal vertices this close to the buccal cut's plane set its depth
ORTHO_BSSO_CANAL = 4.0          # mm: the canal's width (its vertices this far beyond the nearest one belong to it)
ORTHO_BSSO_DEFAULT_DEPTH = 6.0  # mm: depth of the buccal cut when neither teeth nor nerve canal are found there
ORTHO_BSSO_TEETH_DISTANCE = 2.0 # mm the buccal cut stops lateral to the teeth, in its own plane (surgeon; to be tested)
ORTHO_BSSO_TEETH_HEIGHT = 10.0  # mm above and below the two blue points where the lower teeth are looked for
ORTHO_BSSO_MIN_DEPTH = 0.5      # mm: the buccal cut never stops shallower than this past the blue points' line
ORTHO_BSSO_EXIT = 6.0           # mm the split runs past its last point (so it exits the lingual cortex)
ORTHO_BSSO_HEIGHT_RADIUS = 4.0  # mm: the bone this close to each point of the split sets its height there
ORTHO_BSSO_HEIGHT_MARGIN = 5.0  # mm the split reaches above and below the bone
ORTHO_BSSO_SPACING = 1.5        # mm between samples of the split's path
ORTHO_KERF = 0.5                # mm: thickness of the simulated saw cut
ORTHO_SMOOTH_STEPS = 6          # samples per segment of the smooth line through the clicked points
ORTHO_MIN_PIECE = 500.0         # mm3: smaller pieces left by the cut (chips) join the nearest large piece

# Points shown as solid balls (point_balls.py): landmarks, osteotomy line points
POINT_BALL_COLOUR = (0.15, 0.85, 0.30, 1.0)   # green
LANDMARK_AI_COLOUR = (1.0, 0.45, 0.0, 1.0)    # orange: a landmark proposed by the AI, not yet re-placed by hand
POINT_BALL_MIN_RADIUS = 1.2     # mm: a ball is never smaller than this, whatever the point's own size

# The splint's / cap's limit while it is set (splint.py): blue balls on an olive tube lying on the teeth
SPLINT_BALL_COLOUR = (0.0, 0.0, 0.85, 1.0)
SPLINT_TUBE_COLOUR = (0.62, 0.58, 0.12, 1.0)
SPLINT_BALL_RADIUS = 1.2        # mm
SPLINT_TUBE_RADIUS = 0.4        # mm
SPLINT_LIMIT_STEP = 0.4         # mm between the tube's rings
SPLINT_LIMIT_SMOOTH = 0.6       # mm: the tube is smoothed over this length (gaps between the teeth, scan noise)
SPLINT_LIMIT_DEPTH = 6.0        # mm: a hit this far lingual of the straight line between two points is not the buccal side
SPLINT_LIMIT_HIDDEN = 0.22      # opacity of what is behind the teeth

# Measurements (Section & Analysis, measure.py)
MEASURE_COLOUR = (1.0, 0.85, 0.1, 1.0)   # yellow line, end points and label
MEASURE_LINE_WIDTH = 2.5                 # px
MEASURE_POINT_SIZE = 9.0                 # px, end points
MEASURE_DRAG_PX = 6                      # px: shorter mouse travel = a click (then click the second point)

# CBCT teeth crowns brought onto the scan crowns (crown_fusion.py, last step of the teeth registration)
FUSE_SNAP_MAX = 1.0           # mm: a CBCT tooth vertex this close to the scan crowns is a crown vertex
FUSE_MAX_ANGLE = 60.0         # degrees between the tooth's and the scan's surface directions (else: other side)
FUSE_BORDER_GAP = 0.3         # mm: closest point this near the edge of the scan crown patch (gum line): not snapped
FUSE_MAX_EDGE = 0.25          # mm: crown edges longer than this are split before snapping
FUSE_SUBDIVIDE_PASSES = 2     # at most 2 halvings
FUSE_CROWN_CLOSE = 4          # rings: the scan crown selection's small holes are filled (grow then shrink)
FUSE_REPORT_MARGIN = 0.5      # mm: the reported deviation leaves out this band along the gum line
FUSE_GROOVE_PASSES = 6        # rounds of reverse pull into the grooves the CBCT could not see
FUSE_RELAX_PASSES = 1         # rounds evening out the crown triangles on the scan surface, after each pull
FUSE_BLEND = 1.0              # mm: transition band below the crown; beyond it the roots never move
# Exact crowns: the scan's own triangles replace the crown proper (occlusal / incisal anatomy identical to the scan)
FUSE_EXACT = True             # False: crowns only projected onto the scan (previous method)
FUSE_EXACT_TOL = 0.15         # mm: scan crown points this close to the fused crown (same side) can be transplanted
FUSE_EXACT_MARGIN = 0.5       # mm from the gum line: below it, the projected CBCT crown stays (joins the root)
FUSE_EXACT_GAP = 0.1          # mm: clearance around the transplanted triangles, closed by the seam
FUSE_EXACT_MIN_FACES = 200    # triangles: smaller transplanted pieces (or teeth crumbs left in a hole) dropped
FUSE_EXACT_PAIR = 1.0         # mm: a scan zone border and a teeth hole border this close (on average) are joined
FUSE_EXACT_SMALL_HOLE = 60    # vertices: a smaller leftover hole (either side) is closed by a fan of triangles
FUSE_EXACT_RETRIES = 12       # rounds leaving out the zone pieces whose border can't be joined to the teeth
FUSE_CROWN_REACH = 0.5        # mm: scan points this close to the CBCT teeth (same side) are crown, added to the "Crowns" selection

# Le Fort I movement (ortho_movement.py)
LEFORT_TEETH_REACH = 2.0      # mm: a teeth vertex this close to the Le Fort segment is in the maxilla (roots)
LEFORT_TEETH_SHARE = 0.15     # teeth with at least this share of vertices in the segment move with it
OCCLUSAL_PLANE_COLOUR = (0.2, 0.85, 0.95, 1.0)   # cyan: occlusal plane drawn in the view

# Rotation about the condylar axis (condyle.py)
HINGE_MIN, HINGE_MAX = -15.0, 30.0             # degrees of opening; past ~30° it is no longer a pure rotation
HINGE_AXIS_PAST = 15.0                           # mm drawn past each condyle
HINGE_AXIS_COLOUR = (1.0, 0.6, 0.1, 1.0)         # orange

# Intermediate splint (intermediate.py): operated mandible against the pre-op upper arch
INTERMEDIATE_STEP = 0.5                          # degrees between the trials of "Fermer au premier contact"
INTERMEDIATE_TOUCH = 0.05                        # mm of overlap counted as a contact
INTERMEDIATE_FIT_SAMPLES = 2000                  # impression vertices looked up on the CBCT teeth
INTERMEDIATE_FIT_REACH = 1.0                     # mm: this close = on the teeth
INTERMEDIATE_FIT_MIN = 0.10                      # share on the teeth below which the impression is not registered
INTERMEDIATE_COLOURS = ((0.95, 0.90, 0.75, 1.0), (0.70, 0.85, 0.95, 1.0))      # upper, lower arch
INTERMEDIATE_GHOST_COLOUR = (0.75, 0.75, 0.75, 0.25)

# Segmental seating: choosing the cuts of the upper arch (occlusion_segments.py)
SEG_MIDLINE_SEARCH = 2.0      # mm searched either side of the midline for the contact between the centrals
SEG_STEP = 0.25               # mm between the arch curve's stations
SEG_SLAB = 0.5                # mm: half thickness of the slab across the arch read at each station
SEG_CROSS = 7.0               # mm: half width of the crowns read across the arch
SEG_MIN_BIN_POINTS = 8        # crown points a 2-degree bin needs to place the arch curve (fewer: skipped)
SEG_END_MARGIN = 3.0          # mm: no contact closer than this to the ends of the arch curve (it ends mid last tooth)
SEG_MIDLINE_BAND = 2.5        # mm either side of the midline: the central incisors' palatal end, the bend of the U
SEG_STOP_BEHIND = 1.5         # mm: the midline cut stops this far behind the central incisors
SEG_REACH_OUT = 6.0           # mm: a cut starts this far outside the arch (buccal side)
SEG_DRAPE_STEP = 0.3          # mm between the points of a line laid on the surface
SEG_TANGENT_SPAN = 2.0        # mm either side over which the arch's direction is taken
SEG_REACH_IN = 6.0            # mm: the cut crosses the arch to this far inside the crowns' middle, then turns to the midline
SEG_WALL_ANGLE = 45.0         # degrees: a surface point facing within this of the arch's direction is a proximal wall
SEG_ROOT_DEPTH = 3.0          # mm beyond the gum line where the CBCT root trunks still count
BONY_GRID_STEP = 1.0          # mm: bony segments: grid of the cutters that follow the set-up's cut sheets
SEG_NEIGHBOUR_OVERLAP = 0.1    # mm a seated segment may enter its neighbours (teeth cut at their contact slide on each other; surgeon 2026-12-20: 0.75 mm into the canine)
SEG_NEIGHBOUR_REACH = 3.0      # mm: the points of a segment and its neighbour this close are checked against each other
SEG_NEIGHBOUR_POINTS = 4000
SEG_CLEAR_STEPS = 20           # at most this many pushes out of the neighbours before seating
SEG_RESEAT_ROUNDS = 3          # with neighbours, the finishing seating is started again while it still moves
SEG_RESEAT_STILL = 0.01        # mm: below this, it no longer moves    # at most this many of each side
SEG_SMOOTH = 0.5              # mm either side over which the contact signal is averaged
SEG_PEAK = 0.8                # contact signal (in spreads above its mean) a peak must reach to be a candidate cut
SEG_MIN_GAP = 4.0             # mm: two candidate cuts are never closer (the narrowest tooth is wider)
SEG_AXIS_MIN_COS = 0.6        # a tooth axis tilted more than ~53 degrees from the occlusal axis is not trusted (vertical used)
SEG_ROOT_LEVELS = (5.0, 15.0)  # mm from the crown's middle towards the apices where the gap between two roots is read
SEG_ROOT_STEP = 1.5           # mm between those levels
SEG_ROOT_ACROSS = 3.0         # mm either side of the roots' middle (bucco-palatal) read at each level
SEG_ROOT_REACH = 8.0          # mm either side of the cut where root points count
SEG_DASH = 0.8                # mm: dashes of a candidate cut
SEG_HOVER_PX = 10             # px: a candidate cut this close to the mouse is highlighted
SEG_CANDIDATE_COLOUR = (0.0, 0.0, 0.0, 1.0)     # black, dashed
SEG_HOVER_COLOUR = (1.0, 0.92, 0.2, 1.0)        # bright yellow
SEG_CHOSEN_COLOUR = (1.0, 0.45, 0.05, 1.0)      # orange
SEG_MIDLINE_COLOUR = (0.6, 0.05, 0.05, 1.0)     # dark red: the palatal midline cut, always there
SEG_COLOURS = ((0.35, 0.65, 1.0, 0.28), (1.0, 0.55, 0.25, 0.28), (0.4, 0.9, 0.45, 0.28), (0.85, 0.4, 0.9, 0.28),
               (1.0, 0.9, 0.3, 0.28), (0.3, 0.9, 0.9, 0.28), (1.0, 0.4, 0.5, 0.28))   # segment tints
SEG_LOWER_ALPHA = 0.25        # opacity of the lower arch while the cuts are chosen (1 = opaque)
SEG_HOLD_DEFAULT = 70.0       # %: angulation hold of a segment (the anterior one, with the incisors: 100 %)
SEG_HOLD_STIFFNESS = 500.0    # mm² per rad²: rotational spring at 50 % (at h %: x h / (100 - h)); patient: 70 % -> 0.8 degrees
SEG_CURVE_SHARE = 0.5         # share of the guidance given to the contact-curve springs ("Selon la courbe")

# --- Slice viewer (slice_viewer.py, slice_core.py; draft 2026-11-21) ---------------------------------------------
DICOM_PYTHON = "~/miniconda3/envs/dentalseg/bin/python"  # Python with SimpleITK: runs segmentation/dicom_to_nrrd.py
DICOM_TIMEOUT = 600             # s, reading a DICOM series
CASE_SEGMENTATION_MODE = 'PRECISE'  # Nouveau cas: 'PRECISE' (~20-30 min, as the Segmentator app) or 'FAST' (~3-5 min)
CASE_POLL_INTERVAL = 1.0        # s between two looks at the background segmentation
AI_LANDMARKS_DEVICE = "mps"     # ALI-CBCT: "mps" (GPU, ~3 min on the M5 Pro) or "cpu" (~5 min); same landmarks
SLICE_PIXEL = 0.0               # mm per slice pixel; 0 = the volume's smallest voxel spacing (no detail lost)
SLICE_FIT = 0.9                 # view distance of a slice view, as a share of the volume's largest extent
SLICE_COLUMN_FACTOR = 0.3       # share of the 3D viewport's width given to the column of three slice views (left)
SLICE_RECT_TOLERANCE = 0.02     # a saved file's slice views found again by their rectangle (share of the window)
SLICE_LANDMARK_MM = 1.5         # a landmark closer than this to a slice is drawn on it (dot + name)
SLICE_LANDMARK_RADIUS = 5.0     # px, the dot of a landmark on a slice
SLICE_SCROLL_PIXELS = 4         # mouse pixels per slice, left + right buttons held
SLICE_TRACKPAD_PIXELS = 6       # trackpad pixels per slice (two-finger swipe)
SLICE_DRAG_THRESHOLD = 4        # px before a left drag moves the crosshair (left then right = scroll, not a move)
SLICE_WL_SPEED = 2.0            # window / level change per mouse pixel, in thousandths of the automatic window
SLICE_ZOOM_STEP = 1.15          # Ctrl + wheel
SLICE_CONTOUR_WIDTH = 2.0       # px, mesh contours on the slices
SLICE_WINDOW_PERCENTILES = (1.0, 99.5)  # automatic window: these gray value percentiles become black and white
SLICE_PRESETS = (               # (name, window, level). CT values (HU); a CBCT isn't calibrated: starting points
    ("Os", 2000.0, 400.0),
    ("Tissus mous", 400.0, 40.0),
)

# --- Soft tissue that follows the bone (soft_tissue.py) ---------------------------------------------------
# Soft-tissue / hard-tissue ratios per moved segment: (bony landmark, ratio). The ratio at a skin point is
# interpolated between these landmarks (inverse squared distance from its anchor on the bone). Literature
# orders of magnitude, TO VALIDATE BY THE SURGEON (2026-11-30): genioplasty soft pogonion ~0.9; mandible (BSSO)
# soft pogonion / B ~1.0, lower lip ~0.75; Le Fort I subnasale ~0.55 of A, upper lip ~0.7 of the upper incisor,
# nasal tip ~0.25.
SOFT_TISSUE_RATIOS = {
    'GENIO': (('POG', 0.9), ('ME', 0.9), ('B', 0.6)),
    'BSSO': (('POG', 1.0), ('ME', 1.0), ('B', 0.95), ('LI', 0.75)),
    'LEFORT': (('A', 0.55), ('ANS', 0.25), ('UI', 0.7)),
}
SOFT_DEFAULT_RATIO = 0.8        # a segment whose landmarks are not placed
SOFT_FULL_MM = 18.0             # skin up to this far from the moved bone follows it fully (x ratio)
SOFT_ZERO_MM = 35.0             # ... and not at all from this far
SOFT_BLEND_MM = 4.0             # where the fixed bone is about as close: half and half over this band
SOFT_SMOOTH_STEPS = 12          # smoothing of the weights over the skin mesh (no tears between regions)
SOFT_PREOP_COLOUR = (0.55, 0.75, 1.0, 0.35)   # pre-op skin ghost: light blue, see-through
