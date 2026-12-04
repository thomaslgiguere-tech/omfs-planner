# Cephalometric landmarks: the surgeon's master list

Source: the surgeon's printed "Céphalométrie" guide (3 pages, given 2026-12-04). This list is the target
set of landmarks. Rule: **ALI-CBCT places what it can; every other point is placed by hand** (same
landmark panel, green = manual, orange = AI).

Columns: AI = ALI-CBCT label that gives it (installed groups), "derived" = computed from other points,
"manual" = the surgeon clicks it. "Probable" = the ALI label very likely matches, to check on Case 1.

## Page 1

| Code | Name | Definition (guide) | Source |
|---|---|---|---|
| S | Sella | Centre of the sella turcica | AI `S` (already shown) |
| Po | Porion | Highest point of the external auditory meatus | AI `RPo` / `LPo` (already shown) |
| Ba | Basion | Junction mastoid / skull base | AI `Ba` (already shown) |
| – | Hinge axis | Centre of rotation of the condyle | AI, derived: midpoint of the medial and lateral condylar poles (`RMCo`/`RLCo`, `LMCo`/`LLCo`) → `HA_R`/`HA_L` |
| – | Pterygoid | Post.-sup. side of the pterygoid fissure (11 o'clock of the inverted drop) | manual (ALI's `RPF`/`LPF` sit at the palate level on Case 1: greater palatine foramina, not the fissure) |
| Na | Nasion | Most anterior point of the frontonasal suture | AI `N` (already shown) |
| Or | Orbitale | Lowest point of the infraorbital rim | AI `ROr` / `LOr` (already shown) |
| ANS | Anterior nasal spine | Tip of the spine | AI `ANS` (already shown) |
| PNS | Posterior nasal spine | End of the hard palate | AI `PNS` (already shown) |
| A | Point A | Deepest point of the anterior maxilla | AI `A` (already shown) |
| B | Point B | Deepest point of the anterior mandible | AI `B` (already shown) |
| PM | Promentale | Anterior inflexion point of the symphysis, between Pg and Me (not gnathion) | manual |
| Pg | Pogonion | Most anterior point of the symphysis | AI `Pog` (already shown) |
| Me | Menton | Lowest point of the symphysis (also used for gonion) | AI `Me` (already shown) |
| – | Corpus (inferior) | Lowest point of the inferior border, tangent at the start of the curve (for gonion) | manual (or derived from the bone) |
| – | Ramus (posterior) | Most convex part of the posterior ramus border, tangent (for gonion) | AI `RPRa` / `LPRa`, probable |
| Ar | Articulare | Posterior condyle border meets the skull base (radiographic) | manual, on the radiograph view |
| R3 | – | Lowest point of the sigmoid notch | AI `RSig` / `LSig`, probable |
| R1 | – | Deepest point of the anterior ramus border | AI `RARa` / `LARa`, probable |

## Page 2

| Code | Name | Definition (guide) | Source |
|---|---|---|---|
| – | Mx/Md 1 | Incisal tips and apices of the upper and lower central incisors | AI `UR1O`/`UL1O`/`LR1O`/`LL1O` (tips), `…1R` (apices) |
| – | Occlusal plane | Point at the upper premolar interproximal contact, on the occlusal plane | **not used** (surgeon): the occlusal plane comes from the upper premolar cusps `CUSP_R`/`CUSP_L` (AI `UR4O`/`UL4O`) |
| – | Mx/Md 6 | Distal contact point and apex of the upper and lower first molars | apex AI `…6R`; distal contact manual (the mesiobuccal cusps stay too) |
| – | Bregma | Top of the coronal suture | manual (often outside the CBCT field) |
| Clp | Posterior clinoid | Tip of the posterior clinoid process | manual |
| Ct | Condylion-temporal | Zygomatic arch root over the posterior inflexion of the articular eminence (radiographic) | manual, on the radiograph view (AI `RAE`/`LAE` = eminence, close) |
| – | Occipital squama | First contact on the occipital of the tangent to the inferior mandibular border | derived from the tangent, then on the bone (often outside the field) |
| – | ANS reference | 2 mm anterior to ANS | derived from ANS |
| Fm | Point Fm | Middle of the top of the maxillary frontal process, in line with M-Clp-Oc | manual |
| – | Atlas arch, inferior | Inferior part of the anterior arch of the atlas | manual (vertebrae, see below) |

## Page 3

| Code | Name | Definition (guide) | Source |
|---|---|---|---|
| M | Point M | Junction of the frontonasal and maxillonasal sutures | manual |
| Na' | Nasion prime | 2 mm anterior to Na | derived from Na |
| NP | Nasopalatine point | Anterior side of the nasopalatine canal orifice | AI `IF` (incisive foramen) |
| Od | Odontoid | Post.-sup. side of the top of the dens (about 11 o'clock) | manual (vertebrae) |
| OP | Posterior occipital | Occipital point in line with M-FM-Clp | manual (often outside the field) |
| PTM | – | Inferior tip of the pterygomaxillary fissure (inverted drop) | manual; also the Le Fort posterior stops |
| – | Atlas arch, superior | Superior part of the anterior arch of the atlas | manual (vertebrae) |
| – | Soft-tissue profile | (handwritten "Profil TM") | AMASSS skin, see soft_tissue_spike.md |

## Surgeon's decisions (2026-12-04)

- Kept, from the AI: Mx/Md 1 (tips and apices of 11, 21, 31, 41), first-molar apices, R1, R3, posterior ramus,
  gonions. NP = the AI's incisive foramen.
- Removed from the tool: canine cusps (13, 23, 33, 43), gnathion, condylions (replaced by the hinge axis, computed
  from the AI condylar poles), frontozygomatic sutures, zygomatic points.
- C2, C3, C4 (ALI points, not on the guide) removed; Od and the atlas arch points are clicked by hand on the
  slices. The AMASSS vertebrae and cranial base surfaces were tried and dropped: too rough (later, 2026-12-04).
- Na' and the ANS reference (2 mm anterior) are computed by the analyses, not clicked.

## Vertebrae, cranial base: how to click them

DentalSegmentator gives no vertebrae and no cranial base, so these points have no surface to click on.
- **Click them in the Coupes** (CBCT slices): the point lies on the slice clicked, at that slice's depth; scroll
  to the right slice first. No surface needed. (AMASSS `CV` / `CB` surfaces were tried, then dropped as too
  rough, surgeon, 2026-12-04.)
- Radiographic points (Ar, Ct) are 2D superimpositions: click them on the **radiograph view** (Section &
  Analysis) of the side projection.
- Points outside the CBCT field (bregma, OP, occipital squama): marked "hors champ" and skipped by the
  analyses that need them.

## Check on Case 1 (2026-12-04)

- Lower_Bones_1 run (ALI 112 points, 13.5 min): `RSig`/`LSig` (below and in front of the condyle), `RARa`/`LARa`
  (anterior ramus border, mid-height), `RPRa`/`LPRa` (posterior ramus border) are where R3, R1 and the posterior
  ramus point belong. Condylar poles 17 mm apart, 6 mm below condylion: the hinge point lies inside the condyle head.
  `RAF`/`LAF` = roof of the glenoid fossa, `RAE`/`LAE` = articular eminence (near Ct, not the same point).
- ALI `C2`, `C3` = anterior-inferior corner of the vertebral body (on the front of the AMASSS vertebra mask at
  their height), **not** the dens or the atlas. `C4` lands 0.7 mm from `C3` on this case: wrong, the CBCT field
  ends near C3-C4.
- AMASSS `CV` (3.5 min with `CB`): C1 + C2 + C3 as one mask (33.5 cm³), plus the hyoid as a separate piece.
  On the midline the dens tip stands clear above the anterior arch of the atlas (gap visible): **Od and the
  superior atlas arch point can be found automatically** (highest midline point of the dens; top of the most
  anterior part). The inferior atlas arch point is merged with C2 in the mask: manual for now.
- AMASSS `CB` (cranial base, 64 cm³): gives a surface for the clinoids, sella and occipital points.
