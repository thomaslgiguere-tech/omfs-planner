"""Anatomical landmarks: named points clicked on a mesh surface (porion, nasion, mental foramen, ...).

Each landmark is an Empty (an object with no mesh: just a position) with role LANDMARK and
`obj.omfs.landmark` set to its id. Placing one never changes the mesh it sits on.
Landmarks are the building block for the reference frame, the osteotomy safety distances
and the movement measurements.
"""

import bpy
from bpy_extras import view3d_utils

from . import locking, roles

COLLECTION = "Landmarks"

# (id, name, description, group). Groups are only for the panel layout.
LANDMARKS = (
    ('PO_R', "Porion R", "Highest point of the right external auditory meatus", "Reference frame"),
    ('PO_L', "Porion L", "Highest point of the left external auditory meatus", "Reference frame"),
    ('OR_R', "Orbitale R", "Lowest point of the right infraorbital margin", "Reference frame"),
    ('OR_L', "Orbitale L", "Lowest point of the left infraorbital margin", "Reference frame"),
    ('N', "Nasion", "Midline point of the frontonasal suture", "Reference frame"),
    ('BA', "Basion", "Midline point on the anterior margin of the foramen magnum", "Reference frame"),
    ('MF_R', "Mental foramen R", "Centre of the right mental foramen", "Mandible"),
    ('MF_L', "Mental foramen L", "Centre of the left mental foramen", "Mandible"),
    ('CA_R', "Canine apex R", "Root apex of the right mandibular canine", "Mandible"),
    ('CA_L', "Canine apex L", "Root apex of the left mandibular canine", "Mandible"),
    ('POG', "Pogonion", "Most anterior point of the bony chin", "Mandible"),
    ('ME', "Menton", "Lowest point of the mandibular symphysis", "Mandible"),
    ('ANS', "ANS", "Anterior nasal spine: tip of the spine", "Maxilla and occlusion"),
    ('PNS', "PNS", "Posterior nasal spine: posterior end of the hard palate", "Maxilla and occlusion"),
    ('A', "Point A", "Deepest midline point of the maxillary concavity, between ANS and the upper incisors",
     "Maxilla and occlusion"),
    ('B', "Point B", "Deepest midline point of the mandibular concavity, between the lower incisors and pogonion",
     "Maxilla and occlusion"),
    ('UI', "Upper incisor midline", "Incisal edge of the upper incisors at the dental midline (between the centrals)",
     "Maxilla and occlusion"),
    ('LI', "Lower incisor midline", "Incisal edge of the lower incisors at the dental midline (between the centrals)",
     "Maxilla and occlusion"),
    ('CUSP_R', "Upper premolar cusp R", "Buccal cusp tip of the right upper premolar (occlusal plane)",
     "Maxilla and occlusion"),
    ('CUSP_L', "Upper premolar cusp L", "Buccal cusp tip of the left upper premolar (occlusal plane)",
     "Maxilla and occlusion"),
    ('U6_R', "Molar 16 MB cusp", "Mesiobuccal cusp tip of the upper right first molar", "Maxilla and occlusion"),
    ('U6_L', "Molar 26 MB cusp", "Mesiobuccal cusp tip of the upper left first molar", "Maxilla and occlusion"),
    ('L6_R', "Molar 46 MB cusp", "Mesiobuccal cusp tip of the lower right first molar", "Maxilla and occlusion"),
    ('L6_L', "Molar 36 MB cusp", "Mesiobuccal cusp tip of the lower left first molar", "Maxilla and occlusion"),
    # The surgeon's cephalometric guide (docs/cephalometric_landmarks.md, 2026-12-04): the AI (ALI-CBCT) places
    # what it can, the others are clicked. Own groups, so the genioplasty chain stays MF, CA, POG, ME.
    ('U1_R', "Incisor 11 tip", "Incisal tip of the upper right central incisor (Mx 1)", "Incisor and molar axes"),
    ('U1A_R', "Incisor 11 apex", "Root apex of the upper right central incisor (Mx 1)", "Incisor and molar axes"),
    ('U1_L', "Incisor 21 tip", "Incisal tip of the upper left central incisor (Mx 1)", "Incisor and molar axes"),
    ('U1A_L', "Incisor 21 apex", "Root apex of the upper left central incisor (Mx 1)", "Incisor and molar axes"),
    ('L1_R', "Incisor 41 tip", "Incisal tip of the lower right central incisor (Md 1)", "Incisor and molar axes"),
    ('L1A_R', "Incisor 41 apex", "Root apex of the lower right central incisor (Md 1)", "Incisor and molar axes"),
    ('L1_L', "Incisor 31 tip", "Incisal tip of the lower left central incisor (Md 1)", "Incisor and molar axes"),
    ('L1A_L', "Incisor 31 apex", "Root apex of the lower left central incisor (Md 1)", "Incisor and molar axes"),
    ('U6D_R', "Molar 16 distal contact", "Distal contact point of the upper right first molar (Mx 6)",
     "Incisor and molar axes"),
    ('U6A_R', "Molar 16 apex", "Root apex of the upper right first molar (Mx 6)", "Incisor and molar axes"),
    ('U6D_L', "Molar 26 distal contact", "Distal contact point of the upper left first molar (Mx 6)",
     "Incisor and molar axes"),
    ('U6A_L', "Molar 26 apex", "Root apex of the upper left first molar (Mx 6)", "Incisor and molar axes"),
    ('L6D_R', "Molar 46 distal contact", "Distal contact point of the lower right first molar (Md 6)",
     "Incisor and molar axes"),
    ('L6A_R', "Molar 46 apex", "Root apex of the lower right first molar (Md 6)", "Incisor and molar axes"),
    ('L6D_L', "Molar 36 distal contact", "Distal contact point of the lower left first molar (Md 6)",
     "Incisor and molar axes"),
    ('L6A_L', "Molar 36 apex", "Root apex of the lower left first molar (Md 6)", "Incisor and molar axes"),
    ('GO_R', "Gonion R", "Most posterior-inferior point of the right mandibular angle", "Mandible (orthognathic)"),
    ('GO_L', "Gonion L", "Most posterior-inferior point of the left mandibular angle", "Mandible (orthognathic)"),
    ('HA_R', "Hinge axis R", "Centre of rotation of the right condyle (between its medial and lateral poles)",
     "Mandible (orthognathic)"),
    ('HA_L', "Hinge axis L", "Centre of rotation of the left condyle (between its medial and lateral poles)",
     "Mandible (orthognathic)"),
    ('R1_R', "R1 R", "Deepest point of the anterior border of the right ramus", "Mandible (orthognathic)"),
    ('R1_L', "R1 L", "Deepest point of the anterior border of the left ramus", "Mandible (orthognathic)"),
    ('R3_R', "R3 R", "Lowest point of the right sigmoid notch", "Mandible (orthognathic)"),
    ('R3_L', "R3 L", "Lowest point of the left sigmoid notch", "Mandible (orthognathic)"),
    ('RA_R', "Posterior ramus R", "Most convex part of the posterior border of the right ramus (for gonion)",
     "Mandible (orthognathic)"),
    ('RA_L', "Posterior ramus L", "Most convex part of the posterior border of the left ramus (for gonion)",
     "Mandible (orthognathic)"),
    ('CI_R', "Inferior corpus R", "Lowest point of the right inferior border, start of the curve (for gonion)",
     "Mandible (orthognathic)"),
    ('CI_L', "Inferior corpus L", "Lowest point of the left inferior border, start of the curve (for gonion)",
     "Mandible (orthognathic)"),
    ('AR_R', "Articulare R", "Posterior border of the right condyle meets the skull base", "Mandible (orthognathic)"),
    ('AR_L', "Articulare L", "Posterior border of the left condyle meets the skull base", "Mandible (orthognathic)"),
    ('PM', "Promentale", "Anterior inflexion point of the symphysis, between pogonion and menton",
     "Mandible (orthognathic)"),
    ('S', "Sella", "Centre of the sella turcica", "Cranial base"),
    ('CLP', "Posterior clinoid", "Tip of the posterior clinoid process (behind the sella)", "Cranial base"),
    ('PT_R', "Pterygoid R", "Post.-sup. side of the right pterygomaxillary fissure (11 o'clock of the drop)",
     "Cranial base"),
    ('PT_L', "Pterygoid L", "Post.-sup. side of the left pterygomaxillary fissure (11 o'clock of the drop)",
     "Cranial base"),
    ('PTM_R', "PTM R", "Inferior tip of the right pterygomaxillary fissure (inverted drop)", "Cranial base"),
    ('PTM_L', "PTM L", "Inferior tip of the left pterygomaxillary fissure (inverted drop)", "Cranial base"),
    ('CT_R', "Condylion-temporal R", "Right zygomatic arch root over the posterior inflexion of the articular "
     "eminence", "Cranial base"),
    ('CT_L', "Condylion-temporal L", "Left zygomatic arch root over the posterior inflexion of the articular "
     "eminence", "Cranial base"),
    ('BREGMA', "Bregma", "Top of the coronal suture (often outside the CBCT field)", "Cranial base"),
    ('OCC', "Occipital squama", "First contact on the occipital of the tangent to the inferior mandibular border",
     "Cranial base"),
    ('OP', "Posterior occipital", "Occipital point in line with M, Fm and the posterior clinoid", "Cranial base"),
    ('OD', "Odontoid", "Post.-sup. side of the top of the dens (about 11 o'clock)", "Cervical spine"),
    ('ATL_S', "Atlas arch, superior", "Superior part of the anterior arch of the atlas (C1)", "Cervical spine"),
    ('ATL_I', "Atlas arch, inferior", "Inferior part of the anterior arch of the atlas (C1)", "Cervical spine"),
    ('NP', "Nasopalatine point", "Anterior side of the nasopalatine canal orifice (incisive foramen)", "Face"),
    ('M_R', "Point M R", "Junction of the right frontonasal and maxillonasal sutures", "Face"),
    ('M_L', "Point M L", "Junction of the left frontonasal and maxillonasal sutures", "Face"),
    ('FM_R', "Point Fm R", "Middle of the top of the right frontal process of the maxilla", "Face"),
    ('FM_L', "Point Fm L", "Middle of the top of the left frontal process of the maxilla", "Face"),
)
BY_ID = {lm[0]: lm for lm in LANDMARKS}

DISPLAY_SIZE = 1.5  # mm, radius of the sphere drawn around each landmark

# Landmarks clicked with the mandible hidden (surgeon, 2026-11-30): the lower apices sit inside the bone, on the
# CBCT tooth roots. The mandible comes back as soon as the next landmark is not one of these.
HIDE_MANDIBLE = {'CA_R', 'CA_L', 'L1A_R', 'L1A_L', 'L6A_R', 'L6A_L'}
MANDIBLE_LANDMARKS = ('MF_R', 'MF_L', 'POG', 'ME')     # placed on the mandible: their surface is the bone to hide


def next_missing(scene, landmark_id):
    """The next landmark of the same panel group not placed yet, in panel order (or None): one click places a
    landmark, the next click the following one, without going back to the sidebar."""
    group = BY_ID[landmark_id][3]
    ids = [lm[0] for lm in LANDMARKS]
    for other in ids[ids.index(landmark_id) + 1:]:
        if BY_ID[other][3] == group and find(scene, other) is None:
            return other
    return None


def mandibles(scene):
    """The mandible meshes to hide for the canine apices: the bone the mandibular landmarks sit on, else every
    bone whose name says mandible."""
    found = []
    for lm in MANDIBLE_LANDMARKS:
        obj = find(scene, lm)
        bone = scene.objects.get(obj.omfs.surface) if obj is not None else None
        if bone is not None and bone.omfs.role == 'BONE' and bone not in found:
            found.append(bone)
    if not found:
        found = [o for o in scene.objects if o.type == 'MESH' and o.omfs.role == 'BONE'
                 and ("mandib" in o.name.lower())]
    return found


def find(scene, landmark_id):
    for obj in scene.objects:
        if obj.omfs.role == 'LANDMARK' and obj.omfs.landmark == landmark_id:
            return obj
    return None


def all_landmarks(scene):
    return [obj for obj in scene.objects if obj.omfs.role == 'LANDMARK']


def landmarks_visible(scene):
    return any(not obj.hide_get() for obj in all_landmarks(scene))


def landmark_collection(scene):
    coll = bpy.data.collections.get(COLLECTION)
    if coll is None:
        coll = bpy.data.collections.new(COLLECTION)
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    return coll


AI_TAG = "IA"     # obj.omfs.made_by of a landmark proposed by the AI (orange ball) until the surgeon re-places it


def place(scene, landmark_id, location, surface=None, made_by=""):
    """Create the landmark, or move it if it already exists. Returns the Empty. made_by=AI_TAG for a landmark
    proposed by the AI; placing it again by hand (default "") makes it the surgeon's."""
    obj = find(scene, landmark_id)
    if obj is None:
        name = BY_ID[landmark_id][1]
        obj = bpy.data.objects.new(name, None)   # None data = Empty
        landmark_collection(scene).objects.link(obj)
        obj.empty_display_type = 'SPHERE'
        obj.empty_display_size = DISPLAY_SIZE
        obj.show_name = True       # label in the viewport
        obj.show_in_front = True   # visible through bone
        obj.omfs.role = 'LANDMARK'
        obj.omfs.landmark = landmark_id
    locking.set_locked(obj, False)
    obj.hide_set(False)   # placing a landmark shows it, even if the others are hidden
    obj.location = location
    obj.omfs.surface = surface.name if surface else ""
    obj.omfs.made_by = made_by
    locking.set_locked(obj, True)  # moved only by placing it again
    return obj


def viewport_region_under_mouse(area, event):
    """The 3D view's main region and the mouse position inside it, or None if the mouse is elsewhere.

    Uses window coordinates: when the operator starts from a sidebar button, context.region
    is the sidebar, not the 3D view.
    """
    for region in area.regions:
        if region.type == 'WINDOW':
            x, y = event.mouse_x - region.x, event.mouse_y - region.y
            if 0 <= x < region.width and 0 <= y < region.height:
                return region, (x, y)
    return None


def surface_hit(context, region, mouse):
    """Raycast from the mouse into the scene: (location, object) of the first anatomy hit, or None.

    Helpers such as the reference planes are skipped: the ray continues past them.
    """
    rv3d = region.data
    origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, mouse)
    direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, mouse)
    depsgraph = context.evaluated_depsgraph_get()
    for _ in range(10):
        hit, location, _normal, _index, obj, _matrix = context.scene.ray_cast(depsgraph, origin, direction)
        if not hit:
            return None
        if obj.omfs.role not in roles.NOT_SURFACES:
            return location, obj
        origin = location + direction * 0.01   # 0.01 mm past the helper
    return None


def object_hit(context, region, mouse, obj):
    """Raycast from the mouse against one object only: world location of the hit, or None (also when the object is
    not in the current view layer: no evaluated mesh to hit)."""
    if obj is None or obj.name not in context.view_layer.objects:
        return None
    rv3d = region.data
    origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, mouse)
    direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, mouse)
    to_local = obj.matrix_world.inverted()
    hit, location, _normal, _index = obj.ray_cast(
        to_local @ origin, to_local.to_3x3() @ direction, depsgraph=context.evaluated_depsgraph_get())
    return obj.matrix_world @ location if hit else None


def object_face_hit(context, region, mouse, obj):
    """Raycast from the mouse against one object only: index of the face hit, or None."""
    rv3d = region.data
    origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, mouse)
    direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, mouse)
    to_local = obj.matrix_world.inverted()
    hit, _location, _normal, index = obj.ray_cast(
        to_local @ origin, to_local.to_3x3() @ direction, depsgraph=context.evaluated_depsgraph_get())
    return index if hit else None


class OMFS_OT_place_landmark(bpy.types.Operator):
    """Click on a surface, or on a CBCT slice (Coupes), to place this landmark, then the next missing ones of its
    group follow click after click (Esc or right-click to stop)"""
    bl_idname = "omfs.place_landmark"
    bl_label = "Place Landmark"
    bl_options = {'REGISTER', 'UNDO'}

    landmark_id: bpy.props.StringProperty()

    @classmethod
    def description(cls, context, properties):
        lm = BY_ID.get(properties.landmark_id)
        return f"Click on the surface or on a slice to place {lm[1]}: {lm[2]}" if lm else cls.__doc__

    def invoke(self, context, event):
        if self.landmark_id not in BY_ID:
            self.report({'ERROR'}, f"Unknown landmark {self.landmark_id!r}")
            return {'CANCELLED'}
        self.area = context.area if context.area and context.area.type == 'VIEW_3D' else next(
            (a for a in context.screen.areas if a.type == 'VIEW_3D'), None)
        if self.area is None:
            self.report({'ERROR'}, "No 3D viewport")
            return {'CANCELLED'}
        self.hidden = []                 # names of the mandibles this operator hid (shown again at the end)
        self.start(context, self.landmark_id)
        context.window.cursor_modal_set('CROSSHAIR')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def start(self, context, landmark_id):
        """Make this landmark the one the next click places; mandible hidden for the canine apices only."""
        self.landmark_id = landmark_id
        if landmark_id in HIDE_MANDIBLE:
            for bone in mandibles(context.scene):
                if not bone.hide_get():
                    bone.hide_set(True)
                    self.hidden.append(bone.name)
        else:
            self.show_mandibles(context)
        name = BY_ID[landmark_id][1]
        hidden = "   (mandible hidden: click the root apex)" if self.hidden else ""
        self.area.header_text_set(f"Click on the surface or on a slice to place {name}{hidden}   |   "
                                  "Esc / right-click: stop")
        self.area.tag_redraw()

    def show_mandibles(self, context):
        for name in self.hidden:
            bone = context.scene.objects.get(name)
            if bone is not None:
                bone.hide_set(False)
        self.hidden = []

    def finish(self, context):
        self.show_mandibles(context)
        self.area.header_text_set(None)
        context.window.cursor_modal_restore()

    def modal(self, context, event):
        try:
            return self.handle(context, event)
        except Exception as error:      # never leave the mandible hidden or the cursor stuck
            self.finish(context)
            self.report({'ERROR'}, f"Placement interrompu : {error}")
            return {'CANCELLED'}

    def handle(self, context, event):
        from . import slice_viewer
        on_slice = slice_viewer.slice_under_mouse(context.window, event)
        if event.type == 'RIGHTMOUSE' and on_slice is not None:
            return {'PASS_THROUGH'}   # right drag on a slice: window / level, as usual
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            self.finish(context)
            return {'FINISHED'}       # the landmarks already placed stay (and stay undoable)
        if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            if on_slice is not None:          # on a slice: the point clicked, at the slice's depth
                location = slice_viewer.point_on_slice(on_slice[0], event)
                surface = nearest_surface(context.scene, location)     # information only: may be far
                where = "on the slice"
            else:
                under_mouse = viewport_region_under_mouse(self.area, event)
                if under_mouse is None:
                    return {'PASS_THROUGH'}   # click in the sidebar or elsewhere: let it through
                result = surface_hit(context, *under_mouse)
                if result is None:
                    self.report({'WARNING'}, "No surface under the mouse: click on a mesh or on a slice")
                    return {'RUNNING_MODAL'}
                location, surface = result
                where = f"on {surface.name}"
            placed = BY_ID[self.landmark_id][1]
            place(context.scene, self.landmark_id, location, surface)
            following = next_missing(context.scene, self.landmark_id)
            if following is None:
                self.finish(context)
                self.report({'INFO'}, f"{placed} placed {where}")
                return {'FINISHED'}
            self.report({'INFO'}, f"{placed} placed {where}; next: {BY_ID[following][1]}")
            self.start(context, following)
            return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}   # orbit, pan and zoom (and the slices' wheel) keep working while placing


class OMFS_OT_delete_landmark(bpy.types.Operator):
    """Delete this landmark"""
    bl_idname = "omfs.delete_landmark"
    bl_label = "Delete Landmark"
    bl_options = {'REGISTER', 'UNDO'}

    landmark_id: bpy.props.StringProperty()

    def execute(self, context):
        obj = find(context.scene, self.landmark_id)
        if obj is not None:
            bpy.data.objects.remove(obj)
        return {'FINISHED'}


class OMFS_OT_toggle_landmarks(bpy.types.Operator):
    """Show or hide all landmarks (e.g. once the reference frame is approved)"""
    bl_idname = "omfs.toggle_landmarks"
    bl_label = "Toggle Landmarks"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        hide = landmarks_visible(context.scene)
        for obj in all_landmarks(context.scene):
            obj.hide_set(hide)
        return {'FINISHED'}


# --- AI landmarks (computed in the background by new_case: segmentation/landmarks_ai.py) -------------------

def nearest_surface(scene, point):
    """The BONE / TEETH mesh closest to a point (the landmark's "placed on"), or None."""
    best, found = None, None
    for obj in scene.objects:
        if obj.type != 'MESH' or obj.omfs.role not in ('BONE', 'TEETH'):
            continue
        ok, location, _normal, _index = obj.closest_point_on_mesh(obj.matrix_world.inverted() @ point)
        if ok:
            distance = (obj.matrix_world @ location - point).length
            if best is None or distance < best:
                best, found = distance, obj
    return found


def _ali_coords():
    """segmentation/ali_coords.py (numpy only), the one table ALI label -> our landmark; None if not found."""
    import importlib.util
    from . import new_case
    path = new_case.segmentation_folder() / "ali_coords.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("omfs_ali_coords", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def show_ai(scene, result):
    """Put the AI landmarks of a landmarks_ai.py result into the plan: tagged AI (orange). A landmark the surgeon
    placed by hand is never overwritten. Returns (placed, kept by hand)."""
    import json
    from pathlib import Path
    from mathutils import Vector
    data = json.loads(Path(result).read_text())
    points = data.get("omfs", {})
    if data.get("ali"):           # mapped again with today's table: an older result shows the newer landmarks too
        mapping = _ali_coords()
        if mapping is not None:
            points = {k: list(v) for k, v in mapping.to_omfs(data["ali"], (0.0, 0.0, 0.0)).items()}
    placed, kept = [], []
    for landmark_id, point in points.items():
        if landmark_id not in BY_ID:
            continue
        existing = find(scene, landmark_id)
        if existing is not None and existing.omfs.made_by != AI_TAG:
            kept.append(landmark_id)
            continue
        point = Vector(point)
        place(scene, landmark_id, point, nearest_surface(scene, point), made_by=AI_TAG)
        placed.append(landmark_id)
    return placed, kept


def ai_to_check(scene):
    return [obj for obj in all_landmarks(scene) if obj.omfs.made_by == AI_TAG]


class OMFS_OT_show_ai_landmarks(bpy.types.Operator):
    """Mettre dans le plan les repères calculés par l'IA (orange, avec leur nom). Un repère placé à la main n'est
    jamais remplacé ; Redo sur un repère IA le rend vôtre (vert)"""
    bl_idname = "omfs.show_ai_landmarks"
    bl_label = "Afficher les repères IA"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        from . import new_case
        return new_case.landmarks_ready(context.scene) is not None

    def execute(self, context):
        from . import new_case
        placed, kept = show_ai(context.scene, new_case.landmarks_ready(context.scene))
        text = f"{len(placed)} repères IA placés (orange)"
        if kept:
            text += f" ; {len(kept)} gardés, placés à la main : " + ", ".join(BY_ID[k][1] for k in kept)
        if placed and not any(find(context.scene, k).omfs.surface for k in placed):
            text += " ; pas encore d'os dans le plan : leur os leur sera donné à l'import de la segmentation"
            self.report({'WARNING'}, text)
        else:
            self.report({'INFO'}, text)
        return {'FINISHED'}


class OMFS_OT_run_ai_landmarks(bpy.types.Operator):
    """Calculer (de nouveau) les repères par IA sur le CBCT du cas, en arrière-plan"""
    bl_idname = "omfs.run_ai_landmarks"
    bl_label = "Calculer les repères IA"

    @classmethod
    def poll(cls, context):
        from . import new_case
        cbct = new_case.clean(context.scene.omfs_case.cbct)
        return cbct is not None and cbct.exists() and not new_case.landmarks_running()

    def execute(self, context):
        from . import new_case
        case = context.scene.omfs_case
        what = new_case.start_case_landmarks(context.scene, new_case.clean(case.cbct), force=True)
        if case.lm_status == 'FAILED':
            self.report({'ERROR'}, case.lm_message)
            return {'CANCELLED'}
        self.report({'INFO'}, what)
        return {'FINISHED'}


class OMFS_OT_cancel_ai_landmarks(bpy.types.Operator):
    """Arrêter le calcul des repères IA"""
    bl_idname = "omfs.cancel_ai_landmarks"
    bl_label = "Arrêter"

    def execute(self, context):
        from . import new_case
        new_case.cancel_landmarks()
        return {'FINISHED'}


classes = (OMFS_OT_place_landmark, OMFS_OT_delete_landmark, OMFS_OT_toggle_landmarks, OMFS_OT_show_ai_landmarks,
           OMFS_OT_run_ai_landmarks, OMFS_OT_cancel_ai_landmarks)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
