"""Coupes: a DICOM-style slice viewer next to the 3D view. The 3D viewport is split (2026-12-04, surgeon's choice):
a column of three small locked orthographic views on the left shows the CBCT in grayscale (axial, sagittal,
coronal, top to bottom), the large view on the right stays the ordinary 3D view (orbit, pan, zoom), where the three
slice planes are drawn among the meshes. The column is made of real Blender areas: its borders can be dragged.
Every visible mesh of the scene (bone, teeth, nerve, scans, segments, guides...) is drawn on each slice as a
contour in its own colour: the check that the AI segmentation follows the gray image.

DRAFT (2026-11-21), see docs/slice_viewer.md. Strictly non-destructive and memory-only, like volume_scene.py:
the volume is patient data, it is never written into the .blend; slices are drawn by draw handlers, no objects.

Mouse in a slice view (one modal operator, events elsewhere pass through):
  wheel                    next / previous slice (trackpad: two-finger swipe)
  left + right held, drag  scroll along the view's slices (up = next)
  left click / drag        move the crosshair (the two other slices follow)
  right drag               window (horizontal) / level (vertical)
  Ctrl + wheel             zoom          middle drag   pan

Landmarks: "Place" then a click on a slice puts the landmark on that slice (depth = the slice's), see landmarks.py;
landmarks near a slice are drawn on it.

Blender concepts: an area is one editor of the window (View > Area > Vertical / Horizontal Split makes two of
one; dragging the border between two areas resizes them); a draw handler is Python code that draws in a viewport each time it redraws (nothing is added to the
scene); a modal operator is a tool that keeps receiving the mouse until it ends. No Meshmixer equivalent
(Meshmixer has no CT viewer).
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import blf
import bpy
import gpu
import numpy as np
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import params, roles, slice_core as sc
from .ui import draw_text

# The three slice views, top to bottom of the column (Slicer's colours: red axial, yellow sagittal, green coronal).
QUARTERS = ('AXIAL', 'SAGITTAL', 'CORONAL')
BLENDER_AXIS = {'AXIAL': 'BOTTOM', 'CORONAL': 'FRONT', 'SAGITTAL': 'RIGHT'}   # same screen axes as slice_core.VIEWS
LABELS = {'AXIAL': "Axiale", 'CORONAL': "Coronale", 'SAGITTAL': "Sagittale"}
DEPTH_LETTER = {'AXIAL': "S", 'CORONAL': "A", 'SAGITTAL': "L"}
COLORS = {'AXIAL': (0.95, 0.33, 0.30, 1.0), 'SAGITTAL': (0.95, 0.85, 0.30, 1.0), 'CORONAL': (0.45, 0.80, 0.40, 1.0)}
AXIS_LETTERS = ("R", "L", "A", "P", "I", "S")   # -x, +x, -y, +y, -z, +z in LPS


class _State:
    volume = None          # slice_core.Volume: memory only
    area = 0               # as_pointer() of the large 3D view (free)
    slice_areas = []       # [(area pointer, view)]: the column of slice views, top to bottom
    regions = {}           # RegionView3D.as_pointer() -> view, for the three slice views
    layout_step = 0        # area splits done so far (one per timer tick: a new area has no size before)
    wl_unit = 1.0          # gray values per mouse pixel for window / level
    modal = False
    hover = None           # (rv3d pointer, LPS point, gray value) under the mouse
    images = {}            # view -> (key, raw slice image, corners)
    textures = {}          # view -> (key, GPUTexture)
    triangles = {}         # object name -> (key, triangles (N, 3, 3) float32, low (N, 3), high (N, 3))
    contours = {}          # view -> (key, [(colour, segments (M, 2, 3))])
    versions = {}          # object name -> geometry version (depsgraph updates)


S = _State
_handles = []


def _reset():
    S.volume, S.area, S.slice_areas, S.regions, S.hover, S.layout_step = None, 0, [], {}, None, 0
    S.images, S.textures, S.triangles, S.contours = {}, {}, {}, {}


# --- Settings ---------------------------------------------------------------------------------------------------

def _changed(self, context):
    _sync_depths()
    _redraw()


class OMFS_SliceSettings(bpy.types.PropertyGroup):
    center: bpy.props.FloatVectorProperty(
        name="Croisement", size=3, subtype='TRANSLATION', unit='LENGTH', update=_changed,
        description="Point où se croisent les trois coupes (mm, coordonnées du patient LPS)")
    window: bpy.props.FloatProperty(name="Fenêtre", min=1.0, update=_changed,
                                    description="Largeur de l'échelle de gris (valeurs du CBCT)")
    level: bpy.props.FloatProperty(name="Niveau", update=_changed, description="Centre de l'échelle de gris")
    show_contours: bpy.props.BoolProperty(name="Contours des maillages", default=True, update=_changed,
                                          description="Chaque maillage visible dessiné sur les coupes, dans sa couleur")
    show_planes: bpy.props.BoolProperty(name="Coupes dans la vue 3D", default=True, update=_changed,
                                        description="Les trois coupes dessinées parmi les maillages dans la vue 3D")
    contour_width: bpy.props.FloatProperty(name="Épaisseur", default=params.SLICE_CONTOUR_WIDTH, min=0.5, max=8.0,
                                           update=_changed, description="Épaisseur des contours, en pixels")


def settings(context=None):
    return (context or bpy.context).scene.omfs_slices


# --- Viewer area and regions ------------------------------------------------------------------------------------

def _find_area(pointer):
    """(window, area) of an area pointer, or None (closed by hand, or another file)."""
    if not pointer:
        return None
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.as_pointer() == pointer:
                return window, area
    return None


def _viewer():
    """(window, area) of the large 3D view, or None."""
    return _find_area(S.area)


def _slice_views():
    """[(window, area, view)] of the slice views still open, top to bottom."""
    found = []
    for pointer, view in S.slice_areas:
        hit = _find_area(pointer)
        if hit:
            found.append((hit[0], hit[1], view))
    return found


def _quarters(_area=None):
    """[(region, view)] of the slice views' main regions."""
    found = []
    for _window, area, _view in _slice_views():
        for region in area.regions:
            if region.type == 'WINDOW' and region.data and region.data.as_pointer() in S.regions:
                found.append((region, S.regions[region.data.as_pointer()]))
    return found


def _redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _sync_depths():
    """Keep each slice view's centre on its slice (depth only: the user's pan is kept)."""
    if S.volume is None:
        return
    center = Vector(settings().center)
    for region, view in _quarters():
        scroll = Vector(sc.axes(view)[3])
        rv3d = region.data
        loc = Vector(rv3d.view_location)
        rv3d.view_location = loc + scroll * (scroll.dot(center) - scroll.dot(loc))


# --- Slices as textures -----------------------------------------------------------------------------------------

def _depth(view, center):
    return round(float(np.dot(center, sc.axes(view)[2])), 4)


def _slice(view, center):
    """(raw image, corners) of a view's slice, resampled only when its depth changes."""
    key = (id(S.volume), _depth(view, center))
    hit = S.images.get(view)
    if hit and hit[0] == key:
        return hit[1], hit[2]
    image, corners = sc.reslice(S.volume, view, center, params.SLICE_PIXEL)
    S.images[view] = (key, image, corners)
    return image, corners


def _texture(view, prefs):
    center = np.array(prefs.center)
    image, corners = _slice(view, center)
    key = (id(S.volume), _depth(view, center), round(prefs.window, 3), round(prefs.level, 3))
    hit = S.textures.get(view)
    if hit and hit[0] == key:
        return hit[1], corners
    gray = sc.window_level(image, prefs.window, prefs.level)
    rgba = np.empty(gray.shape + (4,), np.float32)
    rgba[..., :3] = gray[..., None]
    rgba[..., 3] = 1.0
    try:
        buffer = gpu.types.Buffer('FLOAT', rgba.size, rgba.ravel())        # numpy, fast (buffer protocol)
    except TypeError:
        buffer = gpu.types.Buffer('FLOAT', rgba.size, rgba.ravel().tolist())
    texture = gpu.types.GPUTexture((gray.shape[1], gray.shape[0]), format='RGBA16F', data=buffer)
    S.textures[view] = (key, texture)
    return texture, corners


def _draw_quad(texture, corners, on_top):
    shader = gpu.shader.from_builtin('IMAGE')
    batch = batch_for_shader(shader, 'TRI_FAN', {
        "pos": [tuple(map(float, c)) for c in corners], "texCoord": ((0, 0), (1, 0), (1, 1), (0, 1))})
    gpu.state.depth_test_set('NONE' if on_top else 'LESS_EQUAL')
    gpu.state.blend_set('NONE')
    shader.bind()
    shader.uniform_sampler("image", texture)
    batch.draw(shader)


def _draw_lines(points, colour, width, region):
    if len(points) == 0:
        return
    shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    batch = batch_for_shader(shader, 'LINES', {"pos": [tuple(map(float, p)) for p in points]})
    shader.bind()
    shader.uniform_float("viewportSize", (region.width, region.height))
    shader.uniform_float("lineWidth", width)
    shader.uniform_float("color", colour)
    batch.draw(shader)


# --- Meshes on the slices ---------------------------------------------------------------------------------------

def _surfaces(context):
    for obj in context.visible_objects:
        if obj.type != 'MESH':
            continue
        role = getattr(getattr(obj, "omfs", None), "role", 'OTHER')
        if role in roles.NOT_SURFACES:
            continue
        yield obj


def _triangles(obj, depsgraph):
    """World triangles of an object's evaluated mesh (modifiers included), with per-axis bounds per triangle."""
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.data
    key = (S.versions.get(obj.name, 0), tuple(tuple(r) for r in evaluated.matrix_world),
           len(mesh.vertices), len(mesh.loop_triangles))
    hit = S.triangles.get(obj.name)
    if hit and hit[0] == key:
        return hit[1:]
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    index = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get("vertices", index)
    matrix = np.array(evaluated.matrix_world, np.float32)
    world = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    tri = world[index.reshape(-1, 3)]
    low, high = tri.min(axis=1), tri.max(axis=1)
    S.triangles[obj.name] = (key, tri, low, high)
    return tri, low, high


def _contours(context, view, center):
    """[(colour, segments)] of the visible meshes on a view's slice."""
    _right, _up, normal, _scroll = sc.axes(view)
    axis = int(np.argmax(np.abs(normal)))       # the views are axis-aligned: the plane is coordinate = value
    value = float(center[axis])
    depsgraph = context.evaluated_depsgraph_get()
    objects = list(_surfaces(context))
    key = (round(value, 4), tuple((o.name, S.versions.get(o.name, 0), tuple(tuple(r) for r in o.matrix_world),
                                   tuple(o.color)) for o in objects))
    hit = S.contours.get(view)
    if hit and hit[0] == key:
        return hit[1]
    found = []
    for obj in objects:
        tri, low, high = _triangles(obj, depsgraph)
        near = (low[:, axis] <= value) & (high[:, axis] >= value)
        if not near.any():
            continue
        segments = sc.plane_segments(tri[near], center, normal)
        if len(segments):
            colour = tuple(obj.color[:3]) + (1.0,)
            found.append((colour, segments.reshape(-1, 3)))
    S.contours[view] = (key, found)
    return found


# --- Drawing ----------------------------------------------------------------------------------------------------

def _draw_view():
    context = bpy.context
    if S.volume is None or context.region_data is None:
        return
    prefs = settings(context)
    region = context.region
    view = S.regions.get(context.region_data.as_pointer())
    center = np.array(prefs.center)
    try:
        if view:                       # a slice view: the slice on top of everything, contours, crosshair
            texture, corners = _texture(view, prefs)
            _draw_quad(texture, corners, on_top=True)
            if prefs.show_contours:
                for colour, points in _contours(context, view, center):
                    _draw_lines(points, colour, prefs.contour_width, region)
            normal = sc.axes(view)[2]
            reach = float(np.linalg.norm(np.ptp(S.volume.corners(), axis=0)))
            for other in QUARTERS:
                if other == view:
                    continue
                direction = np.cross(normal, sc.axes(other)[2])
                _draw_lines([center - reach * direction, center + reach * direction], COLORS[other], 1.0, region)
        elif prefs.show_planes:        # the 3D view: the three slices among the meshes
            for other in QUARTERS:
                texture, corners = _texture(other, prefs)
                _draw_quad(texture, corners, on_top=False)
                outline = [corners[i] for i in (0, 1, 1, 2, 2, 3, 3, 0)]
                _draw_lines(outline, COLORS[other], 2.0, region)
    finally:
        gpu.state.depth_test_set('NONE')


def _screen_letter(rv3d, screen_axis):
    """LPS letter of a screen direction (e.g. the left edge of an axial slice shows 'R')."""
    world = rv3d.view_rotation @ Vector(screen_axis)
    i = max(range(3), key=lambda k: abs(world[k]))
    return AXIS_LETTERS[2 * i + (1 if world[i] > 0 else 0)]


def _draw_text():
    context = bpy.context
    if S.volume is None or context.region_data is None:
        return
    view = S.regions.get(context.region_data.as_pointer())
    if not view:
        return
    prefs, region, rv3d = settings(context), context.region, context.region_data
    scale = context.preferences.system.ui_scale
    size, pad = 13 * scale, 10 * scale
    center = np.array(prefs.center)
    index, count = sc.slice_index(S.volume, view, center)
    depth = float(np.dot(center, sc.axes(view)[3]))
    lines = [f"{LABELS[view]}   coupe {index + 1} / {count}   {DEPTH_LETTER[view]} {depth:+.1f} mm",
             f"F {prefs.window:.0f}   N {prefs.level:.0f}"]
    if S.hover and S.hover[0] == rv3d.as_pointer():
        p, value = S.hover[1], S.hover[2]
        lines.append(f"({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}) mm   valeur {value:.0f}")
    blf.size(0, size)
    blf.color(0, *COLORS[view])
    y = region.height - pad - size
    for line in lines:
        blf.position(0, pad, y, 0)
        blf.draw(0, line)
        blf.color(0, 0.9, 0.9, 0.9, 1.0)
        y -= size * 1.4
    blf.color(0, 0.9, 0.9, 0.9, 1.0)
    w, h = region.width, region.height
    for axis, (x, y) in (((-1, 0, 0), (pad, h / 2)), ((1, 0, 0), (w - pad - size, h / 2)),
                         ((0, 1, 0), (w / 2, h - pad - size * 4.5)), ((0, -1, 0), (w / 2, pad))):
        blf.position(0, x, y, 0)
        blf.draw(0, _screen_letter(rv3d, axis))
    _draw_landmarks(context, view, region, rv3d, center, size)


def landmarks_near(scene, view, center):
    """[(object, LPS location)] of the visible landmarks within SLICE_LANDMARK_MM of a view's slice."""
    from . import landmarks
    normal = np.array(sc.axes(view)[2])
    depth = float(np.dot(center, normal))
    found = []
    for obj in landmarks.all_landmarks(scene):
        if obj.hide_get() or obj.hide_viewport:     # not visible_get(): the slice view hides Empties itself
            continue
        location = np.array(obj.matrix_world.translation)
        if abs(float(np.dot(location, normal)) - depth) <= params.SLICE_LANDMARK_MM:
            found.append((obj, location))
    return found


def _draw_landmarks(context, view, region, rv3d, center, size):
    """Landmarks on (or close to) this slice: a dot in their ball colour (green, orange for the AI) + name."""
    from . import point_balls
    near = landmarks_near(context.scene, view, center)
    if not near:
        return
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    radius = params.SLICE_LANDMARK_RADIUS * context.preferences.system.ui_scale
    ring = [(np.cos(a), np.sin(a)) for a in np.linspace(0, 2 * np.pi, 17)]
    gpu.state.blend_set('ALPHA')
    for obj, location in near:
        xy = view3d_utils.location_3d_to_region_2d(region, rv3d, Vector(location))
        if xy is None:
            continue
        colour = tuple(point_balls.ball_colour(obj))[:3] + (1.0,)
        batch = batch_for_shader(shader, 'TRI_FAN', {"pos": [(xy.x, xy.y)] + [(xy.x + radius * c, xy.y + radius * s_)
                                                                             for c, s_ in ring]})
        shader.bind()
        shader.uniform_float("color", colour)
        batch.draw(shader)
        blf.color(0, *colour)
        blf.position(0, xy.x + radius + 3, xy.y + 3, 0)
        blf.draw(0, obj.name)
    gpu.state.blend_set('NONE')


# --- Mouse --------------------------------------------------------------------------------------------------------

def _under_mouse(window, event):
    """(region, view) of the slice view under the mouse, or None."""
    if S.volume is None or not any(w == window for w, _a, _v in _slice_views()):
        return None
    for region, view in _quarters():
        if region.x <= event.mouse_x < region.x + region.width and region.y <= event.mouse_y < region.y + region.height:
            return region, view
    return None


def _mouse_point(region, event, center):
    coord = (event.mouse_x - region.x, event.mouse_y - region.y)
    return np.array(view3d_utils.region_2d_to_location_3d(region, region.data, coord, Vector(center)))


def slice_under_mouse(window, event):
    """(region, view) of the slice view under the mouse, or None (public: landmarks.py places on the slices)."""
    return _under_mouse(window, event)


def point_on_slice(region, event):
    """The LPS point under the mouse on that slice view's slice: in the image plane, at the slice's depth."""
    return Vector(_mouse_point(region, event, settings().center))


class OMFS_OT_slices_mouse(bpy.types.Operator):
    """Souris dans les coupes (molette, gauche + droit, fenêtre / niveau, réticule); ailleurs, rien ne change"""
    bl_idname = "omfs.slices_mouse"
    bl_label = "Coupes : souris"
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        if S.modal:
            return {'CANCELLED'}
        S.modal = True
        self.left = self.right = False
        self.mode, self.target, self.start, self.acc = None, None, (0, 0, 0.0, 0.0), 0.0
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def finish(self):
        S.modal = False
        return {'FINISHED'}

    def modal(self, context, event):
        if S.volume is None:
            return self.finish()
        open_views = _slice_views()
        if not open_views:                     # the slice views were all closed by hand: the viewer ends
            _reset()
            _redraw()
            return self.finish()
        hit = self.target if self.mode else _under_mouse(context.window, event)
        if hit is None:
            if S.hover:
                S.hover = None
                _redraw()
            return {'PASS_THROUGH'}
        region, view = hit
        area = next((a for _w, a, _v in open_views if region in a.regions[:]), open_views[0][1])
        prefs = settings(context)
        center = np.array(prefs.center)
        kind, value = event.type, event.value

        if kind in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            sign = 1 if kind == 'WHEELUPMOUSE' else -1
            if event.ctrl:
                region.data.view_distance *= params.SLICE_ZOOM_STEP ** -sign
                area.tag_redraw()
            else:
                prefs.center = sc.step_center(S.volume, view, center, sign)
            return {'RUNNING_MODAL'}
        if kind == 'TRACKPADPAN':
            self.acc += event.mouse_y - event.mouse_prev_y
            self._scroll(prefs, view, center, params.SLICE_TRACKPAD_PIXELS)
            return {'RUNNING_MODAL'}

        if kind == 'LEFTMOUSE':
            if value == 'PRESS':
                self.left = True
                self._press(region, view, event, prefs)
            elif value == 'RELEASE':
                self.left = False
                if self.mode == 'CROSS':
                    self._crosshair(region, event, prefs)
                self.mode, self.target = None, None
            return {'RUNNING_MODAL'}
        if kind == 'RIGHTMOUSE':
            if value == 'PRESS':
                self.right = True
                self._press(region, view, event, prefs)
            elif value == 'RELEASE':
                self.right = False
                self.mode, self.target = None, None
            return {'RUNNING_MODAL'}
        if kind == 'MIDDLEMOUSE':
            if value == 'PRESS':
                self.mode, self.target = 'PAN', hit
                self.start = (event.mouse_x, event.mouse_y, 0.0, 0.0)
            elif value == 'RELEASE':
                self.mode, self.target = None, None
            return {'RUNNING_MODAL'}

        if kind in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            if self.mode == 'CROSS':
                moved = abs(event.mouse_x - self.start[0]) + abs(event.mouse_y - self.start[1])
                if moved >= params.SLICE_DRAG_THRESHOLD:
                    self._crosshair(region, event, prefs)
            elif self.mode == 'SCROLL':
                self.acc += event.mouse_y - event.mouse_prev_y
                self._scroll(prefs, view, center, params.SLICE_SCROLL_PIXELS)
            elif self.mode == 'WL':
                x0, y0, w0, l0 = self.start
                k = params.SLICE_WL_SPEED * S.wl_unit
                prefs.window = max(1.0, w0 + (event.mouse_x - x0) * k)
                prefs.level = l0 + (event.mouse_y - y0) * k
            elif self.mode == 'PAN':
                before = _mouse_point(region, type("E", (), {"mouse_x": event.mouse_prev_x,
                                                             "mouse_y": event.mouse_prev_y}), center)
                now = _mouse_point(region, event, center)
                region.data.view_location = Vector(region.data.view_location) + Vector(before - now)
                area.tag_redraw()
            else:
                point = _mouse_point(region, event, center)
                S.hover = (region.data.as_pointer(), point, float(S.volume.sample(point)))
                area.tag_redraw()
            return {'RUNNING_MODAL'}

        return {'PASS_THROUGH'}       # keyboard shortcuts keep working over the slices

    def _press(self, region, view, event, prefs):
        self.target = (region, view)
        self.acc = 0.0
        if self.left and self.right:
            self.mode = 'SCROLL'          # both buttons: scroll along the view's slices
        elif self.left:
            self.mode = 'CROSS'           # set on release, or while dragging past the threshold
        else:
            self.mode = 'WL'
        self.start = (event.mouse_x, event.mouse_y, prefs.window, prefs.level)

    def _scroll(self, prefs, view, center, pixels):
        steps = int(self.acc / pixels)
        if steps:
            self.acc -= steps * pixels
            prefs.center = sc.step_center(S.volume, view, center, steps)

    def _crosshair(self, region, event, prefs):
        point = _mouse_point(region, event, prefs.center)
        prefs.center = sc.clamp_center(S.volume, point)


# --- Open / close -------------------------------------------------------------------------------------------------

def load_volume(path):
    """A .nrrd read directly; DICOM (folder or .dcm), .nii(.gz), .mha converted first by
    segmentation/dicom_to_nrrd.py with SimpleITK (Blender has no DICOM reader), in a temporary folder deleted
    right after reading."""
    path = Path(path)
    if path.is_file() and path.name.lower().endswith(".nrrd"):
        return sc.read_nrrd(path)
    from . import new_case
    python, folder = new_case.segmentation_python(), new_case.segmentation_folder()
    script = folder / "dicom_to_nrrd.py"
    if not python.exists():
        raise RuntimeError(f"Python avec SimpleITK introuvable : {python} (Préférences de l'extension)")
    if not script.exists():
        raise RuntimeError(f"Dossier segmentation introuvable : {folder} (Préférences de l'extension)")
    work = Path(tempfile.mkdtemp(prefix="omfs_coupes_"))
    try:
        out = work / "volume.nrrd"
        done = subprocess.run([str(python), str(script), str(path), "--sortie", str(out)],
                              capture_output=True, text=True, timeout=params.DICOM_TIMEOUT)
        if done.returncode != 0 or not out.exists():
            raise RuntimeError("Lecture DICOM impossible :\n" + (done.stderr or done.stdout)[-1500:])
        volume = sc.read_nrrd(out)
        volume.path = str(path)
        return volume
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _main_region(area):
    return max((r for r in area.regions if r.type == 'WINDOW'), key=lambda r: r.width * r.height)


def _hide_chrome(window, area):
    """A slice view shows the image only: no header, tool settings, toolbar, sidebar, grid, axes, 3D cursor, view
    text, navigation gizmo or Empties (landmark names would show at every depth: landmarks near the slice are drawn
    by _draw_landmarks). Region visibility is changed inside an override of its own window, screen and area (else
    Blender crashes)."""
    space = area.spaces.active
    with bpy.context.temp_override(window=window, screen=window.screen, area=area):
        space.show_region_header = False
        space.show_region_toolbar = False
        space.show_region_ui = False
        space.show_region_tool_header = True        # off alone leaves it shown when the header was hidden first
        space.show_region_tool_header = False
    overlay = space.overlay
    overlay.show_floor = overlay.show_axis_x = overlay.show_axis_y = overlay.show_cursor = False
    overlay.show_text = overlay.show_stats = False
    space.show_gizmo_navigate = False
    space.show_object_viewport_empty = False


def _remember_rects(window):
    """The slice views' rectangles (shares of the window) on the screen: a file saved with them open gets them
    closed at load (the volume, memory only, is not in the file)."""
    w, h = max(window.width, 1), max(window.height, 1)
    window.screen["omfs_slice_rects"] = [[a.x / w, a.y / h, a.width / w, a.height / h] for _w, a, _v in _slice_views()]


def _build_layout():
    """Timer, one split per tick (a new area has no size before the next redraw). Blender 5.2: a vertical split
    at f gives the left part the share f, a horizontal split gives the bottom part the share f; which of the two
    is the new area varies (mouse position), so the parts are told apart by position, never by which is new.
      step 0: the 3D view -> slice column (left, SLICE_COLUMN_FACTOR) | large 3D view (right)
      step 1: the column -> top 2/3 | coronal (bottom 1/3)
      step 2: the top -> axial (top) | sagittal (middle)
      then each slice view is set up, and the mouse operator started."""
    if S.volume is None:
        return None
    step = S.layout_step
    if step == 0:
        hit = _viewer()
        if hit is None:
            return None
        window, area = hit
        before = {a.as_pointer() for a in window.screen.areas}
        with bpy.context.temp_override(window=window, screen=window.screen, area=area):
            bpy.ops.screen.area_split(direction='VERTICAL', factor=params.SLICE_COLUMN_FACTOR)
        new = [a for a in window.screen.areas if a.as_pointer() not in before]
        if not new:
            return None
        left, right = sorted((area, new[0]), key=lambda a: a.x)
        S.slice_areas = [(left.as_pointer(), 'AXIAL')]       # the column, split again below
        S.area = right.as_pointer()                          # the large 3D view
    elif step in (1, 2):
        hit = _find_area(S.slice_areas[0][0])
        if hit is None:
            return None
        window, area = hit
        before = {a.as_pointer() for a in window.screen.areas}
        with bpy.context.temp_override(window=window, screen=window.screen, area=area):
            bpy.ops.screen.area_split(direction='HORIZONTAL', factor=1 / 3 if step == 1 else 0.5)
        new = [a for a in window.screen.areas if a.as_pointer() not in before]
        if not new:
            return None
        top, bottom = sorted((area, new[0]), key=lambda a: -a.y)    # area.y: from the bottom of the window
        S.slice_areas[0] = (top.as_pointer(), 'AXIAL')       # split again at step 2
        # the lower part: coronal at step 1, sagittal (between axial and coronal) at step 2
        S.slice_areas.insert(1, (bottom.as_pointer(), 'CORONAL' if step == 1 else 'SAGITTAL'))
    else:
        _setup_views()
        return None
    S.layout_step += 1
    return 0.05


def _setup_views():
    """Each slice view gets its axis (Blender's Bottom / Right / Front are the radiological axial / sagittal /
    coronal), orthographic, locked rotation, centred on the volume; then the mouse operator starts."""
    views = _slice_views()
    if not views or S.volume is None:
        return
    prefs = settings()
    center = Vector(prefs.center)
    extent = float(np.ptp(S.volume.corners(), axis=0).max())
    view_prefs = bpy.context.preferences.view
    smooth, view_prefs.smooth_view = view_prefs.smooth_view, 0     # no animation: the location is set right after
    try:
        S.regions = {}
        for window, area, view in views:
            _hide_chrome(window, area)
            region = _main_region(area)
            rv3d = region.data
            rv3d.lock_rotation = False
            with bpy.context.temp_override(window=window, screen=window.screen, area=area, region=region):
                bpy.ops.view3d.view_axis(type=BLENDER_AXIS[view])
            rv3d.lock_rotation = True           # no orbiting by mistake in a slice
            rv3d.view_perspective = 'ORTHO'
            rv3d.view_location = center
            rv3d.view_distance = extent * params.SLICE_FIT
            S.regions[rv3d.as_pointer()] = view
    finally:
        view_prefs.smooth_view = smooth
    window = views[0][0]
    _remember_rects(window)
    big = _viewer()
    if big is not None:
        rv3d = _main_region(big[1]).data
        rv3d.lock_rotation = False              # the large view is the free 3D view
    if not S.modal:
        area = big[1] if big else views[0][1]
        with bpy.context.temp_override(window=window, screen=window.screen, area=area, region=_main_region(area)):
            bpy.ops.omfs.slices_mouse('INVOKE_DEFAULT')
    _redraw()


def _close_slice_areas(window_areas):
    """Close the slice views, bottom first: Blender gives a closed area's room to its best aligned neighbour, so
    coronal joins sagittal, sagittal joins axial, and the full-height axial joins the large 3D view next to it."""
    for window, area in sorted(window_areas, key=lambda wa: wa[1].y):
        try:
            with bpy.context.temp_override(window=window, screen=window.screen, area=area):
                bpy.ops.screen.area_close()
        except RuntimeError:
            pass


class OMFS_OT_slices_open(bpy.types.Operator):
    """Ouvrir un CBCT : un dossier DICOM (entrer dans le dossier, puis Accepter sans choisir de fichier), un .dcm
    de la série, ou un volume .nrrd / .nii / .mha. Trois petites vues de coupes (axiale, sagittale, coronale) à
    gauche, la grande vue 3D à droite"""
    bl_idname = "omfs.slices_open"
    bl_label = "Ouvrir un CBCT (coupes)…"

    filepath: bpy.props.StringProperty(subtype='FILE_PATH')
    directory: bpy.props.StringProperty(subtype='DIR_PATH')
    filter_glob: bpy.props.StringProperty(default="*.nrrd;*.nii;*.nii.gz;*.mha;*.mhd;*.dcm", options={'HIDDEN'})

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == 'VIEW_3D'

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        path = self.filepath if self.filepath and not self.filepath.endswith(os.sep) else self.directory
        if not path or not Path(path).exists():
            self.report({'ERROR'}, "Choisir un dossier DICOM ou un fichier de volume")
            return {'CANCELLED'}
        try:
            volume = load_volume(path)
        except Exception as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        self.report({'INFO'}, show_volume(context, context.window, context.area, volume))
        return {'FINISHED'}


def show_volume(context, window, area, volume):
    """Put a loaded volume in the viewer: three slice views split off this 3D viewport (or the ones already open
    reused), window / level, crosshair at the centre. Main thread only (load_volume, which has no bpy, may run in
    a worker thread: Nouveau cas does)."""
    still_open = [(w, a, v) for w, a, v in _slice_views()] if S.volume is not None else []
    big = S.area
    _reset()
    S.volume = volume
    prefs = settings(context)
    w, l = sc.auto_window(volume, params.SLICE_WINDOW_PERCENTILES)
    S.wl_unit = w / 1000.0
    prefs.window, prefs.level = w, l
    prefs.center = volume.center()
    if len(still_open) == len(QUARTERS) and _find_area(big):      # a second CBCT: same views
        S.area, S.slice_areas = big, [(a.as_pointer(), v) for _w, a, v in still_open]
        S.layout_step = len(QUARTERS)
    else:
        if still_open:
            _close_slice_areas([(w_, a) for w_, a, _v in still_open])
        S.area = area.as_pointer()
        if area.spaces.active.region_quadviews:          # Quad View of an older version: back to one view
            with context.temp_override(window=window, screen=window.screen, area=area, region=_main_region(area)):
                bpy.ops.screen.region_quadview()
    if bpy.app.timers.is_registered(_build_layout):
        bpy.app.timers.unregister(_build_layout)
    bpy.app.timers.register(_build_layout, first_interval=0.05)
    size = " x ".join(str(s) for s in volume.shape)
    spacing = " x ".join(f"{s:.3g}" for s in volume.spacing)
    return f"CBCT {size} voxels de {spacing} mm (mémoire seulement, jamais dans le .blend)"


class OMFS_OT_slices_close(bpy.types.Operator):
    """Fermer les coupes : les trois vues de coupes sont fermées, la vue 3D reprend leur place ; le volume est
    retiré de la mémoire"""
    bl_idname = "omfs.slices_close"
    bl_label = "Fermer les coupes"

    @classmethod
    def poll(cls, context):
        return S.volume is not None

    def execute(self, context):
        views = _slice_views()
        _reset()
        _close_slice_areas([(w, a) for w, a, _v in views])
        for window in context.window_manager.windows:
            if "omfs_slice_rects" in window.screen:
                del window.screen["omfs_slice_rects"]
        _redraw()
        return {'FINISHED'}


class OMFS_OT_slices_goto(bpy.types.Operator):
    """Coupes : les trois coupes passent par ce repère (pour le vérifier sur l'image grise)"""
    bl_idname = "omfs.slices_goto"
    bl_label = "Aller au repère"
    bl_options = {'INTERNAL'}

    landmark_id: bpy.props.StringProperty()

    @classmethod
    def poll(cls, context):
        return S.volume is not None

    def execute(self, context):
        from . import landmarks
        obj = landmarks.find(context.scene, self.landmark_id)
        if obj is None:
            return {'CANCELLED'}
        settings(context).center = sc.clamp_center(S.volume, np.array(obj.matrix_world.translation))
        return {'FINISHED'}


class OMFS_OT_slices_preset(bpy.types.Operator):
    """Préréglage de l'échelle de gris (les valeurs d'un CBCT ne sont pas de vrais HU : point de départ)"""
    bl_idname = "omfs.slices_preset"
    bl_label = "Préréglage"
    bl_options = {'INTERNAL'}

    preset: bpy.props.StringProperty()

    def execute(self, context):
        prefs = settings(context)
        if self.preset == "AUTO" and S.volume is not None:
            prefs.window, prefs.level = sc.auto_window(S.volume, params.SLICE_WINDOW_PERCENTILES)
        else:
            for name, window, level in params.SLICE_PRESETS:
                if name == self.preset:
                    prefs.window, prefs.level = window, level
        return {'FINISHED'}


class OMFS_PT_slices(bpy.types.Panel):
    bl_label = "Coupes (CBCT)"
    bl_idname = "OMFS_PT_slices"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"
    bl_order = 1

    def draw(self, context):
        layout = self.layout
        prefs = settings(context)
        if S.volume is None:
            draw_text(layout, context, "Voir le CBCT en coupes (axiale, sagittale, coronale) avec les maillages "
                                       "en couleur par-dessus. Le volume reste en mémoire seulement.")
            row = layout.row()
            row.scale_y = 1.3
            row.operator("omfs.slices_open", icon='FILE_VOLUME')
            return
        layout.label(text=Path(S.volume.path).name, icon='FILE_VOLUME')
        col = layout.column(align=True)
        col.prop(prefs, "window")
        col.prop(prefs, "level")
        row = layout.row(align=True)
        row.operator("omfs.slices_preset", text="Auto").preset = "AUTO"
        for name, _w, _l in params.SLICE_PRESETS:
            row.operator("omfs.slices_preset", text=name).preset = name
        row = layout.row(align=True)
        row.prop(prefs, "show_contours")
        row.prop(prefs, "contour_width", text="")
        layout.prop(prefs, "show_planes")
        layout.prop(prefs, "center")
        box = layout.box()
        for line in ("Molette : coupe suivante / précédente", "Gauche + droit, glisser : défiler les coupes",
                     "Clic gauche : déplacer le réticule", "Clic droit, glisser : fenêtre / niveau",
                     "Ctrl + molette : zoom   ·   clic milieu : déplacer"):
            box.label(text=line)
        layout.operator("omfs.slices_close", icon='X')


# --- Handlers -----------------------------------------------------------------------------------------------------

@bpy.app.handlers.persistent
def _on_depsgraph(scene, depsgraph):
    for update in depsgraph.updates:
        if update.is_updated_geometry and isinstance(update.id, bpy.types.Object):
            name = update.id.original.name
            S.versions[name] = S.versions.get(name, 0) + 1


@bpy.app.handlers.persistent
def _on_load(*_args):
    _reset()       # another file, maybe another patient: never keep the volume


def _close_saved_slices():
    """Timer after a file is loaded: slice views saved in it (no volume any more) are closed."""
    for window in bpy.context.window_manager.windows:
        screen = window.screen
        rects = screen.get("omfs_slice_rects")
        if not rects:
            continue
        w, h = max(window.width, 1), max(window.height, 1)
        tol = params.SLICE_RECT_TOLERANCE
        doomed = [a for a in screen.areas if a.type == 'VIEW_3D' and any(
            abs(a.x / w - r[0]) < tol and abs(a.y / h - r[1]) < tol and abs(a.width / w - r[2]) < tol
            and abs(a.height / h - r[3]) < tol for r in rects)]
        if len(doomed) < len([a for a in screen.areas if a.type == 'VIEW_3D']):     # never the last 3D view
            _close_slice_areas([(window, a) for a in doomed])
        del screen["omfs_slice_rects"]
    return None


@bpy.app.handlers.persistent
def _on_loaded(*_args):
    if not bpy.app.background:
        bpy.app.timers.register(_close_saved_slices, first_interval=0.3)


classes = (OMFS_SliceSettings, OMFS_OT_slices_mouse, OMFS_OT_slices_open, OMFS_OT_slices_close,
           OMFS_OT_slices_goto, OMFS_OT_slices_preset, OMFS_PT_slices)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.omfs_slices = bpy.props.PointerProperty(type=OMFS_SliceSettings)
    _handles.append(bpy.types.SpaceView3D.draw_handler_add(_draw_view, (), 'WINDOW', 'POST_VIEW'))
    _handles.append(bpy.types.SpaceView3D.draw_handler_add(_draw_text, (), 'WINDOW', 'POST_PIXEL'))
    bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph)
    bpy.app.handlers.load_pre.append(_on_load)
    bpy.app.handlers.load_post.append(_on_loaded)


def unregister():
    _reset()
    for handle in _handles:
        bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
    _handles.clear()
    for handlers, func in ((bpy.app.handlers.depsgraph_update_post, _on_depsgraph),
                           (bpy.app.handlers.load_pre, _on_load), (bpy.app.handlers.load_post, _on_loaded)):
        if func in handlers:
            handlers.remove(func)
    for timer in (_build_layout, _close_saved_slices):
        if bpy.app.timers.is_registered(timer):
            bpy.app.timers.unregister(timer)
    del bpy.types.Scene.omfs_slices
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
