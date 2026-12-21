"""The plan's cephalometry as a table at the bottom right of the 3D view, live while the Le Fort or the maxillomandibular
block moves (surgeon, 2026-12-20): SNA, SNB, ANB, occlusal plane and cant, pre-op / planned / change. Same numbers as
the "Céphalométrie du plan" panel (cephalometry.report); shown once a jaw segment is ready to move and visible.
"""

from math import degrees

import blf
import bpy
import gpu
from gpu_extras.batch import batch_for_shader

from . import cephalometry, movement

HEADERS = ("", "Préop", "Planifié", "Écart")
COLUMNS = (138, 58, 70, 58)                   # widths, at UI scale 1
ROW, PAD, MARGIN = 24, 12, 16
BACKGROUND = (0.07, 0.08, 0.10, 1.0)
STRIPE = (1.0, 1.0, 1.0, 0.05)
RULE = (0.2, 0.85, 0.95, 0.9)                 # the occlusal plane's cyan
TEXT = (1.0, 1.0, 1.0, 1.0)
MUTED = (0.68, 0.72, 0.78, 1.0)
CHANGED = (1.0, 0.78, 0.25, 1.0)


def is_shown(scene):
    if not scene.omfs_lefort.show_table:
        return False
    segs = (movement.segment_of(scene, kind) for kind in ('LEFORT', 'BSSO'))
    return any(s is not None and s.omfs_move.has_preop and movement.in_view(s) for s in segs)


def cells(scene):
    """[(label, pre-op, planned, change, changed)] as text, or None without a reference frame."""
    rows = cephalometry.report(scene)
    if rows is None:
        return None
    out = []
    for label, before, after in rows:
        both = before is not None and after is not None
        change = after - before if both else 0.0
        out.append((label, "—" if before is None else f"{before:.1f}°", "—" if after is None else f"{after:.1f}°",
                    f"{change:+.1f}°" if both else "—", abs(change) >= 0.05))
    return out


def right_edge(context):
    """Right end of the free part of the view: the sidebar lies over it."""
    region = context.region
    edge = region.width
    for other in context.area.regions:
        if other.type == 'UI' and other.width > 1 and other.x > region.x:
            edge = min(edge, other.x - region.x)
    return edge


def _rect(shader, x, y, width, height, colour):
    shader.uniform_float("color", colour)
    batch_for_shader(shader, 'TRI_FAN', {"pos": [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]}).draw(shader)


def _draw():
    context = bpy.context
    scene = context.scene
    if context.area is None or not is_shown(scene):
        return
    scale = context.preferences.system.ui_scale
    width = (sum(COLUMNS) + 2 * PAD) * scale
    edge = right_edge(context)
    if width > 0.5 * edge:                    # a small view (slices): no room
        return
    rows = cells(scene)
    if rows is None:
        return
    row, pad = ROW * scale, PAD * scale
    height = (len(rows) + 2) * row + pad
    x, top = edge - width - MARGIN * scale, height + MARGIN * scale   # bottom right: clear of the bone
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.depth_test_set('NONE')
    gpu.state.blend_set('ALPHA')
    _rect(shader, x, top - height, width, height, BACKGROUND)
    _rect(shader, x, top - 2 * scale, width, 2 * scale, RULE)
    for i in range(0, len(rows), 2):
        _rect(shader, x, top - (i + 3) * row, width, row, STRIPE)

    def text(line, column, value, colour, size=13):
        """Labels on the left of their column, numbers on the right."""
        blf.size(0, size * scale)
        left = x + pad + sum(COLUMNS[:column]) * scale
        if column:
            left += COLUMNS[column] * scale - blf.dimensions(0, value)[0]
        blf.position(0, left, top - (line + 1) * row + 7 * scale, 0)
        blf.color(0, *colour)
        blf.draw(0, value)

    opened = degrees(scene.omfs_condyle.opening)   # SNB and ANB are then those of the open mandible
    text(0, 0, f"Mandibule ouverte de {opened:.1f}°" if abs(opened) >= 0.05 else "Céphalométrie du plan",
         CHANGED if abs(opened) >= 0.05 else TEXT, 14)
    for c, title in enumerate(HEADERS):
        text(1, c, title, MUTED, 12)
    for i, (label, before, after, change, changed) in enumerate(rows):
        text(i + 2, 0, label, TEXT)
        text(i + 2, 1, before, MUTED)
        text(i + 2, 2, after, TEXT)
        text(i + 2, 3, change, CHANGED if changed else MUTED)
    gpu.state.blend_set('NONE')


_handle = None


def register():
    global _handle
    if not bpy.app.background:
        _handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), 'WINDOW', 'POST_PIXEL')


def unregister():
    global _handle
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, 'WINDOW')
        _handle = None
