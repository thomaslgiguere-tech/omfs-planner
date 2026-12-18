"""Tubes and pins: the cutting guide and the cap (chape) plug into each other.

For each connection (usually 3):
- Female, in the cutting guide: a boss (Union) with a conical bore (Difference). Its axis is
  perpendicular to the osteotomy plane and its top face lies exactly in that plane: the male's
  shoulder rests on it, so the axial stop is the osteotomy plane.
- Male: a conical pin, the bore's shape minus the clearance, whose tip stays short of the bore's
  bottom (the shoulder is the only stop), and a shoulder and back above the plane.
- Arm, from the cap: a tube leaving the cap at 90 degrees to its surface where clicked and arriving
  along the pin's axis on its back, joined smoothly (a cubic Bezier, like plugging in a cable).
  Pin and arm are added to the cap (Union).

Every part is a small closed mesh generated from the settings, used by a Boolean modifier: the
guide and the cap meshes are untouched until the modifiers are applied, and changing a setting
rebuilds every part. Each connection is an Empty ("Pin 1"...) at its stop, Z along the pin axis
(towards the teeth): the female, male and arm are rebuilt from it, wherever the Empty is now. When
the guide follows the segment (movement.py), its Empties move with it and every part is rebuilt:
the arms then reach the pins where they are, not where they were placed.

Braces (renforts, surgeon 2026-12-14): "Relier les bras" ties each arm to its neighbour (left to right) with a
straight tube at the same point along both arms (PIN_BRACE_AT of the way from the cap), united to the cap like the
arms and rebuilt with them, so the arms stiffen each other. A brace that comes near the bone is reported.

Reinforcement (renfort entre deux points, surgeon 2026-12-17): two clicks on the object being modified (any
object), a tube between them (Ø 8 mm by default). Its ends flare out and are pulled onto the surface (magnet):
the last ring lies on it, the ones before come closer step by step, so the tube joins the surface smoothly,
without a rim, like Meshmixer's Add Tube. United to the object like the arms; the two points are kept in the
object's coordinates (they follow it), rebuilt when the diameter changes.

Bone rest (appui osseux): one click on the bone above the osteotomy and the closest arm gets a
rectangular block, as wide as the arm, from the arm straight down to the bone; its foot is fitted to
the bone surface ray by ray (BONE_REST_GRID apart), so the cap also rests exactly on the bone that
does not move. United to the cap like the arm; the bone mesh itself is only read, never changed.

The same pins join two printed dental models (model_base.py), so the casts find the planned
occlusion again by plugging them together (kind 'MODEL'): the female stands on the lower model's
base plane (its boss flat on the build plate), slid with the mouse in that plane, and a stem joins it
to the model; the arm leaves the upper model.
"""

import bpy
import numpy as np
from bpy_extras import view3d_utils
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import landmarks, movement, osteotomy, params, reference_frame

SITE_TAG = "pin site"           # made_by of a connection's Empty
PART_TAG = "pin part"           # made_by of its generated parts
SEGMENTS = 48                   # sides of the round parts
OVERSHOOT = 1.0                 # mm a cutter reaches past the surface it opens, for a clean Boolean
SINK = 0.5                      # mm the arm's ends go into the cap and into the pin's back


# --- Geometry -----------------------------------------------------------------------------

def basis(u):
    """Two unit vectors perpendicular to u (and to each other)."""
    u = np.asarray(u, float)
    a = np.array((1.0, 0, 0)) if abs(u[0]) < 0.9 else np.array((0, 1.0, 0))
    v = np.cross(u, a)
    v /= np.linalg.norm(v)
    return v, np.cross(u, v)


def revolve(profile, origin, u):
    """Closed solid of revolution about the axis (origin, u): profile = [(height along u, radius)...]
    from bottom to top. Returns (vertices, faces)."""
    v, w = basis(u)
    angles = np.linspace(0, 2 * np.pi, SEGMENTS, endpoint=False)
    ring = np.outer(np.cos(angles), v) + np.outer(np.sin(angles), w)
    origin, u = np.asarray(origin, float), np.asarray(u, float)
    verts = [origin + u * h + ring * r for h, r in profile]
    verts = np.concatenate(verts + [[origin + u * profile[0][0]], [origin + u * profile[-1][0]]])
    n, k = SEGMENTS, len(profile)
    bottom, top = k * n, k * n + 1
    faces = []
    for i in range(k - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            faces.append((a, b, b + n, a + n))
    faces += [(bottom, (j + 1) % n, j) for j in range(n)]
    faces += [(top, (k - 1) * n + j, (k - 1) * n + (j + 1) % n) for j in range(n)]
    return verts, faces


def bezier(p0, p1, p2, p3, count):
    t = np.linspace(0, 1, count)[:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def tube(path, radius):
    """Closed round tube along a polyline (rotation-minimising frames, so it never twists)."""
    tangents = np.gradient(path, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    v, _w = basis(tangents[0])
    angles = np.linspace(0, 2 * np.pi, SEGMENTS, endpoint=False)
    rings = []
    for t in tangents:
        v = v - t * v.dot(t)                       # carry the frame along, minimal rotation
        v /= np.linalg.norm(v)
        w = np.cross(t, v)
        rings.append(np.outer(np.cos(angles), v) + np.outer(np.sin(angles), w))
    verts = np.concatenate([p + ring * radius for p, ring in zip(path, rings)] + [path[:1], path[-1:]])
    n, k = SEGMENTS, len(path)
    start, end = k * n, k * n + 1
    faces = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
             for i in range(k - 1) for j in range(n)]
    faces += [(start, (j + 1) % n, j) for j in range(n)]
    faces += [(end, (k - 1) * n + j, (k - 1) * n + (j + 1) % n) for j in range(n)]
    return verts, faces


def slab(start, end, axis, half_width, depth):
    """Closed box from `start` to `end` (both on the top face), `half_width` either side across, and
    `depth` down `-axis`: the bridge from a female to the guide, its top flush with the plane."""
    start, end, axis = (np.asarray(x, float) for x in (start, end, axis))
    along = end - start
    across = np.cross(axis, along)
    across *= half_width / np.linalg.norm(across)
    down = -axis * depth
    top = [start - across, end - across, end + across, start + across]
    verts = np.array(top + [t + down for t in top])
    faces = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    return verts, faces


def arm_path(start, normal, end, axis):
    """Centre line of the arm: leaves `start` along `normal`, arrives at `end` along -`axis`
    (down the pin's axis). A cubic Bezier whose handles are a third of the distance long."""
    start, normal, end, axis = (np.asarray(x, float) for x in (start, normal, end, axis))
    reach = np.linalg.norm(end - start) / 3
    count = max(16, int(np.linalg.norm(end - start) / 0.5))
    return bezier(start - normal * SINK, start + normal * reach, end + axis * reach, end - axis * SINK, count)


def reinforcement(a, b, normal_a, normal_b, radius, fillet, project, depth_a, depth_b,
                  step=params.REINFORCE_RING_STEP):
    """Closed tube from `a` to `b` (two points on a surface), its ends flared by `fillet` and pulled onto the
    clicked surface: `project(point, normal) -> point` on the surface straight under it along that end's normal,
    on a face turned the same way, or None. The ring at each end lies on the surface; the rings before move
    towards it by a weight going smoothly from 1 to 0 over the flare (radius + fillet), so the tube meets the
    surface tangentially, without a rim. Where the surface under a vertex is not the clicked one (past a rim, a
    thin ramus' other side), that vertex keeps the tube's radius and is not pulled: nothing wraps round the rim
    (surgeon, 2026-12-17). Each end closes `depth_*` mm inside the object (`normal_*` point outwards)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = float(np.linalg.norm(b - a))
    u = (b - a) / length
    v, w = basis(u)
    flare = min(radius + fillet, length / 2)
    rings_in_flare = max(4, int(np.ceil(flare / step)))
    stations = np.unique(np.concatenate((np.linspace(0, flare, rings_in_flare + 1),
                                         np.linspace(flare, length - flare, max(2, int((length - 2 * flare) / 2) + 2)),
                                         length - np.linspace(0, flare, rings_in_flare + 1))))
    angles = np.linspace(0, 2 * np.pi, SEGMENTS, endpoint=False)
    circle = np.outer(np.cos(angles), v) + np.outer(np.sin(angles), w)
    normal_a, normal_b = np.asarray(normal_a, float), np.asarray(normal_b, float)
    rings = []
    for at in stations:
        t = max(0.0, 1.0 - min(at, length - at) / flare) if flare > 0 else 0.0   # 1 at an end, 0 past the flare
        centre = a + u * at
        plain = centre + circle * radius
        ring = centre + circle * (radius + fillet * t * t)
        weight = t * t * (3 - 2 * t)                       # smooth: tangent to the tube and to the surface
        if weight > 0:
            normal = normal_a if at < length / 2 else normal_b
            for i, point in enumerate(ring):
                on = project(point, normal)
                ring[i] = plain[i] if on is None else point + weight * (on - point)
        rings.append(ring)
    inner = [a - normal_a * depth_a, b - normal_b * depth_b]
    n, k = SEGMENTS, len(rings)
    verts = np.concatenate(rings + [np.array(inner)])
    start, end = k * n, k * n + 1
    faces = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
             for i in range(k - 1) for j in range(n)]
    faces += [(start, (j + 1) % n, j) for j in range(n)]
    faces += [(end, (k - 1) * n + j, (k - 1) * n + (j + 1) % n) for j in range(n)]
    return verts, faces


def rest_block(path, radius, thickness, bone_point, cast, grid=params.BONE_REST_GRID):
    """Closed block from the arm (centre line `path`, tube `radius`) down to the bone near `bone_point`:
    as wide as the tube (2 * radius) across the arm, `thickness` along it. Its top crosses the arm's
    centre line (so it is sunk into the tube); its foot is a grid of points each pushed straight down
    the block onto the bone by `cast(origin, direction)` -> hit point or None (a miss stays on the plane
    through `bone_point`). Returns (vertices, faces, foot points) or an error message."""
    path, bone_point = np.asarray(path, float), np.asarray(bone_point, float)
    i = int(np.argmin(np.linalg.norm(path - bone_point, axis=1)))
    centre = path[i]
    down = bone_point - centre
    length = np.linalg.norm(down)
    if length < radius:
        return "le bras touche déjà l'os à cet endroit"
    down /= length
    tangent = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
    across = np.cross(tangent, down)
    if np.linalg.norm(across) < 1e-9:                    # the arm points straight at the bone
        across = basis(down)[0]
    across /= np.linalg.norm(across)
    along = np.cross(across, down)                       # across x along = up: the top faces up
    up = -down
    top = centre + up * 0.3 * radius                     # past the centre line: no tangent contact with the tube
    n = max(2, int(np.ceil(2 * radius / grid))) + 1
    m = max(2, int(np.ceil(thickness / grid))) + 1
    u, v = np.meshgrid(np.linspace(-radius, radius, n), np.linspace(-thickness / 2, thickness / 2, m), indexing='ij')
    tops = top + u[..., None] * across + v[..., None] * along          # (n, m, 3)
    feet = np.empty_like(tops)
    reach = 2 * length + 10.0
    for a in range(n):
        for b in range(m):
            hit = cast(Vector(tops[a, b]), Vector(down), reach)
            if hit is None:                              # off the bone's edge: flat, at the clicked depth
                feet[a, b] = tops[a, b] + down * (bone_point - tops[a, b]).dot(down)
            else:
                feet[a, b] = np.asarray(hit, float)
    verts = np.concatenate([tops.reshape(-1, 3), feet.reshape(-1, 3)])
    k = n * m
    idx = np.arange(k).reshape(n, m)
    faces = []
    for a in range(n - 1):
        for b in range(m - 1):
            quad = (idx[a, b], idx[a + 1, b], idx[a + 1, b + 1], idx[a, b + 1])
            faces.append(quad)                           # top, facing up
            faces.append(tuple(int(q) + k for q in reversed(quad)))   # foot, facing the bone
    ring = ([idx[a, 0] for a in range(n)] + [idx[n - 1, b] for b in range(1, m)]
            + [idx[a, m - 1] for a in range(n - 2, -1, -1)] + [idx[0, b] for b in range(m - 2, 0, -1)])
    for j in range(len(ring)):                           # walls: counter-clockwise seen from the top
        p, q = int(ring[j]), int(ring[(j + 1) % len(ring)])
        faces.append((p + k, q + k, q, p))
    faces = [tuple(int(x) for x in f) for f in faces]
    return verts, faces, feet.reshape(-1, 3)


def tightest_bend(path):
    """Smallest radius of curvature along a polyline (mm): below the tube's radius it folds on itself."""
    d1, d2 = np.gradient(path, axis=0), np.gradient(np.gradient(path, axis=0), axis=0)
    speed = np.linalg.norm(d1, axis=1)
    curvature = np.linalg.norm(np.cross(d1, d2), axis=1) / np.maximum(speed ** 3, 1e-12)
    return float(1 / curvature.max()) if curvature.max() > 1e-12 else float('inf')


# --- Dimensions ---------------------------------------------------------------------------

def dims(scene):
    p = scene.omfs_pins
    r_base, r_tip = p.base_diameter / 2, p.tip_diameter / 2
    return {
        "male": [(-p.cone_length + p.tip_gap, r_tip + (r_base - r_tip) * p.tip_gap / p.cone_length),
                 (0.0, r_base), (0.0, p.shoulder_diameter / 2), (p.back_length, p.shoulder_diameter / 2)],
        "bore": [(-p.cone_length, r_tip + p.clearance), (0.0, r_base + p.clearance),
                 (OVERSHOOT, r_base + p.clearance)],
        "boss": [(-p.cone_length - p.floor, r_base + p.wall), (0.0, r_base + p.wall)],
        # room for the male where the pin sits over the guide's body: shoulder + clearance, from the
        # plane out along the axis, so the male (and the end of its arm) can come in
        "channel": [(0.0, p.shoulder_diameter / 2 + p.clearance), (params.PIN_MALE_CHANNEL,
                                                                   p.shoulder_diameter / 2 + p.clearance)],
    }


# --- Connections ---------------------------------------------------------------------------

def is_site(obj):
    return isinstance(obj, bpy.types.Object) and obj.omfs.made_by == SITE_TAG


def sites(scene, kind='GUIDE'):
    """The connections of the cutting guide ('GUIDE') or of the dental models ('MODEL'), in order."""
    return sorted((o for o in scene.objects if is_site(o) and o.omfs_pin.kind == kind),
                  key=lambda o: o.omfs_pin.number)


def osteotomy_plane(scene, guide):
    """(point, unit normal towards the teeth) of the osteotomy plane where the guide is: moved with it
    if the guide followed the segment. None without a cut."""
    cut = osteotomy.find_cut(scene)
    if cut is None:
        return None
    c = cut.omfs_cut
    point = cut.matrix_world @ Vector((0, 0, -c.below_foramina))
    normal = (cut.matrix_world.to_3x3().normalized() @ osteotomy.plane_normal(c)).normalized()
    if guide is not None and movement.guide_moved(guide):
        moved = guide.matrix_world @ movement.preop_of(guide).inverted()
        point, normal = moved @ point, (moved.to_3x3() @ normal).normalized()
    frame = reference_frame.find_frame(scene)
    up = frame.matrix_world.col[2].xyz if frame else Vector((0, 0, 1))
    return point, (normal if normal.dot(up) >= 0 else -normal)


def stop_point(click, surface_normal, plane_point, axis, offset):
    """Where the pin's axis meets the plane: the axis runs `offset` mm out from the clicked surface
    point (sideways, perpendicular to the axis), parallel to `axis`."""
    out = surface_normal - axis * surface_normal.dot(axis)
    out = out.normalized() if out.length > 1e-6 else Vector((0, 0, 0))
    through = click + out * offset
    return through + axis * (plane_point - through).dot(axis)


def make_part(name, verts, faces, collection):
    obj = bpy.data.objects.get(name)
    if obj is None:
        obj = bpy.data.objects.new(name, bpy.data.meshes.new(name))
        collection.objects.link(obj)
        obj.omfs.made_by = PART_TAG
        obj.display_type = 'WIRE'
        obj.hide_render = True
    obj.matrix_world = Matrix.Identity(4)         # vertices in world coordinates (older parts were moved
    obj.pop(movement.GUIDE_PREOP, None)           # with the guide: the Empty moves now, they are rebuilt)
    mesh = obj.data
    mesh.clear_geometry()
    mesh.from_pydata(np.asarray(verts).tolist(), [], faces)
    mesh.update()
    return obj


def boolean_on(target, part, operation, solver):
    mod = next((m for m in target.modifiers if m.type == 'BOOLEAN' and m.object == part), None)
    if mod is None:
        mod = target.modifiers.new(part.name, 'BOOLEAN')
        mod.object, mod.operation = part, operation
    mod.solver = solver                           # also on older parts made with another solver
    return mod


def part_name(site, kind):
    return f"{site.name}: {kind}"


def stem_ends(site):
    """World ends of the bridge / stem, stored in the Empty's coordinates (they move with it)."""
    s = site.omfs_pin
    if not s.stem_local:                          # stored in world coordinates before 2026-11-04
        to_site = site.matrix_world.inverted()
        s.stem_start, s.stem_end = to_site @ Vector(s.stem_start), to_site @ Vector(s.stem_end)
        s.stem_local = True
    return site.matrix_world @ Vector(s.stem_start), site.matrix_world @ Vector(s.stem_end)


def set_stem(site, start, end):
    s = site.omfs_pin
    to_site = site.matrix_world.inverted()
    s.stem_start, s.stem_end, s.stem_local = to_site @ start, to_site @ end, True


def build(scene, site):
    """(Re)make the parts of one connection from its Empty and the settings. Returns a warning or None."""
    from . import guide_workshop                  # guide_workshop imports this module's neighbours
    s = site.omfs_pin
    d = dims(scene)
    origin = site.matrix_world.translation
    axis = (site.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
    coll = site.users_collection[0]
    female_solver = guide_workshop.SOLVER        # Exact left open edges (case1: 252 on a model, a few on the guide)
    warning = None
    if s.guide is not None:
        boss = make_part(part_name(site, "bossage"), *revolve(d["boss"], origin, axis), coll)
        bore = make_part(part_name(site, "logement"), *revolve(d["bore"], origin, axis), coll)
        boolean_on(s.guide, boss, 'UNION', female_solver)
        kind = "pont" if s.kind == 'GUIDE' else "tige"
        stem = bpy.data.objects.get(part_name(site, kind))
        if s.has_stem:
            p = scene.omfs_pins
            start, end = stem_ends(site)
            if s.kind == 'GUIDE':                        # bridge: the boss's guide-side half, out to the guide
                shape = slab(start, end, axis, p.base_diameter / 2 + p.wall, p.cone_length + p.floor)
            else:                                        # stem: a rod flat on the model's base plane
                shape = tube(np.linspace(np.array(start), np.array(end), 8), p.stem_diameter / 2)
            stem = make_part(part_name(site, kind), *shape, coll)
            boolean_on(s.guide, stem, 'UNION', female_solver)
        elif stem is not None:                           # slid back against the guide: none any more
            remove_part(stem)
        boolean_on(s.guide, bore, 'DIFFERENCE', female_solver)
        guide_workshop.order_booleans(s.guide)
    if s.cap is not None and s.has_male:
        male = make_part(part_name(site, "mâle"), *revolve(d["male"], origin, axis), coll)
        boolean_on(s.cap, male, 'UNION', 'MANIFOLD')
    if s.cap is not None and s.has_arm:
        path = arm_centre(scene, site)
        radius = scene.omfs_pins.arm_diameter / 2
        arm = make_part(part_name(site, "bras"), *tube(path, radius), coll)
        boolean_on(s.cap, arm, 'UNION', 'MANIFOLD')
        if tightest_bend(path) < radius:
            warning = f"{site.name}: le bras se plie trop serré (départ trop proche de la pin)"
    rest = bpy.data.objects.get(part_name(site, "appui osseux"))
    shape = rest_shape(scene, site) if s.cap is not None and s.has_arm and s.has_rest else None
    if isinstance(shape, tuple):
        rest = make_part(part_name(site, "appui osseux"), *shape[:2], coll)
        boolean_on(s.cap, rest, 'UNION', 'MANIFOLD')
    elif rest is not None:                        # no rest any more, or it no longer fits
        remove_part(rest)
    if isinstance(shape, str):
        warning = f"{site.name}: appui osseux retiré ({shape})"
    return warning


def arm_centre(scene, site):
    """Centre line of a connection's arm, to the pin's back where the Empty is now."""
    s = site.omfs_pin
    axis = (site.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
    back = site.matrix_world.translation + axis * scene.omfs_pins.back_length
    return arm_path(s.arm_start, s.arm_normal, back, axis)


def bone_cast(bone, gap):
    """cast(origin, direction, distance) -> world point on the bone (moved `gap` back up the ray) or None."""
    to_local = bone.matrix_world.inverted()
    def cast(origin, direction, distance):
        hit, location, _normal, _index = bone.ray_cast(to_local @ origin, to_local.to_3x3() @ direction,
                                                      distance=distance)
        return bone.matrix_world @ location - direction * gap if hit else None
    return cast


def rest_shape(scene, site):
    """(vertices, faces, feet) of a connection's bone rest, or why it cannot be made: its bone is gone,
    or its footprint is not wholly above the osteotomy plane (the bone that does not move)."""
    s, p = site.omfs_pin, scene.omfs_pins
    bone = s.rest_bone
    if bone is None or bone.name not in scene.objects:
        return "l'os cliqué n'est plus dans la scène"
    shape = rest_block(arm_centre(scene, site), p.arm_diameter / 2, p.rest_thickness, Vector(s.rest_point),
                       bone_cast(bone, p.rest_gap))
    if isinstance(shape, str):
        return shape
    plane = osteotomy_plane(scene, None)          # where the cut is on the bone that stays (never moved)
    if plane is not None:
        point, normal = plane
        lowest = float(min((shape[2] - np.array(point)) @ np.array(normal)))
        if lowest < params.BONE_REST_CUT_MARGIN:
            return (f"trop près du trait d'ostéotomie: {lowest:.1f} mm, il faut au moins "
                    f"{params.BONE_REST_CUT_MARGIN:.1f} mm au-dessus")
    return shape


def nearest_arm(scene, point):
    """The connection whose arm passes closest to `point` (None without arms)."""
    arms = [site for site in sites(scene) if site.omfs_pin.has_arm and site.omfs_pin.cap is not None]
    return min(arms, key=lambda site: float(np.linalg.norm(arm_centre(scene, site) - np.asarray(point), axis=1).min()),
               default=None)


def set_rest(scene, site, bone, point):
    """Bone rest of a connection at `point` on `bone` (replaces its old one). Returns an error or None:
    then the old rest, if any, is kept."""
    s = site.omfs_pin
    old = (s.has_rest, s.rest_bone, tuple(s.rest_point))
    s.has_rest, s.rest_bone, s.rest_point = True, bone, point
    shape = rest_shape(scene, site)
    if isinstance(shape, str):
        s.has_rest, s.rest_bone, s.rest_point = old
        return shape
    build(scene, site)
    return None


BRACE_PREFIX = "Renfort "


def point_along(path, fraction):
    """The point at `fraction` of a polyline's length."""
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))))
    at = fraction * s[-1]
    return np.array([np.interp(at, s, path[:, i]) for i in range(3)])


def brace_pairs(scene):
    """[(left site, right site)]: the arms of the cutting guide in order across the face (reference frame's
    left-right axis, else world X), each with its neighbour."""
    arms = [site for site in sites(scene) if site.omfs_pin.has_arm and site.omfs_pin.cap is not None]
    frame = reference_frame.find_frame(scene)
    side = np.array(frame.matrix_world.col[0].xyz) if frame else np.array((1.0, 0.0, 0.0))
    arms.sort(key=lambda site: float(np.asarray(site.matrix_world.translation) @ side))
    return list(zip(arms, arms[1:]))


def brace_clearance(scene, path):
    """Smallest distance (mm) from a brace's centre line to the bone, minus its radius (None without bone)."""
    best = None
    for bone in (o for o in scene.objects if o.type == 'MESH' and o.omfs.role == 'BONE' and not o.hide_get()):
        to_local = bone.matrix_world.inverted()
        for point in path:
            ok, location, _normal, _index = bone.closest_point_on_mesh(to_local @ Vector(point))
            if ok:
                d = (bone.matrix_world @ location - Vector(point)).length
                best = d if best is None else min(best, d)
    return None if best is None else best - scene.omfs_pins.brace_diameter / 2


def build_braces(scene):
    """(Re)make the braces between neighbouring arms, or remove them when switched off. Returns a warning or None."""
    p = scene.omfs_pins
    wanted = {}
    if p.braces:
        for left, right in brace_pairs(scene):
            a = point_along(arm_centre(scene, left), p.brace_at)
            b = point_along(arm_centre(scene, right), p.brace_at)
            if np.linalg.norm(b - a) < 1e-3:
                continue
            ahead = (b - a) / np.linalg.norm(b - a) * (p.arm_diameter / 4)      # its ends go into the arms
            wanted[f"{BRACE_PREFIX}{left.omfs_pin.number}-{right.omfs_pin.number}"] = (
                np.linspace(a - ahead, b + ahead, 16), left)
    for obj in [o for o in bpy.data.objects if o.omfs.made_by == PART_TAG and o.name.startswith(BRACE_PREFIX)]:
        if obj.name not in wanted:
            remove_part(obj)
    warnings = []
    for name, (path, site) in wanted.items():
        brace = make_part(name, *tube(path, p.brace_diameter / 2), site.users_collection[0])
        boolean_on(site.omfs_pin.cap, brace, 'UNION', 'MANIFOLD')
        clearance = brace_clearance(scene, path[1:-1])
        if clearance is not None and clearance < params.PIN_BRACE_BONE_CLEARANCE:
            warnings.append(f"{name} à {max(clearance, 0):.1f} mm de l'os: déplacez-le le long des bras")
    return "; ".join(warnings) or None


REINFORCE_TAG = "renfort libre"     # made_by of a reinforcement between two points


def reinforcements(scene):
    return sorted((o for o in scene.objects if o.omfs.made_by == REINFORCE_TAG), key=lambda o: o.name)


def own_bvh(obj):
    """BVH of the object's own mesh, without its modifiers (its reinforcements already united would catch the
    rays: obj.ray_cast works on the evaluated mesh). In the object's coordinates."""
    mesh = obj.data
    co = [v.co for v in mesh.vertices]
    return BVHTree.FromPolygons(co, [tuple(p.vertices) for p in mesh.polygons])


def surface_projector(obj, reach, tree=None):
    """project(world point, unit normal) -> the point straight under it on the object's own surface along -normal
    (looked for from `reach` mm above to `reach` below), on a face turned like `normal`; None elsewhere (past a
    rim)."""
    tree = tree or own_bvh(obj)
    to_local, to_world = obj.matrix_world.inverted(), obj.matrix_world
    rot, rot_back = to_local.to_3x3(), to_world.to_3x3()
    same = np.cos(np.radians(params.REINFORCE_SAME_FACE))
    def project(point, normal):
        n = Vector(normal)
        start = Vector(point) + n * reach
        location, face_normal, _index, _distance = tree.ray_cast(to_local @ start, (rot @ -n).normalized(), 2 * reach)
        if location is None or (rot_back @ face_normal).normalized().dot(n) < same:
            return None
        return np.array(to_world @ location)
    return project


def thickness_under(obj, point, normal, far=50.0, tree=None):
    """mm of object straight under a surface point (to its other side), `far` if it never comes out."""
    tree = tree or own_bvh(obj)
    to_local, to_world = obj.matrix_world.inverted(), obj.matrix_world
    n = Vector(normal)
    start = Vector(point) - n * 0.01
    location, _face, _index, _distance = tree.ray_cast(to_local @ start, (to_local.to_3x3() @ -n).normalized(), far)
    return (to_world @ location - start).length if location is not None else far


def overhang(project, point, axis, normal, radius):
    """Fraction of the tube's own circle at an end that is not over the clicked surface (past its rim)."""
    v, w = basis(axis)
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = np.asarray(point) + radius * (np.outer(np.cos(angles), v) + np.outer(np.sin(angles), w))
    return float(np.mean([project(p, normal) is None for p in ring]))


def build_reinforcement(scene, part):
    """(Re)make one reinforcement from its stored points (in its object's coordinates). False if its object
    is gone (the part is then removed); a warning (str) when the tube itself, at an end, is wider than the
    clicked surface there (a click too close to a rim: the flare stays on the surface, the tube cannot)."""
    target = bpy.data.objects.get(part.get("omfs_target", ""))
    if target is None or target.name not in scene.objects:
        remove_part(part)
        return False
    ends = np.array(part["omfs_ends"], float).reshape(4, 3)        # a, b, normal a, normal b (local)
    m = np.array(target.matrix_world)
    a, b = (m[:3, :3] @ ends[i] + m[:3, 3] for i in (0, 1))
    na, nb = (m[:3, :3] @ ends[i] for i in (2, 3))
    na, nb = na / np.linalg.norm(na), nb / np.linalg.norm(nb)
    p = scene.omfs_pins
    radius = p.reinforce_diameter / 2
    tree = own_bvh(target)
    depths = [max(0.2, min(radius, params.REINFORCE_CAP_DEPTH * thickness_under(target, point, normal, tree=tree)))
              for point, normal in ((a, na), (b, nb))]
    project = surface_projector(target, radius + params.REINFORCE_FILLET + 1.0, tree)
    verts, faces = reinforcement(a, b, na, nb, radius, params.REINFORCE_FILLET, project, *depths)
    make_part(part.name, verts, faces, part.users_collection[0])
    part.omfs.made_by = REINFORCE_TAG
    mod = boolean_on(target, part, 'UNION', 'EXACT')
    mod.use_self = True                       # the flared ends may fold a little onto themselves
    axis = (b - a) / np.linalg.norm(b - a)
    sides = [name for name, point, normal in (("début", a, na), ("fin", b, nb))
             if overhang(project, point, axis, normal, radius) > 0.05]
    if sides:
        return (f"{part.name}: le tube (Ø {2 * radius:.0f} mm) dépasse le rebord au point de {' et de '.join(sides)}: "
                "cliquez plus loin du bord, ou réduisez le diamètre")
    return True


def add_reinforcement(scene, target, a, b, normal_a, normal_b):
    """A new reinforcement on `target` between two clicked points (world). Returns its part."""
    to_local = np.array(target.matrix_world.inverted())
    local = [to_local[:3, :3] @ np.asarray(x, float) + to_local[:3, 3] for x in (a, b)]
    local += [to_local[:3, :3] @ np.asarray(x, float) for x in (normal_a, normal_b)]
    n = 1
    while bpy.data.objects.get(f"Renfort libre {n}") is not None:
        n += 1
    coll = target.users_collection[0] if target.users_collection else scene.collection
    part = make_part(f"Renfort libre {n}", np.zeros((4, 3)), [(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)], coll)
    part.omfs.made_by = REINFORCE_TAG
    part["omfs_target"] = target.name
    part["omfs_ends"] = [float(x) for x in np.concatenate(local)]
    result = build_reinforcement(scene, part)
    part["omfs_warning"] = result if isinstance(result, str) else ""
    return part


def build_all(scene):
    warnings = [w for kind in ('GUIDE', 'MODEL') for w in (build(scene, site) for site in sites(scene, kind)) if w]
    warnings.append(build_braces(scene))
    for part in reinforcements(scene):
        result = build_reinforcement(scene, part)
        if isinstance(result, str):
            part["omfs_warning"] = result
            warnings.append(result)
        elif result:
            part["omfs_warning"] = ""
    return "; ".join(w for w in warnings if w) or None


def guide_start(scene, guide, click, surface_normal):
    """Where a female first appears for a click on the guide: its axis `embed` mm inside the boss's
    edge from the clicked surface, its stop on the osteotomy plane. None without a cut."""
    plane = osteotomy_plane(scene, guide)
    if plane is None:
        return None
    plane_point, axis = plane
    p = scene.omfs_pins
    return stop_point(click, surface_normal, plane_point, axis, p.base_diameter / 2 + p.wall - p.embed)


def guide_stop(scene, guide, foot):
    """(stop, axis) for a female whose axis passes through `foot`: the stop is where that axis meets
    the osteotomy plane, so the axial stop stays exactly in the plane wherever the pin slides."""
    plane_point, axis = osteotomy_plane(scene, guide)
    return foot + axis * (plane_point - foot).dot(axis), axis


def guide_stem(scene, guide, stop, axis):
    """(start, end, gap) of the bridge joining a female slid away from the guide: from the pin's axis,
    in the osteotomy plane, towards the closest point of the guide, out to PIN_STEM_SINK into it, as
    wide as the boss and as deep (its top in the plane: more cutting-plane surface for the blade).
    No bridge (start None) while the boss still reaches into the guide. `gap` = distance from the
    axis to the guide, across the axis."""
    p = scene.omfs_pins
    end, gap = stem_to(guide, stop - axis * (p.cone_length + p.floor) / 2, axis)
    if end is None or gap <= p.base_diameter / 2 + p.wall - p.embed:
        return None, None, gap
    return stop, end + axis * (p.cone_length + p.floor) / 2, gap   # both on the top face, in the plane


def add_site(scene, guide, foot):
    """New female on the guide, its axis through `foot`, its stop on the osteotomy plane; a bridge joins
    it to the guide if it was slid away. Returns the Empty, or an error message."""
    if osteotomy_plane(scene, guide) is None:
        return "Il faut le plan d'ostéotomie (panneau Osteotomy)"
    stop, axis = guide_stop(scene, guide, foot)
    number = max((o.omfs_pin.number for o in sites(scene)), default=0) + 1
    site = bpy.data.objects.new(f"Pin {number}", None)
    site.empty_display_type = 'SINGLE_ARROW'
    site.empty_display_size = 6.0
    guide.users_collection[0].objects.link(site)
    site.omfs.made_by = SITE_TAG
    site.matrix_world = Matrix.LocRotScale(stop, axis.to_track_quat('Z', 'Y'), None)
    s = site.omfs_pin
    s.number, s.guide = number, guide
    start, end, _gap = guide_stem(scene, guide, stop, axis)
    s.has_stem = start is not None
    if start is not None:
        set_stem(site, start, end)
    build(scene, site)
    return site


def male_channel(scene, site):
    """The guide hollowed where the male sits: a cylinder of the shoulder + clearance from the plane
    out along the axis, subtracted from the guide. Returns the part."""
    from . import guide_workshop
    axis = (site.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
    part = make_part(part_name(site, "passage du mâle"),
                     *revolve(dims(scene)["channel"], site.matrix_world.translation, axis), site.users_collection[0])
    boolean_on(site.omfs_pin.guide, part, 'DIFFERENCE', guide_workshop.SOLVER)
    guide_workshop.order_booleans(site.omfs_pin.guide)
    return part


def add_males(scene, cap):
    count = 0
    for site in sites(scene):
        if not site.omfs_pin.has_male:
            site.omfs_pin.cap, site.omfs_pin.has_male = cap, True
            build(scene, site)
            count += 1
    return count


def set_arm(scene, site, cap, start, normal):
    s = site.omfs_pin
    s.cap, s.has_male, s.has_arm = cap, True, True
    s.arm_start, s.arm_normal = start, normal
    return build(scene, site)


def remove_part(part):
    """A part and the Boolean modifiers using it."""
    for obj in bpy.data.objects:
        for mod in [m for m in obj.modifiers if m.type == 'BOOLEAN' and m.object == part]:
            obj.modifiers.remove(mod)
    mesh = part.data
    bpy.data.objects.remove(part)
    if mesh.users == 0:
        bpy.data.meshes.remove(mesh)


def remove_site(site):
    for kind in ("bossage", "logement", "tige", "pont", "mâle", "bras", "appui osseux", "passage du mâle"):
        part = bpy.data.objects.get(part_name(site, kind))
        if part is not None:
            remove_part(part)
    bpy.data.objects.remove(site)


# --- Pins between two dental models -------------------------------------------------------------

def model_base_plane(model):
    """(point, unit up) of a model's flat base, in world coordinates: up points at the teeth."""
    from . import model_base
    report = model_base.last_report(model)
    up_local = Vector(report["up_vector"]).normalized()
    co = np.empty(len(model.data.vertices) * 3)
    model.data.vertices.foreach_get("co", co)
    lowest = float((co.reshape(-1, 3) @ np.array(up_local)).min())   # the base is the lowest along up
    point = model.matrix_world @ (up_local * lowest)
    return point, (model.matrix_world.to_3x3() @ up_local).normalized()


def model_stop(scene, lower, foot):
    """Pin stop above a point of the lower model's base plane: the boss stands on the plane."""
    _point, up = model_base_plane(lower)
    p = scene.omfs_pins
    return foot + up * (p.cone_length + p.floor), up


def stem_to(target, start, axis=None):
    """(end, gap) of a stem from `start` to the target's closest surface point, sunk PIN_STEM_SINK
    into it; with `axis`, the stem stays across it (flat on a model's base plane). `gap` = the
    stem's length to the surface."""
    to_local = target.matrix_world.inverted()
    tree = BVHTree.FromPolygons([tuple(v.co) for v in target.data.vertices],
                                [tuple(f.vertices) for f in target.data.polygons])
    location = tree.find_nearest(to_local @ start)[0]
    if location is None:
        return None, None
    flat = target.matrix_world @ location - start
    if axis is not None:
        flat -= axis * flat.dot(axis)                    # across the axis, never along it
    gap = flat.length
    if gap < 1e-6:
        return start, 0.0
    return start + flat.normalized() * (gap + params.PIN_STEM_SINK), gap


def stem_end(scene, lower, foot, up):
    """Where the stem from the pin (at its foot, on the base plane) enters the lower model."""
    return stem_to(lower, foot + up * scene.omfs_pins.stem_diameter / 2, up)


def add_model_site(scene, lower, upper, foot):
    """New connection standing on the lower model's base plane at `foot`. Returns the Empty."""
    stop, up = model_stop(scene, lower, foot)
    number = max((o.omfs_pin.number for o in sites(scene, 'MODEL')), default=0) + 1
    site = bpy.data.objects.new(f"Pin modèle {number}", None)
    site.empty_display_type = 'SINGLE_ARROW'
    site.empty_display_size = 6.0
    lower.users_collection[0].objects.link(site)
    site.omfs.made_by = SITE_TAG
    site.matrix_world = Matrix.LocRotScale(stop, up.to_track_quat('Z', 'Y'), None)
    s = site.omfs_pin
    s.kind, s.number, s.guide, s.cap = 'MODEL', number, lower, upper
    end, _distance = stem_end(scene, lower, foot, up)
    s.has_stem = end is not None
    if end is not None:
        set_stem(site, foot + up * scene.omfs_pins.stem_diameter / 2, end)
    build(scene, site)
    return site


# --- Properties -------------------------------------------------------------------------------

def _on_dims(props, context):
    build_all(context.scene)


def _dim(name, default, description, minimum=0.0):
    return bpy.props.FloatProperty(name=name, subtype='DISTANCE', default=default, min=minimum, soft_max=20.0,
                                   step=10, precision=2, update=_on_dims, description=description)


class OMFS_PinSettings(bpy.types.PropertyGroup):
    """Dimensions shared by every connection (scene.omfs_pins)."""
    base_diameter: _dim("Ø au plan", params.PIN_BASE_DIAMETER, "Diamètre du cône de la pin au plan d'ostéotomie", 0.5)
    tip_diameter: _dim("Ø pointe", params.PIN_TIP_DIAMETER, "Diamètre du cône à la pointe (plus petit: conique)", 0.3)
    cone_length: _dim("Longueur du cône", params.PIN_CONE_LENGTH, "Profondeur d'emboîtement sous le plan", 0.5)
    clearance: _dim("Jeu", params.PIN_CLEARANCE, "Jeu radial entre la pin et son logement")
    tip_gap: _dim("Écart en pointe", params.PIN_TIP_GAP,
                  "La pointe s'arrête avant le fond: l'épaulement sur le plan est la seule butée")
    wall: _dim("Paroi du bossage", params.PIN_WALL, "Épaisseur autour du logement", 0.3)
    floor: _dim("Fond du bossage", params.PIN_FLOOR, "Épaisseur sous la pointe du logement", 0.3)
    embed: _dim("Ancrage dans le guide", params.PIN_EMBED, "Profondeur du bossage dans la surface du guide")
    shoulder_diameter: _dim("Ø épaulement", params.PIN_SHOULDER_DIAMETER,
                            "Diamètre de la pin au-dessus du plan: il appuie sur le dessus du bossage", 0.5)
    back_length: _dim("Dos de la pin", params.PIN_BACK_LENGTH, "Longueur au-dessus du plan, jusqu'au bras", 0.3)
    arm_diameter: _dim("Ø du bras", params.PIN_ARM_DIAMETER, "Diamètre du tube qui part de la chape", 0.5)
    rest_thickness: _dim("Épaisseur de l'appui", params.BONE_REST_THICKNESS,
                         "Appui osseux: longueur du bloc le long du bras (sa largeur = le Ø du bras)", 0.5)
    braces: bpy.props.BoolProperty(
        name="Renforts entre les bras", default=False, update=_on_dims,
        description="Un tube relie chaque bras à son voisin (de gauche à droite), uni à la chape: les bras se "
                    "renforcent les uns les autres")
    brace_at: bpy.props.FloatProperty(
        name="Position sur les bras", default=params.PIN_BRACE_AT, min=0.05, max=0.95, subtype='FACTOR',
        update=_on_dims, description="Où le renfort rejoint chaque bras: 0 = à la chape, 1 = au dos de la pin")
    brace_diameter: _dim("Ø du renfort", params.PIN_BRACE_DIAMETER, "Diamètre du tube entre deux bras", 0.5)
    reinforce_diameter: _dim("Ø du renfort libre", params.REINFORCE_DIAMETER,
                             "Renfort entre deux points: diamètre du tube (ses bouts s'évasent et épousent la surface)", 0.5)
    rest_gap: _dim("Jeu de l'appui", params.BONE_REST_GAP,
                   "Appui osseux: espace laissé entre le bloc et l'os (0 = contact exact)")
    stem_diameter: _dim("Ø de la tige", params.PIN_STEM_DIAMETER,
                        "Modèles: diamètre de la tige qui relie la femelle au modèle du bas, au ras de la base", 0.5)
    cap: bpy.props.PointerProperty(name="Chape", type=bpy.types.Object,
                                   description="La chape (ou gouttière) qui porte les pins mâles et leurs bras")


class OMFS_PinSite(bpy.types.PropertyGroup):
    """One connection (on its Empty)."""
    number: bpy.props.IntProperty()
    kind: bpy.props.EnumProperty(items=(('GUIDE', "Guide", "Guide de coupe et chape"),
                                        ('MODEL', "Modèles", "Modèle du bas (femelle) et du haut (bras)")))
    guide: bpy.props.PointerProperty(type=bpy.types.Object)   # the female's object (guide, lower model)
    cap: bpy.props.PointerProperty(type=bpy.types.Object)
    has_male: bpy.props.BoolProperty()
    has_arm: bpy.props.BoolProperty()
    arm_start: bpy.props.FloatVectorProperty(size=3, subtype='XYZ')
    arm_normal: bpy.props.FloatVectorProperty(size=3, subtype='XYZ', default=(0, 0, 1))
    has_stem: bpy.props.BoolProperty()
    stem_start: bpy.props.FloatVectorProperty(size=3, subtype='XYZ')
    stem_end: bpy.props.FloatVectorProperty(size=3, subtype='XYZ')
    stem_local: bpy.props.BoolProperty()          # stem ends in the Empty's coordinates (see stem_ends)
    has_rest: bpy.props.BoolProperty()            # bone rest (appui osseux) from the arm to the bone
    rest_bone: bpy.props.PointerProperty(type=bpy.types.Object)
    rest_point: bpy.props.FloatVectorProperty(size=3, subtype='XYZ')   # clicked, world (that bone never moves)


# --- Clicking ---------------------------------------------------------------------------------

def surface_hit(context, region, mouse, obj):
    """World point and normal under the mouse on one object, or None."""
    origin = view3d_utils.region_2d_to_origin_3d(region, region.data, mouse)
    direction = view3d_utils.region_2d_to_vector_3d(region, region.data, mouse)
    to_local = obj.matrix_world.inverted()
    hit, location, normal, _index = obj.ray_cast(to_local @ origin, to_local.to_3x3() @ direction,
                                                 depsgraph=context.evaluated_depsgraph_get())
    if not hit:
        return None
    return obj.matrix_world @ location, (obj.matrix_world.to_3x3() @ normal).normalized()


_running = []                   # the click tool in use: starting another one ends it


def take_over(operator):
    """`operator` becomes the click tool in use; the one running before ends at its next event
    (otherwise it keeps eating the clicks: case1, the females tool still running asked for the lower
    model while the surgeon wanted to click the arms)."""
    _running[:] = [operator]


def superseded(operator):
    return not _running or _running[0] is not operator


class ClickOperator:
    """Modal clicks on one object, with a header; subclasses say what a click does."""
    def start(self, context, target):
        take_over(self)
        self.target = target
        self.area = context.area if context.area and context.area.type == 'VIEW_3D' else next(
            (a for a in context.screen.areas if a.type == 'VIEW_3D'), None)
        if self.area is None:
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        self.area.header_text_set(self.header(context))
        context.window.cursor_modal_set('CROSSHAIR')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def finish(self, context):
        self.area.header_text_set(None)
        context.window.cursor_modal_restore()
        return {'FINISHED'}

    def hit(self, context, region, mouse):
        return surface_hit(context, region, mouse, self.target)

    def modal(self, context, event):
        if superseded(self):
            self.finish(context)
            return {'PASS_THROUGH'}
        if event.value == 'PRESS' and event.type in {'RIGHTMOUSE', 'ESC', 'RET', 'NUMPAD_ENTER'}:
            return self.finish(context)
        if event.type != 'LEFTMOUSE' or event.value != 'PRESS':
            return {'PASS_THROUGH'}   # orbit, pan and zoom keep working
        under_mouse = landmarks.viewport_region_under_mouse(self.area, event)
        if under_mouse is None:
            return {'PASS_THROUGH'}
        hit = self.hit(context, *under_mouse)
        if hit is None:
            self.report({'WARNING'}, f"Cliquez sur {self.target.name}")
            return {'RUNNING_MODAL'}
        if self.clicked(context, *hit):
            return self.finish(context)
        self.area.header_text_set(self.header(context))
        self.area.tag_redraw()
        return {'RUNNING_MODAL'}


class OMFS_OT_add_pin_arm(ClickOperator, bpy.types.Operator):
    """For each pin in turn, click on the cap (or the upper model) where its arm starts: the tube
    leaves at 90 degrees and arrives on the pin's back along its axis, joined by a smooth curve"""
    bl_idname = "omfs.add_pin_arm"
    bl_label = "Bras depuis la chape (un clic par pin)"
    bl_options = {'REGISTER', 'UNDO'}

    kind: bpy.props.EnumProperty(items=(('GUIDE', "Guide", ""), ('MODEL', "Modèles", "")))

    def invoke(self, context, event):
        self.queue = [s for s in sites(context.scene, self.kind) if not s.omfs_pin.has_arm]
        if self.kind == 'MODEL':
            cap = self.queue[0].omfs_pin.cap if self.queue else None
        else:
            cap = context.scene.omfs_pins.cap
        if not self.queue:
            self.report({'ERROR'}, "Toutes les pins ont déjà un bras (ou ajoutez d'abord les femelles)")
            return {'CANCELLED'}
        if cap is None:
            self.report({'ERROR'}, "Choisissez la chape" if self.kind == 'GUIDE' else "Choisissez le modèle du haut")
            return {'CANCELLED'}
        cap.hide_set(False)
        return self.start(context, cap)

    def header(self, context):
        return (f"Cliquez sur {self.target.name} le départ du bras de {self.queue[0].name}"
                "   |   Clic droit / Entrée: terminer")

    def clicked(self, context, point, normal):
        warning = set_arm(context.scene, self.queue.pop(0), self.target, point, normal)
        warning = "; ".join(w for w in (warning, build_braces(context.scene)) if w) or None
        if warning:
            self.report({'WARNING'}, warning)
        return not self.queue


class OMFS_OT_add_bone_rest(ClickOperator, bpy.types.Operator):
    """Appui osseux: click on the bone above the osteotomy; the closest arm gets a block as wide as the
    tube, from the arm down to the bone, its foot fitted exactly to the bone surface. United to the cap.
    One click per rest (again on the same arm: moves it). Right-click or Enter: done"""
    bl_idname = "omfs.add_bone_rest"
    bl_label = "Appui osseux (un clic sur l'os)"
    bl_options = {'REGISTER', 'UNDO'}

    def invoke(self, context, event):
        scene = context.scene
        if nearest_arm(scene, (0, 0, 0)) is None:
            self.report({'ERROR'}, "Faites d'abord les bras depuis la chape")
            return {'CANCELLED'}
        self.bones = [o for o in scene.objects if o.type == 'MESH' and o.omfs.role == 'BONE' and o.visible_get()]
        if not self.bones:
            self.report({'ERROR'}, "Montrez l'os au-dessus du trait (rôle Bone)")
            return {'CANCELLED'}
        self.placed = 0
        return self.start(context, self.bones[0])

    def hit(self, context, region, mouse):
        """The closest bone under the mouse (it becomes the target)."""
        origin = view3d_utils.region_2d_to_origin_3d(region, region.data, mouse)
        hits = [(h, bone) for bone in self.bones if (h := surface_hit(context, region, mouse, bone)) is not None]
        if not hits:
            return None
        found, self.target = min(hits, key=lambda h: (h[0][0] - origin).length)
        return found

    def header(self, context):
        return (f"Cliquez sur l'os au-dessus du trait d'ostéotomie, là où la chape doit s'appuyer "
                f"({self.placed} appui(s))   |   Clic droit / Entrée: terminer")

    def clicked(self, context, point, normal):
        site = nearest_arm(context.scene, point)
        error = set_rest(context.scene, site, self.target, point)
        if error:
            self.report({'WARNING'}, f"{site.name}: {error}")
        else:
            self.placed += 1
            self.report({'INFO'}, f"{site.name}: appui osseux sur {self.target.name}")
        return False


class OMFS_OT_remove_bone_rest(bpy.types.Operator):
    """Remove this connection's bone rest (the arm and pin stay)"""
    bl_idname = "omfs.remove_bone_rest"
    bl_label = "Retirer l'appui osseux"
    bl_options = {'REGISTER', 'UNDO'}

    site_name: bpy.props.StringProperty()

    def execute(self, context):
        site = bpy.data.objects.get(self.site_name)
        if is_site(site):
            site.omfs_pin.has_rest = False
            build(context.scene, site)
        return {'FINISHED'}


class SlideOperator:
    """Click the part, slide the female with the mouse (it stays in its plane, the distance to the
    part shows in the header), click to confirm; again for the next one. Right-click or Enter: done.
    Subclasses give the part, the plane, the first position, the stop for a point of the plane and
    what a confirmed female becomes."""
    PREVIEW = "Pin: aperçu"

    def invoke(self, context, event):
        error = self.setup(context)
        if error:
            self.report({'ERROR'}, error)
            return {'CANCELLED'}
        self.area = context.area if context.area and context.area.type == 'VIEW_3D' else next(
            (a for a in context.screen.areas if a.type == 'VIEW_3D'), None)
        if self.area is None:
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        take_over(self)
        self.part.hide_set(False)
        self.sliding = None                              # offset from the mouse to the pin while sliding
        self.added = 0
        self.preview = None
        self.area.header_text_set(self.header(None))
        context.window.cursor_modal_set('CROSSHAIR')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def header(self, distance):
        if self.sliding is None:
            return (f"Cliquez sur {self.part.name} près de l'endroit voulu ({self.added} femelles placées)"
                    f"   |   Clic droit / Entrée: terminer (ou lancez « {self.next_step} »)")
        where = "dans la pièce" if distance is None else f"à {distance:.1f} mm de la pièce"
        return f"Bougez la souris pour placer la femelle ({where}), clic: confirmer   |   Échap: annuler celle-ci"

    def on_plane(self, region, mouse):
        """Where the mouse ray meets the plane, or None."""
        origin = view3d_utils.region_2d_to_origin_3d(region, region.data, mouse)
        direction = view3d_utils.region_2d_to_vector_3d(region, region.data, mouse)
        point, normal = self.plane
        along = direction.dot(normal)
        if abs(along) < 1e-6:
            return None
        return origin + direction * ((point - origin).dot(normal) / along)

    def show_preview(self, context, foot):
        scene = context.scene
        stop, axis = self.stop_of(scene, foot)
        self.preview = make_part(self.PREVIEW, *revolve(dims(scene)["boss"], stop, axis), self.part.users_collection[0])
        self.area.header_text_set(self.header(self.distance_of(scene, foot)))

    def drop_preview(self):
        if self.preview is not None:
            mesh = self.preview.data
            bpy.data.objects.remove(self.preview)
            bpy.data.meshes.remove(mesh)
            self.preview = None

    def finish(self, context):
        self.drop_preview()
        self.area.header_text_set(None)
        context.window.cursor_modal_restore()
        return {'FINISHED'}

    def modal(self, context, event):
        if superseded(self):
            self.finish(context)
            return {'PASS_THROUGH'}
        if event.value == 'PRESS' and event.type in {'RIGHTMOUSE', 'RET', 'NUMPAD_ENTER'}:
            return self.finish(context)
        if event.value == 'PRESS' and event.type == 'ESC':
            if self.sliding is None:
                return self.finish(context)
            self.sliding = None
            self.drop_preview()
            self.area.header_text_set(self.header(None))
            return {'RUNNING_MODAL'}
        under_mouse = landmarks.viewport_region_under_mouse(self.area, event)
        if under_mouse is None:
            return {'PASS_THROUGH'}
        if event.type == 'MOUSEMOVE' and self.sliding is not None:
            mouse = self.on_plane(*under_mouse)
            if mouse is not None:
                self.show_preview(context, mouse + self.sliding)
            return {'RUNNING_MODAL'}
        if event.type != 'LEFTMOUSE' or event.value != 'PRESS':
            return {'PASS_THROUGH'}   # orbit, pan and zoom keep working
        mouse = self.on_plane(*under_mouse)
        if self.sliding is None:
            hit = surface_hit(context, *under_mouse, self.part)
            if hit is None or mouse is None:
                self.report({'WARNING'}, f"Cliquez sur {self.part.name}")
                return {'RUNNING_MODAL'}
            start = self.first_position(context.scene, *hit)
            self.sliding = start - mouse                 # the pin starts there and follows the mouse
            self.show_preview(context, start)
            return {'RUNNING_MODAL'}
        if mouse is None:
            return {'RUNNING_MODAL'}
        self.drop_preview()
        self.add(context.scene, mouse + self.sliding)
        self.added += 1
        self.sliding = None
        self.area.header_text_set(self.header(None))
        return {'RUNNING_MODAL'}


class OMFS_OT_add_pin_female(SlideOperator, bpy.types.Operator):
    """Place the females on the cutting guide (usually 3): click the guide, slide the pin with the
    mouse in the osteotomy plane (its axial stop always exactly in the plane), click to confirm. A
    bridge joins it to the guide if it is slid away. Right-click or Enter: done"""
    bl_idname = "omfs.add_pin_female"
    bl_label = "Ajouter les femelles (clic, glisser, clic)"
    bl_options = {'REGISTER', 'UNDO'}
    next_step = "Bras depuis la chape"

    def setup(self, context):
        from . import guide_workshop
        self.part = guide_workshop.target_guide(context)
        if self.part is None:
            return "Choisissez l'objet à modifier en haut de Mode création"
        self.plane = osteotomy_plane(context.scene, self.part)
        if self.plane is None:
            return "Il faut le plan d'ostéotomie (panneau Osteotomy)"
        return None

    def first_position(self, scene, point, normal):
        return guide_start(scene, self.part, point, normal)

    def stop_of(self, scene, foot):
        return guide_stop(scene, self.part, foot)

    def distance_of(self, scene, foot):
        stop, axis = guide_stop(scene, self.part, foot)
        p = scene.omfs_pins
        _start, _end, gap = guide_stem(scene, self.part, stop, axis)
        return None if gap is None else max(0.0, gap - (p.base_diameter / 2 + p.wall))

    def add(self, scene, foot):
        add_site(scene, self.part, foot)


class OMFS_OT_add_model_pin(SlideOperator, bpy.types.Operator):
    """Place the females on the lower model's base: click the lower model, slide the pin with the
    mouse (it stays on the base plane, the distance to the model shows in the header), click to
    confirm; a stem joins it to the model. Right-click or Enter: done"""
    bl_idname = "omfs.add_model_pin"
    bl_label = "Ajouter les femelles (base du modèle du bas)"
    bl_options = {'REGISTER', 'UNDO'}
    next_step = "Bras depuis le modèle du haut"

    def setup(self, context):
        from . import model_base
        self.part, self.upper = model_base.pin_models(context.scene)
        if self.part is None or self.upper is None:
            return "Il faut le modèle du bas et le modèle du haut (Créer le modèle)"
        self.plane = model_base_plane(self.part)
        return None

    def first_position(self, scene, point, normal):
        base, up = self.plane
        return point - up * (point - base).dot(up)       # straight down onto the base plane

    def stop_of(self, scene, foot):
        return model_stop(scene, self.part, foot)

    def distance_of(self, scene, foot):
        _end, distance = stem_end(scene, self.part, foot, self.plane[1])
        return distance

    def add(self, scene, foot):
        add_model_site(scene, self.part, self.upper, foot)


class OMFS_OT_remove_pin(bpy.types.Operator):
    """Remove this connection: its female, male and arm, and their Boolean modifiers"""
    bl_idname = "omfs.remove_pin"
    bl_label = "Retirer la pin"
    bl_options = {'REGISTER', 'UNDO'}

    site_name: bpy.props.StringProperty()

    def execute(self, context):
        site = bpy.data.objects.get(self.site_name)
        if is_site(site):
            remove_site(site)
            build_braces(context.scene)               # its neighbours are tied to each other instead
        return {'FINISHED'}


class OMFS_OT_add_reinforcement(ClickOperator, bpy.types.Operator):
    """Renfort entre deux points: cliquez le début puis la fin sur l'objet en modification; un tube les relie, dont
    les bouts s'évasent et épousent la surface (raccord lisse, comme Add Tube de Meshmixer), uni à l'objet"""
    bl_idname = "omfs.add_reinforcement"
    bl_label = "Renfort entre deux points"
    bl_options = {'REGISTER', 'UNDO'}

    def invoke(self, context, event):
        from . import guide_workshop
        target = guide_workshop.target_guide(context)
        if target is None:
            self.report({'ERROR'}, guide_workshop.NO_TARGET)
            return {'CANCELLED'}
        target.hide_set(False)
        self.first = None
        return self.start(context, target)

    def header(self, context):
        which = "le début" if self.first is None else "la fin"
        return f"Cliquez sur {self.target.name} {which} du renfort   |   Clic droit / Échap: terminer"

    def clicked(self, context, point, normal):
        if self.first is None:
            self.first = (point, normal)
            return False
        if (point - self.first[0]).length < 1.0:
            self.report({'WARNING'}, "Les deux points sont trop proches")
            return False
        part = add_reinforcement(context.scene, self.target, self.first[0], point, self.first[1], normal)
        if part.get("omfs_warning"):
            self.report({'WARNING'}, part["omfs_warning"])
        else:
            self.report({'INFO'}, f"{part.name} ajouté à {self.target.name}")
        self.first = None                         # another one can follow, until right-click
        return False


class OMFS_OT_remove_reinforcement(bpy.types.Operator):
    """Retirer ce renfort (et son Boolean)"""
    bl_idname = "omfs.remove_reinforcement"
    bl_label = "Retirer le renfort"
    bl_options = {'REGISTER', 'UNDO'}

    part_name: bpy.props.StringProperty()

    def execute(self, context):
        part = bpy.data.objects.get(self.part_name)
        if part is not None and part.omfs.made_by == REINFORCE_TAG:
            remove_part(part)
        return {'FINISHED'}


class OMFS_OT_pin_braces(bpy.types.Operator):
    """Relier chaque bras à son voisin par un tube de renfort (de gauche à droite), uni à la chape: les bras se
    renforcent les uns les autres. Refait avec les bras; réglages (position, Ø) dans Tubes et pins"""
    bl_idname = "omfs.pin_braces"
    bl_label = "Relier les bras (renforts)"
    bl_options = {'REGISTER', 'UNDO'}

    remove: bpy.props.BoolProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        scene = context.scene
        if not self.remove and len(brace_pairs(scene)) < 1:
            self.report({'ERROR'}, "Il faut au moins deux bras depuis la chape")
            return {'CANCELLED'}
        scene.omfs_pins["braces"] = not self.remove       # (no update: built once just below)
        warning = build_braces(scene)
        if self.remove:
            self.report({'INFO'}, "Renforts retirés")
        elif warning:
            self.report({'WARNING'}, warning)
        else:
            self.report({'INFO'}, f"{len(brace_pairs(scene))} renfort(s) entre les bras")
        return {'FINISHED'}


classes = (OMFS_PinSite, OMFS_PinSettings, OMFS_OT_add_pin_female, OMFS_OT_add_pin_arm, OMFS_OT_add_bone_rest,
           OMFS_OT_remove_bone_rest, OMFS_OT_add_model_pin, OMFS_OT_remove_pin, OMFS_OT_pin_braces,
           OMFS_OT_add_reinforcement, OMFS_OT_remove_reinforcement)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.omfs_pins = bpy.props.PointerProperty(type=OMFS_PinSettings)
    bpy.types.Object.omfs_pin = bpy.props.PointerProperty(type=OMFS_PinSite)


def unregister():
    del bpy.types.Object.omfs_pin
    del bpy.types.Scene.omfs_pins
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
