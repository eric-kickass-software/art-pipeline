"""A generic hand made by script (palm, four fingers, thumb, wrist stub), posed and rendered as passes for the hand
prototype (A11.16, hdart/tools/character/hand_proto.py).

    blender -b -P hand_model.py -- --jobs <jobs.json>

jobs.json: {"out": dir, "res": 768, "ortho": 1.6, "voxel": 0.007, "girth": 1.0,
            "model": "capsule" (default) | "mpfb", "variant": "male.average", "handle": "fit" (default: per variant the
            radius the shared grip closes round) | "shared" (the json's radius) | "solved" (the json's radius, the
            grip solved on that variant), also per job, "blend": path (mpfb; default
            assets/hands_mpfb.blend beside this script, its poses in hands_mpfb.json beside it),
            "jobs": [{"name", "pose": "relaxed"|"grip"|"fist"|"rest" (fist / rest: mpfb only), "side": "L"|"R",
                      "az": deg, "el": deg, "variant": optional per job (mpfb)}, ...]}

Pass 3 (mpfb): "pose" may be a grip type of the json's "grips" ("grip_hammer", ...; per job "r": the radius key,
"weapon": the stand-in, "single": no second hand on grip_two_hand), with "roll" (forearm about its own axis) and
"pitch" (forearm raised forward) in degrees per job; the stand-in weapon (weapon_prims) is the "cyl" pass. "details":
true (default) also writes <name>.hand_d.png / .hand_k.png (detail_attrs: crease phase / weights, nails, knuckles)
and (pass 6) <name>.hand_f.png (finger_ids: which finger each face belongs to).

model "mpfb": a MakeHuman hand (blender/hand_mpfb_export.py made the .blend; MPFB itself is not needed here), posed by
the bone rotations in the json (the same values for every variant), subdivided once; the grip handle is the json's
(radius / axis shared, placed against each variant's palm). Same passes and the same json of projected points.

Per job, in <out>:
  <name>.hand_n.png   hand alone: camera-space normal * 0.5 + 0.5 (x right, y up, z to the viewer), alpha = coverage
  <name>.hand_z.png   hand alone: view depth, 16-bit grey (background 0; coverage is the normal pass's alpha), value = (depth - (DIST - 1)) / 2 (model units: hand length = 1)
  <name>.cyl_n.png / <name>.cyl_z.png   the grip cylinder alone (grip pose only), same encoding
  <name>.json         camera basis and the projected key points (wrist, axis point at w = 1, cylinder axis ends, their
                      depths), so the 2D side can place and layer the passes without guessing.

Model space (u, v, w), hand length 1: w along the fingers (0 = wrist), u across the palm (thumb side +), v the palm
normal (palm side +). A left hand hangs at the figure's side: w -> -Z, u -> -Y (thumb forward), v -> -X (palm to the
thigh); the right hand is its mirror (v -> +X). The figure faces -Y; a camera at azimuth az looks from
(sin az, -cos az) (az > 0: from the figure's left), raised by el.
"""
import json
import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

DIST = 10.0

# ---------------------------------------------------------------------------- the hand, as joint chains (model units)
# fingers: knuckle (u, w), spread (deg, + = toward the thumb side), segment lengths, radii at knuckle .. tip
FINGERS = {
    "index":  dict(k=(0.150, 0.445), spread=5.0,  seg=(0.235, 0.150, 0.125), r=(0.050, 0.046, 0.042, 0.037)),
    "middle": dict(k=(0.048, 0.465), spread=1.0,  seg=(0.255, 0.165, 0.135), r=(0.052, 0.048, 0.044, 0.038)),
    "ring":   dict(k=(-0.054, 0.445), spread=-3.0, seg=(0.235, 0.155, 0.125), r=(0.049, 0.045, 0.041, 0.036)),
    "pinky":  dict(k=(-0.150, 0.405), spread=-8.0, seg=(0.180, 0.120, 0.105), r=(0.043, 0.039, 0.036, 0.032)),
}
# flex per joint (MCP, PIP, DIP) in degrees, toward the palm (+v)
POSES = {
    "relaxed": dict(flex={"index": (18, 32, 16), "middle": (22, 38, 18), "ring": (26, 42, 20), "pinky": (30, 46, 22)},
                    thumb=[(0.125, 0.030, 0.090), (0.230, 0.085, 0.235), (0.275, 0.125, 0.365), (0.270, 0.150, 0.470)]),
    "grip":    dict(wrap=True),      # fingers and thumb are wrapped round the grip cylinder (wrap_chain, grip_thumb)
}
THUMB_R = (0.068, 0.060, 0.052, 0.044)
# semichibi proportions: the realistic chain above with shorter, thicker fingers (cut figures' hands are about 2 wrist
# widths long, a real hand about 3.5)
FL, FR, TL, KU = 0.8, 1.05, 0.85, 1.15   # KU: knuckles (and the palm) wider, so thicker fingers keep a gap
# the grip cylinder: centre, axis (tilted across the palm: higher on the index side), radius, length
CYL = dict(c=(0.0, 0.0, 0.43), axis=(1.0, 0.0, 0.22), r=0.075, length=1.7)   # c[1] is set by grip_cyl


def grip_cyl(g):
    """The cylinder against the palm: its centre just off the palm surface (the palm is 0.06 g thick on each side)."""
    CYL["c"] = (0.0, 0.06 * g + CYL["r"] + 0.012, CYL["c"][2])


def _cw(u):
    """The cylinder axis centre (v, w) in the plane of a finger at u (the axis is tilted: w grows with u)."""
    ax = Vector(CYL["axis"]).normalized()
    return CYL["c"][1], CYL["c"][2] + u * ax.z / ax.x


def wrap_chain(u0, w0, segs, rads):
    """A finger curled round the cylinder: each joint placed at the cylinder radius + the finger's radius from the axis,
    going round (palm side) from the knuckle; the finger stays in its plane u = u0."""
    cv, cw = _cw(u0)
    pts, p = [Vector((u0, 0.0, w0))], (w0, 0.0)
    phi_prev = math.atan2(p[1] - cv, p[0] - cw)
    for seg, r in zip(segs, rads[1:]):
        D = CYL["r"] + r + 0.006
        dx, dy = cw - p[0], cv - p[1]; dd = math.hypot(dx, dy)
        best = None
        if abs(seg - D) <= dd <= seg + D and dd > 1e-6:
            a = (seg * seg - D * D + dd * dd) / (2 * dd); h = math.sqrt(max(0.0, seg * seg - a * a))
            mx, my = p[0] + a * dx / dd, p[1] + a * dy / dd
            for s in (1, -1):
                q = (mx - s * h * dy / dd, my + s * h * dx / dd)
                phi = math.atan2(q[1] - cv, q[0] - cw)
                while phi < phi_prev - 1e-6:
                    phi += 2 * math.pi
                if best is None or phi > best[0]:
                    best = (phi, q)
        if best is None:      # out of reach: bend 60 degrees toward the palm side and go on
            ang = math.atan2(p[1] - pts[-2][1], p[0] - pts[-2][2]) if len(pts) > 1 else 0.0
            ang += math.radians(60)
            q = (p[0] + seg * math.cos(ang), p[1] + seg * math.sin(ang)); best = (phi_prev, q)
        phi_prev, p = best[0], best[1]
        pts.append(Vector((u0, p[1], p[0])))
    return pts


def grip_thumb(g):
    """The thumb over the fingers, round the far side of the cylinder (model units, before the side mirror)."""
    cv, cw = _cw(0.12 * g)
    R, rt = CYL["r"], THUMB_R[2] * g * FR
    return [Vector((0.125 * g, 0.03, 0.09)), Vector((0.215 * g, 0.10 * g, 0.24)),
            Vector((0.17 * g, cv + R * 0.55 + rt, cw - 0.05)), Vector((0.07 * g, cv + R * 0.75 + rt, cw + 0.03))]


def args():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {a[i].lstrip("-"): a[i + 1] for i in range(0, len(a), 2)}


def finger_chain(f, flex):
    """Joint points (u, v, w) of one finger: knuckle, PIP, DIP, tip."""
    u0, w0 = f["k"]
    sp = math.radians(f["spread"])
    d_uw = Vector((math.sin(sp), 0.0, math.cos(sp)))      # the finger's straight direction (u, v, w)
    pts, p, ang = [Vector((u0, 0.0, w0))], Vector((u0, 0.0, w0)), 0.0
    for seg, fl in zip(f["seg"], flex):
        ang += math.radians(fl)
        d = d_uw * math.cos(ang) + Vector((0.0, 1.0, 0.0)) * math.sin(ang)
        p = p + d * seg
        pts.append(p.copy())
    return pts


def capsule(bm, a, b, ra, rb, seg=16):
    """A tapered capsule a -> b (spheres at both ends, a cone between) added to bmesh bm."""
    for p, r in ((a, ra), (b, rb)):
        bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=seg // 2 + 2, radius=r, matrix=Matrix.Translation(p))
    d = b - a
    L = d.length
    if L < 1e-6:
        return
    q = d.normalized().to_track_quat("Z", "Y")
    m = Matrix.Translation((a + b) / 2) @ q.to_matrix().to_4x4()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=ra, radius2=rb, depth=L, matrix=m)


def palm(bm, g):
    """The palm (+ wrist stub) as a convex hull of a point cloud; the remesh and smooth round it off."""
    pts = []
    for w, hw, ht in ((-0.22, 0.135, 0.075), (-0.05, 0.135, 0.072), (0.04, 0.145, 0.070)):   # wrist stub (elliptic)
        for k in range(16):
            t = 2 * math.pi * k / 16
            pts.append((hw * math.cos(t) * g, ht * math.sin(t) * g, w))
    for u, w in ((0.150, 0.43), (0.048, 0.45), (-0.054, 0.43), (-0.150, 0.39), (0.17, 0.30), (-0.17, 0.27),
                 (0.165, 0.14), (-0.155, 0.12)):
        for v in (-0.058, 0.062):
            pts.append((u * g * KU, v * g, w))
    pts += [(0.14 * g, 0.085 * g, 0.17), (-0.13 * g, 0.082 * g, 0.20), (0.0, 0.07 * g, 0.30)]   # thenar, hypothenar, cup
    verts = [bm.verts.new(p) for p in pts]
    bmesh.ops.convex_hull(bm, input=verts)


def build_hand(pose, g=1.0):
    bm = bmesh.new()
    palm(bm, g)
    P = POSES[pose]
    for name, f in FINGERS.items():
        f2 = dict(f, k=(f["k"][0] * g * KU, f["k"][1]), seg=[s * FL for s in f["seg"]])
        r = [x * g * FR for x in f["r"]]
        ch = wrap_chain(f2["k"][0], f2["k"][1], f2["seg"], r) if P.get("wrap") else finger_chain(f2, P["flex"][name])
        capsule(bm, ch[0] - Vector((0, 0, 0.06)), ch[0], r[0] * 1.05, r[0])       # metacarpal head into the palm
        for i in range(3):
            capsule(bm, ch[i], ch[i + 1], r[i], r[i + 1])
    if P.get("wrap"):
        th = grip_thumb(g)
    else:
        th0 = Vector(P["thumb"][0])
        th = [th0 + (Vector(p) - th0) * TL for p in P["thumb"]]
        th = [Vector((p[0] * g, p[1] * (1 + 0.5 * (g - 1)), p[2])) for p in th]
    for i in range(3):
        capsule(bm, th[i], th[i + 1], THUMB_R[i] * g * FR, THUMB_R[i + 1] * g * FR)
    me = bpy.data.meshes.new("hand")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("hand", me)
    bpy.context.scene.collection.objects.link(ob)
    rm = ob.modifiers.new("remesh", "REMESH")
    rm.mode, rm.voxel_size, rm.use_smooth_shade = "VOXEL", VOXEL, True
    sm = ob.modifiers.new("smooth", "SMOOTH")
    sm.factor, sm.iterations = 0.8, 6
    return ob


def build_cyl():
    c, ax = Vector(CYL["c"]), Vector(CYL["axis"]).normalized()
    bm = bmesh.new()
    q = ax.to_track_quat("Z", "Y")
    bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=CYL["r"], radius2=CYL["r"], depth=CYL["length"],
                          matrix=Matrix.Translation(c) @ q.to_matrix().to_4x4())
    me = bpy.data.meshes.new("cyl")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new("cyl", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def side_matrix(side):
    """Model (u, v, w) -> world. Left: u -> -Y, v -> -X, w -> -Z; right: mirrored in X (v -> +X)."""
    sx = -1.0 if side == "L" else 1.0
    return Matrix(((0, sx, 0, 0), (-1, 0, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))


# ---------------------------------------------------------------------------- materials
def mat_normal():
    m = bpy.data.materials.new("n")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    vt = nt.nodes.new("ShaderNodeVectorTransform")
    vt.vector_type, vt.convert_from, vt.convert_to = "NORMAL", "WORLD", "CAMERA"
    mul = nt.nodes.new("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY_ADD"
    mul.inputs[1].default_value = (0.5, 0.5, -0.5)    # Blender camera space looks down -Z: flip z so + = to the viewer
    mul.inputs[2].default_value = (0.5, 0.5, 0.5)
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(geo.outputs["Normal"], vt.inputs[0])
    nt.links.new(vt.outputs[0], mul.inputs[0])
    nt.links.new(mul.outputs[0], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


def mat_depth():
    m = bpy.data.materials.new("z")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    cam = nt.nodes.new("ShaderNodeCameraData")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = DIST - ZSPAN / 2
    mr.inputs["From Max"].default_value = DIST + ZSPAN / 2
    mr.clamp = True
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(cam.outputs["View Z Depth"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


# ---------------------------------------------------------------------------- render
def setup(scene, res):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.filter_width = 0.01
    scene.render.film_transparent = True
    scene.render.resolution_x = scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.look = "None"


def shoot(scene, path, depth16):
    s = scene.render.image_settings
    s.file_format, s.color_mode, s.color_depth = "PNG", ("BW" if depth16 else "RGBA"), ("16" if depth16 else "8")
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


# ---------------------------------------------------------------------------- the MakeHuman hand (model "mpfb")
MPFB_FLIP = Matrix(((-1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))   # hand space (thumb -X) -> model (u = -X)


def mpfb_meta(blend):
    return json.load(open(os.path.splitext(blend)[0] + ".json", encoding="utf-8"))


def mpfb_load(blend, variant, subsurf=1):
    """Append hand.<variant> and rig.<variant> from the .blend; returns (mesh, armature). subsurf (pass 8, jobs.json
    "subsurf"): the subdivision level (1 as before)."""
    names = [f"hand.{variant}", f"rig.{variant}"]
    with bpy.data.libraries.load(blend, link=False) as (src, dst):
        missing = [n for n in names if n not in src.objects]
        if missing:
            raise KeyError(f"{missing} not in {blend}")
        dst.objects = names
    ob, rig = dst.objects
    for o in (rig, ob):
        bpy.context.scene.collection.objects.link(o)
    for pb in rig.pose.bones:
        pb.rotation_mode = "QUATERNION"
    sub = ob.modifiers.new("subsurf", "SUBSURF")
    sub.levels = sub.render_levels = int(subsurf)
    finger_ids(ob)
    return ob, rig


FINGER_IDS = ("palm", "thumb", "index", "middle", "ring", "pinky")


def finger_ids(ob):
    """Pass 6: a face-constant colour attribute "f" (corner domain, so nothing blends across a face): R = (id + 0.5) / 8
    with id the index in FINGER_IDS of the finger whose three bones carry most of the face's vertex weight (0 = the
    palm: hand_r / lowerarm_r carry more). The 2D side draws finger lines only where this id changes."""
    me = ob.data
    gname = {g.index: g.name for g in ob.vertex_groups}
    def which(name):
        for i, f in enumerate(FINGER_IDS[1:], 1):
            if name.startswith(f + "_"):
                return i
        return 0
    gid = {i: which(n) for i, n in gname.items()}
    vw = []
    for v in me.vertices:
        w = [0.0] * len(FINGER_IDS)
        for g in v.groups:
            w[gid.get(g.group, 0)] += g.weight
        vw.append(w)
    a = me.color_attributes.get("f") or me.color_attributes.new("f", "FLOAT_COLOR", "CORNER")
    for poly in me.polygons:
        w = [sum(vw[vi][k] for vi in poly.vertices) for k in range(len(FINGER_IDS))]
        fid = max(range(len(FINGER_IDS)), key=lambda k: w[k])
        c = ((fid + 0.5) / 8.0, 0.0, 0.0, 1.0)
        for li in poly.loop_indices:
            a.data[li].color = c


def mpfb_pose(rig, Q):
    from mathutils import Quaternion
    for pb in rig.pose.bones:
        pb.rotation_quaternion = Quaternion(Q[pb.name]) if pb.name in Q else Quaternion()
    bpy.context.view_layer.update()


# ---------------------------------------------------------------------------- pass 3: weapons and details
def _frame(ax):
    """An orthonormal frame round the handle axis: (a, e1, e2), e1 the palm normal (+v) made perpendicular to a."""
    a = Vector(ax).normalized()
    e1 = Vector((0, 1, 0)); e1 = (e1 - a * e1.dot(a)).normalized()
    return a, e1, a.cross(e1)


def weapon_prims(kind, H):
    """The stand-in weapon round the handle H (model space) as primitives: ("cyl", centre, axis, r, length) and
    ("box", centre, (a, e1, e2), (size along a, e1, e2)). e1: away from the palm, e2: the striking direction."""
    c, r = Vector(H["c"]), H["r"]
    a, e1, e2 = _frame(H["axis"])
    P = []
    if kind == "hammer":
        P += [("cyl", c + a * 0.27, a, r, 1.66), ("box", c + a * 1.12, (a, e1, e2), (0.2, 0.2, 0.62))]
    elif kind in ("sword", "longsword"):
        g0 = 0.42 if kind == "sword" else 0.42 + 1.0 * H.get("hand_w", 0.45)
        p0 = -0.3
        t = Matrix.Rotation(math.radians(9), 3, a)        # off square: flat faces shade evenly
        f1, f2 = t @ e1, t @ e2
        P += [("cyl", c + a * (p0 + g0) / 2, a, r, g0 - p0), ("cyl", c + a * (p0 - 0.04), a, r * 1.5, 0.1),
              ("box", c + a * (g0 + 0.03), (a, f1, f2), (0.06, 0.09, 0.62)),
              ("box", c + a * (g0 + 0.06 + 0.7), (a, f1, f2), (1.4, 0.035, 0.17))]
    elif kind == "staff":
        P += [("cyl", c, a, r, 3.0)]
    elif kind == "shield":
        t = Matrix.Rotation(math.radians(9), 3, a)        # the board a little off square (flat faces shade evenly)
        P += [("cyl", c, a, r, 0.7),
              ("box", c + e1 * (r + 0.24), (a, t @ e1, t @ e2), (1.3, 0.05, 1.3))]   # the board in front of the fist
    else:
        P += [("cyl", c, a, r, H.get("length", 1.7))]
    return P


def build_prims(P):
    bm = bmesh.new()
    for p in P:
        if p[0] == "cyl":
            _, c, a, r, L = p
            q = Vector(a).to_track_quat("Z", "Y")
            bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=r, radius2=r, depth=L,
                                  matrix=Matrix.Translation(c) @ q.to_matrix().to_4x4())
        else:
            _, c, (a, e1, e2), (sa, s1, s2) = p
            R = Matrix((a, e1, e2)).transposed().to_4x4()
            bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation(c) @ R @ Matrix.Diagonal((sa, s1, s2, 1)))
    me = bpy.data.meshes.new("cyl")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = p.area < 0.02
    ob = bpy.data.objects.new("cyl", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


# ---------------------------------------------------------------------------- pass 4: weapons from assets/weapons.json
def weapons_doc():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "weapons.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def weapon_from_json(kind, H, doc):
    """A weapon of weapons.json held on the handle H (model space): weapon space (x striking direction, y flat, z the
    grip axis, the grip point at the origin) -> c + e2 x + e1 y + a z, with the handle axis moved along e1 (away from
    the palm) by the weapon's radius minus the solved grip's, so the handle surface stays on the palm. Every vertex
    carries the colour attribute "wid" (red = (material id + 0.5) / 8). Returns (object, the handle centre used)."""
    W = doc[kind]
    a, e1, e2 = _frame(H["axis"])
    c = Vector(H["c"]) + e1 * (W["r"] - H["r"]) - a * Vector(W["grip"]).dot(Vector((0, 0, 1)))
    R = Matrix((e2, e1, a)).transposed().to_4x4()
    base = Matrix.Translation(c) @ R
    bm = bmesh.new()
    ids = []
    mats = doc["mats"]

    def add(fn):
        n0 = len(bm.verts)
        fn()
        bm.verts.ensure_lookup_table()
        ids.extend([mats.index(p["mat"])] * (len(bm.verts) - n0))

    for p in W["parts"]:
        k = p["kind"]
        if k in ("cyl", "cone"):
            z0, z1 = p["z"]
            r0, r1 = (p["r"], p["r"]) if k == "cyl" else p["r"]
            M = base @ Matrix.Translation((0, 0, (z0 + z1) / 2))
            add(lambda: bmesh.ops.create_cone(bm, cap_ends=True, segments=40, radius1=r0, radius2=r1, depth=z1 - z0,
                                              matrix=M))
        elif k == "sphere":
            M = base @ Matrix.Translation((0, 0, p["z"]))
            add(lambda: bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=p["r"], matrix=M))
        elif k == "box":
            M = base @ Matrix.Translation(p["c"]) @ Matrix.Diagonal((*p["size"], 1))
            add(lambda: bmesh.ops.create_cube(bm, size=1.0, matrix=M))
        elif k == "flanges":
            for i in range(p["n"]):
                th = 2 * math.pi * (i + 0.5) / p["n"]
                M = base @ Matrix.Rotation(th, 4, "Z") @ Matrix.Translation((p["out"], 0, p["z"])) \
                    @ Matrix.Diagonal((*p["size"], 1))
                add(lambda: bmesh.ops.create_cube(bm, size=1.0, matrix=M))
        elif k == "blade":
            z0, z1 = p["z"]; w, t, tip = p["w"] / 2, p["t"] / 2, p["tip"]
            zt = z1 - tip
            ring = lambda z, s: [(w * s, 0, z), (0, t * s, z), (-w * s, 0, z), (0, -t * s, z)]   # a diamond section

            def blade():
                vs = [bm.verts.new(base @ Vector(q)) for q in ring(z0, 1.0) + ring(zt, 0.9)]
                pt_ = bm.verts.new(base @ Vector((0, 0, z1)))
                bm.faces.new(vs[3::-1])
                for i in range(4):
                    j = (i + 1) % 4
                    bm.faces.new((vs[i], vs[j], vs[4 + j], vs[4 + i]))
                    bm.faces.new((vs[4 + i], vs[4 + j], pt_))
            add(blade)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)     # the frame is left-handed (a mirror): fix the winding
    me = bpy.data.meshes.new("cyl")
    bm.to_mesh(me)
    bm.free()
    for pg in me.polygons:
        pg.use_smooth = pg.area < 0.004
    at = me.color_attributes.new("wid", "FLOAT_COLOR", "POINT")
    for i, m_ in enumerate(ids):
        at.data[i].color = ((m_ + 0.5) / 8, 0.0, 0.0, 1.0)
    ob = bpy.data.objects.new("cyl", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob, c


def roll_pitch(job):
    """Model -> model: the forearm rolled about its own axis (w) by job["roll"] and raised forward by job["pitch"]
    (about v, through the wrist: w -> u), degrees."""
    R = Matrix.Rotation(math.radians(job.get("roll", 0.0)), 4, "Z")
    P = Matrix.Rotation(-math.radians(job.get("pitch", 0.0)), 4, "Y")
    return P @ R


def pair_matrix(H, spacing, roll):
    """Model -> model for the second hand of a two-hand grip: hand A mirrored through the plane holding the handle axis
    (palms facing each other across the handle, both thumbs toward the blade, both forearms from the same side),
    moved along the handle toward the pommel by `spacing` and rolled about it by `roll` degrees."""
    c = Vector(H["c"]); a, e1, _ = _frame(H["axis"])
    n = e1
    Refl = Matrix.Identity(4)
    for i in range(3):
        for j in range(3):
            Refl[i][j] -= 2 * n[i] * n[j]
    Rot = Matrix.Rotation(math.radians(roll), 4, a)
    return Matrix.Translation(c - a * spacing) @ Rot @ Refl @ Matrix.Translation(-c)


# details as colour attributes, rendered as two extra passes:
#   <name>.hand_d.png  R: position across a finger joint (0.5 = the joint, +-1 finger radius -> 0 / 1)
#                      G: back-of-finger crease weight (stronger where the joint is straight)
#                      B: palm-side crease weight (stronger where it is bent)
#   <name>.hand_k.png  R: fingernail, G: knuckle bump (the knuckle heads on the back of a bent hand)
JOINTS = (("_01", "head", "mcp"), ("_01", "tail", "pip"), ("_02", "tail", "dip"))


def _qangle(q):
    return math.degrees(2 * math.acos(max(-1.0, min(1.0, abs(q[0])))))


def detail_attrs(ob, rig, Q):
    """Per vertex (rest mesh, stored hand space) the detail values for pose Q, as colour attributes "d" and "k"."""
    me = ob.data
    B = rig.data.bones
    gi = {g.name: g.index for g in ob.vertex_groups}
    rad = {}
    for b in B:
        if b.name in ("hand_r", "lowerarm_r"):
            continue
        g = gi.get(b.name)
        h, t = b.head_local, b.tail_local
        d = (t - h).normalized()
        ds = sorted(((v.co - h) - d * (v.co - h).dot(d)).length for v in me.vertices
                    for gg in v.groups if gg.group == g and gg.weight > 0.6)
        rad[b.name] = ds[int(len(ds) * 0.6)] if ds else 0.04
    D = [[0.5, 0.0, 0.0, 1.0] for _ in me.vertices]
    K = [[0.0, 0.0, 0.0, 1.0] for _ in me.vertices]
    for f in ("thumb", "index", "middle", "ring", "pinky"):
        palm_dir = Vector((0.7, 1.0, 0.0)).normalized() if f == "thumb" else Vector((0, 1, 0))
        names = [f"{f}_0{i}_r" for i in (1, 2, 3)]
        gids = {gi[n] for n in names if n in gi}
        bends = [_qangle(Q[n]) if n in Q else 0.0 for n in names]
        for bi, (suf, end, kind) in enumerate(JOINTS):
            if f == "thumb" and kind != "dip":
                continue                        # the thumb's lower joints sit in the ball of the thumb
            b = B[f"{f}{suf}_r"]
            J = b.head_local if end == "head" else b.tail_local
            d0 = (b.tail_local - b.head_local).normalized()
            if end == "tail":
                nb = B[f"{f}_0{int(suf[-1]) + 1}_r"]
                d0 = (d0 + (nb.tail_local - nb.head_local).normalized()).normalized()
                bend = bends[int(suf[-1])]
            else:
                bend = bends[0]
            r = min(rad[b.name], 0.06)
            dors = -(palm_dir - d0 * palm_dir.dot(d0)).normalized()
            w_dor = max(0.25, min(1.0, 1.0 - bend / 70.0))
            w_pal = max(0.0, min(1.0, (bend - 10.0) / 50.0))
            w_kn = max(0.0, min(1.0, (bend - 20.0) / 50.0))
            for i, v in enumerate(me.vertices):
                if not any(gg.group in gids and gg.weight > 0.2 for gg in v.groups):
                    continue
                q = v.co - J
                s = q.dot(d0) / r
                if abs(s) > 1.2:
                    continue
                rho = q - d0 * q.dot(d0)
                if rho.length < 1e-6:
                    continue
                hcos = rho.normalized().dot(dors)
                if kind == "mcp":
                    if hcos > 0.45 and abs(s) < 0.9:
                        K[i][1] = max(K[i][1], w_kn * (1 - abs(s) / 0.9))
                    continue
                if hcos > 0.5 and abs(s) < (0.35 if f == "thumb" else 1.0):    # the thumb: one crease
                    D[i][0] = 0.5 + 0.5 * s
                    D[i][1] = max(D[i][1], w_dor * min(1.0, (hcos - 0.5) / 0.3))
                    if kind == "pip":
                        K[i][1] = max(K[i][1], w_kn * (1 - abs(s)) * 0.8)
                elif hcos < -0.55 and abs(s) < 0.45:
                    D[i][0] = 0.5 + 0.5 * s
                    D[i][2] = max(D[i][2], w_pal * (1 - abs(s) / 0.45))
        # the nail: the back of the last bone's outer half
        b = B[names[2]]
        h, t = b.head_local, b.tail_local
        L = (t - h).length; d0 = (t - h) / L
        dors = -(palm_dir - d0 * palm_dir.dot(d0)).normalized()
        side = d0.cross(dors)
        g3 = gi.get(names[2])
        for i, v in enumerate(me.vertices):
            if not any(gg.group == g3 and gg.weight > 0.5 for gg in v.groups):
                continue
            q = v.co - h
            tt = q.dot(d0) / L
            rho = q - d0 * q.dot(d0)
            if rho.length < 1e-6:
                continue
            hcos = rho.normalized().dot(dors)
            lat = abs(rho.dot(side)) / max(rad[names[2]], 1e-6)
            if 0.48 < tt < 1.05 and hcos > 0.55 and lat < 0.62:
                K[i][0] = 1.0
    for name, vals in (("d", D), ("k", K)):
        a = me.color_attributes.get(name) or me.color_attributes.new(name, "FLOAT_COLOR", "POINT")
        for i, c in enumerate(vals):
            a.data[i].color = c


def mat_attr(name):
    m = bpy.data.materials.new("attr_" + name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = name
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(at.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


def main():
    global VOXEL, ZSPAN, WDOC
    a = args()
    cfg = json.load(open(a["jobs"], encoding="utf-8"))
    out, res, ortho = cfg["out"], int(cfg.get("res", 768)), float(cfg.get("ortho", 1.6))
    ZSPAN, WDOC = float(cfg.get("z_span", 2.0)), weapons_doc()
    VOXEL, g = float(cfg.get("voxel", 0.007)), float(cfg.get("girth", 1.0))
    mpfb = cfg.get("model", "capsule") == "mpfb"
    if mpfb:
        blend = cfg.get("blend") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "hands_mpfb.blend")
        meta = mpfb_meta(blend)
        CYL.update(axis=tuple(meta["handle"]["axis"]), r=meta["handle"]["r"], length=meta["handle"]["length"])
    else:
        grip_cyl(g)
    os.makedirs(out, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup(scene, res)
    mn, mz = mat_normal(), mat_depth()
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.type, cam.data.ortho_scale = "ORTHO", ortho
    cam.data.clip_start, cam.data.clip_end = 0.1, 40
    hands, rigs, twins = {}, {}, {}
    cyl = None if mpfb else build_cyl()
    md, mk, mw, mf = mat_attr("d"), mat_attr("k"), mat_attr("wid"), mat_attr("f")
    for job in cfg["jobs"]:
        M = side_matrix(job["side"])
        wid = False
        held = job["pose"] == "grip" or job["pose"].startswith("grip_")
        if mpfb:
            M = M @ roll_pitch(job)
            var = job.get("variant") or cfg.get("variant", meta["ref"])
            key = var
            if var not in hands:
                hands[var], rigs[var] = mpfb_load(blend, var, cfg.get("subsurf", 1))
            mv = meta["variants"][var]
            hmode = job.get("handle") or cfg.get("handle", "fit")
            pair = None
            if job["pose"].startswith("grip_"):       # pass 3: a grip type, solved per variant and radius
                G = meta["grips"][job["pose"]]
                rec = G["variants"][var][job.get("r") or f"{G['r']:.3f}"]
                Q = rec["Q"]
                Hh = dict(rec["handle"], hand_w=mv["hand_width"])
                CYL.update(c=tuple(Hh["c"]), axis=tuple(Hh["axis"]), r=Hh["r"], length=Hh["length"])
                prims = weapon_prims(job.get("weapon") or G["weapon"], Hh)
                if job.get("weapon") in WDOC:            # pass 4: a weapon of weapons.json
                    prims = ("json", job["weapon"], Hh)
                if G.get("pair") and not job.get("single"):
                    pair = pair_matrix(Hh, G["pair"]["spacing"] * mv["hand_width"], G["pair"]["roll"])
            else:
                Q = {} if job["pose"] == "rest" else meta["poses"][job["pose"]]
                if job.get("Q"):                     # pass 8: bone quaternions given per job (e.g. more joint bend)
                    Q = dict(Q, **job["Q"])
                if hmode == "fit":                   # the radius the shared grip values close round on this hand
                    CYL.update(c=tuple(mv["handle_c_fit"]), r=mv["handle_r_fit"])
                else:                                # the shared radius, against this hand's palm
                    CYL.update(c=tuple(mv["handle_c"]), r=meta["handle"]["r"])
                    if hmode == "solved" and job["pose"] == "grip":
                        Q = mv["grip_solved"]        # the grip solved on this hand (not the shared values)
                CYL.update(axis=tuple(meta["handle"]["axis"]), length=meta["handle"]["length"])
                prims = [("cyl", Vector(CYL["c"]), Vector(CYL["axis"]).normalized(), CYL["r"], CYL["length"])]
            mpfb_pose(rigs[var], Q)
            if cfg.get("details", True):
                detail_attrs(hands[var], rigs[var], Q)
            if cyl is not None:
                bpy.data.objects.remove(cyl)
            wid = isinstance(prims, tuple) and prims[0] == "json"
            if wid:
                cyl, hc = weapon_from_json(prims[1], prims[2], WDOC)
                CYL.update(c=tuple(hc), r=WDOC[prims[1]]["r"])
            else:
                cyl = build_prims(prims)
            for k, r in rigs.items():
                r.matrix_world = M @ MPFB_FLIP
                hands[k].hide_render = k != key
            for k, (ob2, r2) in twins.items():
                ob2.hide_render = True
            if pair is not None:
                if var not in twins:
                    ob2, r2 = hands[var].copy(), rigs[var].copy()
                    for o in (r2, ob2):
                        bpy.context.scene.collection.objects.link(o)
                    ob2.parent = r2
                    for m_ in ob2.modifiers:
                        if m_.type == "ARMATURE":
                            m_.object = r2
                    twins[var] = (ob2, r2)
                ob2, r2 = twins[var]
                mpfb_pose(r2, Q)
                r2.matrix_world = M @ pair @ MPFB_FLIP
                ob2.hide_render = False
            bpy.context.view_layer.update()
        else:
            key = (job["pose"], job["side"])
            if key not in hands:
                hands[key] = build_hand(job["pose"], g)
            for k, h in hands.items():
                h.matrix_world = M
                h.hide_render = k != key
        cyl.matrix_world = M
        az, el = math.radians(job["az"]), math.radians(job["el"])
        d = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
        target = M @ Vector((0.0, 0.05, 0.42))            # mid-hand
        cam.rotation_mode = "QUATERNION"
        cam.rotation_quaternion = (-d).to_track_quat("-Z", "Y")
        cam.location = target + d * DIST
        bpy.context.view_layer.update()
        right = cam.rotation_quaternion @ Vector((1, 0, 0))
        up = cam.rotation_quaternion @ Vector((0, 1, 0))

        def proj(p_model):
            P = M @ Vector(p_model)
            q = P - target
            return [(q.dot(right) / ortho + 0.5) * res, (0.5 - q.dot(up) / ortho) * res, (P - cam.location).dot(-d)]

        hand = hands[key]
        twin = twins[key][0] if mpfb and key in twins and not twins[key][0].hide_render else None
        base = os.path.join(out, job["name"])
        cyl.hide_render = True
        hand.data.materials.clear(); hand.data.materials.append(mn); shoot(scene, base + ".hand_n.png", False)
        hand.data.materials.clear(); hand.data.materials.append(mz); shoot(scene, base + ".hand_z.png", True)
        if mpfb and cfg.get("details", True):
            hand.data.materials.clear(); hand.data.materials.append(md); shoot(scene, base + ".hand_d.png", False)
            hand.data.materials.clear(); hand.data.materials.append(mk); shoot(scene, base + ".hand_k.png", False)
            hand.data.materials.clear(); hand.data.materials.append(mf); shoot(scene, base + ".hand_f.png", False)
        info = {"res": res, "ortho": ortho, "dist": DIST, "z_lo": DIST - ZSPAN / 2, "z_span": ZSPAN, "az": job["az"],
                "el": job["el"], "side": job["side"], "pose": job["pose"], "model": "mpfb" if mpfb else "capsule",
                "variant": key if mpfb else None, "roll": job.get("roll", 0.0), "pitch": job.get("pitch", 0.0),
                "pair": twin is not None,
                "pts": {"wrist": proj((0, 0, 0)), "axis": proj((0, 0, 1.0)), "stub": proj((0, 0, -0.08)),
                        "thumb_dir": proj((1.0, 0, 0)), "palm_dir": proj((0, 1.0, 0))}}
        if held:
            hand.hide_render = True
            if twin is not None:
                twin.hide_render = True
            cyl.hide_render = False
            c, ax = Vector(CYL["c"]), Vector(CYL["axis"]).normalized()
            cyl.data.materials.clear(); cyl.data.materials.append(mn); shoot(scene, base + ".cyl_n.png", False)
            cyl.data.materials.clear(); cyl.data.materials.append(mz); shoot(scene, base + ".cyl_z.png", True)
            if mpfb and wid:
                cyl.data.materials.clear(); cyl.data.materials.append(mw); shoot(scene, base + ".cyl_k.png", False)
                info["weapon"] = job["weapon"]
            info["pts"]["cyl_a"] = proj(tuple(c - ax * CYL["length"] / 2))
            info["pts"]["cyl_b"] = proj(tuple(c + ax * CYL["length"] / 2))
            info["cyl_r"] = CYL["r"]
            cyl.hide_render = True
            hand.hide_render = False
            if twin is not None:
                twin.hide_render = False
        json.dump(info, open(base + ".json", "w"), indent=1)
        print(f"[hand] {job['name']}", flush=True)


VOXEL = 0.007
ZSPAN = 2.0             # the depth pass covers DIST +- ZSPAN / 2 (jobs.json "z_span": long weapons need more)
WDOC = {}
main()
