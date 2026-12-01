"""One-time export of generic hands from MakeHuman humans made by MPFB (A11.16, pass 2). Run headless:

    blender -b -P hand_mpfb_export.py -- --out blender/assets [--only male.average]

Pass 3 (grip types from reference, GRIP_TYPES): re-solve the poses on the hands already in the .blend, no MPFB needed,
rewriting the json's poses (relaxed, fist) and its "grips" (per type, variant and radius: Q, the handle carried by the
wrist, thumb solve, finger clearances):

    blender -b -P hand_mpfb_export.py -- --poses-only 1 [--radii all|r0] [--variants male.average,..] [--types grip_hammer,..]

Needs the MPFB extension (bl_ext.user_default.mpfb) only for the full export; the result is plain Blender data:
  <out>/hands_mpfb.blend   per variant a mesh "hand.<variant>" (the right hand + a wrist stub, skin weights kept) parented
                           to an armature "rig.<variant>" (the game_engine rig's lowerarm_r, hand_r and the 15 finger
                           bones: one shared layout, same names and hierarchy in every variant)
  <out>/hands_mpfb.json    the variants (macros, targets), bone names per finger, rest lengths, the poses as bone
                           rotations (local quaternions, solved once on the reference variant), the grip handle

Stored space ("hand space", proper, the right hand as it is): origin at the wrist (hand_r's head), +Z along the hand
(wrist -> middle knuckle), +Y the palm normal (palm side +), -X toward the thumb; hand length (wrist -> middle tip at
rest) = 1. hand_model.py's model space (u, v, w) is this with u = -X: a left hand, its capsule model's convention.
"""
import json
import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

MPFB = "bl_ext.user_default.mpfb"
REF = "male.average"            # the variant the poses are solved on
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
BONES = {f: [f"{f}_0{i}_r" for i in (1, 2, 3)] for f in FINGERS}
KEEP = ["lowerarm_r", "hand_r"] + [b for f in FINGERS for b in BONES[f]]
STUB = 0.30                     # wrist stub kept below the wrist (hand lengths)

# macros: gender 0 female .. 1 male; weight / muscle 0 .. 1 (0.5 average)
BASE = dict(age=0.5, proportions=0.5, height=0.5, cupsize=0.5, firmness=0.5,
            race=dict(asian=0.33, caucasian=0.34, african=0.33))
BUILDS = {"slender": dict(weight=0.15, muscle=0.25), "average": dict(weight=0.5, muscle=0.5),
          "broad": dict(weight=0.85, muscle=0.9), "chunky": dict(weight=0.85, muscle=0.7)}
# MakeHuman's weight / muscle macros leave the hand's vertices alone (checked: same hand to 4 decimals), so the builds
# are carried by its own hand targets (data/targets/hands, data/targets/arms)
HAND_TARGETS = {
    "slender": {"r-hand-fingers-diameter-decr": 1.0, "r-hand-fingers-length-incr": 0.3, "measure-wrist-circ-decr": 0.6},
    "average": {},
    "broad": {"r-hand-fingers-diameter-incr": 0.8, "r-hand-fingers-distance-incr": 0.4, "measure-wrist-circ-incr": 0.8,
              "r-lowerarm-muscle-incr": 0.6},
    # the semichibi attempt
    "chunky": {"r-hand-fingers-length-decr": 1.0, "r-hand-fingers-diameter-incr": 1.0,
               "r-hand-fingers-distance-incr": 0.5, "measure-wrist-circ-incr": 0.8},
}
CHUNKY_TARGETS = HAND_TARGETS["chunky"]
# and per-bone scale on top (the targets alone stay too long): finger bones shorter, thicker (scale on the rest mesh
# and bones before the export, so the pose values stay plain rotations)
CHUNKY_SCALE = dict(length=0.82, girth=1.18)

# poses: (flex, spread) degrees per joint; flex toward the palm, spread toward the thumb side
POSE_DEF = {
    "relaxed": {"index": [(16, 2), (30, 0), (14, 0)], "middle": [(20, 0), (36, 0), (16, 0)],
                "ring": [(24, -1), (40, 0), (18, 0)], "pinky": [(28, -3), (44, 0), (20, 0)],
                "thumb": [(8, 4), (10, 0), (14, 0)]},
    "fist":    {"index": [(88, 0), (100, 0), (60, 0)], "middle": [(90, 0), (102, 0), (60, 0)],
                "ring": [(92, 0), (102, 0), (58, 0)], "pinky": [(94, 0), (100, 0), (56, 0)],
                "thumb": [(30, -30), (40, 0), (40, 0)]},
    # pass 5b (A11.16): poses that read as a drawn hand at puppet size. relaxed_open: the fingers nearly straight and
    # together (a fan of a degree or two), the thumb out from the index so it shows in the silhouette; loose_fist:
    # half closed, the thumb along the index's side (the row of knuckles and the thumb show)
    "relaxed_open": {"index": [(10, -5), (16, 0), (8, 0)], "middle": [(11, 0), (17, 0), (8, 0)],
                     "ring": [(12, 4), (18, 0), (9, 0)], "pinky": [(14, 8), (20, 0), (10, 0)],
                     "thumb": [(14, 22), (10, 0), (12, 0)]},
    # pass 6: a naturally hanging relaxed hand, the curl growing from the index to the little finger, the thumb relaxed
    # alongside the index and a little forward (between relaxed_open and loose_fist). Started at index 28/38/20 ..
    # pinky 46/56/30 (the fingertips turned back into the palm: a claw at puppet size, sweep_relaxed_curl_*.png), eased
    # to this, with a small fan so the fingers part at puppet size
    "relaxed_curl": {"index": [(22, 4), (32, 0), (16, 0)], "middle": [(27, 0), (38, 0), (19, 0)],
                     "ring": [(32, -3), (44, 0), (22, 0)], "pinky": [(37, -6), (50, 0), (25, 0)],
                     "thumb": [(12, 2), (14, 0), (16, 0)]},
    # pass 6b: relaxed_curl was a claw at puppet size (the tips curled under, short fingers). About 40 % of the way from
    # relaxed_open to it, the bend mostly in the middle joint and little at the knuckle (the fingers stay long in the
    # picture), a small fan so each gap shows, the thumb lying along the side of the palm (no C-shaped hole). Tried
    # beside it on human.male's sweeps: knuckle 14-18 / middle 30-36 (scored higher on 3 of 4 hands, the fingers
    # shorter by eye) and knuckle 8-12 / middle 20-26 with the thumb out 16 (lower on all four)
    "relaxed_hang": {"index": [(11, 3), (24, 0), (13, 0)], "middle": [(12, 0), (26, 0), (14, 0)],
                     "ring": [(13, -2), (28, 0), (15, 0)], "pinky": [(15, -4), (30, 0), (16, 0)],
                     "thumb": [(4, 10), (6, 0), (8, 0)]},
    "loose_fist": {"index": [(58, 0), (72, 0), (38, 0)], "middle": [(60, 0), (75, 0), (40, 0)],
                   "ring": [(62, 0), (77, 0), (40, 0)], "pinky": [(64, 0), (78, 0), (42, 0)],
                   "thumb": [(22, -10), (20, 0), (18, 0)]},
}
SIMPLE_POSES = ("relaxed", "relaxed_open", "relaxed_curl", "relaxed_hang", "loose_fist")    # plain rotations (no solver), rewritten by --poses-only
GRIP = dict(r=0.075, axis=(1.0, 0.0, 0.22), length=1.7, gap=0.01)   # model space (u, v, w), u toward the thumb

# Pass 3: grip types from reference (work/review/2026-11-30-a11-hands-grips/grip_notes.md). Per type:
#   r, r_range   handle radius (hand lengths) and the range it is solved over
#   theta        the handle's angle in the palm plane against the knuckle line (deg; the thumb end toward the fingers):
#                the handle runs diagonally from the base of the index finger to the heel of the hand
#   w_index      where it crosses the index finger's line, against the index knuckle (hand lengths, + toward the tips)
#   tilt         the handle's tilt out of the palm plane (deg, + the thumb end lifts off the palm)
#   squeeze      per finger the clearance it closes to (hand lengths; < 0: pressed into the handle, the little and
#                ring fingers tightest, the index a little open)
#   thumb        "wrap" (over the index / middle fingers' middle bones) | "along" (pad on the handle, pointing along it)
#   wrist        (extension, ulnar deviation) in degrees: the hand bent back and toward the little finger
#   weapon       the stand-in drawn with it (hand_model.py); pitch: forearm raised (deg) for the cells (staff upright)
#   pair         two hands on one handle: the second hand's offset along the handle (hand widths) and its roll (deg)
SQ_HAMMER = dict(index=0.006, middle=0.0, ring=-0.004, pinky=-0.008)
GRIP_TYPES = {
    "grip_hammer": dict(r=0.075, r_range=(0.06, 0.09), theta=28, w_index=-0.06, tilt=0, squeeze=SQ_HAMMER, thumb="wrap",
                        wrist=(12, -10), weapon="hammer"),
    "grip_saber": dict(r=0.065, r_range=(0.05, 0.08), theta=40, w_index=-0.05, tilt=0,
                       squeeze=dict(index=0.006, middle=0.0, ring=-0.004, pinky=-0.008), thumb="along",
                       wrist=(8, 2), weapon="sword"),
    "grip_staff": dict(r=0.095, r_range=(0.08, 0.12), theta=20, w_index=-0.01, tilt=0, squeeze=SQ_HAMMER,
                       thumb="wrap", wrist=(8, 6), weapon="staff", pitch=80),
    "grip_two_hand": dict(r=0.07, r_range=(0.06, 0.08), theta=26, w_index=0.0, tilt=0, squeeze=SQ_HAMMER,
                          thumb="wrap", wrist=(12, 14), weapon="longsword", pair=dict(spacing=1.0, roll=18)),
    "grip_shield": dict(r=0.055, r_range=(0.045, 0.065), theta=10, w_index=0.0, tilt=0,
                        squeeze=dict(index=0.0, middle=-0.002, ring=-0.006, pinky=-0.01), thumb="wrap",
                        wrist=(5, 0), weapon="shield"),
}
SINK = 0.035            # how far a handle presses into the palm (hand lengths; the MakeHuman palm is thick at the
                        # finger roots, so a handle kept off it blocks the knuckle joints: fingers only hook round)
FLEX_PRIOR = dict(index=(45, 70, 45), middle=(55, 80, 50), ring=(60, 85, 50), pinky=(65, 90, 50))   # MCP, PIP, DIP
FLEX_PRIOR_W = 1e-6     # per deg^2 (a 40 deg miss costs about what a 0.04 clearance error does)
ARC_W = 0.2                          # thumb wrap: reward for the pad going round the handle (per whole arc)
PALM_C = Vector((0.0, 0.0, 0.3))      # model space: the middle of the palm (fist: "away from the palm" for the thumb)


def args():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {a[i].lstrip("-"): a[i + 1] for i in range(0, len(a), 2)}


def mpfb():
    import importlib
    hs = importlib.import_module(MPFB + ".services.humanservice").HumanService
    ts = importlib.import_module(MPFB + ".services.targetservice").TargetService
    ls = importlib.import_module(MPFB + ".services.locationservice").LocationService
    ver = "?"
    try:
        import tomllib
        mf = os.path.join(os.path.dirname(importlib.import_module(MPFB).__file__), "blender_manifest.toml")
        ver = tomllib.load(open(mf, "rb")).get("version", "?")
    except Exception:
        pass
    return hs, ts, ls, ver


def variants():
    out = {}
    for sex, g in (("female", 0.0), ("male", 1.0)):
        for b, m in BUILDS.items():
            out[f"{sex}.{b}"] = dict(BASE, gender=g, **m)
    return out


# ---------------------------------------------------------------------------- making one hand
def make_human(name, macros, hs, ts, ls):
    human = hs.create_human(mask_helpers=False, macro_detail_dict=macros)
    used = {}
    for t, w in HAND_TARGETS[name.split(".")[1]].items():
        sub = "arms" if "lowerarm" in t else "hands"
        ts.load_target(human, os.path.join(ls.get_mpfb_data("targets"), sub, t + ".target.gz"), weight=w, name=t)
        used[t] = w
    rig = hs.add_builtin_rig(human, "game_engine")
    return human, rig, used


def frame(rig):
    """Armature space -> hand space (4x4) and the hand length, from the rest bones."""
    B = rig.data.bones
    W = rig.matrix_world
    head = lambda n: W @ B[n].head_local
    tail = lambda n: W @ B[n].tail_local
    wrist = head("hand_r")
    w = (head("middle_01_r") - wrist).normalized()
    u = head("index_01_r") - head("pinky_01_r")
    u = (u - w * u.dot(w)).normalized()          # toward the thumb
    v = u.cross(w)                               # right hand: palm = u x w
    L = (tail("middle_03_r") - wrist).length
    R = Matrix((-u, v, w))                       # rows: stored X = -u, Y = v, Z = w
    T = Matrix.Scale(1.0 / L, 4) @ R.to_4x4() @ Matrix.Translation(-wrist)
    return T, L


def bake_and_cut(name, human, rig):
    """Shape keys applied, the helpers and the body dropped, everything in hand space, bones pruned."""
    T, L = frame(rig)
    ctx = dict(object=human, active_object=human, selected_objects=[human])
    if human.data.shape_keys:
        with bpy.context.temp_override(**ctx):
            bpy.ops.object.shape_key_remove(all=True, apply_mix=True)
    for md in list(human.modifiers):
        if md.type != "ARMATURE":
            human.modifiers.remove(md)
    Mh = human.matrix_world.copy()
    human.parent = None
    human.matrix_world = Matrix.Identity(4)
    human.data.transform(T @ Mh)
    Ma = rig.matrix_world.copy()
    rig.matrix_world = Matrix.Identity(4)
    rig.data.transform(T @ Ma)
    # keep: skin of the hand bones (+ the body group: no helpers), and the forearm down to the stub
    gi = {g.name: g.index for g in human.vertex_groups}
    hand_ids = {gi[b] for b in KEEP[1:] if b in gi}
    body = gi.get("body")
    bm = bmesh.new()
    bm.from_mesh(human.data)
    dl = bm.verts.layers.deform.active
    kill = []
    for vt in bm.verts:
        d = vt[dl]
        if body is not None and d.get(body, 0.0) <= 0.0:
            kill.append(vt); continue
        hw = sum(d.get(i, 0.0) for i in hand_ids)
        if hw > 0.02 and vt.co.z > -STUB:
            continue
        if vt.co.z > -STUB and vt.co.z < 0.2 and math.hypot(vt.co.x, vt.co.y) < 0.35:
            continue
        kill.append(vt)
    bmesh.ops.delete(bm, geom=kill, context="VERTS")
    # remove loose bits (eyebrows etc. would not survive the body test, but be safe)
    bm.to_mesh(human.data)
    bm.free()
    # vertex groups: only the kept bones
    for g in list(human.vertex_groups):
        if g.name not in KEEP:
            human.vertex_groups.remove(g)
    for p in human.data.polygons:
        p.use_smooth = True
    human.data.materials.clear()
    # bones
    bpy.context.view_layer.objects.active = rig
    with bpy.context.temp_override(active_object=rig, object=rig, selected_objects=[rig]):
        bpy.ops.object.mode_set(mode="EDIT")
        eb = rig.data.edit_bones
        for b in list(eb):
            if b.name not in KEEP:
                eb.remove(b)
        bpy.ops.object.mode_set(mode="OBJECT")
    human.parent = rig
    human.matrix_parent_inverse = Matrix.Identity(4)
    for md in human.modifiers:
        if md.type == "ARMATURE":
            md.object = rig
    human.name = human.data.name = f"hand.{name}"
    rig.name = rig.data.name = f"rig.{name}"
    for pb in rig.pose.bones:
        pb.rotation_mode = "QUATERNION"
    return L


def chunky_scale(human, rig):
    """Finger bones shorter and the fingers thicker, on the rest mesh and the rest bones (after the cut, in hand
    space): each finger's joints are moved toward its knuckle by `length`, each finger vertex scaled about its bone's
    line by `girth` (weighted by its skin weights)."""
    k_len, k_g = CHUNKY_SCALE["length"], CHUNKY_SCALE["girth"]
    B = rig.data.bones
    rest = {n: (B[n].head_local.copy(), B[n].tail_local.copy()) for n in KEEP}
    new = {}
    for f in FINGERS:
        root = rest[BONES[f][0]][0]
        for n in BONES[f]:
            h, t = rest[n]
            new[n] = (root + (h - root) * k_len, root + (t - root) * k_len)
    # mesh: per vertex, the weighted displacement each finger bone's change gives it
    gi = {g.index: g.name for g in human.vertex_groups}
    for vt in human.data.vertices:
        acc, wsum = Vector(), 0.0
        for g in vt.groups:
            n = gi.get(g.group)
            if n in new and g.weight > 0:
                h, t = rest[n]
                d = (t - h); Ld = d.length; d = d / Ld
                s = max(0.0, min(1.0, (vt.co - h).dot(d) / Ld))
                foot = h + d * (s * Ld)
                h2, t2 = new[n]
                foot2 = h2 + (t2 - h2) * s
                acc += (foot2 + (vt.co - foot) * k_g - vt.co) * g.weight
                wsum += g.weight
        if wsum > 0:
            tot = sum(g.weight for g in vt.groups)
            vt.co = vt.co + acc / max(tot, 1e-6)
    bpy.context.view_layer.objects.active = rig
    with bpy.context.temp_override(active_object=rig, object=rig, selected_objects=[rig]):
        bpy.ops.object.mode_set(mode="EDIT")
        for n, (h, t) in new.items():
            e = rig.data.edit_bones[n]
            e.head, e.tail = h, t
        bpy.ops.object.mode_set(mode="OBJECT")


# ---------------------------------------------------------------------------- poses
def to_model(p):
    return Vector((-p.x, p.y, p.z))


def axes(rig, n):
    """Flex and spread axes of a bone, in its local rest space (stored space: palm +Y, thumb -X)."""
    b = rig.data.bones[n]
    d = (b.tail_local - b.head_local).normalized()
    tgt = Vector((0.0, 1.0, 0.0))
    if n.startswith("thumb"):
        tgt = Vector((0.7, 1.0, 0.0)).normalized()      # the thumb curls toward the palm and the pinky
    k = d.cross(tgt).normalized()
    s = Vector((0.0, 1.0, 0.0))                          # spread: about the palm normal ...
    if (s.cross(d)).x > 0:                               # ... signed so + moves the tip toward the thumb (-X)
        s = -s
    R = b.matrix_local.to_3x3().inverted()
    return (R @ k).normalized(), (R @ s).normalized()


def quats(rig, pose_def):
    out = {}
    for f, joints in pose_def.items():
        for n, (fl, sp) in zip(BONES[f], joints):
            k, s = axes(rig, n)
            q = Quaternion(k, math.radians(fl))
            if sp:
                q = Quaternion(s, math.radians(sp)) @ q
            out[n] = list(q)
    return out


def apply(rig, Q):
    for pb in rig.pose.bones:
        pb.rotation_quaternion = Quaternion(Q[pb.name]) if pb.name in Q else Quaternion()
    bpy.context.view_layer.update()


def bone_radius(human, rig, n):
    """The finger's radius along a bone: 70th percentile of the distance to its line of the vertices it mostly moves."""
    g = human.vertex_groups.get(n)
    if g is None:
        return 0.04
    b = rig.data.bones[n]
    h, t = b.head_local, b.tail_local
    d = (t - h).normalized()
    ds = []
    for vt in human.data.vertices:
        for gg in vt.groups:
            if gg.group == g.index and gg.weight > 0.6:
                q = vt.co - h
                ds.append((q - d * q.dot(d)).length)
    ds.sort()
    return ds[int(len(ds) * 0.7)] if ds else 0.04


def grip_handle(human, rig):
    """The handle (model space): across the palm at the finger roots, touching the palm surface."""
    B = rig.data.bones
    kn = [to_model(B[f"{f}_01_r"].head_local) for f in ("index", "middle", "ring", "pinky")]
    wc = sum(p.z for p in kn) / 4 - 0.03
    palm = [to_model(v.co) for v in human.data.vertices]
    palm = [p for p in palm if abs(p.z - wc) < 0.05 and abs(p.x) < 0.12]
    vs = max(p.y for p in palm) if palm else 0.06
    ax = Vector(GRIP["axis"]).normalized()
    c = Vector((0.0, vs + GRIP["r"] + GRIP["gap"], wc))
    return dict(c=list(c), axis=list(ax), r=GRIP["r"], length=GRIP["length"])


def _seg_clear(a, b, H, ra, rb):
    """Least clearance (model space) between a tapered segment a -> b and the handle H (negative: inside)."""
    c, ax = Vector(H["c"]), Vector(H["axis"])
    best = 1e9
    for i in range(9):
        s = i / 8
        p = a.lerp(b, s)
        q = p - c
        dist = (q - ax * q.dot(ax)).length
        best = min(best, dist - H["r"] - (ra + (rb - ra) * s))
    return best


def solve_grip(human, rig, H):
    """Fingers wrapped round the handle: per joint from the knuckle, the least flex that makes the bone touch it."""
    Q = {}
    apply(rig, Q)
    rad = {n: bone_radius(human, rig, n) for f in FINGERS for n in BONES[f]}
    pb = rig.pose.bones
    for f in ("index", "middle", "ring", "pinky"):
        for n in BONES[f]:
            k, _ = axes(rig, n)
            pick = 95
            for fl in range(-10, 111):
                Q[n] = list(Quaternion(k, math.radians(fl)))
                apply(rig, Q)
                a, b = to_model(pb[n].head), to_model(pb[n].tail)
                if _seg_clear(a, b, H, rad[n], rad[n] * 0.9) <= 0.004:
                    pick = fl; break
            Q[n] = list(Quaternion(k, math.radians(pick)))
            apply(rig, Q)
    thumb = solve_thumb(rig, Q, rad, H)
    return Q, dict(thumb_01=thumb), rad


def solve_thumb(rig, Q, rad, H=None, bend=(25, 30)):
    """The thumb over the index finger's middle bone (outside it, as in a power grip or a fist): thumb_01 by a search
    over rotations about the three hand axes, thumb_02 / 03 bent by `bend`. Penalised for going into the handle (H)
    or the index / middle fingers. Writes into Q; returns the thumb_01 angles (about X, Y, Z of hand space)."""
    th = BONES["thumb"]
    pb = rig.pose.bones
    apply(rig, Q)
    ix = pb["index_02_r"]
    mid = to_model((ix.head + ix.tail) / 2)
    if H is not None:
        c, ax = Vector(H["c"]), Vector(H["axis"])
        q = mid - c; out = (q - ax * q.dot(ax)).normalized()
    else:
        out = Vector((0.0, 1.0, 0.0))
    tgt = mid + out * (rad["index_02_r"] + rad[th[2]] * 0.8) + Vector((0, 0, -0.02))
    R = rig.data.bones[th[0]].matrix_local.to_3x3().inverted()
    AX = [(R @ Vector(e)).normalized() for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    for n, f2 in zip(th[1:], bend):
        Q[n] = list(Quaternion(axes(rig, n)[0], math.radians(f2)))
    others = [b for f in ("index", "middle") for b in BONES[f]]
    best = None
    rng = range(-60, 61, 10)
    for a in rng:
        for b in rng:
            for c_ in rng:
                Q[th[0]] = list(Quaternion(AX[2], math.radians(c_)) @ Quaternion(AX[1], math.radians(b))
                                @ Quaternion(AX[0], math.radians(a)))
                apply(rig, Q)
                tip = to_model(pb[th[2]].tail)
                cost = (tip - tgt).length
                segs = [(to_model(pb[n].head), to_model(pb[n].tail), rad[n]) for n in th[1:]]
                if H is not None:
                    pen = min(_seg_clear(s0, s1, H, r0, r0) for s0, s1, r0 in segs)
                    cost += 3 * max(0.0, -pen)
                for n in others:     # fingers: their mid points as balls
                    p = to_model((pb[n].head + pb[n].tail) / 2)
                    for s0, s1, r0 in segs:
                        dd = min((s0.lerp(s1, k / 4) - p).length for k in range(5)) - r0 * 0.8 - rad[n]
                        cost += 3 * max(0.0, -dd)
                if best is None or cost < best[0]:
                    best = (cost, a, b, c_)
    _, a, b, c_ = best
    Q[th[0]] = list(Quaternion(AX[2], math.radians(c_)) @ Quaternion(AX[1], math.radians(b)) @ Quaternion(AX[0], math.radians(a)))
    apply(rig, Q)
    return dict(xyz=(a, b, c_), miss=round(best[0], 4))


# ---------------------------------------------------------------------------- pass 3: grip types
def _seg_seg(p1, q1, p2, q2):
    """Least distance between segments p1-q1 and p2-q2 (sampled: fine for short bones)."""
    best = 1e9
    for i in range(7):
        a = p1.lerp(q1, i / 6)
        d = q2 - p2; L2 = d.dot(d)
        s = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, (a - p2).dot(d) / L2))
        best = min(best, (a - (p2 + d * s)).length)
    return best


def palm_points(human):
    """Model-space points of the palm proper (mostly moved by hand_r)."""
    g = human.vertex_groups.get("hand_r")
    out = []
    for vt in human.data.vertices:
        for gg in vt.groups:
            if gg.group == g.index and gg.weight > 0.5:
                out.append(to_model(vt.co)); break
    return out


def typed_handle(rig, palm, G, r):
    """The handle's pose in the hand (model space, rest wrist) for grip type G at radius r: the axis at theta to the
    knuckle line in the palm plane (tilted by tilt), crossing the index finger's line at w_index from its knuckle, moved
    off the palm along +v until it clears the palm by a small gap; centre on the middle finger's line."""
    B = rig.data.bones
    ki, km = to_model(B["index_01_r"].head_local), to_model(B["middle_01_r"].head_local)
    th, tl = math.radians(G["theta"]), math.radians(G.get("tilt", 0))
    ax = Vector((math.cos(th) * math.cos(tl), math.sin(tl), math.sin(th) * math.cos(tl))).normalized()
    gap = -G.get("sink", SINK)      # the handle presses into the palm's soft tissue
    P0 = lambda v: Vector((ki.x, v, ki.z + G["w_index"]))

    def clear(v):
        p0 = P0(v)
        return min(((q - p0) - ax * (q - p0).dot(ax)).length for q in palm) - r - gap
    lo, hi = -0.1, 0.8
    for _ in range(30):
        mid = (lo + hi) / 2
        if clear(mid) > 0:
            hi = mid
        else:
            lo = mid
    p0 = P0(hi)
    c = p0 + ax * ((km.x - p0.x) / ax.x)
    return dict(c=list(c), axis=list(ax), r=r, length=1.7)


def solve_fingers(rig, H, rad, squeeze):
    """Each finger wrapped round the handle. Pass 2 flexed joint by joint from the knuckle, each to the first touch:
    with the handle under the knuckles the first bone touched its top almost straight and the finger draped over the
    rod. Here the whole finger is solved at once: MCP and PIP on a grid (DIP coupled at 0.7 x PIP, then refined), the
    cost is every bone's distance from its clearance (squeeze), going into the handle costs 10 x. Returns Q (fingers
    only) and per finger the angles and clearances."""
    Q = {}
    apply(rig, Q)
    pb = rig.pose.bones
    info = {}
    for f in ("index", "middle", "ring", "pinky"):
        tgt = squeeze[f]
        ns = BONES[f]
        ks = [axes(rig, n)[0] for n in ns]

        def setf(fl):
            for n, k, x in zip(ns, ks, fl):
                Q[n] = list(Quaternion(k, math.radians(x)))
            apply(rig, Q)

        def cost(fl):
            setf(fl)
            c = 0.0
            cl = []
            for i, n in enumerate(ns):
                e = _seg_clear(to_model(pb[n].head), to_model(pb[n].tail), H, rad[n], rad[n] * 0.9) - tgt
                cl.append(e)
                w = (0.6, 1.0, 1.0)[i]
                c += w * (e * e if e > 0 else 100 * e * e)
            # a weak pull toward a power grip's joint angles (else a straight finger lying along a steep handle
            # scores as well as a wrapped one)
            c += FLEX_PRIOR_W * sum((x - x0) ** 2 for x, x0 in zip(fl, FLEX_PRIOR[f]))
            return c, cl
        best = None
        for m in range(0, 101, 5):
            for p in range(0, 116, 5):
                cst = cost((m, p, 0.7 * p))[0]
                if best is None or cst < best[0]:
                    best = (cst, [m, p, 0.7 * p])
        x, cx = best[1], best[0]
        for step in (4, 2, 1):
            improved = True
            while improved:
                improved = False
                for i in range(3):
                    for sgn in (1, -1):
                        y = list(x); y[i] = max(-10, min(120, y[i] + sgn * step))
                        cy = cost(y)[0]
                        if cy < cx - 1e-9:
                            x, cx, improved = y, cy, True
        _, cl = cost(x)
        info[f] = dict(flex=[round(v, 1) for v in x], clear=[round(v + tgt, 4) for v in cl])
    return Q, info


def thumb_pose(rig, abc, f2, f3):
    th = BONES["thumb"]
    R = rig.data.bones[th[0]].matrix_local.to_3x3().inverted()
    AX = [(R @ Vector(e)).normalized() for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    a, b, c = (math.radians(x) for x in abc)
    return {th[0]: list(Quaternion(AX[2], c) @ Quaternion(AX[1], b) @ Quaternion(AX[0], a)),
            th[1]: list(Quaternion(axes(rig, th[1])[0], math.radians(f2))),
            th[2]: list(Quaternion(axes(rig, th[2])[0], math.radians(f3)))}


def solve_thumb2(rig, Q, rad, H=None, mode="wrap"):
    """The thumb (pass 3). Pass 2's solve_thumb fixed thumb_02 / 03 at small bends (25 / 30 deg), searched thumb_01
    only within +-60 deg (its answer sat on the edge of that range: the metacarpal needs more opposition to come round
    a handle) and aimed the thumb *tip* at the target, so a straight thumb poking past the index finger scored as well
    as a wrapped one. Here: thumb_01 (3 angles, +-90) and the two thumb joints are solved together, the *pad* (60 %
    along thumb_03) is aimed, thumb_03's direction is part of the cost, and every finger bone and the handle push it
    out. Modes: "wrap" -- the pad on the outside of the index finger's middle bone, the thumb crossing toward the little
    finger (power / hammer grip, fist); "along" -- the pad on the handle beyond the index finger, the thumb lying along
    the handle (saber / handshake grip). Writes into Q; returns the angles and the miss (hand lengths)."""
    th = BONES["thumb"]
    pb = rig.pose.bones
    apply(rig, Q)
    segs_f = {n: (to_model(pb[n].head), to_model(pb[n].tail), rad[n]) for f in ("index", "middle", "ring", "pinky")
              for n in BONES[f]}
    h2, t2, ri = segs_f["index_02_r"]
    mid = h2.lerp(t2, 0.55)
    if H is not None:
        c, ax = Vector(H["c"]), Vector(H["axis"])
    rt = rad[th[2]]
    if mode == "along":
        s_i = (segs_f["index_01_r"][0] - c).dot(ax)
        wv = Vector((0, 0, 1)); vv = Vector((0, 1, 0))
        n_ = (-(wv - ax * ax.dot(wv)) + (vv - ax * ax.dot(vv))).normalized()
        T = c + ax * (s_i + 0.10) + n_ * (H["r"] + rt * 0.9)
        D = ax.copy()
    else:
        def outside(p):
            if H is not None:
                q = p - c; return (q - ax * q.dot(ax)).normalized()
            dd = (t2 - h2).normalized(); q = p - PALM_C; return (q - dd * q.dot(dd)).normalized()
        # the pad anywhere on the outside of the index finger from its middle knuckle to the middle of its middle
        # bone (thick handles: by the knuckle; thin ones and the fist: over the middle bone)
        T = mid + outside(mid) * (ri + rt * 0.85)
        mh, mt, _ = segs_f["middle_02_r"]
        D = (mh.lerp(mt, 0.55) - mid).normalized()      # across the fingers, toward the little finger
        ARC = None
        if H is not None:
            # the MakeHuman thumb is too short to reach the index's middle bone round a handle of r 0.075 (its pad
            # misses by 0.07 even with no collisions at all), so the target is an arc on the handle's surface just
            # beyond the index finger, from the side facing the thumb's base round to the far side (where the index
            # finger's middle bone is): the pad presses on the handle as far round as it reaches (a small reward
            # per step round), the thumb crossing the handle beside the index finger
            s_i = (segs_f["index_01_r"][0] - c).dot(ax)
            t0 = to_model(pb[th[1]].head)
            q = t0 - c; n_near = (q - ax * q.dot(ax)).normalized()
            n_far = outside(mid)
            pc = c + ax * (s_i + ri + rt * 0.8)
            ARC = []
            for i in range(11):
                nn = n_near.slerp(n_far, i / 10) if hasattr(n_near, "slerp") else n_near.lerp(n_far, i / 10)
                ARC.append((pc + nn.normalized() * (H["r"] + rt * 0.9), i / 10))
            q = T - t0; D = (q - ax * q.dot(ax)).normalized()
        TA = h2 + outside(h2) * (ri + rt * 0.85)

    def cost(abc, f2, f3):
        Q.update(thumb_pose(rig, abc, f2, f3))
        apply(rig, Q)
        S = [(to_model(pb[n].head), to_model(pb[n].tail), rad[n]) for n in th]
        pad = S[2][0].lerp(S[2][1], 0.6)
        d3 = (S[2][1] - S[2][0]).normalized()
        extra = 0.0
        if mode == "along":
            miss = (pad - T).length
        elif ARC:
            tot, miss = min(((pad - p).length + ARC_W * (1 - f), (pad - p).length) for p, f in ARC)
            extra = tot - miss
        else:
            e = T - TA; s = max(0.0, min(1.0, (pad - TA).dot(e) / max(e.dot(e), 1e-9)))
            miss = (pad - (TA + e * s)).length
        cst = miss + extra + 0.06 * (1 - d3.dot(D))
        pen = 0.0
        for s0, s1, r0 in S[1:]:
            if H is not None:
                pen += max(0.0, -_seg_clear(s0, s1, H, r0, r0))
            for n, (f0, f1, rf) in segs_f.items():
                pen += max(0.0, -(_seg_seg(s0, s1, f0, f1) - r0 * 0.9 - rf * 0.9))
        lim = max(0.0, -f2) + max(0.0, f2 - 75) + max(0.0, -10 - f3) + max(0.0, f3 - 85)
        lim += max(0.0, math.sqrt(sum(x * x for x in abc)) - 100)
        return cst + 4 * pen + 0.01 * lim, miss
    cand = []
    rng = range(-80, 81, 20)
    for a in rng:
        for b in rng:
            for c_ in rng:
                for f2, f3 in ((15, 15), (40, 20), (40, 50), (65, 30), (65, 65), (20, 45)):
                    cand.append((cost((a, b, c_), f2, f3)[0], [a, b, c_, f2, f3]))
    cand.sort(key=lambda t: t[0])
    best = None
    for c0, x in cand[:5]:
        x = list(x); cx = c0
        for step in (8, 4, 2, 1):
            improved = True
            while improved:
                improved = False
                for i in range(5):
                    for sgn in (1, -1):
                        y = list(x); y[i] += sgn * step
                        cy = cost(y[:3], y[3], y[4])[0]
                        if cy < cx - 1e-6:
                            x, cx, improved = y, cy, True
        if best is None or cx < best[0]:
            best = (cx, x)
    x = best[1]
    _, miss = cost(x[:3], x[3], x[4])
    return dict(xyz=x[:3], bend=x[3:], miss=round(miss, 4), cost=round(best[0], 4), mode=mode, target=list(T))


def wrist_quat(rig, ext, uln):
    """hand_r bent back (ext) and toward the little finger (uln), degrees (stored space: +X the little-finger side,
    +Y the palm)."""
    R = rig.data.bones["hand_r"].matrix_local.to_3x3().inverted()
    q = Quaternion((R @ Vector((0, 1, 0))).normalized(), math.radians(uln)) @ \
        Quaternion((R @ Vector((1, 0, 0))).normalized(), math.radians(ext))
    return list(q)


def wrist_carry(rig, H):
    """The handle carried by the posed hand_r (model space)."""
    pb, b = rig.pose.bones["hand_r"], rig.data.bones["hand_r"]
    Dm = pb.matrix @ b.matrix_local.inverted()
    c = to_model(Dm @ to_model(Vector(H["c"])))
    ax = to_model(Dm.to_3x3() @ to_model(Vector(H["axis"]))).normalized()
    return dict(H, c=list(c), axis=list(ax))


def solve_type(human, rig, palm, rad, G, r):
    """One grip type on one hand at radius r: handle, fingers, thumb, wrist. Returns the record for the json."""
    H = typed_handle(rig, palm, G, r)
    Q, finfo = solve_fingers(rig, H, rad, G["squeeze"])
    thumb = solve_thumb2(rig, Q, rad, H, G["thumb"])
    Q["hand_r"] = wrist_quat(rig, *G["wrist"])
    apply(rig, Q)
    Hw = wrist_carry(rig, H)
    ang = math.degrees(math.acos(max(-1.0, min(1.0, Vector(Hw["axis"]).dot(Vector((0, 0, 1)))))))
    apply(rig, {})
    return dict(Q=Q, handle=Hw, handle_hand=H, thumb=thumb, fingers=finfo, weapon_vs_forearm_deg=round(ang, 1))


def solve_grips(rigs, radii="all", types=None):
    """Every grip type on every variant, at its radius and the ends of its range (radii="all") or its radius only."""
    out = {}
    for gname, G in GRIP_TYPES.items():
        if types and gname not in types:
            continue
        rec = dict(GRIP_TYPES[gname], variants={})
        for name, (human, rig) in rigs.items():
            apply(rig, {})
            palm = palm_points(human)
            rad = {n: bone_radius(human, rig, n) for f in FINGERS for n in BONES[f]}
            rs = [G["r"]] + (list(G["r_range"]) if radii == "all" else [])
            rec["variants"][name] = {}
            for r in rs:
                rr = round(r * (1.0 if not name.endswith("chunky") else 1.0), 4)
                rec["variants"][name][f"{rr:.3f}"] = solve_type(human, rig, palm, rad, G, rr)
            v = rec["variants"][name][f"{G['r']:.3f}"]
            print(f"[grips] {gname} {name}: thumb miss {v['thumb']['miss']} ({v['thumb']['xyz']}, bend "
                  f"{v['thumb']['bend']}), weapon/forearm {v['weapon_vs_forearm_deg']} deg", flush=True)
        out[gname] = rec
    return out


def poses_only(blend, js, radii, only=None, types=None, grips=True):
    """Re-solve the poses on the hands already in the .blend (no MPFB needed); rewrites the json's pose data.
    only / types (comma lists): re-solve the grips of just those variants / types, keeping the json's others.
    grips False (--grips 0): only the plain SIMPLE_POSES, the fist and grips kept as they are (seconds, not minutes)."""
    meta = json.load(open(js, encoding="utf-8"))
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    names = [n for v in meta["variants"] for n in (f"hand.{v}", f"rig.{v}")]
    with bpy.data.libraries.load(blend, link=False) as (src, dst):
        dst.objects = names
    objs = {o.name: o for o in dst.objects}
    rigs = {}
    for v in meta["variants"]:
        h, r = objs[f"hand.{v}"], objs[f"rig.{v}"]
        for o in (r, h):
            bpy.context.scene.collection.objects.link(o)
        for pbn in r.pose.bones:
            pbn.rotation_mode = "QUATERNION"
        rigs[v] = (h, r)
    human, rig = rigs[REF]
    rad = {n: bone_radius(human, rig, n) for f in FINGERS for n in BONES[f]}
    # fist and relaxed refined: the fist's thumb by the new solver (pad over the index / middle fingers' middle bones)
    poses = dict(meta["poses"])
    for p in SIMPLE_POSES:
        poses[p] = quats(rig, POSE_DEF[p])
        meta["pose_def"][p] = POSE_DEF[p]
    if not grips:
        meta["poses"] = poses
        apply(rig, {})
        json.dump(meta, open(js, "w"), indent=1)
        print(f"[poses] wrote {', '.join(SIMPLE_POSES)} to {js}", flush=True)
        return
    Qf = {k: v for k, v in quats(rig, POSE_DEF["fist"]).items() if not k.startswith("thumb")}
    ft = solve_thumb2(rig, Qf, rad, None, "wrap")
    poses["fist"] = Qf
    meta["poses"] = poses
    meta["pose_def"]["relaxed"] = POSE_DEF["relaxed"]
    meta["pose_def"]["fist"] = POSE_DEF["fist"]
    meta["pose_def"]["fist_thumb"] = dict(solved_on=REF, **ft)
    print(f"[grips] fist thumb miss {ft['miss']} ({ft['xyz']}, bend {ft['bend']})", flush=True)
    sel = {k: v for k, v in rigs.items() if not only or k in only.split(",")}
    new = solve_grips(sel, radii, types.split(",") if types else None)
    old = meta.get("grips", {})
    for g, rec in new.items():
        if g in old:
            old[g]["variants"].update(rec["variants"])
            rec["variants"] = old[g]["variants"]
        old[g] = rec
    meta["grips"] = old
    apply(rig, {})
    json.dump(meta, open(js, "w"), indent=1)
    print(f"[grips] wrote {js}", flush=True)


# ---------------------------------------------------------------------------- main
def main():
    a = args()
    out = a.get("out", os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets"))
    if a.get("poses-only"):
        poses_only(os.path.join(out, "hands_mpfb.blend"), os.path.join(out, "hands_mpfb.json"),
                   a.get("radii", "all"), a.get("variants"), a.get("types"), a.get("grips", "1") != "0")
        return
    only = a.get("only")
    os.makedirs(out, exist_ok=True)
    hs, ts, ls, ver = mpfb()
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    meta = dict(mpfb=ver, blender=bpy.app.version_string, rig="game_engine", ref=REF, space=__doc__.split("Stored space")[1].strip(),
                bones=BONES, chain=KEEP, chunky=dict(targets=CHUNKY_TARGETS, scale=CHUNKY_SCALE), variants={})
    V = variants()
    if only:
        V = {k: v for k, v in V.items() if k in only.split(",") or k == REF}
    rigs = {}
    for name, mac in V.items():
        human, rig, used = make_human(name, mac, hs, ts, ls)
        L = bake_and_cut(name, human, rig)
        if name.endswith("chunky"):
            chunky_scale(human, rig)
        B = rig.data.bones
        rest = {n: round((B[n].tail_local - B[n].head_local).length, 4) for n in KEEP}
        kn = [to_model(B[f"{f}_01_r"].head_local) for f in ("index", "pinky")]
        width = (kn[0] - kn[1]).length
        xs = [to_model(v.co) for v in human.data.vertices]
        palm_w = max(p.x for p in xs if 0.25 < p.z < 0.45) - min(p.x for p in xs if 0.25 < p.z < 0.45)
        fr = sum(bone_radius(human, rig, f"{f}_0{i}_r") for f in ("index", "middle", "ring", "pinky") for i in (1, 2)) / 8
        meta["variants"][name] = dict(macros=mac, targets=used, scale_m=round(L, 4), verts=len(human.data.vertices),
                                      finger_r=round(fr, 4), hand_width=round(width + 2 * fr, 4),
                                      wrist_w=round(max(p.x for p in xs if abs(p.z + 0.08) < 0.02)
                                                    - min(p.x for p in xs if abs(p.z + 0.08) < 0.02), 4),
                                      rest_lengths=rest, knuckle_span=round(width, 4), palm_width=round(palm_w, 4),
                                      tip=list(to_model(B["middle_03_r"].tail_local)))
        rigs[name] = (human, rig)
        print(f"[export] {name}: {len(human.data.vertices)} verts, palm width {palm_w:.3f}", flush=True)
    human, rig = rigs[REF]
    H = grip_handle(human, rig)
    poses = {p: quats(rig, d) for p, d in POSE_DEF.items()}
    poses["grip"], thumb, rad = solve_grip(human, rig, H)
    Qf = {k: v for k, v in poses["fist"].items() if not k.startswith("thumb")}
    fist_thumb = solve_thumb(rig, Qf, rad, None, bend=(30, 45))
    poses["fist"] = Qf
    apply(rig, {})
    meta["poses"] = poses
    meta["pose_def"] = dict(POSE_DEF, grip=dict(solved_on=REF, thumb_01=thumb), fist_thumb=dict(solved_on=REF, **fist_thumb))
    meta["handle"] = H
    meta["radius_ref"] = {k: round(v, 4) for k, v in rad.items()}
    # every variant: its own handle placement (same axis / radius; touching its palm), and the clearance the shared
    # grip values leave per finger bone (negative: into the handle) -- how well "the same bone values" hold
    for name, (h, r) in rigs.items():
        Hv = grip_handle(h, r)
        apply(r, poses["grip"])
        pb = r.pose.bones
        clear = {}
        for f in FINGERS:
            for n in BONES[f]:
                rr = bone_radius(h, r, n)
                clear[n] = round(_seg_clear(to_model(pb[n].head), to_model(pb[n].tail), Hv, rr, rr * 0.9), 4)
        meta["variants"][name]["grip_clearance"] = clear
        # the handle radius these same values close round on this hand (the fingers' 9 bones, least mean |clearance|)
        segs = [(to_model(pb[n].head), to_model(pb[n].tail), bone_radius(h, r, n))
                for f in ("index", "middle", "ring", "pinky") for n in BONES[f]]
        best = None
        for i in range(0, 41):
            rv = 0.03 + i * 0.0025
            Hr = dict(Hv, r=rv, c=[Hv["c"][0], Hv["c"][1] - H["r"] + rv, Hv["c"][2]])
            err = sum(abs(_seg_clear(a_, b_, Hr, rr, rr * 0.9)) for a_, b_, rr in segs) / len(segs)
            if best is None or err < best[0]:
                best = (err, rv, Hr["c"])
        meta["variants"][name]["handle_r_fit"] = round(best[1], 4)
        meta["variants"][name]["handle_c_fit"] = best[2]
        meta["variants"][name]["handle_c"] = Hv["c"]
        # and the grip solved on this hand itself at the shared radius (the fallback when the shared values drift),
        # with how far its joint angles are from the shared ones
        Qv, _, _ = solve_grip(h, r, Hv)
        ang = lambda q: math.degrees(2 * math.acos(max(-1.0, min(1.0, abs(q[0])))))
        meta["variants"][name]["grip_solved"] = Qv
        meta["variants"][name]["grip_solved_minus_shared_deg"] = {
            n: round(ang(Qv[n]) - ang(poses["grip"][n]), 1) for f in ("index", "middle", "ring", "pinky") for n in BONES[f]}
        apply(r, {})
    path = os.path.join(out, "hands_mpfb.blend")
    for ob in bpy.data.objects:
        if not (ob.name.startswith("hand.") or ob.name.startswith("rig.")):
            bpy.data.objects.remove(ob)
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)
    meta["blend_bytes"] = os.path.getsize(path)
    json.dump(meta, open(os.path.join(out, "hands_mpfb.json"), "w"), indent=1)
    print(f"[export] saved {path} ({meta['blend_bytes'] / 1e6:.2f} MB)", flush=True)


main()
