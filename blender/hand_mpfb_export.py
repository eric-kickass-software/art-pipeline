"""One-time export of generic hands from MakeHuman humans made by MPFB (A11.16, pass 2). Run headless:

    blender -b -P hand_mpfb_export.py -- --out blender/assets [--only male.average]

Needs the MPFB extension (bl_ext.user_default.mpfb) only here; the result is plain Blender data:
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
}
GRIP = dict(r=0.075, axis=(1.0, 0.0, 0.22), length=1.7, gap=0.01)   # model space (u, v, w), u toward the thumb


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


# ---------------------------------------------------------------------------- main
def main():
    a = args()
    out = a.get("out", os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets"))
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
