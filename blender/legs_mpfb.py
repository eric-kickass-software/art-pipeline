"""The 3D leg guide for "Turn the legs" (A11.19, hdart/tools/character/figure_legs.py): a MakeHuman body's legs, posed
in the figure's stance and rendered from the puppet's camera. Run headless:

    blender -b -P legs_mpfb.py -- --jobs <jobs.json>            render (reads blender/assets/legs_mpfb.blend)
    blender -b -P legs_mpfb.py -- --export <assets dir>         one-time export of the bodies (needs MPFB)

The export makes one body per build (BODIES: MakeHuman macros + leg targets) through the MPFB extension and keeps only
its legs: per body an armature "rig.<body>" (MPFB's game_engine rig) and two meshes "leg.<body>.L" / "leg.<body>.R"
(skin weights and the armature modifier kept, a subsurf on top), saved to <assets>/legs_mpfb.blend with
legs_mpfb.json beside it (the bodies, MPFB and Blender versions). A render then needs only Blender; a body missing from
the .blend is made through MPFB at run time (a plain error when the extension isn't installed).

jobs.json: {"out": dir, "res": 1024, "ortho": 1.25, "jobs": [{"name", "body": build id, "macros", "targets" (only
used when the body isn't in the .blend), "foot": uniform foot scale, "az", "el", "ankle_dx": {"L": r, "R": r}, "angles":
{"L": deg, "R": deg} (optional: fixed turn-out angles, no bisection; how the back reuses the front's stance)}]}. Per job,
per leg L / R (the body's own left / right):

  <name>.<leg>_n.png   normals in camera space (RGBA, x right, y up, z to the viewer; alpha = the leg)
  <name>.<leg>_z.png   view depth, 16 bit, (z - (DIST - 1)) / 2
  <name>.json          projected points (render px + depth) per leg: hip, knee, ankle, heel, sole, ball, toe, and the
                       knee's / foot's forward direction (knee_fwd, foot_fwd: the point 0.15 m ahead); the angles

The legs stand straight, knees and feet pointing the way the body faces (-Y), feet parallel and flat; each thigh is
turned out about the body's forward axis until its ankle sits at `ankle_dx` (screen dx / dy of hip -> ankle, the
figure's stance), the foot turned back so the sole stays flat. Camera: az + = from the figure's left, el up.
"""
import importlib
import json
import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

MPFB = "bl_ext.user_default.mpfb"
DIST = 10.0
TARGET = Vector((0.0, 0.0, 0.47))
BASE = dict(age=0.5, proportions=0.5, height=0.5, cupsize=0.5, firmness=0.5, gender=1.0, muscle=0.5, weight=0.5,
            race=dict(asian=0.33, caucasian=0.34, african=0.33))
KEEP_W = 0.2    # a vertex stays when this much of its weight is on its side's leg bones
ASSET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "legs_mpfb.blend")
# the bodies (figure_legs.BODY / TARGETS are the same numbers; the json beside the .blend records what was exported)
TARGETS = {"measure-thigh-circ-incr": 1.0, "measure-calf-circ-incr": 1.0, "measure-knee-circ-incr": 0.6,
           "upperlegs-height-decr": 1.0, "lowerlegs-height-decr": 1.0}
BODIES = {"human.male": dict(gender=1.0, muscle=0.7, weight=0.5), "human.female": dict(gender=0.0, muscle=0.5, weight=0.5),
          "elf.male": dict(gender=1.0, muscle=0.5, weight=0.35), "elf.female": dict(gender=0.0, muscle=0.4, weight=0.35),
          "halforc.male": dict(gender=1.0, muscle=0.95, weight=0.75),
          "halforc.female": dict(gender=0.0, muscle=0.8, weight=0.6)}


def args():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {a[i].lstrip("-"): a[i + 1] for i in range(0, len(a), 2)}


def services():
    try:
        hs = importlib.import_module(MPFB + ".services.humanservice").HumanService
        ts = importlib.import_module(MPFB + ".services.targetservice").TargetService
        ls = importlib.import_module(MPFB + ".services.locationservice").LocationService
    except ImportError:
        raise SystemExit("[legs] the MPFB extension (bl_ext.user_default.mpfb) is not installed in this Blender, and "
                         "blender/assets/legs_mpfb.blend has no body for this build: install MPFB or run the export")
    return hs, ts, ls


def leg_bone(name, side):
    s = "_" + side.lower()
    return name.endswith(s) and any(k in name for k in ("thigh", "calf", "foot", "ball"))


def key(body):
    return body.replace(".", "_")


# ---------------------------------------------------------------------------- the body
def make_legs(body, macros, targets):
    """A MakeHuman body through MPFB, cut down to its legs: (rig, {"L": mesh, "R": mesh})."""
    hs, ts, ls = services()
    human = hs.create_human(mask_helpers=False, macro_detail_dict=dict(BASE, **macros))
    td = ls.get_mpfb_data("targets")
    for t, w in targets.items():
        sub = "feet" if "foot" in t or "feet" in t else "legs"
        ts.load_target(human, os.path.join(td, sub, t + ".target.gz"), weight=w, name=t)
    rig = hs.add_builtin_rig(human, "game_engine")
    ctx = dict(object=human, active_object=human, selected_objects=[human])
    if human.data.shape_keys:
        with bpy.context.temp_override(**ctx):
            bpy.ops.object.shape_key_remove(all=True, apply_mix=True)
    for md in list(human.modifiers):
        if md.type != "ARMATURE":
            human.modifiers.remove(md)
    gi = {g.name: g.index for g in human.vertex_groups}
    bg = gi.get("body")
    legs = {}
    for side in "LR":
        ob = human.copy(); ob.data = human.data.copy(); bpy.context.scene.collection.objects.link(ob)
        ids = {gi[n] for n in gi if leg_bone(n, side)}
        bm = bmesh.new(); bm.from_mesh(ob.data); dl = bm.verts.layers.deform.active
        kill = []
        for vt in bm.verts:
            d = vt[dl]
            if bg is not None and d.get(bg, 0.0) <= 0.0:
                kill.append(vt); continue
            tot = sum(w for k, w in d.items() if k != bg) or 1.0
            if sum(d.get(i, 0.0) for i in ids) / tot < KEEP_W:
                kill.append(vt)
        bmesh.ops.delete(bm, geom=kill, context="VERTS")
        bm.to_mesh(ob.data); bm.free()
        for p in ob.data.polygons:
            p.use_smooth = True
        ob.data.materials.clear()
        sub = ob.modifiers.new("subsurf", "SUBSURF"); sub.levels = sub.render_levels = 1
        ob.name = ob.data.name = f"leg.{key(body)}.{side}"
        legs[side] = ob
    bpy.data.objects.remove(human)
    rig.name = rig.data.name = f"rig.{key(body)}"
    for pb in rig.pose.bones:
        pb.rotation_mode = "QUATERNION"
    return rig, legs


def load_legs(body):
    """The body's rig and legs from the exported .blend, or None when it isn't there."""
    if not os.path.exists(ASSET):
        return None
    names = [f"rig.{key(body)}", f"leg.{key(body)}.L", f"leg.{key(body)}.R"]
    with bpy.data.libraries.load(ASSET, link=False) as (src, dst):
        if not all(n in src.objects for n in names):
            return None
        dst.objects = list(names)   # a copy: Blender swaps the names in this list for the loaded objects
    objs = {o.name: o for o in dst.objects}
    for o in objs.values():
        bpy.context.scene.collection.objects.link(o)
    rig = objs[names[0]]
    for pb in rig.pose.bones:
        pb.rotation_mode = "QUATERNION"
    for side in "LR":
        for md in objs[f"leg.{key(body)}.{side}"].modifiers:
            if md.type == "ARMATURE":
                md.object = rig
    return rig, {s: objs[f"leg.{key(body)}.{s}"] for s in "LR"}


def W(rig, v):
    return rig.matrix_world @ v


def pose_leg(rig, side, ang_deg, foot_scale):
    """Thigh turned out by ang about the body's forward axis (Y) at the hip; the foot turned back (sole flat) and
    scaled uniformly."""
    s = side.lower()
    th, ft = rig.pose.bones[f"thigh_{s}"], rig.pose.bones[f"foot_{s}"]
    th.matrix_basis = Matrix.Identity(4); ft.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    sgn = -1.0 if side == "L" else 1.0                 # out = away from the body's middle (+X for the left leg);
    Wm = rig.matrix_world                              # a turn about +Y takes -Z toward -X
    h = Wm @ th.head
    Rw = Matrix.Translation(h) @ Matrix.Rotation(math.radians(ang_deg) * sgn, 4, "Y") @ Matrix.Translation(-h)
    th.matrix = Wm.inverted() @ Rw @ Wm @ th.matrix
    bpy.context.view_layer.update()
    rest = ft.bone.matrix_local
    ft.matrix = Matrix.Translation(ft.head - rest.translation) @ rest @ Matrix.Scale(foot_scale, 4)
    bpy.context.view_layer.update()


def leg_points(rig, side):
    s = side.lower()
    P = rig.pose.bones
    hip, knee, ankle = P[f"thigh_{s}"].head, P[f"calf_{s}"].head, P[f"foot_{s}"].head
    ball, toe = P[f"ball_{s}"].head, P[f"ball_{s}"].tail
    out = {k: W(rig, v) for k, v in dict(hip=hip, knee=knee, ankle=ankle, ball=ball, toe=toe).items()}
    fwd = Vector((0, -0.15, 0))
    out["knee_fwd"], out["foot_fwd"] = out["knee"] + fwd, out["ankle"] + fwd
    return out


# ---------------------------------------------------------------------------- materials / render
def mat_normal():
    m = bpy.data.materials.new("n"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    vt = nt.nodes.new("ShaderNodeVectorTransform"); vt.vector_type, vt.convert_from, vt.convert_to = "NORMAL", "WORLD", "CAMERA"
    mul = nt.nodes.new("ShaderNodeVectorMath"); mul.operation = "MULTIPLY_ADD"
    mul.inputs[1].default_value = (0.5, 0.5, -0.5); mul.inputs[2].default_value = (0.5, 0.5, 0.5)
    em = nt.nodes.new("ShaderNodeEmission"); out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(geo.outputs["Normal"], vt.inputs[0]); nt.links.new(vt.outputs[0], mul.inputs[0])
    nt.links.new(mul.outputs[0], em.inputs["Color"]); nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


def mat_depth():
    m = bpy.data.materials.new("z"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    cam = nt.nodes.new("ShaderNodeCameraData"); mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = DIST - 1.0; mr.inputs["From Max"].default_value = DIST + 1.0; mr.clamp = True
    em = nt.nodes.new("ShaderNodeEmission"); out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(cam.outputs["View Z Depth"], mr.inputs["Value"]); nt.links.new(mr.outputs["Result"], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


def setup(scene, res):
    scene.render.engine = "CYCLES"; scene.cycles.device = "CPU"; scene.cycles.samples = 1
    scene.cycles.use_denoising = False; scene.cycles.pixel_filter_type = "BOX"; scene.cycles.filter_width = 0.01
    scene.render.film_transparent = True
    scene.render.resolution_x = scene.render.resolution_y = res; scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "Raw"; scene.view_settings.look = "None"


def shoot(scene, path, depth16):
    s = scene.render.image_settings
    s.file_format, s.color_mode, s.color_depth = "PNG", ("BW" if depth16 else "RGBA"), ("16" if depth16 else "8")
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def render(cfg):
    out, res, ortho = cfg["out"], int(cfg.get("res", 1024)), float(cfg.get("ortho", 1.25))
    os.makedirs(out, exist_ok=True)
    for job in cfg["jobs"]:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene; setup(scene, res)
        mn, mz = mat_normal(), mat_depth()
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); scene.collection.objects.link(cam)
        scene.camera = cam; cam.data.type, cam.data.ortho_scale = "ORTHO", ortho
        cam.data.clip_start, cam.data.clip_end = 0.1, 40
        az, el = math.radians(job["az"]), math.radians(job["el"])
        d = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
        cam.rotation_mode = "QUATERNION"; cam.rotation_quaternion = (-d).to_track_quat("-Z", "Y")
        cam.location = TARGET + d * DIST
        bpy.context.view_layer.update()
        right = cam.rotation_quaternion @ Vector((1, 0, 0)); up = cam.rotation_quaternion @ Vector((0, 1, 0))

        def proj(P):
            q = P - TARGET
            return [(q.dot(right) / ortho + 0.5) * res, (0.5 - q.dot(up) / ortho) * res, (P - cam.location).dot(-d)]

        body = job.get("body", "")
        got = load_legs(body) if body else None
        source = "blend" if got else "mpfb"
        rig, legs = got or make_legs(body or "job", job.get("macros", {}), job.get("targets", {}))
        fs = float(job.get("foot", 1.0))
        info = {"res": res, "ortho": ortho, "dist": DIST, "z_lo": DIST - 1.0, "z_span": 2.0, "az": job["az"],
                "el": job["el"], "body": body, "source": source, "foot": fs, "legs": {}}
        for side in "LR":
            fixed = job.get("angles", {}).get(side)
            want = float(job.get("ankle_dx", {}).get(side, 0.0))
            lo, hi = (-20.0, 40.0) if fixed is None else (float(fixed), float(fixed))
            for _ in range(22 if fixed is None else 0):   # bisection: turned out further = the ankle further out on screen
                mid = (lo + hi) / 2
                pose_leg(rig, side, mid, fs)
                p = leg_points(rig, side); h, a = proj(p["hip"]), proj(p["ankle"])
                r = (a[0] - h[0]) / max(1e-6, a[1] - h[1])
                out_r = r if side == ("L" if right.x > 0 else "R") else -r    # screen dx away from the body's middle
                want_out = want if side == ("L" if right.x > 0 else "R") else -want
                if out_r < want_out:
                    lo = mid
                else:
                    hi = mid
            pose_leg(rig, side, (lo + hi) / 2, fs)
            pts = leg_points(rig, side)
            ev = legs[side].evaluated_get(bpy.context.evaluated_depsgraph_get())
            sole = min((ev.matrix_world @ v.co).z for v in ev.data.vertices)
            pts["heel"] = Vector((pts["ankle"].x, pts["ankle"].y + 0.05 * fs, sole))
            pts["sole"] = Vector((pts["ankle"].x, pts["ankle"].y, sole))
            info["legs"][side] = {"angle": round((lo + hi) / 2, 2), "pts": {k: proj(v) for k, v in pts.items()}}
        if job.get("stance_only"):
            json.dump(info, open(os.path.join(out, job["name"] + ".json"), "w"), indent=1)
            print(f"[legs] {job['name']} (stance, {source})", flush=True)
            continue
        for side in "LR":
            for s2, ob in legs.items():
                ob.hide_render = s2 != side
            ob = legs[side]
            base = os.path.join(out, f"{job['name']}.{side}")
            ob.data.materials.clear(); ob.data.materials.append(mn); shoot(scene, base + "_n.png", False)
            ob.data.materials.clear(); ob.data.materials.append(mz); shoot(scene, base + "_z.png", True)
        json.dump(info, open(os.path.join(out, job["name"] + ".json"), "w"), indent=1)
        print(f"[legs] {job['name']} ({source})", flush=True)


def export(out):
    """The bodies' legs into <out>/legs_mpfb.blend (+ legs_mpfb.json), once; needs MPFB."""
    os.makedirs(out, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    services()
    for body, macros in BODIES.items():
        rig, legs = make_legs(body, macros, TARGETS)
        print(f"[export] {body}: {sum(len(o.data.vertices) for o in legs.values())} verts", flush=True)
    for ob in list(bpy.data.objects):
        if not (ob.name.startswith("rig.") or ob.name.startswith("leg.")):
            bpy.data.objects.remove(ob)
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    path = os.path.join(out, "legs_mpfb.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)
    ver = "?"
    try:
        import tomllib
        mf = os.path.join(os.path.dirname(importlib.import_module(MPFB).__file__), "blender_manifest.toml")
        ver = tomllib.load(open(mf, "rb")).get("version", "?")
    except Exception:
        pass
    meta = dict(mpfb=ver, blender=bpy.app.version_string, rig="game_engine", keep_w=KEEP_W, base=BASE, targets=TARGETS,
                bodies={b: dict(macros=m, objects=[f"rig.{key(b)}", f"leg.{key(b)}.L", f"leg.{key(b)}.R"])
                        for b, m in BODIES.items()}, blend_bytes=os.path.getsize(path))
    json.dump(meta, open(os.path.join(out, "legs_mpfb.json"), "w"), indent=1)
    print(f"[export] saved {path} ({meta['blend_bytes'] / 1e6:.2f} MB)", flush=True)


def main():
    a = args()
    if a.get("export"):
        export(a["export"])
    else:
        render(json.load(open(a["jobs"], encoding="utf-8")))


main()
