"""Turn a figure's legs to the view, a prototype (A11.19, legs test 2): a MakeHuman body's legs (blender/legs_mpfb.py)
stand in the figure's stance with knees and feet pointing the way the chest faces, are rendered from the puppet's front
camera, placed on the approved front by its hips and ground line, toon-shaded in the figure's own skin colours
(hand_proto's _shade), and FLUX repaints only the legs over that guide (masked img2img, the figure as the reference).
Nothing imports this module; it reads the data and writes only to the review folder.

    python -m hdart.tools.character.legs_proto --main <checkout of main> [--builds human.male elf.female]
           [--denoise 0.35 0.5 0.65] [--seeds 1] [--no-flux] [--sheet-denoise] [--summary]
           [--backs human.male:d65_s1 ...]     (raw/prompts.json, raw/backs_src.json: the builds' prompts and approved
                                                backs, read once from main's races / workshop state)
    walk strips: python legs_proto_cut.py walk <build> front <new figure png> <out png> (PYTHONPATH = main)

The cut side (Eric's saved joints, the leg parts' masks, the walk strips) needs main's puppet_cut, so it runs in a
subprocess with PYTHONPATH at `--main` (hdart/tools/character/legs_proto_cut.py).

Code map: BODY / TARGETS (the 3D build per figure), cut_data (masks + joints, via legs_proto_cut), colours (skin, line),
guide (Blender), place / toon_leg (render px -> figure px, shaded), make_init (init + mask), repaint (FLUX, composite,
check outside the mask), measure (directions, silhouettes, IoU), sheets, main.
"""
import argparse, json, os, shutil, subprocess, tempfile, time
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter

from hdart.core import config
from hdart.imaging import imageops
from hdart.tools.character import puppet_paint as ppaint
from hdart.tools.character.hand_proto import _shade, _dil, _run_width, SS

OUT = "work/review/2026-11-30-a11-legs-3d"
CAM = dict(az=35.0, el=10.0)
BUILDS = ("human.male", "human.female", "elf.male", "elf.female", "halforc.male", "halforc.female")
# MakeHuman's macros per build (sex and bulk change the legs); the semichibi legs: shorter and thicker, big feet
BODY = {"human.male": dict(gender=1.0, muscle=0.7, weight=0.5), "human.female": dict(gender=0.0, muscle=0.5, weight=0.5),
        "elf.male": dict(gender=1.0, muscle=0.5, weight=0.35), "elf.female": dict(gender=0.0, muscle=0.4, weight=0.35),
        "halforc.male": dict(gender=1.0, muscle=0.95, weight=0.75), "halforc.female": dict(gender=0.0, muscle=0.8, weight=0.6)}
TARGETS = {"measure-thigh-circ-incr": 1.0, "measure-calf-circ-incr": 1.0, "measure-knee-circ-incr": 0.6,
           "upperlegs-height-decr": 1.0, "lowerlegs-height-decr": 1.0}
FOOT = 1.45
GIRTH = (1.0, 1.8)    # the 2D widening across each leg's axis may go this far to reach the figure's leg widths
SIDE = {"legA": "R", "legB": "L"}        # front camera (az 35, from the figure's left): image left = the body's right
LEG_SENT = ("Both legs turned with the body in the same three-quarter view as the chest: knees and feet pointing down "
            "and to the left, feet parallel, both feet seen from the front-left, the legs drawn exactly where the "
            "guide shows them.")
BG = 255
KEEP_GROW = 8         # px round the guide's legs where FLUX's own outline may still land (4 cut real outlines)


def out_dir():
    return config.data_dir() / OUT


# ----------------------------------------------------------------------------- the cut side (main's code)
def cut_data(build, main, view="front"):
    raw = out_dir() / "raw" / "cut"
    f = raw / f"{build}_{view}_cut.json"
    if not f.exists():
        run_cut(main, ["masks", build, view, str(raw)])
    doc = json.loads(f.read_text(encoding="utf-8"))
    m = {n: np.asarray(Image.open(raw / f"{build}_{view}_{n}.png")) > 127
         for n in ("legA.upper", "legA.lower", "legA.hand", "legB.upper", "legB.lower", "legB.hand", "torso")}
    doc["masks"] = m
    return doc


def run_cut(main, a):
    env = dict(os.environ, PYTHONPATH=str(main))
    script = Path(__file__).with_name("legs_proto_cut.py")
    r = subprocess.run([str(Path(os.sys.executable)), str(script)] + a, env=env, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("legs_proto_cut failed:\n" + r.stdout[-2000:] + r.stderr[-3000:])
    return r.stdout


# ----------------------------------------------------------------------------- colours
def colours(rgb, m):
    """Skin (lit / shadow / hl) from the lower legs, the line colour and width from the legs' outline."""
    lower = m["legA.lower"] | m["legB.lower"]
    legs = lower | m["legA.upper"] | m["legB.upper"]
    inner = imageops.erode_cross(lower, 6)
    skin = rgb[inner].astype(float)
    lum = skin @ [0.299, 0.587, 0.114]; o = np.argsort(lum); skin = skin[o]; n = len(skin)
    shadow = np.median(skin[int(n * 0.12): max(2, int(n * 0.38))], 0)
    lit = np.median(skin[int(n * 0.55): int(n * 0.92)], 0)
    hl = np.median(skin[int(n * 0.96):], 0)
    med = np.median(skin, 0)
    lw = ppaint.line_width(legs, rgb.astype(int), med, most=8)
    ring = legs & ~imageops.erode_cross(legs, max(1, lw))
    dark = ring & (rgb.astype(int).sum(-1) < 0.55 * med.sum())
    line = np.median(rgb[dark].astype(float), 0) if dark.any() else np.array([30, 30, 30.0])
    return dict(lit=lit.round().tolist(), shadow=shadow.round().tolist(), hl=hl.round().tolist(),
                line=line.round().tolist(), lw=int(max(2, lw)))


# ----------------------------------------------------------------------------- the 3D guide
def figure_stance(J):
    """Screen dx / dy of hip -> ankle per body leg (the figure's stance)."""
    out = {}
    for leg, side in SIDE.items():
        p, e = np.array(J[leg]["pivot"]), np.array(J[leg]["end"])
        out[side] = round(float((e[0] - p[0]) / (e[1] - p[1])), 4)
    return out


def guide(build, J, force=False, targets=None, foot=None, tag=""):
    raw = out_dir() / "raw" / "blender"; raw.mkdir(parents=True, exist_ok=True)
    name = build.replace(".", "_") + tag
    if force or not (raw / f"{name}.json").exists():
        job = dict(name=name, macros=BODY[build], targets=targets or TARGETS, foot=foot or FOOT,
                   ankle_dx=figure_stance(J), **CAM)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump(dict(out=str(raw), res=1024, ortho=1.25, jobs=[job]), f)
        r = subprocess.run([config.blender(), "-b", "-P", str(config.ROOT / "blender" / "legs_mpfb.py"), "--",
                            "--jobs", f.name], capture_output=True, text=True)
        if r.returncode or not (raw / f"{name}.json").exists():
            raise RuntimeError("Blender failed:\n" + r.stdout[-3000:] + r.stderr[-2000:])
    info = json.loads((raw / f"{name}.json").read_text())
    R = {}
    for side in "LR":
        n = np.asarray(Image.open(raw / f"{name}.{side}_n.png").convert("RGBA")).astype(np.float32) / 255
        z = np.asarray(Image.open(raw / f"{name}.{side}_z.png")).astype(np.float32)
        z = z / (65535.0 if z.max() > 255 else 255.0)
        R[side] = (n[..., 3] > 0.5, n[..., :3] * 2 - 1, info["z_lo"] + z * info["z_span"])
    return info, R


def _widths(mask, a, b, fr=(0.3, 0.45, 0.7, 0.82)):
    """The run widths of `mask` across the line a -> b at fractions fr."""
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    t = (b - a) / np.linalg.norm(b - a); n = np.array([-t[1], t[0]])
    return np.array([_run_width(mask, a + (b - a) * f, n, reach=150) for f in fr])


def fit(info, J, ground, R=None, legmask=None):
    """Shared scale (the figure's hip -> ground over the render's hip -> near sole), each leg's hip onto the figure's
    hip pivot; across its own hip -> ankle axis each leg is widened by g (one g for both legs: the figure's thigh and
    calf widths over the guide's, clipped to GIRTH). Returns {side: F}, s, g."""
    P = info["legs"]
    hip_r = np.mean([P[s]["pts"]["hip"][1] for s in "LR"])
    sole_r = max(P[s]["pts"]["sole"][1] for s in "LR")
    hip_f = np.mean([J[leg]["pivot"][1] for leg in SIDE])
    s = (ground - hip_f) / (sole_r - hip_r)
    g, ratios = 1.0, []
    if R is not None:
        for leg, side in SIDE.items():
            p = P[side]["pts"]
            wf = _widths(legmask[leg], J[leg]["pivot"], J[leg]["end"])
            wg = _widths(R[side][0], p["hip"], p["ankle"]) * s
            ok = (wf > 0) & (wg > 0)
            ratios += list(wf[ok] / wg[ok])
        g = float(np.clip(np.median(ratios), *GIRTH)) if ratios else 1.0
    def build(s):
        F = {}
        for leg, side in SIDE.items():
            p = P[side]["pts"]; h = np.array(p["hip"][:2]); ax = np.array(p["ankle"][:2]) - h; ax /= np.linalg.norm(ax)
            n = np.array([-ax[1], ax[0]])
            F[side] = (h, np.array(J[leg]["pivot"]), s * (np.outer(ax, ax) + g * np.outer(n, n)))
        return F
    F = build(s)
    if R is not None:   # the lowest drawn pixel (toes reach below the sole point from above) onto the ground line
        for _ in range(3):
            low = max(to_fig(F[side], np.argwhere(R[side][0])[:, ::-1].astype(float))[:, 1].max() for side in "LR")
            hip_f2 = max(J[leg]["pivot"][1] for leg in SIDE)
            s *= (ground - hip_f2) / (low - hip_f2)
            F = build(s)
    return F, s, g, [round(float(r), 3) for r in ratios]


def to_fig(F, p):
    h, pv, M = F
    return pv + (np.asarray(p, float)[..., :2] - h) @ M.T


def toon_leg(R, F, cols, size, res):
    """One leg's RGBA layer on the figure (file px): the render passes warped by F (nearest, at SS x), shaded."""
    mask, N, Z = R
    ys, xs = np.nonzero(mask)
    c = to_fig(F, np.array([[xs.min(), ys.min()], [xs.max(), ys.max()]], float))
    x0, y0 = np.floor(c.min(0)).astype(int) - 4; x1, y1 = np.ceil(c.max(0)).astype(int) + 4
    h, pv, M = F
    Mi = np.linalg.inv(M)
    gx, gy = np.meshgrid(x0 + (np.arange((x1 - x0) * SS) + 0.5) / SS, y0 + (np.arange((y1 - y0) * SS) + 0.5) / SS)
    dx, dy = gx - pv[0], gy - pv[1]
    px = np.round(h[0] + Mi[0, 0] * dx + Mi[0, 1] * dy).astype(int); py = np.round(h[1] + Mi[1, 0] * dx + Mi[1, 1] * dy).astype(int)
    ok = (px >= 0) & (py >= 0) & (px < res) & (py < res)
    px, py = np.clip(px, 0, res - 1), np.clip(py, 0, res - 1)
    M, NN, ZZ = mask[py, px] & ok, N[py, px], Z[py, px]
    lw_ss = cols["lw"] * SS; in_ss = max(1.5, 0.3 * cols["lw"] * SS)
    img = _shade(M, NN, ZZ, cols, lw_ss, in_ss)
    small = Image.fromarray(img.clip(0, 255).astype(np.uint8)).resize((x1 - x0, y1 - y0), Image.BOX)
    cv = Image.new("RGBA", size); cv.paste(small, (int(x0), int(y0)))
    return np.asarray(cv)


# ----------------------------------------------------------------------------- init + mask
def foreground(rgb):
    return (rgb.astype(int).min(-1) < 236)


def make_init(rgb, C, layers, grow=10, blur=4):
    """The figure with its legs taken out below the hip crease (white), the toon legs in (far, then near), the
    figure's torso part back on top. Mask = old legs | new legs, grown and softened; the torso part itself is kept
    out of the hard core but the grown edge may reach a few px into it (the seam)."""
    m = dict(C["masks"])
    # the torso part's thin slivers down the inner thighs (the cut's border lines) go with the legs: an opening
    m["torso"] = _dil(~_dil(~m["torso"], 4), 4) & m["torso"]
    old = m["legA.upper"] | m["legA.lower"] | m["legA.hand"] | m["legB.upper"] | m["legB.lower"] | m["legB.hand"]
    old = _dil(old, 6) & (rgb.astype(int).min(-1) < 252) & ~m["torso"]   # the outline's faint edge px go too
    init = rgb.copy(); init[old] = BG
    im = Image.fromarray(init).convert("RGBA")
    for k in ("legA", "legB"):
        im.alpha_composite(Image.fromarray(layers[k]))
    init = np.asarray(im.convert("RGB")).copy()
    init[m["torso"]] = rgb[m["torso"]]
    new = (layers["legA"][..., 3] > 0) | (layers["legB"][..., 3] > 0)
    core = (old | new) & ~m["torso"]
    hard = _dil(core, grow)
    soft = np.asarray(Image.fromarray((hard * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur))) / 255.0
    soft = np.maximum(soft, core.astype(float))
    return init, soft.astype(np.float32), old, new


# ----------------------------------------------------------------------------- FLUX
def gpu_status():
    q = j = None
    try:
        r = requests.get("http://127.0.0.1:8188/queue", timeout=3).json()
        q = dict(running=len(r.get("queue_running", [])), pending=len(r.get("queue_pending", [])))
    except Exception:
        pass
    try:
        jj = requests.get("http://127.0.0.1:4321/api/ws/jobs", timeout=3).json().get("jobs", [])
        j = sum(1 for x in jj if x.get("status") in ("queued", "running"))
    except Exception:
        pass
    return q, j


def wait_gpu(max_pending=2):
    while True:
        q, j = gpu_status()
        if q is None:
            raise RuntimeError("ComfyUI is not reachable")
        if q["pending"] <= max_pending:
            return q, j
        print(f"  [gpu] waiting: comfy {q}, studio jobs {j}", flush=True)
        time.sleep(20)


USED = {"images": 0}


def flux(init, prompt, ref, mask, seed, denoise, cache):
    if cache.exists():
        return Image.open(cache).convert("RGB")
    from hdart.core import comfy
    q, j = wait_gpu()
    print(f"  [flux] {cache.name} (comfy {q}, studio jobs {j})", flush=True)
    out = comfy.img2img(Image.fromarray(init), prompt, seed=seed, denoise=denoise, refs=[ref], mask=mask,
                        prefix="hdart/a11_legs3d").convert("RGB")
    USED["images"] += 1
    if out.size != ref.size:
        out = out.resize(ref.size, Image.LANCZOS)
    out.save(cache)
    return out


def composite(rgb, init, out, mask, keep):
    """FLUX's pixels inside the mask (soft, blended with the init), the original outside: exactly the original
    wherever mask == 0. `keep` (bool): where FLUX may draw at all (the guide's legs and the pelvis, grown a little);
    elsewhere the init stays (white where the old legs were), so a stroke echoing the old legs is dropped."""
    o = np.asarray(out).astype(np.float32); m = (mask * keep)[..., None]
    res = np.where(m > 0, np.round(o * m + init.astype(np.float32) * (1 - m)), init).astype(np.uint8)
    # loose strokes FLUX leaves beside a leg (not joined to the figure): white, inside the mask only
    fg = foreground(res)
    loose = fg & ~imageops.components(fg, 1500) & (mask > 0)
    res[loose] = BG
    res[mask <= 0] = rgb[mask <= 0]
    return res


def back_of(front_png, seed, cache):
    if cache.exists():
        return Image.open(cache).convert("RGB")
    from hdart.core import comfy
    from hdart.tools.character import races
    q, j = wait_gpu()
    print(f"  [flux back] {cache.name} (comfy {q}, studio jobs {j})", flush=True)
    name = comfy.upload(front_png)
    im = comfy.image(comfy.build_edit(name, races.FIGURE_BACK, seed=seed, lora_strength=0.0,
                                      prefix="hdart/a11_legs3d_back")).convert("RGB")
    USED["images"] += 1
    im = races._square(im, 1024)
    im.save(cache)
    return im


# ----------------------------------------------------------------------------- measuring
def iou(a, b):
    u = (a | b).sum()
    return round(float((a & b).sum() / u), 3) if u else None


def _ang(v):
    """Screen angle of a direction (deg, 0 = right, 90 = down, 180 = left)."""
    return round(float(np.degrees(np.arctan2(v[1], v[0]))), 1)


def foot_axis(fg, ankle, ground, xwin=(-140, 110)):
    """A foot's direction from the silhouette: the pixels below the ankle in a window round it; the toe = the point
    farthest from the heel side. Returns (angle of ankle -> toe, toe-left reach / height, width / height)."""
    y0 = int(ankle[1]); y1 = int(ground) + 3
    x0, x1 = int(ankle[0] + xwin[0]), int(ankle[0] + xwin[1])
    sub = fg[y0:y1, max(0, x0):x1]
    ys, xs = np.nonzero(sub)
    if not len(xs):
        return None
    xs = xs + max(0, x0); ys = ys + y0
    left = xs.min(); right = xs.max()
    tip = np.array([left, ys[xs <= left + 3].mean()])
    return dict(toe_angle=_ang(tip - np.array(ankle)), reach_left=round(float(ankle[0] - left), 1),
                reach_right=round(float(right - ankle[0]), 1), width=round(float(right - left), 1),
                height=round(float(ys.max() - y0), 1))


def leg_regions(shape, crease_y, ground):
    m = np.zeros(shape, bool); m[int(crease_y):int(ground) + 4] = True
    return m


# ----------------------------------------------------------------------------- sheets
def _lab(im, t, xy=(8, 6)):
    d = ImageDraw.Draw(im); d.rectangle((xy[0] - 3, xy[1] - 2, xy[0] + 7 * len(t.split("\n")[0]) + 4, xy[1] + 13 * len(t.split("\n")) + 2), fill=(255, 255, 255))
    d.multiline_text(xy, t, fill=(10, 10, 10)); return im


def _row(ims, pad=6, bg=(240, 240, 240)):
    w = sum(i.width for i in ims) + pad * (len(ims) + 1); h = max(i.height for i in ims) + 2 * pad
    sh = Image.new("RGB", (w, h), bg); x = pad
    for i in ims:
        sh.paste(i, (x, pad)); x += i.width + pad
    return sh


def _col(ims, pad=6, bg=(240, 240, 240)):
    w = max(i.width for i in ims) + 2 * pad; h = sum(i.height for i in ims) + pad * (len(ims) + 1)
    sh = Image.new("RGB", (w, h), bg); y = pad
    for i in ims:
        sh.paste(i, (pad, y)); y += i.height + pad
    return sh


def legs_crop(im, box):
    return im.crop(box)


# ----------------------------------------------------------------------------- one build
def run_build(build, main, prompts, denoises, seeds, flux_on=True, res_doc=None):
    t0 = time.time()
    C = cut_data(build, main)
    J = C["joints_file_px"]
    rgb = np.asarray(Image.open(C["figure"]).convert("RGB"))
    H, Wd = rgb.shape[:2]
    fg = foreground(rgb)
    ys, xs = np.nonzero(fg); top, ground = int(ys.min()), int(ys.max())
    cols = colours(rgb, C["masks"])
    info, R = guide(build, J)
    mk = C["masks"]
    legmask = {leg: (mk[f"{leg}.upper"] | mk[f"{leg}.lower"] | mk[f"{leg}.hand"]) for leg in SIDE}
    F, s, girth, ratios = fit(info, J, ground, R, legmask)
    layers = {leg: toon_leg(R[side], F[side], cols, (Wd, H), info["res"]) for leg, side in SIDE.items()}
    init, mask, old, new = make_init(rgb, C, layers)
    raw = out_dir() / "raw"
    Image.fromarray(init).save(raw / f"{build}_init.png")
    Image.fromarray((mask * 255).astype(np.uint8)).save(raw / f"{build}_mask.png")
    # guide points on the figure
    gp = {leg: {k: to_fig(F[side], info["legs"][side]["pts"][k]).round(1).tolist() for k in
                ("hip", "knee", "ankle", "toe", "ball", "heel", "sole", "knee_fwd", "foot_fwd")} for leg, side in SIDE.items()}
    crease = min(np.nonzero(old.any(1))[0].min(), np.nonzero(new.any(1))[0].min())
    doc = dict(build=build, figure=C["figure"], saved_joints=C["saved"], colours=cols, scale=round(float(s), 4),
               girth=round(girth, 3), width_ratios=ratios, targets=TARGETS, foot=FOOT, body=BODY[build],
               stance=figure_stance(J), angles={side: info["legs"][side]["angle"] for side in "LR"},
               ground=ground, top=top, height=ground - top, crease_y=int(crease),
               figure_joints=J, guide_joints=gp, runs={})
    # target directions (the guide's own projected joints)
    for leg in SIDE:
        g = gp[leg]
        doc.setdefault("target", {})[leg] = dict(knee_dir=_ang(np.subtract(g["knee_fwd"], g["knee"])),
                                                 foot_dir=_ang(np.subtract(g["toe"], g["ankle"])))
        f = J[leg]
        doc.setdefault("before", {})[leg] = dict(foot_dir_rig=_ang(np.subtract(f["tip"], f["end"])))
    region = leg_regions(fg.shape, crease, ground)
    newsil = new | (fg & ~old & region)      # what the guide's silhouette is in the leg region
    oldsil = fg & region
    for leg in SIDE:
        doc["before"][leg]["foot"] = foot_axis(fg & old, J[leg]["end"], ground)
        doc["target"][leg]["foot"] = foot_axis(new, gp[leg]["ankle"], ground)
    doc["guide_iou_old"] = iou(newsil & region, oldsil)
    results = {}
    keep = _dil(new, KEEP_GROW) | _dil(C["masks"]["torso"], 8)
    if flux_on:
        prompt = prompts[build] + ". " + LEG_SENT
        ref = Image.open(C["figure"]).convert("RGB")
        for d in denoises:
            for sd in seeds:
                key = f"d{int(round(d * 100)):02d}_s{sd}"
                out = flux(init, prompt, ref, mask, sd, d, raw / f"{build}_flux_{key}.png")
                comp = composite(rgb, init, out, mask, keep)
                Image.fromarray(comp).save(raw / f"{build}_{key}.png")
                ch = np.any(comp != rgb, -1)
                fg2 = foreground(comp)
                r = dict(changed_outside_mask=int((ch & (mask <= 0)).sum()), changed_px=int(ch.sum()),
                         iou_guide=iou(fg2 & region, newsil & region), iou_old=iou(fg2 & region, oldsil),
                         ground=int(np.nonzero(fg2)[0].max()),
                         feet={leg: foot_axis(fg2 & _dil(old | new, 6) & region, gp[leg]["ankle"], ground) for leg in SIDE})
                doc["runs"][key] = r
                results[key] = comp
                print(f"  {build} {key}: iou guide {r['iou_guide']} old {r['iou_old']} outside {r['changed_outside_mask']}", flush=True)
    doc["seconds"] = round(time.time() - t0, 1)
    if res_doc is not None:
        res_doc[build] = doc
    return dict(C=C, rgb=rgb, init=init, mask=mask, layers=layers, results=results, doc=doc, info=info, F=F, gp=gp)


def figbox(doc, W=1024, pad=30):
    J = doc["figure_joints"]
    return (0, max(0, doc["top"] - pad), W, min(1024, doc["ground"] + pad))


def legbox(doc, W=1024):
    J = doc["figure_joints"]; xs = [J[l][k][0] for l in SIDE for k in ("pivot", "end", "tip")]
    cx = (min(xs) + max(xs)) / 2
    return (int(cx - 210), int(doc["crease_y"] - 40), int(cx + 210), int(min(1024, doc["ground"] + 20)))


def guide_sheet(B, out):
    doc = B["doc"]; rgb = B["rgb"]
    on = Image.fromarray(rgb).convert("RGBA")
    for k in ("legA", "legB"):
        lay = B["layers"][k].copy(); lay[..., 3] = (lay[..., 3] * 0.8).astype(np.uint8)
        on.alpha_composite(Image.fromarray(lay))
    on = on.convert("RGB"); d = ImageDraw.Draw(on)
    for leg, colr in (("legA", (230, 30, 30)), ("legB", (30, 60, 230))):
        f = doc["figure_joints"][leg]; g = doc["guide_joints"][leg]
        for k in ("pivot", "mid", "end", "tip"):
            x, y = f[k]; d.ellipse((x - 5, y - 5, x + 5, y + 5), outline=(255, 160, 0), width=2)
        for k in ("hip", "knee", "ankle", "toe"):
            x, y = g[k]; d.ellipse((x - 5, y - 5, x + 5, y + 5), outline=colr, width=3)
        d.line([tuple(g["knee"]), tuple(g["knee_fwd"])], fill=colr, width=2)
    mk = Image.fromarray((B["mask"] * 255).astype(np.uint8)).convert("RGB")
    bx = figbox(doc)
    cells = [_lab(Image.fromarray(rgb).crop(bx), "figure"), _lab(on.crop(bx), "3D legs placed\n(orange: figure joints)"),
             _lab(Image.fromarray(B["init"]).crop(bx), "init"), _lab(mk.crop(bx), "mask")]
    cells = [c.resize((c.width // 2, c.height // 2), Image.LANCZOS) for c in cells]
    _row(cells).save(out / f"guide_{doc['build']}.png")


def denoise_sheet(B, out):
    """Per denoise: the full figure and the legs x2."""
    doc = B["doc"]; bx = figbox(doc); lb = legbox(doc)
    top = [_lab(Image.fromarray(B["rgb"]).crop(bx), "original")] + \
          [_lab(Image.fromarray(B["init"]).crop(bx), "init (guide)")] + \
          [_lab(Image.fromarray(im).crop(bx), f"{k}  iou guide {doc['runs'][k]['iou_guide']} / old {doc['runs'][k]['iou_old']}")
           for k, im in B["results"].items()]
    top = [c.resize((c.width // 2, c.height // 2), Image.LANCZOS) for c in top]
    legs = [Image.fromarray(B["rgb"]).crop(lb), Image.fromarray(B["init"]).crop(lb)] + \
           [Image.fromarray(im).crop(lb) for im in B["results"].values()]
    legs = [c.resize((int(c.width * 0.9), int(c.height * 0.9)), Image.LANCZOS) for c in legs]
    _col([_row(top), _row(legs)]).save(out / f"denoise_{doc['build']}.png")


def summary_sheets(res, keys):
    """summary.png (original | result per build, full figure) and legs_x2.png (the legs enlarged); `keys`: {build:
    [run keys]}."""
    out = out_dir(); raw = out / "raw"; full, legs = [], []
    for b, ks in keys.items():
        doc = res[b]; bx = figbox(doc); lb = legbox(doc)
        orig = Image.open(doc["figure"]).convert("RGB")
        ims = [(f"{b} original", orig)] + [(f"{b} {k}", Image.open(raw / f"{b}_{k}.png").convert("RGB")) for k in ks]
        full.append(_row([_lab(im.crop(bx).resize(((bx[2] - bx[0]) // 2, (bx[3] - bx[1]) // 2), Image.LANCZOS), t)
                          for t, im in ims]))
        legs.append(_row([_lab(im.crop(lb).resize(((lb[2] - lb[0]) * 2 // 2, (lb[3] - lb[1]) * 2 // 2), Image.LANCZOS)
                               .resize(((lb[2] - lb[0]) * 2, (lb[3] - lb[1]) * 2), Image.LANCZOS), t) for t, im in ims]))
    half = (len(full) + 1) // 2
    _row([_col(full[:half]), _col(full[half:])]).save(out / "summary.png")
    _row([_col(legs[:half]), _col(legs[half:])]).save(out / "legs_x2.png")


def backs(res, picks, main, seed=1):
    """For each "<build>:<run key>": the back made from the new front the way the figure route does (the FLUX edit
    with races.FIGURE_BACK), beside the approved back and the new front. Writes backs.png."""
    out = out_dir(); raw = out / "raw"; rows = []
    for pk in picks:
        b, k = pk.split(":")
        front = raw / f"{b}_{k}.png"
        bk = back_of(front, seed, raw / f"{b}_{k}_back_s{seed}.png")
        old_back = Image.open(config.data_dir() / "sprites" / "ai" / res[b]["back_figure"]).convert("RGB") \
            if res[b].get("back_figure") else None
        orig = Image.open(res[b]["figure"]).convert("RGB")
        cells = [("approved front", orig), ("approved back", old_back), (f"new front {k}", Image.open(front).convert("RGB")),
                 ("back from the new front", bk)]
        rows.append(_row([_lab(im.resize((512, 512), Image.LANCZOS), f"{b} {t}") for t, im in cells if im is not None]))
    _col(rows).save(out / "backs.png")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True, help="a checkout of main (the cut side runs with it)")
    ap.add_argument("--builds", nargs="+", default=["human.male", "elf.female"])
    ap.add_argument("--denoise", nargs="+", type=float, default=[0.35, 0.5, 0.65])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1])
    ap.add_argument("--no-flux", action="store_true")
    ap.add_argument("--sheet-denoise", action="store_true", help="write denoise_<build>.png")
    ap.add_argument("--backs", nargs="*", default=[], help='"<build>:<run key>" pairs, e.g. human.male:d65_s2')
    ap.add_argument("--summary",action="store_true", help="write summary.png and legs_x2.png (every run kept)")
    a = ap.parse_args(argv)
    out = out_dir(); (out / "raw").mkdir(parents=True, exist_ok=True)
    prompts = json.loads((out / "raw" / "prompts.json").read_text(encoding="utf-8"))
    rf = out / "results.json"
    res = json.loads(rf.read_text(encoding="utf-8")) if rf.exists() else {}
    for b in a.builds:
        print(b, flush=True)
        kept = dict(res.get(b, {}).get("runs", {}))
        B = run_build(b, a.main, prompts, a.denoise, a.seeds, not a.no_flux, res)
        B["doc"]["runs"] = {**kept, **B["doc"]["runs"]}
        guide_sheet(B, out)
        if a.sheet_denoise and B["results"]:
            denoise_sheet(B, out)
        res[b] = B["doc"]
        rf.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    if a.backs:
        joints = json.loads((out / "raw" / "backs_src.json").read_text(encoding="utf-8"))
        for b in res:
            res[b]["back_figure"] = joints.get(b)
        backs(res, a.backs, a.main)
        rf.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    if a.summary:
        keys = {b: sorted(res[b]["runs"]) for b in BUILDS if b in res and res[b].get("runs")}
        summary_sheets(res, keys)
    print("images used this run:", USED["images"])


if __name__ == "__main__":
    main()
