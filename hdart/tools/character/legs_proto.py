"""Turn a figure's legs to the view, a prototype (A11.19, legs pass 3). A MakeHuman body's legs (blender/legs_mpfb.py)
stand in the figure's stance with knees and feet pointing the way the chest faces, rendered from the puppet's front
(az 35) or back (az 215) camera. Each leg is placed by its own hip and its own hip -> ankle length from Eric's saved
joints (test 2 squeezed both legs onto the old ground line, which shortened the near leg); the feet stand where the 3D
camera puts them (a ground plane, not a line). The guide is toon-shaded in the figure's own tones (hand_proto's
_shade), shorts are carried down the thigh to the original hem, and FLUX repaints only the legs (masked img2img, the
figure as the reference). The back is the approved back's legs turned the same way: the same 3D stance seen from
behind. Nothing imports this module; it reads the data and writes only to the review folder.

    python -m hdart.tools.character.legs_proto --main <checkout of main> [--builds human.male elf.female]
           [--views front back] [--stance pinned 3d] [--denoise 0.65] [--seeds 1 2 3] [--no-flux]
           [--like] [--sheets]
    (raw/prompts.json, raw/backs_src.json: the builds' prompts and approved backs, as test 2 read them)

Stances: "pinned" = test 2's 3D stance (each thigh turned until its screen hip -> ankle direction is the figure's),
then each leg aimed and scaled in 2D so the 3D ankle lands exactly on the figure's ankle; "3d" = one turn-out angle
for both legs (the mean of the pinned ones), each leg scaled to the figure's hip -> ankle length but keeping the 3D
direction, so the ankle lands where the 3D stance puts it. The back reuses the front's angles of the same stance.

The cut side (Eric's saved joints, the leg parts' masks) needs main's puppet_cut, so it runs in a subprocess with
PYTHONPATH at `--main` (hdart/tools/character/legs_proto_cut.py).

Code map: BODY / TARGETS (the 3D build per figure), cut_data, colours / cloth (skin, line, shorts), guide (Blender),
LegMap / fit (render px -> figure px per leg: hip pinned, length kept, girth ramped off at the ankle), toon_leg,
make_init, flux + composite + clean_loose (rejects), measure_leg, run_view (one build, one view, one stance), sheets,
main. fit_test2 is test 2's placement, kept only to measure what it did.
"""
import argparse, json, math, os, subprocess, tempfile, time
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter

from hdart.core import config
from hdart.imaging import imageops
from hdart.tools.character import puppet_paint as ppaint
from hdart.tools.character.hand_proto import _shade, _dil, _run_width, SS

OUT = "work/review/2026-11-30-a11-legs-length"
TEST2 = "work/review/2026-11-30-a11-legs-3d"
# the render camera: the puppet's azimuths, but 28 deg up (not the puppet's 10): the figures draw their feet as seen
# from about 30 deg (the far foot's slope on screen), so at 10 the 3D feet lie flat and the legs read short
CAMS = {"front": (35.0, 28.0), "back": (215.0, 28.0)}
BUILDS = ("human.male", "human.female", "elf.male", "elf.female", "halforc.male", "halforc.female")
# MakeHuman's macros per build (sex and bulk change the legs); the semichibi legs: shorter and thicker, big feet
BODY = {"human.male": dict(gender=1.0, muscle=0.7, weight=0.5), "human.female": dict(gender=0.0, muscle=0.5, weight=0.5),
        "elf.male": dict(gender=1.0, muscle=0.5, weight=0.35), "elf.female": dict(gender=0.0, muscle=0.4, weight=0.35),
        "halforc.male": dict(gender=1.0, muscle=0.95, weight=0.75), "halforc.female": dict(gender=0.0, muscle=0.8, weight=0.6)}
TARGETS = {"measure-thigh-circ-incr": 1.0, "measure-calf-circ-incr": 1.0, "measure-knee-circ-incr": 0.6,
           "upperlegs-height-decr": 1.0, "lowerlegs-height-decr": 1.0}
FOOT = 1.45
GIRTH = (0.85, 1.8)    # the 2D widening across each leg's axis may go this far to reach the figure's leg widths
RAMP = (0.72, 0.97)
GFR = (0.42, 0.55, 0.7)   # where the girth is measured (fractions of hip -> ankle): below a shorts hem, above the ankle   # ... and fades out between these fractions of hip -> ankle, so the foot keeps the 3D's shape
SIDE = {"legA": "R", "legB": "L"}        # test 2's front map (az 35, from the figure's left): image left = body right
LEG_SENT = {"front": ("Both legs turned with the body in the same three-quarter view as the chest: knees and feet "
                      "pointing down and to the left, feet parallel, both feet seen from the front-left, the near foot "
                      "lower in the picture than the far foot, the legs drawn exactly where the guide shows them."),
            "back": ("Seen from behind, both legs turned with the body in the same three-quarter back view as the back: "
                     "the backs of the knees and calves showing, heels toward the viewer, feet pointing up and to the "
                     "right, feet parallel, the near foot lower in the picture than the far foot, the legs drawn "
                     "exactly where the guide shows them.")}
SHORTS_SENT = " Grey shorts covering the upper thighs down to a hem above the knees, bare legs below the hem."
# likeness tries (--like): the original's leg crop as a 2nd reference, a lower denoise, the look's body wording
LIKE = {"halforc.male": dict(denoise=0.58, phrase=" Thick powerful legs with bulging defined thigh and calf muscles, "
                                                   "muscle lines drawn as in the reference.")}
BG = 255
KEEP_GROW = 26        # px round the guide's legs where FLUX may still draw (8 and 16 cut white notches)
MAX_TRIES = 3
CHOSEN = "3d"         # the stance the sheets, the backs and the summary use (stance.png compares both)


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
def _tones(px):
    px = px.astype(float)
    lum = px @ [0.299, 0.587, 0.114]; o = np.argsort(lum); px = px[o]; n = len(px)
    return dict(shadow=np.median(px[int(n * 0.12): max(2, int(n * 0.38))], 0).round().tolist(),
                lit=np.median(px[int(n * 0.55): int(n * 0.92)], 0).round().tolist(),
                hl=np.median(px[int(n * 0.96):], 0).round().tolist(), med=np.median(px, 0))


def colours(rgb, m):
    """Skin (lit / shadow / hl) from the lower legs, the line colour and width from the legs' outline."""
    lower = m["legA.lower"] | m["legB.lower"]
    legs = lower | m["legA.upper"] | m["legB.upper"]
    inner = imageops.erode_cross(lower, 6)
    t = _tones(rgb[inner]); med = t.pop("med")
    lw = ppaint.line_width(legs, rgb.astype(int), med, most=8)
    ring = legs & ~imageops.erode_cross(legs, max(1, lw))
    dark = ring & (rgb.astype(int).sum(-1) < 0.55 * med.sum())
    line = np.median(rgb[dark].astype(float), 0) if dark.any() else np.array([30, 30, 30.0])
    return dict(t, line=line.round().tolist(), lw=int(max(2, lw)))


def cloth_mask(rgb):
    f = rgb.astype(float); mx, mn = f.max(-1), f.min(-1)
    lum = f @ [0.299, 0.587, 0.114]
    return ((mx - mn) / np.maximum(mx, 1) < 0.13) & (lum > 55) & (lum < 215)


def cloth(rgb, m, J, legs):
    """Shorts on the thighs: per leg the hem as a fraction of hip -> ankle (97th percentile of the projection on the
    leg's axis of the cloth pixels below the hip and near the axis), and the cloth's tones. `on` when both hems reach
    below 0.1 of the leg (boxer briefs: 0.11 to 0.24 here; briefs: 0 to 0.09)."""
    cm = cloth_mask(rgb) & imageops.erode_cross(m["torso"] | m["legA.upper"] | m["legB.upper"], 3)
    out = dict(hem={}, px={})
    for leg in legs:
        P, E = np.array(J[leg]["pivot"]), np.array(J[leg]["end"]); ax = E - P; L = np.linalg.norm(ax); ax /= L
        ys, xs = np.nonzero(cm)          # the cloth near this leg's axis (the cut gives most of the shorts to the torso)
        d = np.c_[xs, ys] - P; t = d @ ax / L; u = np.abs(d @ np.array([-ax[1], ax[0]])) / L
        sel = (t > 0) & (u < 0.22)
        out["px"][leg] = int(sel.sum())
        out["hem"][leg] = round(float(np.percentile(t[sel], 97)), 3) if sel.sum() > 300 else 0.0
    out["on"] = bool(min(out["hem"].values()) > 0.1)
    if cm.sum() > 200:
        t = _tones(rgb[cm]); t.pop("med"); out["cols"] = t
    return out


# ----------------------------------------------------------------------------- the 3D guide
def figure_stance(J, smap):
    """Screen dx / dy of hip -> ankle per body leg (the figure's stance)."""
    out = {}
    for leg, side in smap.items():
        p, e = np.array(J[leg]["pivot"]), np.array(J[leg]["end"])
        out[side] = round(float((e[0] - p[0]) / (e[1] - p[1])), 4)
    return out


def guide(build, J, view="front", angles=None, tag="", smap=SIDE, el=None, foot=FOOT):
    raw = out_dir() / "raw" / "blender"; raw.mkdir(parents=True, exist_ok=True)
    az, el0 = CAMS[view]; el = el0 if el is None else el
    name = f"{build.replace('.', '_')}_{view}_e{int(el)}_f{int(round(foot * 100))}{tag}"
    if not (raw / f"{name}.json").exists():
        job = dict(name=name, macros=BODY[build], targets=TARGETS, foot=foot, az=az, el=el)
        if angles:
            job["angles"] = angles
        else:
            job["ankle_dx"] = figure_stance(J, smap)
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


def side_map(info, J):
    """Which body leg (L / R) is which figure leg: by the hips' screen x order."""
    gs = sorted("LR", key=lambda s: info["legs"][s]["pts"]["hip"][0])
    fl = sorted(("legA", "legB"), key=lambda l: J[l]["pivot"][0])
    return dict(zip(fl, gs))


def _widths(mask, a, b, fr=(0.3, 0.45, 0.7, 0.82)):
    """The run widths of `mask` across the line a -> b at fractions fr."""
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    t = (b - a) / np.linalg.norm(b - a); n = np.array([-t[1], t[0]])
    return np.array([_run_width(mask, a + (b - a) * f, n, reach=150) for f in fr])


class LegMap:
    """Render px -> figure px for one leg. In the leg's own frame (t along the render's hip -> ankle, u across) the
    leg is widened by g(t) (g on the thigh and calf, fading to 1 at the ankle: the foot keeps the 3D's shape), then
    scaled by k = the figure's hip -> ankle length over the render's, turned by th (pinned: so the ankle lands on the
    figure's ankle; 3d: 0, the 3D direction kept) and moved so the hip sits on the figure's hip pivot."""

    def __init__(self, h, a, P, E, g, pin):
        self.h, self.P = np.asarray(h, float)[:2], np.asarray(P, float)[:2]
        vg = np.asarray(a, float)[:2] - self.h; vf = np.asarray(E, float)[:2] - self.P
        self.Lg, self.Lf = float(np.linalg.norm(vg)), float(np.linalg.norm(vf))
        self.ax = vg / self.Lg; self.n = np.array([-self.ax[1], self.ax[0]])
        self.k = self.Lf / self.Lg; self.g = g
        self.th = (math.atan2(vf[1], vf[0]) - math.atan2(vg[1], vg[0])) if pin else 0.0
        c, s = math.cos(self.th), math.sin(self.th); self.Rm = np.array([[c, -s], [s, c]])

    def gt(self, t):
        r = np.clip((t / self.Lg - RAMP[0]) / (RAMP[1] - RAMP[0]), 0, 1)
        return self.g + (1 - self.g) * r

    def t_of(self, p):
        return (np.asarray(p, float)[..., :2] - self.h) @ self.ax

    def fwd(self, p):
        d = np.asarray(p, float)[..., :2] - self.h; t = d @ self.ax; u = d @ self.n
        loc = t[..., None] * self.ax + (u * self.gt(t))[..., None] * self.n
        return self.P + self.k * loc @ self.Rm.T

    def inv(self, q):
        d = (np.asarray(q, float) - self.P) @ self.Rm / self.k; t = d @ self.ax; u = (d @ self.n) / self.gt(t)
        return self.h + t[..., None] * self.ax + u[..., None] * self.n


def fit(info, J, R, legmask, smap, pin=True):
    """Each leg: hip on the figure's hip pivot, the figure's own hip -> ankle length (the far leg stays as short as
    the figure draws it), aimed at the figure's ankle when pinned. One girth g for both legs: the figure's thigh and
    calf widths over the scaled guide's, clipped to GIRTH. Returns {leg: LegMap}, g, ratios."""
    P = info["legs"]; ratios = []
    for leg, side in smap.items():
        p = P[side]["pts"]; f = J[leg]
        k = np.linalg.norm(np.subtract(f["end"], f["pivot"])) / np.linalg.norm(np.subtract(p["ankle"][:2], p["hip"][:2]))
        wf = _widths(legmask[leg], f["pivot"], f["end"], fr=GFR)
        wg = _widths(R[side][0], p["hip"], p["ankle"], fr=GFR) * k
        ok = (wf > 0) & (wg > 0)
        ratios += list(wf[ok] / wg[ok])
    g = float(np.clip(np.median(ratios), *GIRTH)) if ratios else 1.0
    M = {leg: LegMap(P[side]["pts"]["hip"], P[side]["pts"]["ankle"], J[leg]["pivot"], J[leg]["end"], g, pin)
         for leg, side in smap.items()}
    return M, g, [round(float(r), 3) for r in ratios]


def foot_ratio(info, R, LM, smap, J, mk):
    """The figure's feet over the guide's: per leg the 98th percentile of the foot's pixels' distance from the ankle
    (the figure's foot part; the guide's pixels past the ankle, placed), both legs together."""
    fr, gr = [], []
    for leg, side in smap.items():
        E = np.array(J[leg]["end"], float)
        ys, xs = np.nonzero(mk[f"{leg}.hand"])
        fr.append(float(np.percentile(np.hypot(xs - E[0], ys - E[1]), 98)))
        ys, xs = np.nonzero(R[side][0]); p = np.c_[xs, ys].astype(float)
        sel = LM[leg].t_of(p) > LM[leg].Lg * 0.97
        a = LM[leg].fwd(info["legs"][side]["pts"]["ankle"])
        q = LM[leg].fwd(p[sel]); gr.append(float(np.percentile(np.hypot(*(q - a).T), 98)))
    return float(np.mean(fr) / np.mean(gr)), dict(figure=[round(v, 1) for v in fr], guide=[round(v, 1) for v in gr])


def fit_test2(info, J, ground, R, legmask):
    """Test 2's placement (one scale for both legs, the lowest toe onto the old ground line), only to measure it."""
    P = info["legs"]
    hip_r = np.mean([P[s]["pts"]["hip"][1] for s in "LR"]); sole_r = max(P[s]["pts"]["sole"][1] for s in "LR")
    hip_f = np.mean([J[leg]["pivot"][1] for leg in SIDE])
    s = (ground - hip_f) / (sole_r - hip_r)
    ratios = []
    for leg, side in SIDE.items():
        p = P[side]["pts"]
        wf = _widths(legmask[leg], J[leg]["pivot"], J[leg]["end"]); wg = _widths(R[side][0], p["hip"], p["ankle"]) * s
        ok = (wf > 0) & (wg > 0); ratios += list(wf[ok] / wg[ok])
    g = float(np.clip(np.median(ratios), *GIRTH)) if ratios else 1.0

    def mk(s):
        F = {}
        for leg, side in SIDE.items():
            p = P[side]["pts"]; h = np.array(p["hip"][:2]); ax = np.array(p["ankle"][:2]) - h; ax /= np.linalg.norm(ax)
            n = np.array([-ax[1], ax[0]])
            F[side] = (h, np.array(J[leg]["pivot"]), s * (np.outer(ax, ax) + g * np.outer(n, n)))
        return F
    tf = lambda F, p: F[1] + (np.asarray(p, float)[..., :2] - F[0]) @ F[2].T
    F = mk(s)
    for _ in range(3):
        low = max(tf(F[side], np.argwhere(R[side][0])[:, ::-1].astype(float))[:, 1].max() for side in "LR")
        hip_f2 = max(J[leg]["pivot"][1] for leg in SIDE)
        s *= (ground - hip_f2) / (low - hip_f2); F = mk(s)
    return {leg: dict(hip=tf(F[side], P[side]["pts"]["hip"]), ankle=tf(F[side], P[side]["pts"]["ankle"]),
                      knee=tf(F[side], P[side]["pts"]["knee"]),
                      low=float(tf(F[side], np.argwhere(R[side][0])[:, ::-1].astype(float))[:, 1].max()))
            for leg, side in SIDE.items()}


def toon_leg(R, Lm, cols, size, res, shorts=None):
    """One leg's RGBA layer on the figure (file px): the render passes pulled back through Lm (nearest, at SS x),
    shaded; `shorts` = (hem fraction of hip -> ankle, cloth tones): above the hem the cloth's tones, a hem line."""
    mask, N, Z = R
    ys, xs = np.nonzero(mask)
    c = Lm.fwd(np.array([[xs.min(), ys.min()], [xs.max(), ys.min()], [xs.min(), ys.max()], [xs.max(), ys.max()]], float))
    x0, y0 = np.floor(c.min(0)).astype(int) - int(8 * Lm.g); x1, y1 = np.ceil(c.max(0)).astype(int) + int(8 * Lm.g)
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, size[0]), min(y1, size[1])
    gx, gy = np.meshgrid(x0 + (np.arange((x1 - x0) * SS) + 0.5) / SS, y0 + (np.arange((y1 - y0) * SS) + 0.5) / SS)
    src = Lm.inv(np.stack([gx, gy], -1))
    px = np.round(src[..., 0]).astype(int); py = np.round(src[..., 1]).astype(int)
    ok = (px >= 0) & (py >= 0) & (px < res) & (py < res)
    px, py = np.clip(px, 0, res - 1), np.clip(py, 0, res - 1)
    M, NN, ZZ = mask[py, px] & ok, N[py, px], Z[py, px]
    lw_ss = cols["lw"] * SS; in_ss = max(1.5, 0.3 * cols["lw"] * SS)
    img = _shade(M, NN, ZZ, cols, lw_ss, in_ss)
    if shorts and shorts[1]:
        hem, cc = shorts
        t = Lm.t_of(src) / Lm.Lg
        cimg = _shade(M, NN, ZZ, dict(cols, **cc), lw_ss, in_ss)
        up = (t < hem)[..., None]
        img = np.where(up, cimg, img)
        line = M & (np.abs(t - hem) * Lm.Lf * SS < 0.5 * lw_ss)
        img[line, :3] = np.array(cols["line"], np.float32)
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
    m["torso"] = _dil(~_dil(~m["torso"], 4), 4) & m["torso"]
    old = m["legA.upper"] | m["legA.lower"] | m["legA.hand"] | m["legB.upper"] | m["legB.lower"] | m["legB.hand"]
    old = _dil(old, 6) & (rgb.astype(int).min(-1) < 252) & ~m["torso"]
    init = rgb.copy(); init[old] = BG
    im = Image.fromarray(init).convert("RGBA")
    for k in layers.get("_order", ("legA", "legB")):
        im.alpha_composite(Image.fromarray(layers[k]))
    init = np.asarray(im.convert("RGB")).copy()
    init[m["torso"]] = rgb[m["torso"]]
    new = (layers["legA"][..., 3] > 0) | (layers["legB"][..., 3] > 0)
    core = (old | new) & ~m["torso"]
    hard = _dil(core, grow)
    soft = np.asarray(Image.fromarray((hard * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur))) / 255.0
    soft = np.maximum(soft, core.astype(float))
    # the composite takes FLUX's pixels a little wider than the mask FLUX got: FLUX draws a heel or a calf a few px past
    # it, and the soft edge blended that into white (notches)
    wide = np.asarray(Image.fromarray((_dil(core, grow + 12) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur))) / 255.0
    wide = np.maximum(wide, soft)
    return init, soft.astype(np.float32), old, new, m["torso"], wide.astype(np.float32)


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


def wait_gpu(max_pending=1):
    while True:
        q, j = gpu_status()
        if q is None:
            raise RuntimeError("ComfyUI is not reachable")
        if q["pending"] <= max_pending:
            return q, j
        print(f"  [gpu] waiting: comfy {q}, studio jobs {j}", flush=True)
        time.sleep(20)


USED = {"images": 0}


def flux(init, prompt, refs, mask, seed, denoise, cache):
    if cache.exists():
        return Image.open(cache).convert("RGB")
    from hdart.core import comfy
    q, j = wait_gpu()
    print(f"  [flux] {cache.name} (comfy {q}, studio jobs {j})", flush=True)
    out = comfy.img2img(Image.fromarray(init), prompt, seed=seed, denoise=denoise, refs=refs, mask=mask,
                        prefix="hdart/a11_legslen").convert("RGB")
    USED["images"] += 1
    if out.size != refs[0].size:
        out = out.resize(refs[0].size, Image.LANCZOS)
    out.save(cache)
    return out


def _reconstruct(seed, within):
    """The parts of `within` connected (8 neighbours) to `seed`."""
    cur = seed & within
    while True:
        nxt = _dil(cur, 1) & within
        if nxt.sum() == cur.sum():
            return nxt
        cur = nxt


def composite(rgb, init, out, mask, keep, new, torso):
    """FLUX's pixels inside the mask (soft, blended with the init), the original outside. `keep`: where FLUX may
    draw at all (the guide's legs and the pelvis, grown a little); elsewhere the init stays. Then loose strokes go:
    a piece not joined to the figure, a stroke in the band outside the guide's silhouette (grown 3 px) that does not
    touch the figure inside that band's edge, or a small dark dash (< 400 px) not joined to the figure by dark px.
    Returns (image, loose px removed)."""
    o = np.asarray(out).astype(np.float32); m = (mask * keep)[..., None]
    res = np.where(m > 0, np.round(o * m + init.astype(np.float32) * (1 - m)), init).astype(np.uint8)
    fg = foreground(res)
    loose = fg & ~imageops.components(fg, 1500) & (mask > 0)
    band = (mask > 0) & ~_dil(new, 3) & ~_dil(torso, 3)
    strict = res.astype(int).min(-1) < 200          # faint grey px must not bridge a stroke to the figure
    inb = strict & band
    attached = _reconstruct(_dil(strict & ~band, 1) & inb, inb)
    loose |= _dil(inb & ~attached, 2) & fg & band
    # small dark dashes anywhere in the mask (also inside the guide's silhouette, e.g. a guide toe FLUX left as a line)
    inm = strict & (mask > 0) & ~_dil(torso, 3)
    free = inm & ~_reconstruct(_dil(strict & ~inm, 1) & inm, inm)
    loose |= _dil(free & ~imageops.components(free, 400), 2) & fg & (mask > 0)
    res[loose] = BG
    res[mask <= 0] = rgb[mask <= 0]
    return res, int(loose.sum())


# ----------------------------------------------------------------------------- measuring
def iou(a, b):
    u = (a | b).sum()
    return round(float((a & b).sum() / u), 3) if u else None


def measure_leg(hip, ankle, low, ground):
    hip, ankle = np.asarray(hip, float)[:2], np.asarray(ankle, float)[:2]
    return dict(len=round(float(np.linalg.norm(ankle - hip)), 1), ankle=[round(float(v), 1) for v in ankle],
                toe_y=int(round(low)), toe_vs_ground=int(round(low - ground)))


def leg_regions(shape, crease_y, ground):
    m = np.zeros(shape, bool); m[int(crease_y):int(ground) + 60] = True
    return m


# ----------------------------------------------------------------------------- one build, one view, one stance
def prompt_for(prompts, build, view, shorts_on, like):
    p = prompts[build]
    if view == "back":
        p = p.replace("three-quarter view facing left", "three-quarter back view seen from behind, facing away to "
                      "the right, back of the bald head, no face visible").replace(" cleavage,", "")
    p += ". " + LEG_SENT[view]
    if shorts_on:
        p += SHORTS_SENT
    if like:
        p += like["phrase"]
    return p


def legref(rgb, lb):
    """The original's legs, cropped and padded square to 1024 (a 2nd reference image)."""
    im = Image.fromarray(rgb).crop(lb); s = max(im.size)
    sq = Image.new("RGB", (s, s), (255, 255, 255)); sq.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return sq.resize((1024, 1024), Image.LANCZOS)


def run_view(build, main, prompts, view, stance, flux_on, denoise, seeds, like=False, angles=None, tag="", foot=None,
             shorts_on=None):
    t0 = time.time()
    C = cut_data(build, main, view)
    J = C["joints_file_px"]
    rgb = np.asarray(Image.open(C["figure"]).convert("RGB"))
    H, Wd = rgb.shape[:2]
    fg = foreground(rgb)
    ys, xs = np.nonzero(fg); top, ground = int(ys.min()), int(ys.max())
    mk = C["masks"]
    cols = colours(rgb, mk)
    legmask = {leg: (mk[f"{leg}.upper"] | mk[f"{leg}.lower"] | mk[f"{leg}.hand"]) for leg in ("legA", "legB")}
    if view == "front":
        info0, R0 = guide(build, J, "front", smap=SIDE, el=10)     # test 2's camera and stance, only measured
        pin_info, _ = guide(build, J, "front", smap=SIDE)          # the per-leg bisection at this camera
        pin_angles = {s: pin_info["legs"][s]["angle"] for s in "LR"}
    if angles is None:          # the front: pinned = the bisected angles; 3d = their mean for both legs
        if stance == "3d":
            a = round(float(np.mean(list(pin_angles.values()))), 2); angles = {"L": a, "R": a}
        else:
            angles = pin_angles
    fixed_foot = foot is not None
    foot = foot or FOOT
    for _ in range(2):          # the 3D foot sized to the figure's feet (one scale for both, as one body)
        info, R = guide(build, J, view, angles=angles, tag=f"_{stance}", foot=foot)
        smap = side_map(info, J)
        LM, girth, ratios = fit(info, J, R, legmask, smap, pin=(stance == "pinned"))
        sf, freach = foot_ratio(info, R, LM, smap, J, mk)
        if fixed_foot or abs(sf - 1) < 0.06 or foot != FOOT:
            break
        foot = round(FOOT * float(np.clip(sf, 0.7, 1.7)), 2)
    sh = cloth(rgb, mk, J, smap)
    if shorts_on is not None:   # the back wears what the front wears (from behind, briefs reach down the buttocks)
        sh["on"] = bool(shorts_on)
    layers = {leg: toon_leg(R[side], LM[leg], cols, (Wd, H), info["res"],
                            shorts=(sh["hem"][leg], sh.get("cols")) if sh["on"] else None) for leg, side in smap.items()}
    # draw the far leg first: the one whose body side is farther from the camera (its hip lies deeper)
    depth = {leg: info["legs"][side]["pts"]["hip"][2] for leg, side in smap.items()}
    layers["_order"] = tuple(sorted(("legA", "legB"), key=lambda l: -depth[l]))
    init, mask, old, new, torso, wide = make_init(rgb, C, layers)
    raw = out_dir() / "raw"
    key0 = f"{build}_{view}_{stance}{tag}"
    Image.fromarray(init).save(raw / f"{key0}_init.png")
    Image.fromarray((mask * 255).astype(np.uint8)).save(raw / f"{key0}_mask.png")
    gp = {leg: {k: LM[leg].fwd(info["legs"][side]["pts"][k]).round(1).tolist() for k in
                ("hip", "knee", "ankle", "toe", "ball", "heel", "sole", "knee_fwd")} for leg, side in smap.items()}
    crease = min(np.nonzero(old.any(1))[0].min(), np.nonzero(new.any(1))[0].min())
    meas = {"before": {}, "now_guide": {}}
    for leg in ("legA", "legB"):
        f = J[leg]
        meas["before"][leg] = measure_leg(f["pivot"], f["end"], np.nonzero(legmask[leg])[0].max(), ground)
        meas["now_guide"][leg] = measure_leg(gp[leg]["hip"], gp[leg]["ankle"], np.nonzero(layers[leg][..., 3] > 0)[0].max(), ground)
    if view == "front":
        t2 = fit_test2(info0, J, ground, R0, legmask)
        meas["test2"] = {leg: measure_leg(t2[leg]["hip"], t2[leg]["ankle"], t2[leg]["low"], ground) for leg in t2}
    doc = dict(build=build, view=view, stance=stance, figure=C["figure"], saved_joints=C["saved"], colours=cols,
               girth=round(girth, 3), width_ratios=ratios, scale={leg: round(LM[leg].k, 4) for leg in LM},
               turn_deg={leg: round(math.degrees(LM[leg].th), 2) for leg in LM}, angles=angles, side_map=smap,
               foot=foot, foot_reach=freach, el=info["el"],
               shorts=sh, ground=ground, top=top, height=ground - top, crease_y=int(crease), figure_joints=J,
               guide_joints=gp, measure=meas, guide_box_bottom=int(np.nonzero(new.any(1))[0].max()),
               init_box_bottom=int(np.nonzero(foreground(init).any(1))[0].max()), runs={})
    region = leg_regions(fg.shape, crease, max(ground, doc["guide_box_bottom"]))
    newsil = new | (fg & ~old & region)
    oldsil = fg & region
    doc["guide_iou_old"] = iou(newsil & region, oldsil)
    results = {}
    keep = _dil(new, KEEP_GROW) | _dil(torso, 8)
    lb = legbox(doc)
    lk = LIKE.get(build) if like else None
    if flux_on:
        prompt = prompt_for(prompts, build, view, sh["on"], lk)
        doc["prompt"] = prompt
        ref = Image.open(C["figure"]).convert("RGB")
        refs = [ref] + ([legref(rgb, lb)] if lk else [])
        d = lk["denoise"] if lk else denoise
        for sd in seeds[:MAX_TRIES]:
            key = f"d{int(round(d * 100)):02d}_s{sd}{'_like' if lk else ''}"
            out = flux(init, prompt, refs, mask, sd, d, raw / f"{key0}_flux_{key}.png")
            comp, nloose = composite(rgb, init, out, wide, keep, new, torso)
            Image.fromarray(comp).save(raw / f"{key0}_{key}.png")
            fg2 = foreground(comp)
            ch = np.any(comp != rgb, -1)
            r = dict(changed_outside_mask=int((ch & (wide <= 0)).sum()), loose_px=nloose,
                     iou_guide=iou(fg2 & region, newsil & region), iou_old=iou(fg2 & region, oldsil),
                     bottom=int(np.nonzero(fg2.any(1))[0].max()), top=int(np.nonzero(fg2.any(1))[0].min()))
            r["height"] = r["bottom"] - r["top"]
            # snap-back: where the guide and the old legs differ, FLUX filled more of the old legs than the guide
            G, O = (newsil & ~oldsil & region), (oldsil & ~newsil & region)
            r["cover_guide_only"] = round(float((fg2 & G).sum() / max(1, G.sum())), 3)
            r["cover_old_only"] = round(float((fg2 & O).sum() / max(1, O.sum())), 3)
            r["reject"] = bool(r["cover_old_only"] > r["cover_guide_only"])
            doc["runs"][key] = r
            results[key] = comp
            print(f"  {key0} {key}: iou guide {r['iou_guide']} old {r['iou_old']}, cover guide-only {r['cover_guide_only']} "
                  f"old-only {r['cover_old_only']}, loose {nloose}"
                  f"{'  REJECT (snap-back)' if r['reject'] else ''}", flush=True)
            if not r["reject"]:
                doc["pick"] = key
                break
        else:
            doc["pick"] = max(doc["runs"], key=lambda k: doc["runs"][k]["cover_guide_only"] - doc["runs"][k]["cover_old_only"])
    doc["seconds"] = round(time.time() - t0, 1)
    return dict(C=C, rgb=rgb, init=init, mask=mask, layers=layers, results=results, doc=doc, info=info, LM=LM,
                key0=key0)


# ----------------------------------------------------------------------------- sheets
def _font(sz=15):
    from PIL import ImageFont
    for f in ("arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(f, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def _lab(im, t, xy=(8, 6), sz=15):
    d = ImageDraw.Draw(im); fnt = _font(sz)
    bb = d.multiline_textbbox(xy, t, font=fnt)
    d.rectangle((bb[0] - 3, bb[1] - 2, bb[2] + 3, bb[3] + 2), fill=(255, 255, 255))
    d.multiline_text(xy, t, fill=(10, 10, 10), font=fnt); return im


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


def figbox(doc, W=1024, pad=30):
    return (0, max(0, doc["top"] - pad), W, min(1024, max(doc["ground"], doc.get("guide_box_bottom", 0)) + pad))


def legbox(doc):
    J = doc["figure_joints"]; xs = [J[l][k][0] for l in ("legA", "legB") for k in ("pivot", "end", "tip")]
    cx = (min(xs) + max(xs)) / 2
    return (int(cx - 210), int(doc["crease_y"] - 40), int(cx + 210),
            int(min(1024, max(doc["ground"], doc.get("guide_box_bottom", 0)) + 20)))


LEGCOL = {"legA": (220, 30, 30), "legB": (30, 70, 230)}


def draw_legs(im, pts, ground, lens=None):
    """Hip -> knee -> ankle lines per leg with the hip -> ankle length, the old ground line thin."""
    d = ImageDraw.Draw(im); fnt = _font(16)
    d.line((0, ground, im.width, ground), fill=(0, 170, 255), width=1)
    for leg, p in pts.items():
        c = LEGCOL[leg]
        d.line([tuple(p["hip"]), tuple(p["knee"]), tuple(p["ankle"])], fill=c, width=3)
        for k in ("hip", "knee", "ankle"):
            x, y = p[k]; d.ellipse((x - 5, y - 5, x + 5, y + 5), outline=c, width=3)
        if lens:
            x, y = (np.add(p["hip"], p["ankle"]) / 2)
            dx = -70 if leg == "legA" else 18
            d.rectangle((x + dx - 2, y - 2, x + dx + 52, y + 18), fill=(255, 255, 255))
            d.text((x + dx, y), f"{lens[leg]:.0f}", fill=c, font=fnt)
    return im


def length_sheet(res, build):
    """length_<build>.png: original | test 2's result | now, the measured lengths on the legs, the table below."""
    out = out_dir(); raw = out / "raw"
    doc = res[build][f"front_{CHOSEN}"]; J = doc["figure_joints"]; M = doc["measure"]
    t2 = json.loads((config.data_dir() / TEST2 / "results.json").read_text(encoding="utf-8"))[build]
    orig = Image.open(doc["figure"]).convert("RGB")
    t2im = Image.open(config.data_dir() / TEST2 / "raw" / f"{build}_d65_s1.png").convert("RGB")
    now = Image.open(raw / f"{build}_front_{CHOSEN}_{doc['pick']}.png").convert("RGB")
    fj = {l: dict(hip=J[l]["pivot"], knee=J[l]["mid"], ankle=J[l]["end"]) for l in ("legA", "legB")}
    tj = {l: dict(hip=t2["guide_joints"][l]["hip"], knee=t2["guide_joints"][l]["knee"], ankle=t2["guide_joints"][l]["ankle"]) for l in ("legA", "legB")}
    nj = {l: {k: doc["guide_joints"][l][k] for k in ("hip", "knee", "ankle")} for l in ("legA", "legB")}
    bx = figbox(doc)
    cells = []
    for t, im, pts, key in (("original (Eric's joints)", orig, fj, "before"), ("test 2", t2im, tj, "test2"),
                            ("now", now, nj, "now_guide")):
        im = draw_legs(im.copy(), pts, doc["ground"], {l: M[key][l]["len"] for l in pts})
        cells.append(_lab(im.crop(bx), t, sz=18))
    sheet = _row(cells)
    lines = [f"{build} front, {CHOSEN} stance, pick {doc['pick']}.  Thin blue line = the old ground line (y {doc['ground']}). "
             f"Red = legA (image left), blue = legB (image right).",
             "leg   |  hip->ankle px: before / test 2 / now  |  ankle (x, y): before / test 2 / now  |  lowest toe y vs old ground: before / test 2 / now"]
    for l in ("legA", "legB"):
        b, t, n = M["before"][l], M["test2"][l], M["now_guide"][l]
        lines.append(f"{l}  |  {b['len']:.0f} / {t['len']:.0f} / {n['len']:.0f}  |  ({b['ankle'][0]:.0f},{b['ankle'][1]:.0f}) / "
                     f"({t['ankle'][0]:.0f},{t['ankle'][1]:.0f}) / ({n['ankle'][0]:.0f},{n['ankle'][1]:.0f})  |  "
                     f"{b['toe_vs_ground']:+d} / {t['toe_vs_ground']:+d} / {n['toe_vs_ground']:+d}")
    r = doc["runs"][doc["pick"]]
    lines.append(f"figure height (top -> lowest px): before {doc['height']}  /  now {r['height']}  (box bottom {doc['ground']} -> {r['bottom']}, "
                 f"{r['bottom'] - doc['ground']:+d} px)")
    txt = Image.new("RGB", (sheet.width, 30 + 24 * len(lines)), (255, 255, 255))
    ImageDraw.Draw(txt).multiline_text((12, 10), "\n".join(lines), fill=(10, 10, 10), font=_font(18), spacing=6)
    _col([sheet, txt]).save(out / f"length_{build}.png")


def stance_sheet(res, builds):
    out = out_dir(); raw = out / "raw"; rows = []
    for b in builds:
        cells = []
        d0 = res[b][f"front_{CHOSEN}"]; bx = figbox(d0)
        cells.append(_lab(Image.open(d0["figure"]).convert("RGB").crop(bx), f"{b} original"))
        for st in ("3d", "pinned"):
            d = res[b].get(f"front_{st}")
            if not d:
                continue
            im = Image.open(raw / f"{b}_front_{st}_{d['pick']}.png").convert("RGB")
            pts = {l: {k: d["guide_joints"][l][k] for k in ("hip", "knee", "ankle")} for l in ("legA", "legB")}
            im = draw_legs(im, pts, d["ground"], {l: d["measure"]["now_guide"][l]["len"] for l in pts})
            J = d["figure_joints"]; dr = ImageDraw.Draw(im)
            for l in ("legA", "legB"):
                x, y = J[l]["end"]; dr.rectangle((x - 6, y - 6, x + 6, y + 6), outline=(255, 150, 0), width=3)
            lab = {"3d": f"3D stance (one angle {d['angles']['L']} deg, 3D direction)",
                   "pinned": f"pinned (ankles on the figure's, turn {d['turn_deg']['legA']}/{d['turn_deg']['legB']} deg)"}[st]
            cells.append(_lab(im.crop(bx), f"{b} {lab}\norange squares: the figure's ankles"))
        rows.append(_row([c.resize((c.width * 2 // 3, c.height * 2 // 3), Image.LANCZOS) for c in cells]))
    _col(rows).save(out / "stance.png")


def summary_sheets(res, view):
    out = out_dir(); raw = out / "raw"; full = []
    for b in BUILDS:
        d = res.get(b, {}).get(f"{view}_{CHOSEN}")
        if not d or "pick" not in d:
            continue
        bx = figbox(d)
        ims = [(f"{b} {view} original", Image.open(d["figure"]).convert("RGB")),
               (f"{b} {view} now ({d['pick']})", Image.open(raw / f"{b}_{view}_{CHOSEN}_{d['pick']}.png").convert("RGB"))]
        full.append(_row([_lab(im.crop(bx).resize(((bx[2] - bx[0]) // 2, (bx[3] - bx[1]) // 2), Image.LANCZOS), t)
                          for t, im in ims]))
    if full:
        half = (len(full) + 1) // 2
        _row([_col(full[:half]), _col(full[half:])]).save(out / f"summary_{view}.png")


def legs_sheet(res):
    out = out_dir(); raw = out / "raw"; legs = []
    for b in BUILDS:
        d = res.get(b, {}).get(f"front_{CHOSEN}")
        if not d or "pick" not in d:
            continue
        lb = legbox(d)
        ims = [(f"{b} original", Image.open(d["figure"]).convert("RGB")),
               (f"{b} test 2", Image.open(config.data_dir() / TEST2 / "raw" / f"{b}_d65_s1.png").convert("RGB")),
               (f"{b} now", Image.open(raw / f"{b}_front_{CHOSEN}_{d['pick']}.png").convert("RGB"))]
        legs.append(_row([_lab(im.crop(lb).resize(((lb[2] - lb[0]) * 3 // 2, (lb[3] - lb[1]) * 3 // 2), Image.LANCZOS), t)
                          for t, im in ims]))
    if not legs:
        return
    half = (len(legs) + 1) // 2
    _row([_col(legs[:half]), _col(legs[half:])]).save(out / "legs_x2.png")


def pairs_sheet(res):
    """Each build: new front | new back (half size), then both feet enlarged x2."""
    out = out_dir(); raw = out / "raw"; rows = []
    for b in BUILDS:
        f, k = res.get(b, {}).get(f"front_{CHOSEN}"), res.get(b, {}).get(f"back_{CHOSEN}")
        if not f or not k or "pick" not in f or "pick" not in k:
            continue
        cells = []
        for d, v in ((f, "front"), (k, "back")):
            im = Image.open(raw / f"{b}_{v}_{CHOSEN}_{d['pick']}.png").convert("RGB"); bx = figbox(d)
            cells.append(_lab(im.crop(bx).resize(((bx[2] - bx[0]) * 2 // 5, (bx[3] - bx[1]) * 2 // 5), Image.LANCZOS), f"{b} new {v}"))
        for d, v in ((f, "front"), (k, "back")):
            im = Image.open(raw / f"{b}_{v}_{CHOSEN}_{d['pick']}.png").convert("RGB")
            J = d["figure_joints"]; ys = [J[l]["end"][1] for l in ("legA", "legB")]
            xs = [J[l][q][0] for l in ("legA", "legB") for q in ("end", "tip")]
            fb = (int(min(xs) - 80), int(min(ys) - 50), int(max(xs) + 80), int(max(d["ground"], d["guide_box_bottom"]) + 15))
            c = im.crop(fb); c = c.resize((c.width * 2, c.height * 2), Image.LANCZOS)
            cells.append(_lab(c, f"{v} feet x2"))
        rows.append(_row(cells))
    if rows:
        _col(rows).save(out / "pairs.png")


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True, help="a checkout of main (the cut side runs with it)")
    ap.add_argument("--builds", nargs="+", default=["human.male", "elf.female"])
    ap.add_argument("--views", nargs="+", default=["front"])
    ap.add_argument("--stance", nargs="+", default=["pinned"])
    ap.add_argument("--denoise", type=float, default=0.65)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--no-flux", action="store_true")
    ap.add_argument("--like", action="store_true", help="the likeness try for builds in LIKE (key suffix _like)")
    ap.add_argument("--sheets", action="store_true")
    ap.add_argument("--el", type=float, help="the render camera's elevation (default 10, the puppet's)")
    ap.add_argument("--tag", default="", help="a suffix for this try's files and results key")
    ap.add_argument("--stance-builds", nargs="*", default=["human.male", "elf.female"])
    a = ap.parse_args(argv)
    if a.el is not None:
        for v in CAMS:
            CAMS[v] = (CAMS[v][0], a.el)
    out = out_dir(); (out / "raw").mkdir(parents=True, exist_ok=True)
    prompts = json.loads((out / "raw" / "prompts.json").read_text(encoding="utf-8"))
    rf = out / "results.json"
    res = json.loads(rf.read_text(encoding="utf-8")) if rf.exists() else {}
    for b in a.builds:
        for v in a.views:
            for st in a.stance:
                print(b, v, st, flush=True)
                angles = foot = shorts_on = None
                if v == "back":   # the same 3D stance as the front: the front's angles
                    fr = res.get(b, {}).get(f"front_{st}{a.tag}")
                    angles, foot = (fr["angles"], fr.get("foot")) if fr else (None, None)
                    shorts_on = fr["shorts"]["on"] if fr else None
                    if angles is None:
                        raise SystemExit(f"run the front of {b} ({st}) first")
                B = run_view(b, a.main, prompts, v, st, not a.no_flux, a.denoise, a.seeds, a.like, angles, a.tag, foot, shorts_on)
                k = f"{v}_{st}{a.tag}"
                kept = dict(res.get(b, {}).get(k, {}).get("runs", {}))
                B["doc"]["runs"] = {**kept, **B["doc"]["runs"]}
                if a.like and "pick" in B["doc"]:
                    B["doc"]["like_pick"] = B["doc"]["pick"]
                    prev = res.get(b, {}).get(k, {}).get("pick")
                    if prev:
                        B["doc"]["pick"] = prev     # the plain run stays the pick unless chosen by hand
                res.setdefault(b, {})[k] = B["doc"]
                rf.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    if a.sheets:
        for b in BUILDS:
            if res.get(b, {}).get(f"front_{CHOSEN}", {}).get("pick"):
                length_sheet(res, b)
        stance_sheet(res, [b for b in a.stance_builds if b in res])
        summary_sheets(res, "front"); summary_sheets(res, "back")
        legs_sheet(res); pairs_sheet(res)
    print("images used this run:", USED["images"])


if __name__ == "__main__":
    main()
