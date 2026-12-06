"""Turn the legs (A11.19): a figure's legs redrawn turned to the view, knees and feet pointing the way the chest faces,
as new candidates beside the approved figure front and back. The generator draws the legs nearly frontal, so a cut
puppet's knee seems to bend sideways; this runs before the joint check.

How (from the `legs-proto` prototype, pass 3):
  1. the cut of the approved figure (puppet_cut: its kept proposal, Eric's saved joints if any) gives each leg's own
     pixels and its hip / knee / ankle / toe
  2. a MakeHuman body's legs (blender/legs_mpfb.py, exported once to blender/assets/legs_mpfb.blend) stand in a
     three-quarter stance (one turn-out for both legs: the "3D stance") and are rendered from the puppet's camera, 28 deg
     up (the figures draw their feet as seen from about 30); the 3D foot is sized to the figure's feet
  3. each leg is fitted by its own hip and its own hip -> ankle length (a leg keeps its length; the feet stand where
     the 3D camera puts them, on a ground plane, not on the old ground line), widened to the figure's leg widths, toon
     shaded in the figure's tones; shorts are carried down the thigh to the original hem
  4. the figure's legs are replaced by that guide and FLUX repaints only the legs (masked img2img, the figure as the
     reference, denoise 0.65; for bulky builds 0.58 with the leg crop as a 2nd reference, LIKE); FLUX's pixels are taken
     a bit wider than the mask; loose strokes are cleaned
  5. a result that snaps back to the old legs (it covers more of where only the old legs were than of where only the
     guide is) is rejected and the next seed tried
  6. the approved back's legs are turned the same way: the same stance and foot seen from the back camera, and the
     front's shorts decision

    turn_legs(build, seeds=2, seed=1)   job "race_legs": front twins, then back twins, as new candidates (meta `legs`)
    make_guide(build, view, rgb, C, stance)   steps 2-3 + the init and mask: the one step a test replaces
    carry_joints(build, view)           job "race_legs_joints": an approved twin gets its original's saved joints, the
                                        legs' taken from the guide (queued by character.approve_mannequin)

Nothing is approved or replaced here. Imports races / comfy / figure_check at the top and the cut's modules
(puppet_cut, puppet_template, puppet_paint) inside the functions, so it sits after puppet_cut in the import order.
"""
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from hdart.core import comfy, config, jobs
from hdart.imaging import imageops
from hdart.tools.character import figure_check, races, rig, workshop as ws

CAMS = {"front": (35.0, 28.0), "back": (215.0, 28.0)}   # the render camera: the puppet's azimuths, 28 deg up
LEGS = ("legA", "legB")
LEG_PARTS = ("upper", "lower", "hand")   # the cut's leg parts (the foot is a leg's "hand")
FOOT = 1.45            # the 3D foot's first scale; then sized to the figure's feet (foot_ratio)
GIRTH = (0.85, 1.8)    # the 2D widening across each leg's axis may go this far to reach the figure's leg widths
RAMP = (0.72, 0.97)    # ... and fades out between these fractions of hip -> ankle, so the foot keeps the 3D's shape
GFR = (0.42, 0.55, 0.7)   # where the girth is measured (fractions of hip -> ankle): below a shorts hem, above the ankle
SS = 4                 # supersampling of the toon pass (lines drawn at SS x, then box-filtered)
LIGHT = np.array([-0.35, 0.55, 0.76])   # camera space (x right, y up, z to the viewer): from the upper left, in front
DENOISE = 0.65
LEG_SENT = {"front": ("Both legs turned with the body in the same three-quarter view as the chest: knees and feet "
                      "pointing down and to the left, feet parallel, both feet seen from the front-left, the near foot "
                      "lower in the picture than the far foot, the legs drawn exactly where the guide shows them."),
            "back": ("Seen from behind, both legs turned with the body in the same three-quarter back view as the back: "
                     "the backs of the knees and calves showing, heels toward the viewer, feet pointing up and to the "
                     "right, feet parallel, the near foot lower in the picture than the far foot, the legs drawn "
                     "exactly where the guide shows them.")}
SHORTS_SENT = " Grey shorts covering the upper thighs down to a hem above the knees, bare legs below the hem."
# likeness for bulky builds: the original's leg crop as a 2nd reference, a lower denoise, body wording
LIKE = {"halforc.male": dict(denoise=0.58, phrase=" Thick powerful legs with bulging defined thigh and calf muscles, "
                                                   "muscle lines drawn as in the reference.")}
BG = 255
KEEP_GROW = 26         # px round the guide's legs where FLUX may still draw
HIP_REFILL = 48        # px from the torso part where the blanked hip disc's cloth is put back (make_init)
EXTRA_TRIES = 1        # seeds tried past `seeds` when some were rejected (snap-back)
TO_CUT = {"hip": "pivot", "knee": "mid", "ankle": "end", "toe": "tip"}   # guide point -> the cut's leg joint


# ----------------------------------------------------------------------------- small image helpers
def _dil(m, r):
    """Dilate a bool mask by about r px (octagon: alternating cross and square steps)."""
    m = m.copy()
    for i in range(int(round(r))):
        if i % 2:
            m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(3))) > 0
        else:
            m = imageops.grow_cross(m, 1)
    return m


def _ero(m, r):
    return ~_dil(~m, r)


def _run_width(mask, p, dirn, reach=150.0, step=0.5):
    """Length of the run of `mask` through point p along dirn (px)."""
    s = np.arange(-reach, reach + step, step)
    q = p[None] + s[:, None] * dirn[None]
    x, y = np.round(q[:, 0]).astype(int), np.round(q[:, 1]).astype(int)
    ok = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
    on = np.zeros(len(s), bool); on[ok] = mask[y[ok], x[ok]]
    i0 = int(np.argmin(np.abs(s)))
    if not on[i0]:
        idx = np.nonzero(on)[0]
        if not len(idx):
            return 0.0
        i0 = idx[np.argmin(np.abs(idx - i0))]
    a = b = i0
    while a > 0 and on[a - 1]:
        a -= 1
    while b < len(s) - 1 and on[b + 1]:
        b += 1
    return float((b - a + 1) * step)


def foreground(rgb):
    return rgb.astype(int).min(-1) < 236


def _reconstruct(seed, within):
    """The parts of `within` connected (8 neighbours) to `seed`."""
    cur = seed & within
    while True:
        nxt = _dil(cur, 1) & within
        if nxt.sum() == cur.sum():
            return nxt
        cur = nxt


def _share(a, b):
    return round(float((a & b).sum() / max(1, b.sum())), 3)


# ----------------------------------------------------------------------------- the cut side (puppet_cut)
def height_of(build: str) -> float:
    """The race's height (races.json; 1 = the Template figure's)."""
    return float(races.races_doc()["races"][build.split(".", 1)[0]].get("height", 1.0))


def placed(path, view: str, height: float) -> tuple:
    """(crop in the file's px, box on the paint canvas) where puppet_cut places the figure of a file."""
    from hdart.tools.character import puppet_cut as pc, puppet_template as pt
    spec = pt.load()
    crop, box, _ = pc.placement(Image.open(path), pc.figure_box(pt.render(spec, view, rig.S), spec["views"][view]["order"]),
                                height)
    return tuple(int(v) for v in crop), tuple(int(v) for v in box)


def file_px(p, crop, box):
    """A rig px point -> the figure file's px (the inverse of the placement)."""
    kx, ky = (crop[2] - crop[0]) / (box[2] - box[0]), (crop[3] - crop[1]) / (box[3] - box[1])
    return [crop[0] + (p[0] * rig.S - box[0]) * kx, crop[1] + (p[1] * rig.S - box[1]) * ky]


def rig_px(q, crop, box):
    """A figure file's px point -> rig px on the canvas as puppet_cut places that file."""
    kx, ky = (box[2] - box[0]) / (crop[2] - crop[0]), (box[3] - box[1]) / (crop[3] - crop[1])
    return [round((box[0] + (q[0] - crop[0]) * kx) / rig.S, 2), round((box[1] + (q[1] - crop[1]) * ky) / rig.S, 2)]


def _to_file(mask, crop, box, size):
    """A canvas-px bool mask -> file px."""
    sub = Image.fromarray((mask[box[1]:box[3], box[0]:box[2]] * 255).astype(np.uint8))
    sub = np.asarray(sub.resize((crop[2] - crop[0], crop[3] - crop[1]), Image.BILINEAR)) > 127
    out = np.zeros(size[::-1], bool); out[crop[1]:crop[3], crop[0]:crop[2]] = sub
    return out


def figure_cut(build: str, view: str, file: str) -> dict:
    """The cut of a figure file as the joint check left it (its kept proposal, fitted now when there is none; Eric's
    saved joints for that file if any): {"masks": {"legA.upper", ..., "torso": bool, file px}, "joints": {legA / legB:
    {pivot, mid, end, tip}, pelvis, crotch: file px}, "placed": {crop, box}, "saved": bool}."""
    from hdart.tools.character import puppet_cut as pc, puppet_template as pt
    spec = pt.load(); h = height_of(build); path = ws.ai_dir() / file
    e = ws.load_state()["builds"].get(build, {}).get("cut_joints", {}).get(file)
    J = e["joints"] if e and e.get("view") == view else None
    c, p = pc.view_cut(spec, view, path, h)
    if J:
        c, p = pc.view_cut(spec, view, path, h, J, p)
    crop, box = tuple(p["placed"]["crop"]), tuple(p["placed"]["box"])
    size = Image.open(path).size
    masks = {f"{leg}.{k}": _to_file(c.own[f"{leg}.{k}"], crop, box, size) for leg in LEGS for k in LEG_PARTS}
    masks["torso"] = _to_file(c.own["torso"], crop, box, size)
    jr = pc.joints_of(c.V)
    joints = {leg: {k: file_px(jr[leg][k], crop, box) for k in ("pivot", "mid", "end", "tip")} for leg in LEGS}
    joints.update({k: file_px(jr[k], crop, box) for k in ("pelvis", "crotch")})
    return {"masks": masks, "joints": joints, "placed": {"crop": list(crop), "box": list(box)}, "saved": bool(J)}


# ----------------------------------------------------------------------------- colours
def _tones(px):
    px = px.astype(float)
    lum = px @ [0.299, 0.587, 0.114]; o = np.argsort(lum); px = px[o]; n = len(px)
    return dict(shadow=np.median(px[int(n * 0.12): max(2, int(n * 0.38))], 0).round().tolist(),
                lit=np.median(px[int(n * 0.55): int(n * 0.92)], 0).round().tolist(),
                hl=np.median(px[int(n * 0.96):], 0).round().tolist(), med=np.median(px, 0))


def colours(rgb, m):
    """Skin (lit / shadow / hl) from the lower legs, the line colour and width from the legs' outline."""
    from hdart.tools.character import puppet_paint as ppaint
    lower = m["legA.lower"] | m["legB.lower"]
    legs = lower | m["legA.upper"] | m["legB.upper"]
    t = _tones(rgb[imageops.erode_cross(lower, 6)]); med = t.pop("med")
    lw = ppaint.line_width(legs, rgb.astype(int), med, most=8)
    ring = legs & ~imageops.erode_cross(legs, max(1, lw))
    dark = ring & (rgb.astype(int).sum(-1) < 0.55 * med.sum())
    line = np.median(rgb[dark].astype(float), 0) if dark.any() else np.array([30, 30, 30.0])
    return dict(t, line=line.round().tolist(), lw=int(max(2, lw)))


def _cloth_mask(rgb):
    f = rgb.astype(float); mx, mn = f.max(-1), f.min(-1)
    lum = f @ [0.299, 0.587, 0.114]
    return ((mx - mn) / np.maximum(mx, 1) < 0.13) & (lum > 55) & (lum < 215)


def cloth(rgb, m, J):
    """Shorts on the thighs: per leg the hem as a fraction of hip -> ankle (97th percentile of the cloth pixels below
    the hip near the leg's axis), and the cloth's tones. `on` when both hems reach below 0.1 of the leg (boxer briefs;
    briefs stay with the pelvis)."""
    cm = _cloth_mask(rgb) & imageops.erode_cross(m["torso"] | m["legA.upper"] | m["legB.upper"], 3)
    out = dict(hem={}, px={})
    ys, xs = np.nonzero(cm)
    for leg in LEGS:
        P, E = np.array(J[leg]["pivot"]), np.array(J[leg]["end"]); ax = E - P; L = np.linalg.norm(ax); ax /= L
        d = np.c_[xs, ys] - P; t = d @ ax / L; u = np.abs(d @ np.array([-ax[1], ax[0]])) / L
        sel = (t > 0) & (u < 0.22)
        out["px"][leg] = int(sel.sum())
        out["hem"][leg] = round(float(np.percentile(t[sel], 97)), 3) if sel.sum() > 300 else 0.0
    out["on"] = bool(min(out["hem"].values()) > 0.1)
    if cm.sum() > 200:
        t = _tones(rgb[cm]); t.pop("med"); out["cols"] = t
    return out


# ----------------------------------------------------------------------------- the 3D guide (Blender)
BODY = {"human.male": dict(gender=1.0, muscle=0.7, weight=0.5), "human.female": dict(gender=0.0, muscle=0.5, weight=0.5),
        "elf.male": dict(gender=1.0, muscle=0.5, weight=0.35), "elf.female": dict(gender=0.0, muscle=0.4, weight=0.35),
        "halforc.male": dict(gender=1.0, muscle=0.95, weight=0.75), "halforc.female": dict(gender=0.0, muscle=0.8, weight=0.6)}
TARGETS = {"measure-thigh-circ-incr": 1.0, "measure-calf-circ-incr": 1.0, "measure-knee-circ-incr": 0.6,
           "upperlegs-height-decr": 1.0, "lowerlegs-height-decr": 1.0}


def body_of(build: str) -> dict:
    """MakeHuman macros for a build: its own, else by sex (a new race until it gets its own body)."""
    sex = build.split(".", 1)[1]
    return BODY.get(build) or BODY["human." + sex]


def blender_jobs(jobs_: list, out: Path) -> dict:
    """Run blender/legs_mpfb.py on jobs; {name: info}. Plain errors when Blender fails."""
    out.mkdir(parents=True, exist_ok=True)
    jf = out / "jobs.json"
    jf.write_text(json.dumps(dict(out=str(out), res=1024, ortho=1.25, jobs=jobs_)), encoding="utf-8")
    r = subprocess.run([config.blender(), "-b", "-P", str(config.ROOT / "blender" / "legs_mpfb.py"), "--", "--jobs",
                        str(jf)], capture_output=True, text=True)
    missing = [j["name"] for j in jobs_ if not (out / f"{j['name']}.json").exists()]
    if r.returncode or missing:
        tail = (r.stdout[-1500:] + r.stderr[-1500:]).strip()
        hint = next((ln for ln in tail.splitlines() if "[legs]" in ln and "MPFB" in ln), "")
        raise RuntimeError(f"Blender could not make the leg guide{': ' + hint if hint else ''}\n{tail[-2000:]}")
    return {j["name"]: json.loads((out / f"{j['name']}.json").read_text(encoding="utf-8")) for j in jobs_}


def _job(build, view, name, foot, angles=None, ankle_dx=None, stance_only=False):
    az, el = CAMS[view]
    j = dict(name=name, body=build if build in BODY else "", macros=body_of(build), targets=TARGETS, foot=foot, az=az,
             el=el)
    if angles:
        j["angles"] = angles
    else:
        j["ankle_dx"] = ankle_dx
    if stance_only:
        j["stance_only"] = True
    return j


def _passes(out: Path, name: str, info: dict) -> dict:
    R = {}
    for side in "LR":
        n = np.asarray(Image.open(out / f"{name}.{side}_n.png").convert("RGBA")).astype(np.float32) / 255
        z = np.asarray(Image.open(out / f"{name}.{side}_z.png")).astype(np.float32)
        z = z / (65535.0 if z.max() > 255 else 255.0)
        R[side] = (n[..., 3] > 0.5, n[..., :3] * 2 - 1, info["z_lo"] + z * info["z_span"])
    return R


def figure_stance(J, smap):
    """Screen dx / dy of hip -> ankle per body leg (the figure's stance)."""
    out = {}
    for leg, side in smap.items():
        p, e = np.array(J[leg]["pivot"]), np.array(J[leg]["end"])
        out[side] = round(float((e[0] - p[0]) / (e[1] - p[1])), 4)
    return out


def side_map(info, J):
    """Which body leg (L / R) is which figure leg: by the hips' screen x order."""
    gs = sorted("LR", key=lambda s: info["legs"][s]["pts"]["hip"][0])
    fl = sorted(LEGS, key=lambda leg: J[leg]["pivot"][0])
    return dict(zip(fl, gs))


def _widths(mask, a, b, fr):
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    t = (b - a) / np.linalg.norm(b - a); n = np.array([-t[1], t[0]])
    return np.array([_run_width(mask, a + (b - a) * f, n) for f in fr])


class LegMap:
    """Render px -> figure px for one leg. In the leg's own frame (t along the render's hip -> ankle, u across) the
    leg is widened by g(t) (g on the thigh and calf, fading to 1 at the ankle: the foot keeps the 3D's shape), scaled
    by k = the figure's hip -> ankle length over the render's (the 3D direction kept) and moved so the hip sits on the
    figure's hip pivot."""

    def __init__(self, h, a, P, E, g):
        self.h, self.P = np.asarray(h, float)[:2], np.asarray(P, float)[:2]
        vg = np.asarray(a, float)[:2] - self.h; vf = np.asarray(E, float)[:2] - self.P
        self.Lg, self.Lf = float(np.linalg.norm(vg)), float(np.linalg.norm(vf))
        self.ax = vg / self.Lg; self.n = np.array([-self.ax[1], self.ax[0]])
        self.k = self.Lf / self.Lg; self.g = g

    def gt(self, t):
        r = np.clip((t / self.Lg - RAMP[0]) / (RAMP[1] - RAMP[0]), 0, 1)
        return self.g + (1 - self.g) * r

    def t_of(self, p):
        return (np.asarray(p, float)[..., :2] - self.h) @ self.ax

    def fwd(self, p):
        d = np.asarray(p, float)[..., :2] - self.h; t = d @ self.ax; u = d @ self.n
        return self.P + self.k * (t[..., None] * self.ax + (u * self.gt(t))[..., None] * self.n)

    def inv(self, q):
        d = (np.asarray(q, float) - self.P) / self.k; t = d @ self.ax; u = (d @ self.n) / self.gt(t)
        return self.h + t[..., None] * self.ax + u[..., None] * self.n


def fit(info, J, R, legmask, smap):
    """Each leg: hip on the figure's hip pivot, the figure's own hip -> ankle length (the far leg stays as short as
    the figure draws it). One girth g for both legs: the figure's thigh and calf widths over the scaled guide's,
    clipped to GIRTH. Returns ({leg: LegMap}, g)."""
    P = info["legs"]; ratios = []
    for leg, side in smap.items():
        p = P[side]["pts"]; f = J[leg]
        k = np.linalg.norm(np.subtract(f["end"], f["pivot"])) / np.linalg.norm(np.subtract(p["ankle"][:2], p["hip"][:2]))
        wf = _widths(legmask[leg], f["pivot"], f["end"], GFR)
        wg = _widths(R[side][0], p["hip"], p["ankle"], GFR) * k
        ok = (wf > 0) & (wg > 0)
        ratios += list(wf[ok] / wg[ok])
    g = float(np.clip(np.median(ratios), *GIRTH)) if ratios else 1.0
    return {leg: LegMap(P[side]["pts"]["hip"], P[side]["pts"]["ankle"], J[leg]["pivot"], J[leg]["end"], g)
            for leg, side in smap.items()}, g


def foot_ratio(info, R, LM, smap, J, mk):
    """The figure's feet over the guide's: per leg the 98th percentile of the foot's pixels' distance from the ankle."""
    fr, gr = [], []
    for leg, side in smap.items():
        E = np.array(J[leg]["end"], float)
        ys, xs = np.nonzero(mk[f"{leg}.hand"])
        if not len(xs):
            continue
        fr.append(float(np.percentile(np.hypot(xs - E[0], ys - E[1]), 98)))
        ys, xs = np.nonzero(R[side][0]); p = np.c_[xs, ys].astype(float)
        sel = LM[leg].t_of(p) > LM[leg].Lg * 0.97
        a = LM[leg].fwd(info["legs"][side]["pts"]["ankle"])
        gr.append(float(np.percentile(np.hypot(*(LM[leg].fwd(p[sel]) - a).T), 98)) if sel.any() else 1.0)
    return float(np.mean(fr) / np.mean(gr)) if fr else 1.0


def _shade(mask, N, Z, cols, lw_ss, inner_ss):
    """Toon: 2 skin levels and a highlight by N . LIGHT, a silhouette line inside the edge, thinner lines at depth steps
    and creases."""
    d = N @ (LIGHT / np.linalg.norm(LIGHT))
    img = np.zeros(mask.shape + (4,), np.float32)
    lit, sh, hl, line = (np.array(cols[k], np.float32) for k in ("lit", "shadow", "hl", "line"))
    img[..., :3] = np.where((d > 0.08)[..., None], lit, sh)
    img[..., :3] = np.where((d > 0.86)[..., None], hl, img[..., :3])
    img[..., 3] = mask * 255
    edge = mask & ~_ero(mask, lw_ss)
    Zm = np.where(mask, Z, np.inf)
    st = np.zeros_like(mask)
    with np.errstate(invalid="ignore"):   # inf - inf outside the leg: no step there
        for ax in (0, 1):
            for sgn in (1, -1):
                nb = np.roll(Zm, sgn, ax)
                st |= mask & np.isfinite(nb) & (Zm - nb > 0.035)
    cr = np.zeros_like(mask)
    k = max(1, SS // 2)
    for ax in (0, 1):
        nb = np.roll(N, k, ax); nm = np.roll(mask, k, ax)
        cr |= mask & nm & ((N * nb).sum(-1) < 0.35)
    img[edge | (_dil(st | cr, inner_ss) & mask), :3] = line
    return img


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
        img = np.where((t < hem)[..., None], _shade(M, NN, ZZ, dict(cols, **cc), lw_ss, in_ss), img)
        img[M & (np.abs(t - hem) * Lm.Lf * SS < 0.5 * lw_ss), :3] = np.array(cols["line"], np.float32)
    small = Image.fromarray(img.clip(0, 255).astype(np.uint8)).resize((x1 - x0, y1 - y0), Image.BOX)
    cv = Image.new("RGBA", size); cv.paste(small, (int(x0), int(y0)))
    return np.asarray(cv)


def make_init(rgb, m, layers, order, grow=10, blur=4):
    """The figure with its legs taken out below the hip crease (white), the toon legs in (far, then near), the
    figure's torso part back on top. Returns (init, soft mask for FLUX, wide mask for the composite, old legs, new legs,
    torso)."""
    torso = _dil(~_dil(~m["torso"], 4), 4) & m["torso"]
    old = np.any([m[f"{leg}.{k}"] for leg in LEGS for k in LEG_PARTS], 0)
    old = _dil(old, 6) & (rgb.astype(int).min(-1) < 252) & ~torso
    init = rgb.copy(); init[old] = BG
    im = Image.fromarray(init).convert("RGBA")
    for k in order:
        im.alpha_composite(Image.fromarray(layers[k]))
    init = np.asarray(im.convert("RGB")).copy()
    init[torso] = rgb[torso]
    new = np.any([layers[leg][..., 3] > 0 for leg in LEGS], 0)
    # The near thigh owns its round disc at the hip, cloth included (A11.18): blanked above, the guide's thigh doesn't
    # fill its top, and FLUX keeps that white as white cloth. Put the figure's own cloth back there: cloth pixels left
    # blank, near the torso part and joined to its cloth (so no old leg comes back further down).
    cl = _cloth_mask(rgb)
    gap = old & ~new & _dil(torso, HIP_REFILL)
    refill = _reconstruct(cl & torso, cl & (torso | gap)) & gap
    refill |= _ero(_dil(refill | torso, 3), 3) & gap   # the cloth's own fold lines and specks inside it
    init[refill] = rgb[refill]
    core = (old | new) & ~torso

    def soft(r):
        return np.asarray(Image.fromarray((_dil(core, r) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur))) / 255.0
    mask = np.maximum(soft(grow), core.astype(float))
    wide = np.maximum(soft(grow + 12), mask)   # FLUX draws a heel or a calf a few px past the mask: take it
    return init, mask.astype(np.float32), wide.astype(np.float32), old, new, torso


def make_guide(build: str, view: str, rgb: np.ndarray, C: dict, stance: dict | None = None) -> dict:
    """The 3D guide fitted to a figure, and the init and mask FLUX repaints: steps 2-3 (Blender, CPU). `C` is
    figure_cut's; `stance` (the back): the front's {"angles", "foot", "shorts"}; None (the front): found here (each
    thigh turned until its ankle sits where the figure's does, then one mean turn-out for both legs). Returns {"init"
    (H x W x 3 uint8), "mask" / "wide" (float 0..1), "old" / "new" / "torso" (bool), "joints" ({leg: {hip, knee, ankle,
    toe: [x, y]}}, file px), "stance" ({"angles", "foot", "shorts", "elevation"}), "notes"}. Tests replace this."""
    t0 = time.time()
    J, mk = C["joints"], C["masks"]
    H, Wd = rgb.shape[:2]
    cols = colours(rgb, mk)
    legmask = {leg: np.any([mk[f"{leg}.{k}"] for k in LEG_PARTS], 0) for leg in LEGS}
    out = Path(tempfile.mkdtemp(prefix="hdart_legs_"))
    key = build.replace(".", "_")
    if stance is None:
        smap0 = {"legA": "R", "legB": "L"}   # az 35 (from the figure's left): image left = the body's right
        st = blender_jobs([_job(build, view, f"{key}_stance", FOOT, ankle_dx=figure_stance(J, smap0), stance_only=True)],
                          out)[f"{key}_stance"]
        a = round(float(np.mean([st["legs"][s]["angle"] for s in "LR"])), 2)
        angles, foot, fixed = {"L": a, "R": a}, FOOT, False
    else:
        angles, foot, fixed = stance["angles"], float(stance["foot"]), True
    for i in range(2):   # the 3D foot sized to the figure's feet (one scale for both, as one body)
        name = f"{key}_{view}_f{int(round(foot * 100))}"
        info = blender_jobs([_job(build, view, name, foot, angles=angles)], out)[name]
        R = _passes(out, name, info)
        smap = side_map(info, J)
        LM, girth = fit(info, J, R, legmask, smap)
        sf = foot_ratio(info, R, LM, smap, J, mk)
        if fixed or i or abs(sf - 1) < 0.06:
            break
        foot = round(FOOT * float(np.clip(sf, 0.7, 1.7)), 2)
    sh = cloth(rgb, mk, J)
    if stance is not None:   # the back wears what the front wears (from behind, briefs reach down the buttocks)
        sh["on"] = bool(stance.get("shorts"))
    layers = {leg: toon_leg(R[side], LM[leg], cols, (Wd, H), info["res"],
                            shorts=(sh["hem"][leg], sh.get("cols")) if sh["on"] else None) for leg, side in smap.items()}
    depth = {leg: info["legs"][side]["pts"]["hip"][2] for leg, side in smap.items()}
    order = tuple(sorted(LEGS, key=lambda leg: -depth[leg]))   # the far leg first
    init, mask, wide, old, new, torso = make_init(rgb, mk, layers, order)
    gp = {leg: {k: [round(float(v), 1) for v in LM[leg].fwd(info["legs"][side]["pts"][k])] for k in TO_CUT}
          for leg, side in smap.items()}
    return {"init": init, "mask": mask, "wide": wide, "old": old, "new": new, "torso": torso, "joints": gp,
            "stance": {"angles": angles, "foot": foot, "shorts": sh["on"], "elevation": CAMS[view][1]},
            "notes": {"girth": round(girth, 3), "side_map": smap, "colours": cols, "hem": sh["hem"],
                      "scale": {leg: round(LM[leg].k, 4) for leg in LM}, "source": info.get("source"),
                      "seconds": round(time.time() - t0, 1)}}


# ----------------------------------------------------------------------------- FLUX, composite, reject
def composite(rgb, init, out, mask, keep, new, torso):
    """FLUX's pixels inside the mask (soft, blended with the init), the original outside; `keep`: where FLUX may draw
    at all (the guide's legs and the pelvis, grown). Then loose strokes go: a piece not joined to the figure, a stroke
    in the band outside the guide's silhouette that doesn't touch the figure inside that band's edge, or a small dark
    dash (< 400 px) not joined to the figure by dark px. Returns (image, loose px removed)."""
    o = np.asarray(out).astype(np.float32); m = (mask * keep)[..., None]
    res = np.where(m > 0, np.round(o * m + init.astype(np.float32) * (1 - m)), init).astype(np.uint8)
    fg = foreground(res)
    loose = fg & ~imageops.components(fg, 1500) & (mask > 0)
    band = (mask > 0) & ~_dil(new, 3) & ~_dil(torso, 3)
    strict = res.astype(np.float32) @ np.float32([0.299, 0.587, 0.114]) < 200   # by luminance: pale skin's blue
    # channel dips under 200, and by the darkest channel its lit patches read as dark dashes (white specks on elf legs)
    inb = strict & band
    attached = _reconstruct(_dil(strict & ~band, 1) & inb, inb)
    loose |= _dil(inb & ~attached, 2) & fg & band
    inm = strict & (mask > 0) & ~_dil(torso, 3)
    free = inm & ~_reconstruct(_dil(strict & ~inm, 1) & inm, inm)
    loose |= _dil(free & ~imageops.components(free, 400), 2) & fg & (mask > 0)
    res[loose] = BG
    res[mask <= 0] = rgb[mask <= 0]
    return res, int(loose.sum())


def snap_back(rgb, comp, old, new) -> dict:
    """Did FLUX follow the guide? Below the hip crease, where the guide and the old legs differ: the share of the
    guide-only area the result covers and of the old-only area. `reject` when it covers more of the old legs' (it
    snapped back to them)."""
    fg, fg2 = foreground(rgb), foreground(comp)
    rows = np.nonzero((old | new).any(1))[0]
    region = np.zeros(fg.shape, bool)
    if len(rows):
        region[int(rows.min()):] = True
    newsil, oldsil = (new | (fg & ~old)) & region, fg & region
    G, O = newsil & ~oldsil, oldsil & ~newsil
    r = {"cover_guide_only": _share(fg2, G), "cover_old_only": _share(fg2, O)}
    r["reject"] = bool(r["cover_old_only"] > r["cover_guide_only"])
    return r


def prompt_for(build: str, view: str, look: str, shorts: bool) -> str:
    """The figure's own prompt (its look's), turned to the back for a back, with the legs' sentence."""
    race, sex = build.split(".", 1)
    p = races.race_prompt(race, sex, "front", look=look)
    if view == "back":
        p = p.replace("three-quarter view facing left", "three-quarter back view seen from behind, facing away to "
                      "the right, back of the bald head, no face visible").replace(" cleavage,", "")
    p += ". " + LEG_SENT[view] + (SHORTS_SENT if shorts else "")
    return p + (LIKE[build]["phrase"] if build in LIKE else "")


def _legref(rgb, joints, g):
    """The original's legs, cropped and padded square to 1024 (the 2nd reference for LIKE builds)."""
    xs = [joints[leg][k][0] for leg in LEGS for k in ("pivot", "end", "tip")]
    rows = np.nonzero((g["old"] | g["new"]).any(1))[0]
    cx = (min(xs) + max(xs)) / 2
    im = Image.fromarray(rgb).crop((int(cx - 210), int(rows.min() - 40), int(cx + 210), int(min(rgb.shape[0], rows.max() + 20))))
    s = max(im.size); sq = Image.new("RGB", (s, s), (255, 255, 255))
    sq.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return sq.resize((1024, 1024), Image.LANCZOS)


def turn_view(build: str, view: str, file: str, seeds: int, seed: int, stance: dict | None = None) -> dict:
    """One view: the cut of `file`, its guide, FLUX at seeds seed, seed + 1, ... until `seeds` results follow the
    guide (at most seeds + EXTRA_TRIES tries). Returns {"stance", "joints" (file px), "made": [(seed, image)],
    "tried": [{seed, reject, cover_guide_only, cover_old_only, loose_px}], "denoise", "notes"}."""
    path = ws.ai_dir() / file
    rgb = np.asarray(Image.open(path).convert("RGB"))
    C = figure_cut(build, view, file)
    g = make_guide(build, view, rgb, C, stance)
    like = LIKE.get(build)
    denoise = like["denoise"] if like else DENOISE
    look = ws.load_state()["builds"][build].get("front", {}).get("meta", {}).get(
        races.approved(ws.load_state(), build, "front"), {}).get("look", "")
    prompt = prompt_for(build, view, look, g["stance"]["shorts"])
    ref = Image.open(path).convert("RGB")
    refs = [ref] + ([_legref(rgb, C["joints"], g)] if like else [])
    keep = _dil(g["new"], KEEP_GROW) | _dil(g["torso"], 8)
    race, sex = build.split(".", 1)
    made, tried = [], []
    for k in range(max(1, int(seeds)) + EXTRA_TRIES):
        if len(made) >= seeds or (k >= seeds and not any(t["reject"] for t in tried)):
            break
        sd = seed + k
        out = comfy.img2img(Image.fromarray(g["init"]), prompt, seed=sd, denoise=denoise, refs=refs, mask=g["mask"],
                            prefix=f"hdart/race_{race}_{sex}_legs").convert("RGB")
        if out.size != ref.size:
            out = out.resize(ref.size, Image.LANCZOS)
        comp, nloose = composite(rgb, g["init"], out, g["wide"], keep, g["new"], g["torso"])
        r = {"seed": sd, **snap_back(rgb, comp, g["old"], g["new"]), "loose_px": nloose}
        tried.append(r)
        if not r["reject"]:
            made.append((sd, comp))
    return {"stance": g["stance"], "joints": g["joints"], "made": made, "tried": tried, "denoise": denoise,
            "notes": g["notes"], "cut_saved": C["saved"]}


def turn_legs(build: str, seeds: int = 2, seed: int = 1) -> dict:
    """Queue job "race_legs": for a build's approved front and approved back (both needed), up to `seeds` front twins
    with the legs turned to the view and, in the stance found on the front, as many back twins. Each twin is a new
    candidate in its cell (`<facing>_[<look>_]legs_s<seed>_<time>.png`), figure-checked, with meta: `from` (the
    original), the original's `look` / `ref`, `seed`, `legs` {of, stance, elevation, foot, denoise, tries, rejected
    (seeds that snapped back), joints (the guide's hip / knee / ankle / toe per leg as the cut's pivot / mid / end / tip,
    rig px on the canvas as puppet_cut places the twin), joints_px (file px), check}. Nothing is approved or replaced.
    Returns {"front": {...}, "back": {...}, "message"}: per view the twins made and the seeds tried."""
    race, _, sex = build.partition(".")
    if sex not in races.FIGURE_SEXES:
        raise ValueError(f"Turning the legs is for a male or female figure ('<race>.male' / '<race>.female'), not {build!r}.")
    s = ws.load_state()
    files = {v: races.approved(s, build, v) for v in ("front", "back")}
    for v, f in files.items():
        if not f or not (ws.ai_dir() / f).exists():
            raise ValueError(f"{build} needs an approved figure {v} first: the legs are turned on the approved pair.")
    h = height_of(build); res = {}; stance = None; msgs = []
    out_dir = ws.candidates_dir() / race / sex
    out_dir.mkdir(parents=True, exist_ok=True)
    for view in ("front", "back"):
        file = files[view]
        orig = s["builds"][build][view].get("meta", {}).get(file, {})
        look = orig.get("look", "")
        T = turn_view(build, view, file, seeds, seed, stance)
        if view == "front":
            stance = T["stance"]
        rejected = [t["seed"] for t in T["tried"] if t["reject"]]
        twins = []
        for sd, comp in T["made"]:
            dst = out_dir / f"{view}_{look + '_' if look else ''}legs_s{sd}_{int(time.time())}.png"
            while dst.exists():
                dst = dst.with_name(dst.stem + "b.png")
            Image.fromarray(comp).save(dst)
            crop, box = placed(dst, view, h)
            jr = {leg: {TO_CUT[k]: rig_px(q, crop, box) for k, q in pts.items()} for leg, pts in T["joints"].items()}
            chk = figure_check.cached([dst], config.data_dir() / "work" / "cache").get(str(dst)) or {}
            r_ = ws.rel(dst)
            twins.append(r_)
            meta = {"from": file, "seed": sd, **{x: orig[x] for x in ("look", "ref") if x in orig},
                    "legs": {"of": file, "stance": {"kind": "3d", "angles": T["stance"]["angles"]},
                             "elevation": T["stance"]["elevation"], "foot": T["stance"]["foot"],
                             "shorts": T["stance"]["shorts"], "denoise": T["denoise"], "tries": len(T["tried"]),
                             "rejected": rejected, "joints": jr, "joints_px": T["joints"],
                             "placed": {"crop": list(crop), "box": list(box)},
                             "check": {x: chk.get(x) for x in ("flag", "note")}}}
            with ws.edit_state() as st:   # merge: approvals may have happened while ComfyUI ran
                b = st["builds"][build].setdefault(view, {})
                b["candidates"] = [r_] + [c for c in b.get("candidates", []) if c != r_]
                b.setdefault("meta", {})[r_] = meta
        res[view] = {"of": file, "twins": twins, "tried": T["tried"], "rejected": rejected,
                     "stance": T["stance"], "notes": T["notes"]}
        if not twins:
            msgs.append(f"{view}: every seed snapped back to the old legs ({', '.join(map(str, rejected))}): no twin")
        else:
            msgs.append(f"{view}: {len(twins)} twin{'s' if len(twins) > 1 else ''}"
                        + (f" (seed {', '.join(map(str, rejected))} rejected: snapped back)" if rejected else ""))
    res["message"] = f"{race} · {sex} legs turned: " + "; ".join(msgs) + \
        (". Approve a front twin, then its back." if res["front"]["twins"] else ".")
    return res


# ----------------------------------------------------------------------------- the joints carried over
def carried_joints(build: str, view: str, s: dict | None = None) -> dict | None:
    """The joints an approved legs twin of a view should get, or None when it isn't a twin or its original has no
    saved joints: the original's saved joints (arms, neck, pelvis, crotch) moved from the original's placement to the
    twin's through the file's px (the same art pixels; the twin's figure box can differ by a few px), the legs' pivot /
    mid / end / tip from the guide's joints in the twin's meta. Rig px, joints_of's shape, kept on the rig canvas (a
    joint mapped past its edge would make save_joints refuse the lot)."""
    s = s or ws.load_state(); f = races.approved(s, build, view)
    m = s["builds"].get(build, {}).get(view, {}).get("meta", {}).get(f or "", {}).get("legs")
    if not m:
        return None
    e = s["builds"][build].get("cut_joints", {}).get(m["of"])
    if not e or e.get("view") != view:
        return None
    h = height_of(build)
    oc, ob = placed(ws.ai_dir() / m["of"], view, h)
    tc, tb = tuple(m["placed"]["crop"]), tuple(m["placed"]["box"])
    on = lambda q: [min(max(float(c), 0.0), float(rig.PX)) for c in q]
    move = lambda p: on(rig_px(file_px(p, oc, ob), tc, tb))
    J = {}
    for k, v in e["joints"].items():
        J[k] = {j: move(q) for j, q in v.items()} if isinstance(v, dict) else move(v)
    for leg, pts in m["joints"].items():
        J[leg] = {j: on(q) for j, q in pts.items()}
    return J


def carry_joints(build: str, view: str) -> dict:
    """Job "race_legs_joints": after a legs twin of `view` is approved, the twin gets its original's saved joints with
    the legs' from the guide (carried_joints), saved for the twin's file through puppet_cut.save_joints. The twin's
    fit runs first when it has no proposal yet (puppet_cut.propose, CPU, about 40 s a view). Returns {"view", "file",
    "carried": bool, "moved"} (carried False: not a twin, or its original had no saved joints, or another figure was
    approved while the fit ran: save_joints saves for whatever is approved then)."""
    from hdart.tools.character import puppet_cut as pc
    s = ws.load_state(); f = races.approved(s, build, view)   # one read: the file and its joints from the same state
    J = carried_joints(build, view, s)
    if J is None:
        return {"view": view, "file": f, "carried": False}
    pc.propose(build)
    if races.approved(ws.load_state(), build, view) != f:
        return {"view": view, "file": f, "carried": False, "note": "another figure was approved meanwhile: not saved"}
    e = pc.save_joints(build, view, J)
    return {"view": view, "file": f, "carried": True, "moved": e["moved"]}


@jobs.kind("race_legs")
def _job_race_legs(a):
    return turn_legs(a["build"], int(a.get("seeds", 2)), int(a.get("seed", 1)))


@jobs.kind("race_legs_joints", gpu=False)
def _job_race_legs_joints(a):
    return carry_joints(a["build"], a["view"])
