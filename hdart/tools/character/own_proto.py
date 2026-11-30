"""Prototype (A11.18), nothing imports it: torso against each upper arm decided by the figure's drawn lines.

Today (puppet_cut.labels + round_joints) a shoulder pixel goes to the nearest bone or the torso's fitted shape, and
round_joints then gives the torso the far arm's whole disc plus the arm's pixels behind the pivot and on the body's
side. Nothing reads the drawing, so the torso's colour runs over the far shoulder ball along an arc and a ragged line.

Here, per shoulder, starting from a Cut (view_cut on the kept proposal):
  1. lines     the figure's baked line pixels (dark against the brightest pixel near them: disc_colours' test)
  2. compete   one Dijkstra from two seed sets at once, the arm's (its upper bone past halfway, its forearm) and the
               torso's (the spine, torso pixels far from the arm), through torso + upper arm + forearm pixels only;
               a step costs 1 + W_LINE on a line pixel, so the fronts stop at a drawn contour and the border lands on
               it. A line with a way round it (shading, collarbone, straps) is not a border: a front just goes round.
  3. arc       where the drawing has no line between them (the top of the shoulder) the joint disc's rim, away from
               the bone (cos < ARC_COS), is a virtual line of W_ARC per px: the border falls back to the round joint
  4. owner     a line on the border goes to the part on top (the chest's contour over the far arm is the torso's,
               the near arm's contour over the chest is the arm's)
  5. joints    far arm (under the torso): keeps what the competition gives it, ball included; its hidden round cap
               under the torso is round_alpha's as today. Near arm (over): the disc as today, plus what the
               competition gives it beyond the disc. Hips, elbows, legs, head: as today.

    python -m hdart.tools.character.own_proto [build ...] [--views front,back] [--out DIR]
        -> per build <build>.png (shoulders x3: today | prototype | lines and border) and <build>_posed.png (walk 0,
           walk 0.5, both arms raised 70 deg: today above prototype), summary.png (every far shoulder), times.json
"""
import copy
import heapq
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from hdart.tools.character import puppet as pp, puppet_cut as pc, puppet_template as pt, rig

W_LINE = 60.0     # extra cost of stepping onto a drawn line pixel (per px)
W_ARC = 60.0      # extra cost of the virtual arc (the disc's rim away from the bone) where the drawing has no line
BEHIND_SEED = True   # the figure behind the pivot past the disc seeds the torso
FAR_GROW = 1.0    # a far arm's disc grows by this x the line width: out to the silhouette's edge, so the arm's own
                  # outline at the shoulder's top is inside its round end (outside it, it leaves a hole as it turns)
ARC_COS = 0.2     # the rim is a virtual line where cos(angle to the bone) is below this (behind and to the sides)
ARC_W = 1.0       # half-thickness of the virtual arc (canvas px)
BOX_K = 1.15      # the shoulder's working box: pivot +- this x the upper bone's length
SEED_T = (0.5, 0.95)   # arm seeds: this stretch of the upper bone (share of pivot -> elbow), on towards the pivot
SEED_MIN = 0.05        # until the first drawn line (or this) ...
SEED_W = 2.5      # ... within this many px of it
FAR_SEED = 0.8    # torso seeds: torso pixels at least this x the box's half-size from the pivot ...
OFF_BONE = 1.6    # ... and at least this many disc radii off the upper bone (today's torso strip on the arm isn't one)

OUT = Path(r"P:\Tools\art-pipeline\work\review\2026-11-30-a11-far-arm")
BUILDS = ("human.male", "human.female", "elf.male", "elf.female", "halforc.male", "halforc.female")
HIP_BUILDS = ("halforc.male", "human.female")


# ----------------------------------------------------------------------------- the rule

def line_mask(rgb: np.ndarray, fg: np.ndarray) -> tuple:
    """(dark: the figure's baked line pixels, line width px). A pixel is line when it is well below the brightest pixel
    within LINE_NEAR px (disc_colours' test, on the whole canvas): flat dark cloth or hair has no bright beside it."""
    lw, line = pc._line_of(rgb, fg); L = rgb.astype(int).sum(-1)
    hi = np.asarray(Image.fromarray((L // 3).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * pc.LINE_NEAR + 1)), int) * 3
    return fg & (L < line + pc.LINE_DARK * (hi - line)) & (hi - L > pc.LINE_STEP), lw


_NB = ((-1, -1, math.sqrt(2)), (-1, 0, 1.0), (-1, 1, math.sqrt(2)), (0, -1, 1.0), (0, 1, 1.0), (1, -1, math.sqrt(2)),
       (1, 0, 1.0), (1, 1, math.sqrt(2)))


def compete(cost: np.ndarray, ok: np.ndarray, seeds: list) -> tuple:
    """(owner: index of the seed set that reaches each pixel first, -1 = unreached; dist): one Dijkstra from all seed
    sets at once over the pixels `ok`, 8 neighbours, a step costing its length x the mean of its two pixels' costs."""
    h, w = cost.shape; n = h * w; c = cost.ravel().tolist(); okf = ok.ravel().tolist()
    dist = [math.inf] * n; own = [-1] * n; heap = []
    for i, s in enumerate(seeds):
        for j in np.flatnonzero((s & ok).ravel()).tolist():
            dist[j] = 0.0; own[j] = i; heap.append((0.0, j, i))
    heapq.heapify(heap); pop, push = heapq.heappop, heapq.heappush
    while heap:
        d, j, i = pop(heap)
        if d > dist[j]:
            continue
        y, x = divmod(j, w); cj = c[j]
        for dy, dx, l in _NB:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w:
                q = yy * w + xx
                if okf[q]:
                    nd = d + l * 0.5 * (cj + c[q])
                    if nd < dist[q]:
                        dist[q] = nd; own[q] = i; push(heap, (nd, q, i))
    return np.array(own, np.int8).reshape(h, w), np.array(dist).reshape(h, w)


def _dilate4(m):
    o = m.copy(); o[1:] |= m[:-1]; o[:-1] |= m[1:]; o[:, 1:] |= m[:, :-1]; o[:, :-1] |= m[:, 1:]
    return o


def shoulder(c: pc.Cut, lab: np.ndarray, k: str, dark: np.ndarray, lw: int, arc: bool = True) -> dict:
    """Torso against arm k's upper arm, re-decided in a box about the shoulder. Returns {"box", "lab" (the box's new
    labels), "border" (the torso / arm border in the box), "arc" (the virtual arc), "seeds", "secs", "on_line" (share
    of the border within 2 px of a drawn line)}."""
    order = c.V["order"]; S = rig.S; N = c.fg.shape[0]; ti = order.index("torso"); ui = order.index(f"{k}.upper")
    li = order.index(f"{k}.lower"); far = ui < ti
    p = complex(*(rig.joint(c.V, f"{k}.pivot") * S)); m = complex(*(rig.joint(c.V, f"{k}.mid") * S)); u = pc._unit(m - p)
    dk = c.V["discs"][k]; R = dk["R"] * S + (lw * FAR_GROW if far else 0)
    H = BOX_K * abs(m - p); x0, y0, x1, y1 = pc._box(p, H, N); sl = np.s_[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]; P = xx + 1j * yy; L = lab[sl]
    ok = (L == ti) | (L == ui) | (L == li); dk_ = dark[sl]
    q = (P - p) * np.conj(u); r = np.abs(P - p)
    t = np.clip(q.real / abs(m - p), 0, 1); off = np.abs(P - (p + t * (m - p)))
    # arm seeds: the bone from SEED_T[1] back to SEED_T[0], then on towards the pivot until it meets the first drawn
    # line (the chest's contour can lie over the pivot: the bone past it is under the torso)
    t_lo = SEED_T[0]
    for tt in np.arange(SEED_T[0], SEED_MIN, -0.01):
        z = p + tt * (m - p); yi, xi = int(round(z.imag)) - y0, int(round(z.real)) - x0
        if not (0 <= yi < ok.shape[0] and 0 <= xi < ok.shape[1]) or dk_[yi, xi] or not ok[yi, xi]:
            break
        t_lo = tt
    seed_a = ok & ~dk_ & (((q.real >= t_lo * abs(m - p)) & (q.real <= SEED_T[1] * abs(m - p)) & (np.abs(q.imag) <= SEED_W))
                          | (L == li))
    nk, pv = complex(*(rig.joint(c.V, "neck") * S)), complex(*(rig.joint(c.V, "pelvis") * S))
    ts = np.clip(((P - nk) * np.conj(pv - nk)).real / max(abs(pv - nk) ** 2, 1e-9), 0, 1)
    spine = np.abs(P - (nk + ts * (pv - nk))) <= 2.5
    # torso seeds: far from the arm, the spine, and (BEHIND_SEED) the figure behind the pivot past the disc (the
    # shoulder's top is the torso's there, as in round_joints: without it the arm runs on along the rim light)
    # (the same sector as the arc: an arm pixel there outside the disc would leave a hole when the arm turns)
    behind = (q.real < ARC_COS * r) & (r > R + ARC_W + 1) if BEHIND_SEED else np.zeros_like(ok)
    seed_t = ok & ~dk_ & (((L == ti) & (((r >= FAR_SEED * H) & (off >= OFF_BONE * R)) | spine)) | ((L != li) & behind)) & ~seed_a
    cost = 1.0 + W_LINE * dk_
    ring = np.zeros_like(ok)
    if arc:
        ring = (np.abs(r - R) <= ARC_W) & ((q.real / np.maximum(r, 1e-9)) < ARC_COS) & ~dk_
        cost = cost + W_ARC * ring
    t0 = time.time(); own, _ = compete(cost, ok, [seed_a, seed_t]); secs = time.time() - t0
    new = L.copy(); ch = ((L == ti) | (L == ui)) & (own >= 0)
    new[ch & (own == 0)] = ui; new[ch & (own == 1)] = ti
    top, low = (ti, ui) if far else (ui, ti)   # the line on the border goes to the part on top
    grow = new == top
    for _ in range(lw + 1):
        g = _dilate4(grow) & dk_ & (new == low) & ch
        if not g.any():
            break
        new[g] = top; grow |= g
    if not far:   # the near arm keeps its whole disc (it turns with its ball), the torso continues under it
        new[(r <= R) & ((new == ti) | (new == ui))] = ui
    a, b = new == ui, new == ti
    border = (a & _dilate4(b)) | (b & _dilate4(a))
    near_line = _dilate4(_dilate4(dk_))
    on = float(near_line[border].mean()) if border.any() else 0.0
    return {"box": (x0, y0, x1, y1), "lab": new, "border": border, "arc": ring, "seeds": (seed_a, seed_t), "secs": secs,
            "on_line": round(on, 3), "far": far}


def proto_cut(c: pc.Cut, arc: bool = True) -> tuple:
    """(Cut with the shoulders re-decided, {arm: shoulder() result}, secs)."""
    t0 = time.time(); order = c.V["order"]
    lab = np.full(c.fg.shape, -1, np.int16)
    for i, n in enumerate(order):
        lab[c.own[n]] = i
    dark, lw = line_mask(c.rgb, c.fg); out = {}
    for k in ("armA", "armB"):
        sh = shoulder(c, lab, k, dark, lw, arc); x0, y0, x1, y1 = sh["box"]
        lab[y0:y1, x0:x1] = sh["lab"]; out[k] = sh
    lab = pc._grow(pc._main_pieces(lab), c.fg)
    _, discs = pc.round_joints(c.V, order, lab, c.fg, c.rgb)   # only the discs (the same as the cut's): labels stay ours
    V = copy.deepcopy(c.V)
    for k in ("armA", "armB"):
        if out[k]["far"]:
            discs[k]["R"] += lw * FAR_GROW; V["discs"][k]["R"] = round(discs[k]["R"] / rig.S, 1)
    own, alpha = pc.parts_from(order, c.shapes, lab)
    alpha = pc.round_alpha(order, lab, c.fg, alpha, discs)
    c2 = pc.Cut(c.view, V, c.rgb, c.fg, c.shapes, own, alpha, c.fits, c.scores, c.body, c.extras)
    return c2, out, time.time() - t0


def proto_flat_parts(c: pc.Cut) -> dict:
    """flat_parts, except the torso keeps its own lines inside a far arm's disc: they are its contour over the arm now,
    not the arm's lines left behind."""
    dc = pc.disc_colours(c); S = rig.S; N = c.fg.shape[0]
    if "torso" in dc:
        m, rgb_ = dc["torso"]; m = m.copy()
        for k, d in c.V["discs"].items():
            if k.startswith("arm") and d["over"] == "torso":
                m &= ~pc._disc_mask(complex(*d["c"]) * S, d["R"] * S, N)
        dc["torso"] = (m, rgb_)
    out = {}
    for n in c.V["order"]:
        px = c.rgb[c.own[n]].astype(int); px = px[px.sum(1) > 300]
        im = np.zeros(c.rgb.shape[:2] + (4,), np.uint8)
        im[c.alpha[n]] = tuple(np.median(px, 0).astype(int)) + (255,) if len(px) else (200, 200, 200, 255)
        im[c.own[n], :3] = c.rgb[c.own[n]]
        if n in dc:
            im[dc[n][0], :3] = dc[n][1][dc[n][0]]
        out[n] = im
    return out


def frame(c: pc.Cut, spec: dict, parts: dict, phase: float = 0.0, raise_deg: float = 0.0, shift: bool = True) -> Image.Image:
    """A walk frame (raise_deg 0) or the rest pose with both arms raised out by raise_deg about their pivots, from
    `parts` (flat_parts-like), on the previews' grey (rig px). shift=False: the walk without puppet.pose's shoulders
    "set slightly outward" (0.3 R): that slide, not the turn, opens a crescent at a far arm that keeps its ball."""
    one = copy.deepcopy(spec); one["views"] = {c.view: c.V}; order = c.V["order"]
    B2, pieces = pt.rig_from(pt.rig_from_spec(one, c.view), rig.pivots(one, c.view, parts)); B2["rigid"] = (pieces, order)
    if not raise_deg:
        T, _ = pp.pose(B2, c.view, phase, "walk")
        if not shift:
            for k in ("armA", "armB"):
                sh0 = B2["joints"][k]["pivot"]; d = np.array([(1.0 if sh0[0] > B2["J"]["pelvis"][0] else -1.0) * 0.3 * B2["joints"][k]["R"], 0.0])
                for s in ("upper", "lower", "hand"):
                    p0, p1, th = T[f"{k}.{s}"]; T[f"{k}.{s}"] = (p0, p1 - d, th)
        canvas = np.zeros((pp.PX, pp.PX, 4), np.uint8)
        for name in order:
            rgba, _, bone = pieces[name]; p0, p1, th = T[bone]; pp.draw_rigid(canvas, rgba, p0, p1, th)
        return pp.on_bg(canvas)
    T, _ = pp.pose(B2, c.view, 0.0, "idle")
    for k in ("armA", "armB"):
        sh0 = np.asarray(B2["joints"][k]["pivot"], float); th = -math.radians(raise_deg) * (1 if sh0[0] > B2["J"]["pelvis"][0] else -1)
        Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        for seg in ("upper", "lower", "hand"):
            p0 = np.asarray(T[f"{k}.{seg}"][0], float); T[f"{k}.{seg}"] = (p0, sh0 + Rm @ (p0 - sh0), th)
    for b in ("torso", "head") + tuple(f"{l}.{s}" for l in ("legA", "legB") for s in ("upper", "lower", "hand")):
        p0 = np.asarray(T[b][0], float); T[b] = (p0, p0, 0.0)
    canvas = np.zeros((pp.PX, pp.PX, 4), np.uint8)
    for name in order:
        rgba, _, bone = pieces[name]; p0, p1, th = T[bone]; pp.draw_rigid(canvas, rgba, p0, p1, th)
    return pp.on_bg(canvas)


# ----------------------------------------------------------------------------- hips (Eric's rule: the part on top owns the disc)
# Today every hip disc is the torso's, so a thigh drawn over the torso (the near leg) ends in a concave bite. Eric's
# rule: at every root joint the part on top in `order` owns the disc (a convex round end) and the part under continues
# whole under it. Variants, on today's cut (shoulders as today):
#   today  the torso owns both hip discs
#   top    the top thigh owns its disc with the art's own pixels in it (briefs too), the torso continues under it
#   hem    the top thigh owns the disc only on its side of the drawn hem (a competition in the disc as at the
#          shoulders, the hem line itself the briefs'); the briefs in the disc stay the torso's, drawn under the thigh

def _lab_of(c: pc.Cut) -> np.ndarray:
    lab = np.full(c.fg.shape, -1, np.int16)
    for i, n in enumerate(c.V["order"]):
        lab[c.own[n]] = i
    return lab


def _with_lab(c: pc.Cut, lab: np.ndarray, over: dict) -> pc.Cut:
    """A Cut from labels, the discs' over / under set per limb by `over` ({limb: part on top})."""
    order = c.V["order"]; _, discs = pc.round_joints(c.V, order, lab, c.fg, c.rgb); V = copy.deepcopy(c.V)
    for k, top in over.items():
        low = "torso" if top != "torso" else f"{k}.upper"
        discs[k]["over"], discs[k]["under"] = top, low; V["discs"][k]["over"], V["discs"][k]["under"] = top, low
    own, alpha = pc.parts_from(order, c.shapes, lab)
    alpha = pc.round_alpha(order, lab, c.fg, alpha, discs)
    return pc.Cut(c.view, V, c.rgb, c.fg, c.shapes, own, alpha, c.fits, c.scores, c.body, c.extras)


def hip_variants(c: pc.Cut, dark: np.ndarray, lw: int) -> dict:
    """{"today", "top", "hem": Cut} (see above); "hem_info": {leg: share of the top thigh's disc it keeps}."""
    order = c.V["order"]; ti = order.index("torso"); S = rig.S; N = c.fg.shape[0]; lab0 = _lab_of(c)
    tops = [k for k in pc._limbs(c.V) if k.startswith("leg") and order.index(f"{k}.upper") > ti]
    lab_top, lab_hem = lab0.copy(), lab0.copy(); info = {}
    for k in tops:
        ui, li = order.index(f"{k}.upper"), order.index(f"{k}.lower")
        p = complex(*(rig.joint(c.V, f"{k}.pivot") * S)); m = complex(*(rig.joint(c.V, f"{k}.mid") * S)); u = pc._unit(m - p)
        R = c.V["discs"][k]["R"] * S; disc = pc._disc_mask(p, R, N) & c.fg & ((lab0 == ti) | (lab0 == ui))
        lab_top[disc] = ui
        H = BOX_K * abs(m - p); x0, y0, x1, y1 = pc._box(p, H, N); sl = np.s_[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]; P = xx + 1j * yy; L = lab0[sl]; dk_ = dark[sl]; q = (P - p) * np.conj(u)
        t = np.clip(q.real / abs(m - p), 0, 1); off = np.abs(P - (p + t * (m - p))); r = np.abs(P - p)
        ok = (L == ti) | (L == ui) | (L == li)
        seed_a = ok & ~dk_ & (((q.real >= 0.45 * abs(m - p)) & (q.real <= 0.95 * abs(m - p)) & (np.abs(q.imag) <= SEED_W)) | (L == li))
        seed_t = ok & ~dk_ & (L == ti) & (r > R + 2) & (off >= OFF_BONE * R) & ~seed_a
        own, _ = compete(1.0 + W_LINE * dk_, ok, [seed_a, seed_t])
        d = disc[sl]; new = L.copy(); new[d & (own == 0)] = ui; new[d & (own == 1)] = ti
        grow = new == ti   # the hem line is the briefs': nothing dark turns with the leg
        for _ in range(lw + 1):
            g = _dilate4(grow) & dk_ & (new == ui) & d
            if not g.any():
                break
            new[g] = ti; grow |= g
        lab_hem[sl] = new; info[k] = round(float((new[d] == ui).mean()), 2) if d.any() else 0.0
    lab_top, lab_hem = (pc._grow(pc._main_pieces(x), c.fg) for x in (lab_top, lab_hem))
    over = {k: f"{k}.upper" for k in tops}
    return {"today": c, "top": _with_lab(c, lab_top, over), "hem": _with_lab(c, lab_hem, over), "hem_info": info}


def hips_sheet(c: pc.Cut, spec: dict, title: str, dark: np.ndarray, lw: int) -> Image.Image:
    """Rows: the rest overlay at the hips, walk 0, walk 0.5; columns today | top | hem (x2.5, rig px for the frames)."""
    hv = hip_variants(c, dark, lw); names = ("today", "top", "hem"); S = rig.S
    pv = rig.joint(c.V, "pelvis"); cr = rig.joint(c.V, "crotch"); bx = (int(pv[0] - 100), int(cr[1] - 75), int(pv[0] + 100), int(cr[1] + 70))
    z = 2.5; sz = (int((bx[2] - bx[0]) * z), int((bx[3] - bx[1]) * z))
    ov = [pc.overlay(hv[n], borders=True).crop(tuple(v * S for v in bx)).resize(sz, Image.NEAREST) for n in names]
    fr = {ph: [frame(hv[n], spec, pc.flat_parts(hv[n]), ph).crop(bx).resize(sz, Image.NEAREST)
               for n in names] for ph in (0.0, 0.5)}
    rows = [_label(_row(ov), f"{title}: today | top thigh owns its disc | ... cut along the hem (thigh keeps "
                   + ", ".join(f"{k} {v:.0%}" for k, v in hv["hem_info"].items()) + " of its disc)"),
            _label(_row(fr[0.0]), "walk 0"), _label(_row(fr[0.5]), "walk 0.5")]
    return _col(rows)


# ----------------------------------------------------------------------------- the bench

def _font(n=16):
    try:
        return ImageFont.load_default(size=n)
    except TypeError:
        return ImageFont.load_default()


def _label(im: Image.Image, text: str) -> Image.Image:
    out = Image.new("RGB", (im.width, im.height + 22), (255, 255, 255)); out.paste(im, (0, 22))
    ImageDraw.Draw(out).text((4, 3), text, fill=(0, 0, 0), font=_font()); return out


def _row(ims, gap=6, bg=(255, 255, 255)):
    W = sum(i.width for i in ims) + gap * (len(ims) - 1); H = max(i.height for i in ims)
    out = Image.new("RGB", (W, H), bg); x = 0
    for i in ims:
        out.paste(i, (x, 0)); x += i.width + gap
    return out


def _col(ims, gap=6, bg=(255, 255, 255)):
    W = max(i.width for i in ims); H = sum(i.height for i in ims) + gap * (len(ims) - 1)
    out = Image.new("RGB", (W, H), bg); y = 0
    for i in ims:
        out.paste(i, (0, y)); y += i.height + gap
    return out


def _sq(c: pc.Cut, k: str) -> tuple:
    """The square shown for shoulder k (canvas px): pivot +- 0.8 x the upper bone, within 45..80 px."""
    S = rig.S; p = rig.joint(c.V, f"{k}.pivot") * S; m = rig.joint(c.V, f"{k}.mid") * S
    h = int(np.clip(1.0 * np.hypot(*(m - p)), 60, 110))
    return int(p[0] - h), int(p[1] - h), int(p[0] + h), int(p[1] + h)


def lines_tile(c: pc.Cut, sh: dict, dark: np.ndarray) -> Image.Image:
    """The figure faded, the detected line pixels blue, the virtual arc yellow, the seeds (arm green, torso magenta),
    the chosen border red."""
    im = c.rgb.astype(float) * 0.45 + 255 * 0.55; im[dark] = (60, 90, 230)
    x0, y0, x1, y1 = sh["box"]; sub = im[y0:y1, x0:x1]
    sub[sh["seeds"][0]] = (40, 180, 60); sub[sh["seeds"][1]] = (210, 60, 200); sub[sh["arc"]] = (240, 200, 0)
    sub[sh["border"]] = (230, 20, 20)
    return Image.fromarray(np.clip(im, 0, 255).astype(np.uint8))


def shoulders(im: Image.Image, c: pc.Cut, z: int = 3, only=None) -> Image.Image:
    return _row([im.crop(_sq(c, k)).resize(((_sq(c, k)[2] - _sq(c, k)[0]) * z,) * 2, Image.NEAREST)
                 for k in (only or ("armA", "armB"))], gap=4)


def view_sheets(c: pc.Cut, spec: dict, title: str, short: str, arc: bool = True) -> tuple:
    """(shoulders row, posed rows, [far shoulder tiles], stats) of one cut view."""
    c2, sh, t_proto = proto_cut(c, arc)
    dark, _ = line_mask(c.rgb, c.fg)
    ov0, ov1 = pc.overlay(c, borders=True), pc.overlay(c2, borders=True)
    ln, ln2 = lines_tile(c, sh["armA"], dark), lines_tile(c, sh["armB"], dark)
    far = [k for k in ("armA", "armB") if sh[k]["far"]]
    tiles = [_label(shoulders(ov0, c), f"{title}: today"), _label(shoulders(ov1, c), "prototype"),
             _label(_row([shoulders(ln, c, only=["armA"]), shoulders(ln2, c, only=["armB"])], gap=4),
                    "lines (blue), arc (yellow), seeds, border (red); on line: "
                    + ", ".join(f"{k} {sh[k]['on_line']:.2f}" for k in ("armA", "armB")))]
    fr = []
    for parts in (pc.flat_parts(c), proto_flat_parts(c2)):
        fr.append([frame(c, spec, parts, 0.0), frame(c, spec, parts, 0.5), frame(c, spec, parts, 0.0, 70.0),
                   frame(c, spec, parts, 0.0, shift=False)])
    nk = rig.joint(c.V, "neck"); pv = rig.joint(c.V, "pelvis")
    box = (int(pv[0] - 190), int(nk[1] - 90), int(pv[0] + 190), int(nk[1] + 130))
    crop = lambda im: im.crop(box).resize(((box[2] - box[0]) * 2, (box[3] - box[1]) * 2), Image.NEAREST)
    posed = _col([_label(_row([crop(i) for i in fr[0]]), f"{title}: today  (walk 0 | walk 0.5 | arms raised 70 | walk 0 without the 0.3 R shoulder slide)"),
                  _label(_row([crop(i) for i in fr[1]]), "prototype")])
    far_tiles = [_label(_col([shoulders(ov0, c, 2, [k]), shoulders(ov1, c, 2, [k])], gap=3), short) for k in far]
    stats = {"proto_s": round(t_proto, 2), "dijkstra_s": {k: round(sh[k]["secs"], 2) for k in sh},
             "on_line": {k: sh[k]["on_line"] for k in sh}, "far": far, "rebuilt_error": round(pc.rebuilt_error(c2), 4)}
    return _row(tiles, gap=12), posed, far_tiles, stats


def bench_figure(path, view: str, name: str, out: Path = OUT) -> dict:
    """One figure that has no kept proposal (an anime candidate): fitted in memory by cut_view (about 40 s, nothing is
    written to the data folder), then the same sheets as <name>.png / <name>_posed.png."""
    spec = pt.load(); t0 = time.time(); c = pc.cut_view(spec, view, Image.open(path)); t_cut = time.time() - t0
    row, posed, far_tiles, st = view_sheets(c, spec, f"{name} {view}", name)
    row.save(out / f"{name}.png"); _col([posed] + far_tiles, gap=12).save(out / f"{name}_posed.png")
    st["fit_s"] = round(t_cut, 1); print(name, view, st, flush=True)
    return st


def bench(builds=BUILDS, views=("front", "back"), out: Path = OUT, arc: bool = True, hips: bool = True) -> dict:
    spec = pt.load(); out.mkdir(parents=True, exist_ok=True); times = {}; far_tiles = []; hip_rows = []
    for build in builds:
        figs = pc.figures(build); h = pc._height(build); rows, posed_rows = [], []
        for v in views:
            p = pc.proposal_for(spec, v, figs[v], h)
            if p is None:
                print(f"{build} {v}: no kept proposal, skipped"); continue
            t0 = time.time(); c, _ = pc.view_cut(spec, v, figs[v], h, None, p, flat=True); t_cut = time.time() - t0
            row, posed, ft, st = view_sheets(c, spec, f"{build} {v}", f"{build.split('.')[0][:5]}.{build.split('.')[1][0]} {v}", arc)
            rows.append(row); posed_rows.append(posed); far_tiles += ft
            times[f"{build}.{v}"] = {"cut_s": round(t_cut, 2), **st}
            print(build, v, times[f"{build}.{v}"], flush=True)
            dark = line_mask(c.rgb, c.fg)[0]
            if hips and build in HIP_BUILDS:
                hip_rows.append(hips_sheet(c, spec, f"{build} {v}", dark, pc._line_of(c.rgb, c.fg)[0]))
        if rows:
            _col(rows, gap=16).save(out / f"{build}.png")
            _col(posed_rows, gap=16).save(out / f"{build}_posed.png")
    if far_tiles:
        _row(far_tiles, gap=8).save(out / "summary.png")
    if hip_rows:
        _col(hip_rows, gap=20).save(out / "hips.png")
    (out / "times.json").write_text(json.dumps(times, indent=1), encoding="utf-8")
    return times


if __name__ == "__main__":
    a = sys.argv[1:]; views = ("front", "back"); out = OUT; arc = True
    if "--views" in a:
        i = a.index("--views"); views = tuple(a[i + 1].split(",")); del a[i:i + 2]
    if "--out" in a:
        i = a.index("--out"); out = Path(a[i + 1]); del a[i:i + 2]
    if "--no-arc" in a:
        a.remove("--no-arc"); arc = False
    if "--figure" in a:   # --figure <png> <view> <name>: a figure without a kept proposal (fitted in memory)
        i = a.index("--figure"); bench_figure(Path(a[i + 1]), a[i + 2], a[i + 3], out)
    else:
        bench(tuple(a) or BUILDS, views, out, arc)
