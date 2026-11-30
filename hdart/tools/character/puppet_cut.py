"""Puppet cut: an approved figure cut into puppet parts where it stands. The rig is fitted to the art, the art is never
moved onto a rig, so a build keeps its own proportions, silhouette and line work, and the parts put back together in the
rest pose are the approved image, pixel for pixel.

  1. place     the figure on the paint canvas: feet on the base template's ground line, scaled to its height (x the
               race's `height`)
  2. fit       the base template's parts laid onto the figure bone by bone: torso and head first, then each limb as a
               chain with one length scale and its own angles and widths (fit_view). Only the silhouette is read. The
               search starts from the figure's own proportions (landmarks: neck, crotch, ankles, hand tips), so a tall
               figure with a small head is found as well as a chibi one. Hair found by figure_check is left out of
               the silhouette the fit reads (body): it stays in the art, but it can't pull the rig off the body.
               The torso's joints are then measured, not stretched from the template's chibi torso (_measured): neck,
               shoulders in their shoulder balls, hips on the creases, crotch, pelvis; a warp through them and the
               torso's anchors carries the torso's outline onto the figure, and the limbs hang from those joints.
  3. template  the build's own template from the fit (build_template): the base template's joints moved to the figure,
               its outlines stretched along and across each bone (the torso's warped). Same parts, same draw order,
               same joint names.
  4. cut       every figure pixel gets one owner: the nearest bone (in that bone's widths), and between two parts that
               meet at a joint a line through it (labels), so the borders sit on the rig's joints. A part = its own
               pixels + the hidden end its shape reaches under parts drawn over it (parts_from); that end is the only
               thing left to paint: the torso's and head's by FLUX (puppet_paint.complete_pass), a limb's as a plain
               rounded cap in the limb's own colour.

    cut_view(spec, view, img, height)  -> Cut (template view, parts, visible masks, fit scores); with a proposal (and
                                          joints), no fit: the joint check's re-cut (with_joints)
    view_cut / proposal_for            -> the fit kept per figure file (work/cache/cut_proposal), so a re-cut is 2-3 s
    save_joints / saved_joints         -> Eric's joints per approved figure file (workshop.json), used by cut()
    overlay(cut)                       -> the cut drawn over the figure, for review
    joint_miss(cut)                    -> how far each joint is from its two parts' border (0 = through it)
    cut(build, seed)                   -> a paint candidate (sprites/ai/paint/<build>/<id>/) from the build's approved
                                          figure front + back: same folder layout as a painted one, with its own
                                          template.json, so the editor, bands, faces and the export take it as it is
"""
import copy
import datetime
import functools
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from hdart.core import config, jobs, store
from hdart.imaging import imageops
from hdart.tools.character import (figure_check as fc, mannequin_fit as mf, puppet as pp, puppet_paint as ppt,
                                   puppet_template as pt, races, rig, workshop as ws)

FLAG = 0.8          # a part under this fit score is called out
RING = 14           # canvas px around a template part, where the template says background, that should be free of art
N_IN, N_RING = 400, 260   # points sampled per part: inside, ring
TRIM = 1            # canvas px trimmed off the figure's edge (the outline's fade to white)
HAIR_GROW = 3       # canvas px the hair found by figure_check is grown by before the fit leaves it out
HAIR_MOST = 0.75    # the fit keeps at least this share of the figure; a check that takes more off is not believed
D_HIDDEN = 0.6      # how far FLUX may repaint the hidden areas, which start in the part's own colour (the Paint step's 0.9
                    # starts from clay)
LIMB_SCALES = np.arange(0.6, 1.56, 0.08)
LIMB_NEAR = np.arange(0.88, 1.17, 0.04)             # a limb's length around the length measured on the figure
W_REACH = 1.0                                       # what missing the measured ankle / hand tip costs (per limb length)
HAND_LENS = np.array([0.45, 0.55, 0.67, 0.8, 0.95, 1.12])   # a hand's / foot's length against its limb's scale
LIMB_WIDS = (0.45, 0.57, 0.7, 0.9, 1.15, 1.45)      # a limb's width against its length scale (thin limbs on tall figures)
W_STRAY = (0.05, 0.04, 0.02)   # cost of straying: |log length|, |log width / length|, |angle|
LIMB_STRAY = 0.1                # cost of a limb's length scale straying from 1 (|log|): a silhouette rarely shows where a
                                # straight limb bends, so without clear gain its joints stay in the template's proportion
W_ANCHOR = 1.0      # what the torso's anchors missing the figure's cost (mean miss per torso length): the template's own
                    # armpits, shoulder tops and hip points against the figure's, so its shoulder and hip joints land
                    # where the figure's are, not where something wide beside the body (hair) draws the overlap
W_SPINE = 2.0       # the same for the template's spine (at the crotch and the neck) off the figure's spine line, sideways
JUMP = 0.008        # a torso edge stepping out more than this x the figure's height in one row: something joins it there
SHOULDER_UP = 0.45  # the shoulder ball's centre: this share of the way down from the shoulder's top to the armpit
HIP_T = 0.5         # the hip joint on the crease: this share of the way from the crotch to the outer hip point (the thigh's
                    # middle at the crotch row)


@dataclass
class Fit:
    """A template part laid on the figure: its joint t0 goes to m0, turned by `rot`, stretched by s_len along the bone
    direction b and s_wid across it. Points are complex numbers (x + iy) in canvas px."""
    t0: complex
    m0: complex
    b: complex
    rot: float = 0.0
    s_len: float = 1.0
    s_wid: float = 1.0
    score: float = 0.0

    def to_art(self, c):
        """Template points -> figure points."""
        l = (np.asarray(c) - self.t0) * np.conj(self.b)
        return self.m0 + (l.real * self.s_len + 1j * l.imag * self.s_wid) * self.b * np.exp(1j * self.rot)


def _tps_u(r):
    return np.where(r > 0, r * r * np.log(np.maximum(r, 1e-12)), 0.0)


@dataclass
class Measured(Fit):
    """The torso laid on the figure by its measured joints and anchors (_measured): template points go through a
    thin-plate warp that takes each template anchor exactly to the figure's (and where nothing was measured, the plain
    Fit's straight stretch, which the warp then is). `how` says per joint where it came from: measured, mirrored (the
    other side's about the spine) or fit. Coordinates are scaled by 1/1000 inside (better conditioned)."""
    src: np.ndarray = None
    w: np.ndarray = None
    a: np.ndarray = None
    how: dict = field(default_factory=dict)
    along: dict = field(default_factory=dict)   # {joint: unit}: a measured joint its limb may still slide along (hips: the crease)

    def to_art(self, c):
        z = np.asarray(c, complex) / 1000
        return 1000 * (_tps_u(np.abs(z[..., None] - self.src)) @ self.w + self.a[0] + self.a[1] * z.real + self.a[2] * z.imag)


def _tps(src, dst) -> tuple:
    """(src, w, a) of the thin-plate warp taking points src to dst (complex, canvas px)."""
    s, d = np.asarray(src, complex) / 1000, np.asarray(dst, complex) / 1000; n = len(s)
    P = np.stack([np.ones(n), s.real, s.imag], 1)
    A = np.block([[_tps_u(np.abs(s[:, None] - s[None])), P], [P.T, np.zeros((3, 3))]])
    x = np.linalg.lstsq(A.astype(complex), np.concatenate([d, np.zeros(3)]), rcond=None)[0]
    return s, x[:n], x[n:]


@dataclass
class Cut:
    view: str
    V: dict                 # the build's template view (rig px)
    rgb: np.ndarray         # the placed figure on white (N, N, 3)
    fg: np.ndarray          # its pixels
    shapes: dict            # {part: (rgba, guides, pivot)} rendered from V (the parametric shapes)
    own: dict               # {part: bool mask} the figure pixels each part shows in the rest pose
    alpha: dict             # {part: bool mask} own + the hidden end
    fits: dict = field(default_factory=dict)
    scores: dict = field(default_factory=dict)
    body: np.ndarray = None  # the silhouette the rig was fitted to: fg without the figure's hair (figure_check)
    extras: dict = field(default_factory=dict)   # figure_check's summary of the placed figure (flag, hair px, note)


# ----------------------------------------------------------------------------- place

def figure_box(parts: dict, order) -> tuple:
    """(x0, y0, x1, y1) of the whole template figure on its canvas."""
    a = np.any([parts[n][0][..., 3] > 127 for n in order], 0); ys, xs = np.nonzero(a)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def placement(img: Image.Image, box: tuple, height: float = 1.0) -> tuple:
    """Where place() puts the figure of `img`: ((x0, y0, x1, y1) its crop in img px, (x0, y0, x1, y1) where that crop
    lands on the paint canvas, the figure mask of img)."""
    fg = mf.foreground(img.convert("RGB"))
    fg = imageops.components(fg, max(200, int(fg.sum() * 0.01)))   # specks away from the figure don't frame it
    ys, xs = np.nonzero(fg); x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
    k = (box[3] - box[1]) * height / (y1 - y0)
    w, h = max(1, round((x1 - x0) * k)), max(1, round((y1 - y0) * k))
    px = round((box[0] + box[2]) / 2 - w / 2); py = int(box[3] - h)
    if py < 4:   # taller than the canvas has room for: the feet give way, never the head
        py = 4
    return (x0, y0, x1, y1), (int(px), py, int(px) + w, py + h), fg


def place(img: Image.Image, box: tuple, height: float = 1.0) -> tuple:
    """The figure of `img` (on white) on the paint canvas: as tall as the template figure `box` x `height`, standing on
    its ground line, centred on it. Returns (rgb on white, figure mask)."""
    img = img.convert("RGB"); (x0, y0, x1, y1), (px, py, px1, py1), fg = placement(img, box, height); w, h = px1 - px, py1 - py
    art = img.crop((x0, y0, x1, y1)).resize((w, h), Image.LANCZOS)
    m = Image.fromarray(np.where(fg[y0:y1, x0:x1], 255, 0).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    N = rig.N
    rgb = Image.new("RGB", (N, N), (255, 255, 255)); rgb.paste(art, (px, py))
    mask = Image.new("L", (N, N), 0); mask.paste(m, (px, py))
    a = imageops.erode_cross(np.asarray(mask) > 127, TRIM)
    out = np.asarray(rgb).copy(); out[~a] = 255
    return out, a


def body(rgb: np.ndarray, fg: np.ndarray) -> tuple:
    """(the silhouette the rig is fitted to, figure_check's summary): the placed figure without its hair (a ponytail
    beside the head reads as body width and pulls the torso over). The hair mask is grown a little, since it can stop
    short of a strand's tip, and what that leaves cut off from the body goes too. Only the fit reads this; the hair's
    pixels stay in the figure and the labels still give them an owner."""
    e = fc.extras(rgb, fg); info = fc.summary(e, int(fg.sum()))
    if not e["hair_px"]:
        return fg, info
    b = fg & ~imageops.grow(e["hair_mask"], HAIR_GROW)
    b = imageops.components(b, int(b.sum()) // 2 + 1)
    if b.sum() < fg.sum() * HAIR_MOST:   # more than hair went: don't trust the check, fit the whole figure
        return fg, {**info, "left_out": 0, "note": info["note"] + " (too much to leave out: fitted with it)"}
    return b, {**info, "left_out": int((fg & ~b).sum())}


# ----------------------------------------------------------------------------- fit

def _sample(mask, n, rng):
    ys, xs = np.nonzero(mask)
    if len(xs) > n:
        i = rng.choice(len(xs), n, replace=False); ys, xs = ys[i], xs[i]
    return xs + 1j * ys


def _ring(mask, figure, r):
    """The band of r px around `mask` that the template figure leaves free (worked out on the part's own box)."""
    ys, xs = np.nonzero(mask); H, W = mask.shape
    y0, y1, x0, x1 = max(0, ys.min() - r - 2), min(H, ys.max() + r + 3), max(0, xs.min() - r - 2), min(W, xs.max() + r + 3)
    out = np.zeros_like(mask); out[y0:y1, x0:x1] = imageops.grow(mask[y0:y1, x0:x1], r) & ~figure[y0:y1, x0:x1]
    return out


def _scores(t0, b, inside, ring, fg, m0, rot, s_len, s_wid):
    """Scores of a batch of placements (arrays of equal length): the part's inside on art, the ring beside it free."""
    K = len(rot); out = np.zeros(K); H, W = fg.shape
    li = (inside - t0) * np.conj(b); lr = (ring - t0) * np.conj(b)
    def on(l, k):
        a = m0[k, None] + (l.real[None] * s_len[k, None] + 1j * l.imag[None] * s_wid[k, None]) * (b * np.exp(1j * rot[k]))[:, None]
        x = np.round(a.real).astype(np.int32); y = np.round(a.imag).astype(np.int32)
        ok = (x >= 0) & (y >= 0) & (x < W) & (y < H)
        return (ok & fg[np.clip(y, 0, H - 1), np.clip(x, 0, W - 1)]).mean(1)
    for i in range(0, K, 4000):
        k = slice(i, min(K, i + 4000))
        ins = on(li, k) if len(li) else 1.0
        rg = 1 - on(lr, k) if len(lr) else 1.0
        out[k] = 0.65 * ins + 0.35 * rg
    return out


def _best(t0, b, inside, ring, fg, m0, shifts, rots, lens, wids, ref=1.0, pen=None):
    """The best placement on a grid: joint shifts (px), angles, lengths, widths (width as a factor of the length).
    Straying from the reference scale `ref` and from upright costs a little, so featureless art stays put. `pen`
    (m0, rot, s_len, s_wid arrays -> cost array) adds a cost per placement (the torso's anchors)."""
    sh = np.array(list(shifts) if np.iscomplexobj(np.asarray(shifts)) else [complex(dx, dy) for dx in shifts for dy in shifts])
    g = np.stack(np.meshgrid(np.arange(len(sh)), rots, lens, wids, indexing="ij"), -1).reshape(-1, 4)
    m = m0 + sh[g[:, 0].astype(int)]; rot = g[:, 1]; sl = g[:, 2]; sw = g[:, 2] * g[:, 3]
    raw = _scores(t0, b, inside, ring, fg, m, rot, sl, sw)
    v = raw - W_STRAY[0] * np.abs(np.log(sl / ref)) - W_STRAY[1] * np.abs(np.log(g[:, 3])) - W_STRAY[2] * np.abs(rot)
    if pen is not None:
        v = v - pen(m, rot, sl, sw)
    i = int(np.argmax(v))
    return Fit(t0, m[i], b, float(rot[i]), float(sl[i]), float(sw[i]), float(raw[i])), float(v[i])


def _refine(f, inside, ring, fg, ref=1.0, shift=4, pen=None, along=None):
    """A finer grid around a placement (`along`: the joint only slides along that direction)."""
    sh = range(-shift, shift + 1, 2) if shift else (0,)
    sh = [d * along for d in sh] if along is not None else sh
    out, _ = _best(f.t0, f.b, inside, ring, fg, f.m0, sh, f.rot + np.radians(np.arange(-5, 5.1, 1.25)),
                   f.s_len * np.array([0.96, 1.0, 1.04]), (f.s_wid / f.s_len) * np.array([0.88, 0.94, 1.0, 1.06, 1.12]), ref,
                   pen)
    return out


def _runs(row) -> list:
    """[(x0, x1)]: the runs of True in a boolean row (x1 exclusive)."""
    d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
    return list(zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist()))


def _over(a, b) -> int:
    return min(a[1], b[1]) - max(a[0], b[0])


def _valley(w):
    """The index of the narrowest place of a width profile between its first bulge (a head, a foot) and where it widens
    again (the shoulders, the calf); None when the profile has no such waist."""
    w = np.array(w, float)
    if len(w) > 9:
        w = np.array([np.median(w[max(0, i - 2):i + 3]) for i in range(len(w))])
    M = m = 0.0; n = 0
    for i, v in enumerate(w):   # M: the widest so far; m, n: the narrowest since
        if (m < 0.9 * M and v >= 1.6 * m) or (m < 0.8 * M and v >= 1.35 * m):
            return n
        if v > M and m >= 0.9 * M:   # still the first bulge growing (once it has narrowed, a wider row is the far side)
            M = m = v; n = i
        elif v < m:
            m = v; n = i
    return None


def _follow(fg, run, rows):
    """A run followed row by row (the run of each next row that overlaps it most): [(y, x0, x1)], until it ends."""
    out = []
    for y in rows:
        hit = [q for q in _runs(fg[y]) if _over(q, run) > 0]
        if not hit:
            break
        run = max(hit, key=lambda q: _over(q, run)); out.append((y, run[0], run[1]))
    return out


def landmarks(fg: np.ndarray) -> dict:
    """The figure's own proportions, read off its silhouette (canvas px): `top` and `ground` (y), `crotch` (x, y: where
    the gap between the legs closes, followed up from the feet), `neck` (x, y: the narrowest row between the head and
    the shoulders, followed down from the crown) and `ankles` ([left, right] in the image: each leg's narrowest row
    above its foot), and with a crotch the torso's anchors (_torso: `armpits`, `shoulders`, `hips`, `waist`, `spine`).
    One is None when the silhouette doesn't show it (feet together, a head that sits on the shoulders, a leg without a
    waist at the ankle, hair over an armpit): the fit then starts from the template's own layout there."""
    ys = np.nonzero(fg.any(1))[0]; top, ground = int(ys[0]), int(ys[-1]) + 1; H = ground - top
    out = {"top": top, "ground": ground, "crotch": None, "neck": None, "ankles": [None, None],
           "armpits": [None, None], "shoulders": [None, None], "hips": [None, None], "waist": None, "spine": None}
    gap = None; first = None
    for y in range(ground - 1 - max(2, H // 40), top + H // 4, -1):
        inner = [(a[1], b[0]) for a, b in zip(_runs(fg[y]), _runs(fg[y])[1:])]
        if gap is None:
            if inner:
                gap = max(inner, key=lambda g: g[1] - g[0]); rs = _runs(fg[y])
                first = (y, next(r for r in rs if r[1] == gap[0]), next(r for r in rs if r[0] == gap[1]))
            elif y < ground - H * 0.2:
                break
            continue
        hit = [g for g in inner if _over(g, gap) > 0]
        if not hit:
            if 0.12 < (ground - y) / H < 0.7:
                out["crotch"] = ((gap[0] + gap[1]) / 2, float(y + 1))
            break
        gap = max(hit, key=lambda g: _over(g, gap))
    run, w, cx = None, [], []
    for y in range(top, top + int(H * 0.6)):
        runs = _runs(fg[y]); hit = runs if run is None else [r for r in runs if _over(r, run) > 0]
        if not hit:
            break
        run = max(hit, key=(lambda r: r[1] - r[0]) if run is None else (lambda r: _over(r, run)))
        w.append(run[1] - run[0]); cx.append((run[0] + run[1]) / 2)
    n = _valley(w)
    if n is not None and 0.06 < n / H < 0.55:
        out["neck"] = (cx[n], float(top + n))
    if out["crotch"]:   # each leg from its sole up to the crotch: the ankle is its waist above the foot
        cy = int(out["crotch"][1])
        for side in (0, 1):
            down = _follow(fg, first[1 + side], range(first[0] + 1, ground))
            y0, a, b = down[-1] if down else (first[0],) + first[1 + side]
            leg = [(y0, a, b)] + _follow(fg, (a, b), range(y0 - 1, cy, -1))
            n = _valley([r[2] - r[1] for r in leg])
            if n is not None and (y0 - leg[n][0]) < 0.45 * (y0 - cy):
                out["ankles"][side] = ((leg[n][1] + leg[n][2]) / 2, float(leg[n][0]))
        out.update(_torso(fg, out, H))
    return out


def _torso(fg, lm, H) -> dict:
    """The torso's anchors (landmarks), from the torso run followed up from the crotch towards the neck. Each side's edge
    is clean until it first steps out or in (JUMP): out, something joins the torso there. When nothing lies beyond the joined run
    on that row, it is the arm (an armpit); otherwise it is something else beside the body (hair), and that side has no
    armpit. `armpits`, `shoulders` (the top of the column above the armpit, None when it runs on into the head), `hips`
    (the run's ends at the crotch row) and `waist` (the narrowest clean row's ends) are [left, right] points; `spine`
    is the midpoints of the rows where both edges are still clean (every 4th row), None when that stretch is short."""
    out = {"armpits": [None, None], "shoulders": [None, None], "hips": [None, None], "waist": None, "spine": None}
    cx, cy = lm["crotch"]; cy = int(cy) - 1   # the crotch is the gap's last row; the first closed row is above it
    if not (0 <= cy < fg.shape[0]):
        return out
    run = next((r for r in _runs(fg[cy]) if r[0] <= cx < r[1]), None)
    stop = int(lm["neck"][1]) if lm["neck"] else lm["top"] + H // 6
    if run is None or stop >= cy:
        return out
    tr = _follow(fg, run, range(cy, stop, -1))
    if len(tr) < 3:
        return out
    step = max(4.0, JUMP * H); clean = [len(tr), len(tr)]   # per side: the first row (index into tr) past the clean edge
    for side in (0, 1):
        for i in range(1, len(tr)):
            out_step = (tr[i - 1][1] - tr[i][1]) if side == 0 else (tr[i][2] - tr[i - 1][2])
            if out_step < -step:   # a step in (the neck above shoulders without arms, a hand's end): no armpit
                clean[side] = i
                break
            if out_step > step:
                clean[side] = i; y, a, b = tr[i]
                beyond = [r for r in _runs(fg[y]) if (r[1] <= a if side == 0 else r[0] >= b)]
                if not beyond:   # the arm joined: the edge just below is the armpit
                    x = float(tr[i - 1][1] if side == 0 else tr[i - 1][2] - 1)
                    out["armpits"][side] = (x, float(tr[i - 1][0]))
                break
    for side, p in enumerate(out["armpits"]):   # the shoulder's top straight above the armpit
        if p:
            x, y = int(p[0]), int(p[1]); col = fg[:y + 1, x][::-1]
            n = int(np.argmin(col)) if not col.all() else len(col)   # fg rows from the armpit up, until the first gap
            if y - n + 1 > stop:
                out["shoulders"][side] = (float(x), float(y - n + 1))
    y, a, b = tr[0]
    lo = int(0.04 * H)   # the hip points, unless something beside the pelvis (a hand) widens the crotch row
    ref = tr[min(lo, len(tr) - 1)]
    if abs(a - ref[1]) < 0.04 * H:
        out["hips"][0] = (float(a), float(y))
    if abs(b - ref[2]) < 0.04 * H:
        out["hips"][1] = (float(b - 1), float(y))
    rows = tr[:min(clean)]
    if len(rows) > 0.05 * H:
        y, a, b = min(rows, key=lambda r: r[2] - r[1])
        out["waist"] = [(float(a), float(y)), (float(b - 1), float(y))]
        out["spine"] = [((r[1] + r[2] - 1) / 2, float(r[0])) for r in rows[::4]]
    return out


def _line(pts):
    """(x0, k): the line x = x0 + k * y through points (x, y) (least squares)."""
    p = np.array(pts, float); k, x0 = np.polyfit(p[:, 1], p[:, 0], 1)
    return float(x0), float(k)


def _anchors(tl, lm, t0, b, L, neck_y):
    """The torso's anchors, the template's (tl: landmarks of its own silhouette) against the figure's (lm), for a torso
    Fit with joint t0 and bone b. Returns (pen, rot0, x_at, wid): `pen` the cost of a batch of placements (for _best:
    W_ANCHOR x the mean miss of armpits, shoulder tops (sideways only: they move with the arm) and hip points, W_SPINE x
    the sideways miss of the template's spine, at its crotch row and its neck height `neck_y`, off the figure's spine
    line, both per torso length L), `rot0` the turn from the template's spine to the figure's,
    `x_at(y)` where the template's pelvis goes sideways at height y, `wid` the figure's waist and hip widths against the
    template's (mean). Whatever either side doesn't show is left out (None when nothing is left: the fit as before)."""
    # what counts of each anchor's miss (sideways, height): an armpit's height goes up and down with the arm, the neck's
    # x is often hair's
    P, Q, X, Y = [], [], [], []
    for k, wx, wy in (("armpits", 1, 0), ("shoulders", 1, 1), ("hips", 1, 1), ("neck", 0, 1)):
        pairs = [(tl.get(k), lm.get(k))] if k == "neck" else zip(tl.get(k) or [None, None], lm.get(k) or [None, None])
        for p, q in pairs:
            if p and q:
                P.append(complex(*p)); Q.append(complex(*q)); X.append(wx); Y.append(wy)
    P, Q, X, Y = np.array(P, complex), np.array(Q, complex), np.array(X, float), np.array(Y, float)
    rot0, x_at, wid, T = 0.0, None, None, None
    if tl.get("spine") and lm.get("spine") and len(tl["spine"]) > 2 and len(lm["spine"]) > 2:
        (xt, kt), (xf, kf) = _line(tl["spine"]), _line(lm["spine"])
        rot0 = float(np.angle(complex(-kf, -1) / complex(-kt, -1)))
        T = np.array([complex(xt + kt * y, y) for y in (tl["spine"][0][1], neck_y)])   # the crotch row up to the neck
        off = t0.real - (xt + kt * t0.imag)
        x_at = lambda y: xf + kf * y + off
    ws = [np.ptp([q[0] for q in lm[k]]) / max(1.0, np.ptp([p[0] for p in tl[k]]))
          for k in ("waist", "hips") if tl.get(k) and lm.get(k) and all(tl[k]) and all(lm[k])]
    if ws:
        wid = float(np.clip(np.mean(ws), 0.3, 3.0))
    if not len(P) and T is None:
        return None, rot0, x_at, wid

    def on(z, m, rot, sl, sw):
        l = (z - t0) * np.conj(b)
        return m[:, None] + (l.real[None] * sl[:, None] + 1j * l.imag[None] * sw[:, None]) * (b * np.exp(1j * rot))[:, None]

    def pen(m, rot, sl, sw):
        c = np.zeros(len(m))
        if len(P):
            d = on(P, m, rot, sl, sw) - Q[None]
            c += W_ANCHOR * np.hypot(d.real * X[None], d.imag * Y[None]).mean(1) / L
        if T is not None:
            a = on(T, m, rot, sl, sw)
            c += W_SPINE * np.abs(a.real - (xf + kf * a.imag)).mean(1) / L
        return c
    return pen, rot0, x_at, wid


def _shoulder(fg, side, top, pit) -> complex:
    """The centre of the shoulder ball (canvas px) on side 0 (left in the image) or 1, from the shoulder's top and the
    armpit straight below it: SHOULDER_UP of the way down, half the arm's width in from the shoulder's outer edge (the
    width measured across the arm below the armpit, its rows' runs turned by the arm's slant), kept on the body."""
    (sx, sy), (ax, ay) = top, pit; d = max(4.0, ay - sy); sgn = 1 if side == 0 else -1   # sgn: in, towards the spine
    H, W = fg.shape; y = int(np.clip(round(sy + SHOULDER_UP * d), 0, H - 1)); arm = []
    for yy in range(int(ay) + 2, min(H, int(ay + d))):   # the arm's run beside the torso, nearest it
        rs = [r for r in _runs(fg[yy]) if (r[1] <= ax + 2 if side == 0 else r[0] >= ax - 2)]
        if rs:
            r = max(rs, key=lambda r: r[1]) if side == 0 else min(rs, key=lambda r: r[0])
            arm.append(((r[0] + r[1] - 1) / 2, yy, r[1] - r[0]))
    w = 0.8 * d
    if len(arm) >= 4:
        _, k = _line([q[:2] for q in arm]); w = float(np.clip(np.median([q[2] for q in arm]) / np.hypot(1, k), 0.4 * d, 2 * d))
    run = next((r for r in _runs(fg[y]) if r[0] <= ax < r[1]), None)
    edge = ax if run is None else float(run[0] if side == 0 else run[1] - 1)
    # the ball sits over the armpit: its centre within a quarter arm width of the armpit's column (an arm held out
    # level has no outer shoulder edge in the row: it runs on along the arm)
    x = float(np.clip(edge + sgn * w / 2, ax - w / 4, ax + w / 4))
    for _ in range(int(2 * d)):    # back onto the body (a notch in the outline)
        if fg[y, int(np.clip(round(x), 0, W - 1))]:
            break
        x += sgn
    return complex(x, y)


def _measured(base: Fit, tl: dict, lm: dict, J, V: dict, fg) -> Fit:
    """The torso's rig measured on the figure (A11.13), not stretched from the template's chibi torso: neck on the
    spine at the neck row; each shoulder in its shoulder ball (_shoulder); each hip on the crease from the crotch to
    the outer hip point (HIP_T); the crotch; the pelvis on the spine, as far between waist and crotch as the template's.
    These and the torso's anchors (armpits, shoulder tops, waist, hip points: tl the template's, lm the figure's) make
    a warp (Measured) that the torso's outline, waist seam and limbs' roots go through, so the shape follows the
    figure's own silhouette between the joints. A side the figure doesn't show takes the other side's, mirrored about
    the spine; a joint neither side shows (or no crotch at all) keeps `base`, the template fit."""
    if not lm.get("crotch"):
        return base
    spine = _line(lm["spine"]) if lm.get("spine") and len(lm["spine"]) > 2 else None
    at = lambda y: spine[0] + spine[1] * y
    mirror = lambda p: None if p is None or spine is None else (2 * at(p[1]) - p[0], p[1])
    src, dst, how = [], [], {}

    def pair(name, t, q, kind="measured"):
        if q is not None or name:   # a joint always (the fit's where nothing is measured), an anchor only when measured
            src.append(t); dst.append(complex(*q) if q is not None else base.to_art(t))
            if name:
                how[name] = kind if q is not None else "fit"
    side = lambda pre: sorted((k for k in V["joints"] if k.startswith(pre)), key=lambda k: J(f"{k}.pivot").real)
    cr, nk = lm["crotch"], lm.get("neck"); Ct, Nt, Pt = J("crotch"), J("neck"), J("pelvis")
    pits, tops, hips, waist = list(lm["armpits"]), list(lm["shoulders"]), list(lm["hips"]), lm.get("waist")
    piv, kind = [None, None], ["measured", "measured"]
    for s in (0, 1):   # shoulders: the side's own armpit; a missing top (the column runs on into the head): the other
        if pits[s] and not tops[s] and (tops[1 - s] or nk):   # side's height, else the neck's
            tops[s] = (pits[s][0], (tops[1 - s] or nk)[1]); kind[s] = "top mirrored" if tops[1 - s] else "top at neck"
        if pits[s] and tops[s]:
            piv[s] = _shoulder(fg, s, tops[s], pits[s])
    for s in (0, 1):   # no armpit on a side (hair over it): the other side's shoulder, mirrored
        if piv[s] is None and piv[1 - s] is not None and spine is not None:
            q = mirror((piv[1 - s].real, piv[1 - s].imag)); piv[s] = complex(*q); kind[s] = "mirrored"
            pits[s], tops[s] = mirror(pits[1 - s]), mirror(tops[1 - s])
    for s in (0, 1):
        if hips[s] is None and hips[1 - s]:
            hips[s] = mirror(hips[1 - s])
    pair("crotch", Ct, cr)
    pair("neck", Nt, nk)   # the neck run's middle: the spine line, read below the armpits, drifts off it up there
    yp = None   # the pelvis: as far between waist and crotch (or neck and crotch) as the template's
    if waist and tl.get("waist"):
        tw = tl["waist"][0][1]; yp = waist[0][1] + (Pt.imag - tw) / max(1.0, Ct.imag - tw) * (cr[1] - waist[0][1])
    elif nk:
        yp = nk[1] + (Pt.imag - Nt.imag) / max(1.0, Ct.imag - Nt.imag) * (cr[1] - nk[1])
    pair("pelvis", Pt, None if yp is None or spine is None else (at(yp), yp))
    for s, k in enumerate(side("arm")):
        pair(f"{k}.pivot", J(f"{k}.pivot"), None if piv[s] is None else (piv[s].real, piv[s].imag), kind[s])
    along = {}
    for s, k in enumerate(side("leg")):
        h = hips[s]; q = None if not h else (cr[0] + HIP_T * (h[0] - cr[0]), cr[1] + HIP_T * (h[1] - cr[1]))
        pair(f"{k}.pivot", J(f"{k}.pivot"), q, "measured" if lm["hips"][s] else "mirrored")
        if h and abs(complex(*h) - complex(*cr)) > 4:
            along[f"{k}.pivot"] = (complex(*h) - complex(*cr)) / abs(complex(*h) - complex(*cr))
    for name, mine in (("armpits", pits), ("shoulders", tops), ("hips", hips), ("waist", waist or [None, None])):
        for s in (0, 1):   # the outline's anchors: only what both show
            t = (tl.get(name) or [None, None])[s]
            if t and mine[s]:
                pair(None, complex(*t), mine[s])
    keep = []   # a template point on top of an earlier one would make the warp tear: the joint (first) wins
    for i, t in enumerate(src):
        if all(abs(t - src[j]) > 3 for j in keep):
            keep.append(i)
    s_, w_, a_ = _tps([src[i] for i in keep], [dst[i] for i in keep])
    m = Measured(base.t0, base.m0, base.b, base.rot, base.s_len, base.s_wid, base.score, s_, w_, a_, how, along)
    m.m0 = complex(m.to_art(Pt))
    return m


def _map_score(f, inside, ring, fg) -> float:
    """A fitted part's score (as _scores) through any Fit's map."""
    H, W = fg.shape

    def on(P):
        a = np.asarray(f.to_art(P)); x, y = np.round(a.real).astype(int), np.round(a.imag).astype(int)
        ok = (x >= 0) & (y >= 0) & (x < W) & (y < H)
        return float((ok & fg[np.clip(y, 0, H - 1), np.clip(x, 0, W - 1)]).mean()) if len(P) else 0.0
    return 0.65 * (on(inside) if len(inside) else 1.0) + 0.35 * (1 - on(ring) if len(ring) else 1.0)


def fit_view(V: dict, parts: dict, fg: np.ndarray, seed: int = 7) -> dict:
    """{part: Fit}: the template view V (its rendered `parts` on the paint canvas) laid on the figure mask fg. The
    search starts from the figure's own proportions (landmarks: neck, crotch, ground), so a figure with a small head and
    long legs is found as well as one built like the template."""
    rng = np.random.default_rng(seed); S = parts[V["order"][0]][0].shape[0] / rig.PX
    masks = {n: parts[n][0][..., 3] > 127 for n in V["order"]}; figure = np.any(list(masks.values()), 0)
    pin = {n: _sample(m, N_IN, rng) for n, m in masks.items()}
    prg = {n: _sample(_ring(m, figure, RING), N_RING, rng) for n, m in masks.items()}
    J = lambda name: complex(*(np.array(rig.joint(V, name), float) * S))
    unit = lambda z: z / (abs(z) or 1.0)
    out = {}
    # the figure's proportions against the template's: where the pelvis is, and how long torso, head and legs are
    lm = landmarks(fg); tys = np.nonzero(figure.any(1))[0]; t_top, t_ground = float(tys[0]), float(tys[-1] + 1)
    Pt, Ct, Nt = J("pelvis"), J("crotch"), J("neck")
    s_torso = s_head = s_leg = 1.0; m_pelvis = Pt
    if lm["crotch"]:
        Ca = complex(*lm["crotch"]); s_leg = (lm["ground"] - Ca.imag) / max(1.0, t_ground - Ct.imag)
        if lm["neck"]:
            s_torso = (Ca.imag - lm["neck"][1]) / max(1.0, Ct.imag - Nt.imag)
        m_pelvis = Ca + (Pt - Ct) * s_torso
    if lm["neck"]:
        s_head = (lm["neck"][1] - lm["top"]) / max(1.0, Nt.imag - t_top)
    s_torso, s_head, s_leg = (float(np.clip(v, 0.3, 3.0)) for v in (s_torso, s_head, s_leg))
    fys, fxs = np.nonzero(fg)
    legs = sorted((k for k in V["joints"] if k.startswith("leg")), key=lambda k: V["joints"][k]["end"][0])

    def leg_scale(k):   # the leg's length from the art: hip (the fitted torso's) to that leg's ankle
        ank = lm["ankles"][legs.index(k)] if len(legs) == 2 else None
        if not ank:
            return None, None
        j = V["joints"][k]; piv, end = complex(*j["pivot"]) * S, complex(*j["end"]) * S
        return float(np.clip(abs(complex(*ank) - out["torso"].to_art(piv)) / max(1.0, abs(end - piv)), 0.3, 3.0)), complex(*ank)

    def arm_scale(k):   # the arm's length from the art: shoulder (the fitted torso's) to the figure's far point that side
        j = V["joints"][k]; piv, tip = complex(*j["pivot"]) * S, complex(*j["tip"]) * S
        if not lm["neck"] or abs(tip.real - piv.real) < 8:
            return None, None
        x = fxs.max() if tip.real > piv.real else fxs.min(); far = complex(x, fys[fxs == x].mean())
        if far.imag < lm["neck"][1]:   # an ear or the head sticks out further than the hand
            return None, None
        return float(np.clip(abs(far - out["torso"].to_art(piv)) / max(1.0, abs(tip - piv)), 0.3, 3.0)), far
    # torso: around the pelvis, its own height and width; turned and placed sideways by the spine, as wide as waist and
    # hips say, its anchors (armpits, shoulder tops, hip points, spine) held to the figure's
    t = Pt; b = unit(Nt - t); tl = landmarks(figure)
    pen, rot0, x_at, wid = _anchors(tl, lm, t, b, s_torso * abs(Ct - Nt), Nt.imag)
    if x_at is not None:
        m_pelvis = complex(x_at(m_pelvis.imag), m_pelvis.imag)
    wids = np.arange(0.4, 1.61, 0.1) if wid is None else wid / s_torso * np.arange(0.6, 1.67, 0.07)
    f, _ = _best(t, b, pin["torso"], prg["torso"], fg, m_pelvis, range(-36, 37, 6), rot0 + np.radians(np.arange(-15, 16, 5)),
                 s_torso * np.arange(0.7, 1.36, 0.05), wids, ref=s_torso, pen=pen)
    out["torso"] = _refine(f, pin["torso"], prg["torso"], fg, ref=s_torso, pen=pen)
    # then its joints and outline measured on the figure: that fit is only the fallback for what the figure doesn't show
    m = _measured(out["torso"], tl, lm, J, V, fg)
    if m is not out["torso"]:
        m.score = _map_score(m, pin["torso"], prg["torso"], fg); out["torso"] = m
    # a measured root doesn't slide; a mirrored one is a guess (a three-quarter body isn't symmetric): its limb may
    # move it further than a fitted one
    how = getattr(out["torso"], "how", {}); hung = {k for k, v in how.items() if v in ("measured", "top mirrored", "top at neck")}
    # head: from the neck, one scale (its outline comes from the art anyway)
    t = Nt; m0 = out["torso"].to_art(t)
    if lm["neck"] and lm["crotch"]:
        m0 = complex(m0.real, lm["neck"][1])   # the art says where the neck is; the torso fit says where sideways
    f, _ = _best(t, 1j, pin["head"], prg["head"], fg, m0, np.arange(-36, 37, 6) * float(np.clip(s_head, 0.4, 1.0)),
                 np.radians(np.arange(-20, 21, 5)), s_head * np.arange(0.6, 1.41, 0.05), (1.0,), ref=s_head)
    out["head"] = _refine(f, pin["head"], prg["head"], fg, ref=s_head)
    # limbs: a chain with one length scale; each segment its own angle and width, the hand a little freedom in length
    for k in sorted({n.split(".")[0] for n in V["limbs"]}):
        names = [f"{k}.{s}" for s in ("upper", "lower", "hand")]
        bone = {n: (J(V["limbs"][n]["from"]), J(V["limbs"][n]["to"])) for n in names}
        best = None; leg = k.startswith("leg"); est, goal = leg_scale(k) if leg else arm_scale(k)
        root_ = out["torso"].to_art(bone[names[0]][0]); fixed = f"{k}.pivot" in hung
        u = getattr(out["torso"], "along", {}).get(f"{k}.pivot") if fixed else None   # a hip stays on its crease
        root_sh = ([d * u for d in range(-12, 13, 6)] if u is not None else (0,)) if fixed else \
            range(-24, 25, 6) if how.get(f"{k}.pivot") == "mirrored" else range(-12, 13, 6)
        s_mid = est or (s_leg if k.startswith("leg") else float(np.sqrt(s_torso * s_leg)))
        for s in s_mid * (LIMB_NEAR if est else LIMB_SCALES):   # measured: search near it; not: the whole range
            chain, total = {}, 0.0; parent = out["torso"]
            for n in names:
                t0, t1 = bone[n]; seg = n.split(".")[1]
                f, v = _best(t0, unit(t1 - t0), pin[n], prg[n], fg, parent.to_art(t0),
                             (0,) if seg == "lower" else root_sh if seg == "upper" else range(-6, 7, 6),
                             np.radians(np.arange(-132, 133, 6)) if seg == "hand" else np.radians(np.arange(-72, 73, 6)),
                             s * HAND_LENS if seg == "hand" else (s,), LIMB_WIDS, ref=s)
                chain[n] = f; total += v; parent = f
            total -= LIMB_STRAY * abs(np.log(s / s_mid))
            if goal is not None:   # the measured ankle / hand tip: the chain has to arrive there
                reach = chain[names[2]].m0 if leg else chain[names[2]].to_art(bone[names[2]][1])
                total -= W_REACH * abs(reach - goal) / max(1.0, abs(goal - root_))
            if best is None or total > best[0]:
                best = (total, chain, s)
        _, chain, s = best; parent = was = out["torso"]
        for n in names:   # refine down the chain, each child re-hung on its refined parent (keeping its joint's slide)
            f = chain[n]; slide = f.m0 - was.to_art(f.t0)
            g = _refine(Fit(f.t0, parent.to_art(f.t0) + slide, f.b, f.rot, f.s_len, f.s_wid), pin[n], prg[n], fg, ref=s,
                        shift=0 if n.endswith(".lower") or (n.endswith(".upper") and fixed and u is None) else 4,
                        along=u if n.endswith(".upper") else None)
            out[n] = g; was = f; parent = g
    return out


# ----------------------------------------------------------------------------- the build's template

def build_template(V: dict, fits: dict, S: float) -> dict:
    """The build's template view: V with its joints moved onto the figure (fits are in canvas px, S canvas px per rig
    px) and its outlines stretched as fitted. Limb outlines stay in their bone's frame; joint caps stay round."""
    out = copy.deepcopy(V)
    rg = lambda z: [round(float(z.real) / S, 1), round(float(z.imag) / S, 1)]
    cx = lambda p: complex(p[0], p[1]) * S
    for k in sorted({n.split(".")[0] for n in V["limbs"]}):
        up, lo, hd = fits[f"{k}.upper"], fits[f"{k}.lower"], fits[f"{k}.hand"]; j = V["joints"][k]
        new = {"pivot": up.m0, "mid": up.to_art(cx(j["mid"])), "end": hd.m0, "tip": hd.to_art(cx(j["tip"]))}
        out["joints"][k] = {n: rg(z) for n, z in new.items()}
        out["joints"][k]["R"] = round(float(j["R"]) * up.s_wid, 1)
        for seg, a, b_ in (("upper", "pivot", "mid"), ("lower", "mid", "end"), ("hand", "end", "tip")):
            f = fits[f"{k}.{seg}"]; L0 = abs(cx(j[b_]) - cx(j[a])) or 1.0; L1 = abs(new[b_] - new[a]) or 1.0
            cap = L0 * f.s_wid / L1   # a cap's reach past its joint follows the width, so it stays round
            pts = []
            for t, n in V["limbs"][f"{k}.{seg}"]["points"]:
                t2 = t * cap if t < 0 else (1 + (t - 1) * cap if t > 1 else t)
                pts.append([round(float(t2), 3), round(float(n) * f.s_wid, 1)])
            out["limbs"][f"{k}.{seg}"]["points"] = pts
    tor, head = fits["torso"], fits["head"]
    measured = getattr(tor, "how", {}).get("neck") == "measured"   # the neck row on the spine, else where the head sat
    out["joints"]["neck"] = rg(tor.to_art(cx(V["joints"]["neck"])) if measured else head.m0); out["joints"]["pelvis"] = rg(tor.m0)
    out["joints"]["crotch"] = rg(tor.to_art(cx(V["joints"]["crotch"])))
    out["shapes"]["torso"]["points"] = [rg(tor.to_art(cx(p))) for p in V["shapes"]["torso"]["points"]]
    out["shapes"]["head"]["points"] = [rg(head.to_art(cx(p))) for p in V["shapes"]["head"]["points"]]
    fc = V["shapes"]["head"].get("face")
    if fc:
        out["shapes"]["head"]["face"] = {"eyes": [rg(head.to_art(cx(p))) for p in fc["eyes"]], "mouth": rg(head.to_art(cx(fc["mouth"]))),
                                         "center": [rg(head.to_art(cx(p))) for p in fc["center"]]}
    w = V["seams"]["waist"]
    out["seams"]["waist"] = {"y": rg(tor.to_art(cx([V["joints"]["pelvis"][0], w["y"]])))[1], "bow": w.get("bow", 0.18)}
    return out


# ----------------------------------------------------------------------------- cut

def _unit(z):
    return z / (abs(z) or 1.0)


def _bone_cost(P, a, b, pts, S):
    """A limb segment's distance for points P (complex): from its bone a-b, in half-widths of its fitted outline
    (`pts`: [t, n] in the bone's frame, rig px; each side its own, since the bone needn't run down the middle)."""
    d = b - a; t = np.clip(((P - a) * np.conj(d)).real / max(abs(d) ** 2, 1e-9), 0, 1); r = P - (a + t * d)
    side = lambda s: [abs(q) for u, q in pts if 0 <= u <= 1 and q * s > 0] or [abs(q) for _, q in pts] or [10.0]
    w = np.where((r * np.conj(d)).imag > 0, np.mean(side(1)), np.mean(side(-1))) * S
    return np.abs(r) / np.maximum(2.0, w)


def _shape_cost(mask, P, n_edge=600):
    """A part drawn as a filled shape (torso, head), as a bone's distance for points P: 0 at its deepest, 1 on its
    outline, then one more per half-width (its deepest inside distance) beyond it."""
    ys, xs = np.nonzero(mask & ~imageops.erode_cross(mask, 1)); k = np.linspace(0, len(xs) - 1, min(n_edge, len(xs))).astype(int)
    E = xs[k] + 1j * ys[k]
    near = lambda Z: np.concatenate([np.abs(Z[i:i + 20000, None] - E[None]).min(1) for i in range(0, len(Z), 20000)] or [[]])
    iy, ix = np.nonzero(mask); k = np.linspace(0, len(ix) - 1, min(3000, len(ix))).astype(int)
    w = max(2.0, float(near(ix[k] + 1j * iy[k]).max()))
    H, W = mask.shape; inside = mask[np.clip(np.round(P.imag).astype(int), 0, H - 1), np.clip(np.round(P.real).astype(int), 0, W - 1)]
    d = near(P)
    return np.where(inside, 1 - d / w, 1 + d / w)


def _cuts(V: dict, n: str, J) -> list:
    """[(point, normal)]: the lines through part n's joints that split it from its neighbours; n may only own the
    normal's side of each. Across the limb at elbow / knee and wrist / ankle (the bisector of the two bones), the
    crease from the crotch through the hip joint (leg against torso), the neck's row (head against torso). The
    shoulder has none: the arm's round end around its pivot is the arm's."""
    def across(k, j):   # (joint, normal towards the child segment)
        a, m, b = {"mid": ("pivot", "mid", "end"), "end": ("mid", "end", "tip")}[j]
        p, q, r = J(f"{k}.{a}"), J(f"{k}.{m}"), J(f"{k}.{b}")
        return q, _unit(_unit(q - p) + _unit(r - q)) if abs(_unit(q - p) + _unit(r - q)) > 0.2 else _unit(q - p)

    def crease(k):      # (hip joint, normal towards the leg)
        piv = J(f"{k}.pivot"); u = piv - J("crotch"); nrm = _unit(u) * 1j if abs(u) > 4 else 1j
        return piv, (nrm if ((J(f"{k}.mid") - piv) * np.conj(nrm)).real >= 0 else -nrm)
    legs = sorted(k for k in V["joints"] if k.startswith("leg"))
    if n == "head":
        return [(J("neck"), -1j)]
    if n == "torso":
        return [(J("neck"), 1j)] + [(p, -m) for p, m in map(crease, legs)]
    k, seg = n.split(".")
    if seg == "upper":
        q, m = across(k, "mid")
        return [(q, -m)] + ([crease(k)] if k in legs else [])
    if seg == "lower":
        (q, m), (q2, m2) = across(k, "mid"), across(k, "end")
        return [(q, m), (q2, -m2)]
    return [across(k, "end")]


def labels(order, shapes: dict, fg: np.ndarray, V: dict) -> np.ndarray:
    """Every figure pixel's part (index into `order`, -1 = background), owned by the bones: each pixel goes to the part
    whose bone is nearest, counted in that bone's half-widths (a limb from its bone segment and the mean width of its
    fitted outline; the torso and head from their fitted shapes, 1 on the outline). Two parts that meet at a joint are
    split by a line through it instead (_cuts), so on a body shaped unlike the template the borders still fall at the
    joints, not where the template's shapes overlap. A part's pieces cut off from its main one (and anything left
    without an owner) go to the parts around them."""
    S = shapes[order[0]][0].shape[0] / rig.PX; J = lambda n: complex(*(rig.joint(V, n) * S))
    lab = np.full(fg.shape, -1, np.int16); ys, xs = np.nonzero(fg)
    if not len(xs):
        return lab
    P = xs + 1j * ys; cost = np.empty((len(order), len(P)))
    for i, n in enumerate(order):
        if n in V["limbs"]:
            L = V["limbs"][n]; cost[i] = _bone_cost(P, J(L["from"]), J(L["to"]), L["points"], S)
        else:
            cost[i] = _shape_cost(shapes[n][0][..., 3] > 127, P)
        for p, m in _cuts(V, n, J):
            cost[i][((P - p) * np.conj(m)).real < 0] = np.inf
    ok = np.isfinite(cost.min(0)); lab[ys[ok], xs[ok]] = cost.argmin(0)[ok]
    allowed = np.zeros((len(order),) + fg.shape, bool); allowed[:, ys, xs] = np.isfinite(cost)
    lab = _grow(_main_pieces(lab), fg, allowed)   # a stray's pixels go to a neighbour on the right side of the lines
    return _grow(lab, fg)                         # and whatever none of them may own, to any neighbour


def _grow(lab, fg, allowed=None):
    """lab grown through the art (4 neighbours) until every figure pixel has an owner; with `allowed` ({part, y, x}),
    a part only grows where it may own."""
    for _ in range(600):
        todo = fg & (lab < 0)
        if not todo.any():
            break
        new = lab.copy()
        for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
            r = np.roll(lab, sh, ax); take = todo & (new < 0) & (r >= 0)
            if allowed is not None:
                y, x = np.nonzero(take); take[y, x] = allowed[r[y, x], y, x]
            new[take] = r[take]
        if (new == lab).all():
            break
        lab = new
    return lab


def _main_pieces(lab: np.ndarray) -> np.ndarray:
    """lab with each part's pieces (4 neighbours) other than its biggest set to -1: nearest-bone ownership can leave a
    stray bit of a part across a gap in the art, and a stray piece would ride along with the wrong part."""
    ys, xs = np.nonzero(lab >= 0); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sub = np.pad(lab[y0:y1, x0:x1], 1, constant_values=-1); on = sub >= 0; H, W = sub.shape; big = H * W
    cur = np.where(on, np.arange(big).reshape(H, W), big)
    while True:   # each pixel: the smallest flat index of its piece (spread to equal neighbours, then jump)
        n = cur
        for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
            n = np.where(on & (np.roll(sub, sh, ax) == sub), np.minimum(n, np.roll(cur, sh, ax)), n)
        n = np.where(on, np.append(n.ravel(), big)[n], big)
        if (n == cur).all():
            break
        cur = n
    for i in np.unique(sub[on]):
        m = sub == i; ids, cnt = np.unique(cur[m], return_counts=True)
        sub[m & (cur != ids[cnt.argmax()])] = -1
    out = lab.copy(); out[y0:y1, x0:x1] = sub[1:-1, 1:-1]
    return out


def parts_from(order, shapes: dict, lab: np.ndarray) -> tuple:
    """(own, alpha) masks per part. A part shows its own pixels; its shape may reach on under the parts drawn over it
    (the hidden end, painted later), never over the ones drawn before it: put together, the parts are the figure."""
    own = {n: lab == i for i, n in enumerate(order)}; alpha = {}
    for i, n in enumerate(order):
        above = lab > i
        alpha[n] = own[n] | ((shapes[n][0][..., 3] > 127) & above)
    return own, alpha


# Round joints. A limb turns about its pivot as a flat piece, so at a root joint (shoulder, hip) both parts are cut
# round about it: a disc centred on the pivot, as wide as the figure is there (inside its outline). Inside a shoulder's
# disc whichever of arm and torso is drawn on top (the view's `order`) shows the art, the other continues whole under
# it; a hip's disc is always the torso's (the clothes cross it), a thigh under the torso continues under it, one drawn
# over keeps out of it. A disc turned about its centre is the same disc, and the limb's pixels outside it stay outside
# it, so turning the limb neither opens a gap nor swings a corner out. The
# discs are recorded in the view (V["discs"], rig px) and recomputed on every cut from the joints, so a nudged pivot
# (with_joints) takes its disc along and a kept proposal stays good (the fit doesn't change).
DISC_RANGE = (0.5, 1.6)   # a disc's radius against the joint's R, when the figure's width there can't be read
DISC_BEHIND = 2.5         # how far (in disc radii) a limb's pixels behind its pivot go to the torso
LINE_DARK = 0.45          # a baked line pixel: below this share of the way from the line's brightness to the brightest
                          # pixel within LINE_NEAR px (flat dark cloth or hair is not a line: it has no bright beside it)
LINE_NEAR = 4
LINE_STEP = 60            # ... and at least this much darker (sum of rgb) than that brightest pixel


def _box(p, r, N):
    return max(0, int(p.real - r)), max(0, int(p.imag - r)), min(N, int(p.real + r) + 2), min(N, int(p.imag + r) + 2)


def _line_of(rgb, fg) -> tuple:
    """(width px, brightness) of the figure's baked line: line_width on its silhouette, the median of that ring."""
    px = rgb[fg].astype(int); med = np.median(px[px.sum(1) > 300], 0) if (px.sum(1) > 300).any() else np.array([200] * 3)
    lw = max(1, ppt.line_width(fg, rgb, med)); ring = fg & ~imageops.erode_cross(fg, lw)
    return lw, float(np.median(rgb[ring].astype(int).sum(1))) if ring.any() else 90.0


def round_joints(V: dict, order, lab: np.ndarray, fg: np.ndarray, rgb: np.ndarray) -> tuple:
    """(lab, discs) with the shoulders and hips cut round (see above). Per root joint k: the disc's radius is the
    pivot's distance to the background less the line (kept within DISC_RANGE x R); the part that shows the disc
    ("over": at a shoulder the one on top, at a hip the torso) owns the figure in it; the limb's pixels outside the disc
    behind its pivot (across the bone: shoulder top, outer hip) or past the disc on the body's side of the bone
    (armpit, chest, crotch) go to the torso, within DISC_BEHIND radii. Only the limb's and the torso's pixels change
    hands (hair over a shoulder stays the head's). discs: {k: {"c": canvas complex, "R": px, "over", "under": the part
    continuing under the disc or None, "u": bone direction, "spine": the body's side, "limb"}}."""
    lab = lab.copy(); N = fg.shape[0]; S = N / rig.PX; ti = order.index("torso"); lw, _ = _line_of(rgb, fg); discs = {}
    for k in _limbs(V):
        j = V["joints"][k]; p = complex(*(rig.joint(V, f"{k}.pivot") * S)); u = _unit(complex(*(rig.joint(V, f"{k}.mid") * S)) - p)
        Rj = float(j["R"]) * S; h = DISC_RANGE[1] * Rj * DISC_BEHIND + lw + 4; x0, y0, x1, y1 = _box(p, h, N)
        sub = fg[y0:y1, x0:x1]; yy, xx = np.mgrid[y0:y1, x0:x1]; P = xx + 1j * yy
        bg = P[~sub]; d = float(np.abs(bg - p).min()) if len(bg) else h
        R = round(float(np.clip(d - lw, DISC_RANGE[0] * Rj, DISC_RANGE[1] * Rj)) / S, 1) * S   # as recorded (rig px)
        r = np.abs(P - p); disc = r <= R; q = (P - p) * np.conj(u); behind = q.real < 0
        spine = 1 if ((complex(*(rig.joint(V, "pelvis") * S)) - p) * np.conj(u)).imag > 0 else -1
        inner = q.imag * spine > R   # past the disc on the body's side of the bone: armpit, chest, crotch (the bone cost
                                     # gives a limb body there; turning, it would leave a hole)
        i = order.index(f"{k}.upper"); L = lab[y0:y1, x0:x1]
        # who shows the disc: at a shoulder the part on top (the arm's ball turns with it when it is in front); at a hip
        # always the torso: the clothes cross the hip (briefs, belt, skirt) and their hem must not turn with the thigh.
        # A thigh drawn over the torso then keeps out of the disc, one under it continues under the disc
        top = max(i, ti) if k.startswith("arm") else ti; low = min(i, ti) if top == max(i, ti) else None
        L[(L == i) & (behind | inner) & ~disc & (r < DISC_BEHIND * R)] = ti
        L[((L == i) | (L == ti)) & disc & sub] = top
        discs[k] = {"c": p, "R": R, "over": order[top], "under": None if low is None else order[low], "u": u, "spine": spine,
                    "limb": f"{k}.upper"}
    return lab, discs


def _disc_mask(c: complex, R: float, N: int) -> np.ndarray:
    yy, xx = np.ogrid[:N, :N]
    return (xx - c.real) ** 2 + (yy - c.imag) ** 2 <= R * R


def round_alpha(order, lab, fg, alpha: dict, discs: dict) -> dict:
    """alpha with the lower part of each round joint whole inside its disc (on the figure, under parts drawn over it).
    A limb under the torso keeps no hidden end near its pivot outside the disc behind the pivot or on its outer side:
    its shape's round cap there is wider than the figure and would swing out past the torso's silhouette as the limb
    turns. On the body's side it keeps it (turning out, it fills the armpit). A thigh drawn over the torso at a hip
    the torso shows has nothing in the disc."""
    alpha = dict(alpha); N = fg.shape[0]; yy, xx = np.ogrid[:N, :N]
    for k, dk in discs.items():
        disc = _disc_mask(dk["c"], dk["R"], N); n = dk["under"]
        if n is None:
            alpha[dk["limb"]] = alpha[dk["limb"]] & ~disc
            continue
        lo = order.index(n); alpha[n] = alpha[n] | (disc & fg & (lab > lo))
        if n != "torso":
            q = (xx - dk["c"].real + 1j * (yy - dk["c"].imag)) * np.conj(dk["u"])
            out_ = (q.real < 0) | (q.imag * dk["spine"] < 0)
            alpha[n] = alpha[n] & ~(_disc_mask(dk["c"], DISC_BEHIND * dk["R"], N) & ~disc & (lab != lo) & out_)
    return alpha


def _flow(col, known, todo, steps):
    """col (float rgb) with `todo` filled from `known` outward (the mean of the known 8 neighbours, step by step);
    what is still unreached takes the known pixels' median."""
    known = known.copy(); col = col.copy()
    for _ in range(steps):
        t = todo & ~known
        if not t.any():
            break
        acc = np.zeros_like(col); cnt = np.zeros(known.shape)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            kk = np.roll(known, (dy, dx), (0, 1)); cc = np.roll(col, (dy, dx), (0, 1)); acc[kk] += cc[kk]; cnt[kk] += 1
        take = t & (cnt > 0); col[take] = acc[take] / cnt[take][:, None]; known |= take
    left = todo & ~known
    if left.any():
        col[left] = np.median(col[known], 0) if known.any() else 200.0
    return col


def disc_colours(c: Cut) -> dict:
    """{part: (mask, rgb)}: the colours a cut's parts take inside their round joints' discs instead of the figure's.
    At a shoulder the part on top loses the figure's baked line inside the disc (armpit crease, shoulder line, the
    arm's contour), filled from its own pixels around: on the arm they would ride along and stick out as it swings
    far, on the torso they would stay where the arm was and cross it once it turns. A hip's disc is the torso's and
    keeps its lines: there they are the clothes' hem (the briefs' leg opening), which doesn't move. The silhouette's
    outer line is outside the disc. The part under it gets its
    own colours continued over its hidden part of the disc (a thigh under the torso stays thigh, never the briefs' or
    a skin tint)."""
    from PIL import ImageFilter   # here, not at the top: the fit's code hash (fit_code) covers the imports
    discs = dict(c.V.get("discs") or {}); N = c.fg.shape[0]; S = N / rig.PX; out = {}
    for k, f in (c.V.get("feet") or {}).items():   # a turned foot's ankle (turn_feet): its hidden disc under the shin
        if isinstance(f, dict) and f.get("disc"):   # in the foot's own colours too
            discs[f"{k}.ankle"] = {"c": f["disc"]["c"], "R": f["disc"]["R"], "over": f"{k}.lower", "under": f"{k}.hand"}
    if not discs:
        return out
    lw, line = _line_of(c.rgb, c.fg); inner = imageops.erode_cross(c.fg, lw + 1); lum = c.rgb.astype(int).sum(-1)
    for k, dk in discs.items():
        p = complex(*dk["c"]) * S; R = dk["R"] * S; x0, y0, x1, y1 = _box(p, R + 3 * LINE_NEAR + 4, N); sl = np.s_[y0:y1, x0:x1]
        yy, xx = np.ogrid[y0:y1, x0:x1]; disc = (xx - p.real) ** 2 + (yy - p.imag) ** 2 <= R * R
        L = lum[sl]; hi = np.asarray(Image.fromarray((L // 3).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * LINE_NEAR + 1)), int) * 3
        dark = (L < line + LINE_DARK * (hi - line)) & (hi - L > LINE_STEP)
        for n, todo in ((dk["over"], disc & c.own[dk["over"]][sl] & dark & inner[sl] & k.startswith("arm")),
                        (dk["under"], disc & c.alpha[dk["under"]][sl] & ~c.own[dk["under"]][sl] if dk["under"] else None)):
            if todo is None or not todo.any():
                continue
            known = c.own[n][sl] & ~dark & inner[sl] & ~todo   # not the outline nor its fade to white
            col = _flow(c.rgb[sl].astype(float), known, todo, int(2 * R) + 4)
            m, rgb_ = out.get(n, (np.zeros((N, N), bool), c.rgb.copy()))
            m[sl] |= todo; rgb_[sl][todo] = np.clip(col[todo], 0, 255).astype(np.uint8); out[n] = (m, rgb_)
    return out


# Feet turned to the rig. Every figure comes with the near foot in profile and the far one toes-on (front) or heel-on
# (back), whatever the prompt says (A11.6): cut as they stand, one foot slides sideways like a flipper in the walk and
# a heel-on one trails a flap at the ankle. So the cut turns each foot part about its ankle to the Template's foot
# direction for the view (foot_aim), its pixels, shape and tip with it, and the two feet end parallel. A foot too short
# to turn into shape (foreshortened: its length under FOOT_SHORT ankle widths) takes the other foot's turned pixels,
# scaled to its own ankle; with both short, the Template's foot shape in the foot's own colours. The ankle stays as
# the figure has it (the foot's pixels within its width of the ankle don't move), what the turn opens beside it is
# closed and given the figure's line. This changes the rest pose on purpose: the Cut keeps the figure as approved
# (FeetCut.figure_rgb) and rebuilt_error leaves the feet out (feet_zone). Done after the labels, so the fit and a kept
# proposal stay as they are (the proposal keeps the view as fitted, V_fit).
FOOT_SHORT = 1.9   # a foot spreading less than this x its ankle's width across the shin is foreshortened: replaced
                   # (on the 18 test views: toes-on and heel-on 1.55-1.87, profile and three-quarter 1.93-2.96)
FOOT_DEEP = 5.0    # a foot part reaching further than this x its ankle's width down the shin's line holds shin: the
                   # ankle sits up the leg (fix it in the joint check), the foot is left as it is (test views: feet
                   # 1.1-4.2, the two anime backs whose ankle sits mid-shin 6.1 and 7.0)
FOOT_FAR = 0.8     # which way a foot's long axis points: towards the mean of its pixels beyond this quantile of their
                   # distance from the ankle
FOOT_MIN = 10.0    # degrees: a foot this close to the aim stays as it is (a small turn gains less than its seam costs)
FOOT_COPY = (0.8, 1.25)   # a copied foot's scale (this ankle's width / the other's), kept within: a heel-on ankle
                          # reads narrow (the Achilles), and the far foot is hardly smaller than the near one
FOOT_MIRROR = 100  # degrees: a turn further than this is a mirror (about the shin) and the rest: never a sole on top


@dataclass
class FeetCut(Cut):
    figure_rgb: np.ndarray = None   # the placed figure as approved (before the feet turned)
    figure_fg: np.ndarray = None
    feet_zone: np.ndarray = None    # where the turn may change the figure (rebuilt_error leaves it out)
    V_fit: dict = None              # the view before the feet turned: what a proposal keeps


def foot_aim(V0: dict, base: dict) -> complex:
    """The view's foot direction (unit, canvas px, y down): the base Template's two feet (`base`: its rendered parts)
    read as foot_reading reads a figure's, averaged, so the two feet of every build end parallel."""
    S = base[V0["order"][0]][0].shape[0] / rig.PX; u = []
    for k in (k for k in _limbs(V0) if k.startswith("leg")):
        lo = base[f"{k}.lower"][0][..., 3] > 127
        r = foot_reading((base[f"{k}.hand"][0][..., 3] > 127) & ~lo, lo, *(complex(*(rig.joint(V0, f"{k}.{j}") * S)) for j in ("end", "mid")))
        u += [r["d"]] if r else []
    return _unit(sum(u))


def foot_reading(foot: np.ndarray, lower: np.ndarray, ankle: complex, knee: complex) -> dict | None:
    """A foot part's own direction off its pixels (not its tip, which the fit often misplaces): {"d": unit along its
    long axis, heel to toes, pointing the way the ankle -> its far pixels does, "deg", "w": the shin's width just above
    the ankle (its narrow rows, across the shin; "off": its middle off the ankle, across), "spread": the foot's own
    width across the shin, "short": spread / the width of the shin's whole band above the ankle (FOOT_SHORT), "deep": how far it reaches down the shin's line (px)}; None without pixels.
    A foot seen toes-on or heel-on hardly spreads past its ankle's width (FOOT_SHORT)."""
    ys, xs = np.nonzero(foot)
    if len(xs) < 20:
        return None
    z = xs + 1j * ys - ankle; r = np.abs(z); far = _unit(z[r >= np.quantile(r, FOOT_FAR)].mean())
    sh = _unit(ankle - knee); q = z * np.conj(sh); ly, lx = np.nonzero(lower); ql = (lx + 1j * ly - ankle) * np.conj(sh)
    lo = z[q.real >= np.quantile(q.real, 0.5)]; zc = lo - lo.mean()   # the long axis of its lower half (heel -> toes:
    d = complex(*np.linalg.eigh(np.cov(np.stack([zc.real, zc.imag])))[1][:, 1])   # the sole's way, not the ankle's
    d = d if (d * np.conj(far)).real >= 0 else -d                                  # height nor a bit of shin over it); q = z * np.conj(sh); ly, lx = np.nonzero(lower); ql = (lx + 1j * ly - ankle) * np.conj(sh)
    spread = float(np.quantile(q.imag, 0.99) - np.quantile(q.imag, 0.01)); rows = []
    for y in range(-44, -4, 4):   # the shin's rows above the ankle; its narrow ones (the foot's toes can show beside it)
        b = ql.imag[(ql.real >= y) & (ql.real < y + 4)]
        if len(b) > 8:
            rows.append((np.quantile(b, 0.98) - np.quantile(b, 0.02), np.quantile(b, 0.02), np.quantile(b, 0.98)))
    _, lo_, hi_ = sorted(rows)[len(rows) // 4] if rows else (0, -spread / 4, spread / 4)
    w = float(hi_ - lo_); band = ql.imag[(ql.real > -30) & (ql.real < -4)]   # the whole band: what FOOT_SHORT is set on
    wb = float(np.quantile(band, 0.99) - np.quantile(band, 0.01)) if len(band) > 20 else 2 * w
    return {"d": d, "deg": round(float(np.degrees(np.angle(d))), 1), "w": max(6.0, w), "off": float(lo_ + hi_) / 2,
            "short": spread / max(6.0, wb), "spread": spread,
            "deep": float(np.quantile(q.real, 0.99))}


def _warp(src: np.ndarray, a0: complex, a1: complex, k: complex, u: complex | None, box) -> np.ndarray:
    """src (H, W[, C]) carried by p -> a1 + k * M(p - a0) (M: the mirror about direction u, or none) into `box` of a
    canvas like it, nearest pixel (the figure's line stays crisp); zero where nothing maps."""
    x0, y0, x1, y1 = box; yy, xx = np.mgrid[y0:y1, x0:x1]; w = (xx + 1j * yy - a1) / k
    if u is not None:
        w = u * u * np.conj(w)
    q = a0 + w; x = np.round(q.real).astype(int); y = np.round(q.imag).astype(int); H, W = src.shape[:2]
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H); out = np.zeros(src.shape, src.dtype)
    out[y0:y1, x0:x1][ok] = src[y[ok], x[ok]]
    return out


def turn_feet(V: dict, V0: dict, base: dict, order, lab: np.ndarray, fg: np.ndarray, rgb: np.ndarray, shapes: dict) -> tuple:
    """(V, lab, fg, rgb, shapes, zone): the cut with each foot turned to foot_aim (see above; V0 / base: the base
    Template's view and its rendered parts). V's foot tips and outlines move with them, V["feet"] says per leg what was
    done ({"route": turned / copied / template / kept, "was", "now" (deg, off the pixels), "turn", "mirrored",
    "spread_w": foot_reading's "short", "disc": the ankle's hidden disc {c, R} (rig px), "from": the foot copied});
    `zone`: every pixel the turn may have changed."""
    N = fg.shape[0]; S = N / rig.PX; J = lambda n: complex(*(rig.joint(V, n) * S)); aim = foot_aim(V0, base)
    legs = [k for k in _limbs(V) if k.startswith("leg")]; lw, line = _line_of(rgb, fg); lc = _line_rgb(rgb, fg, lw)
    V = copy.deepcopy(V); lab = lab.copy(); rgb = rgb.copy(); shapes = dict(shapes); zone = np.zeros(fg.shape, bool)
    feet = {k: lab == order.index(f"{k}.hand") for k in legs}; src_rgb = rgb.copy(); info = {}
    read = {k: foot_reading(feet[k], lab == order.index(f"{k}.lower"), J(f"{k}.end"), J(f"{k}.mid")) for k in legs}
    yy, xx = np.ogrid[:N, :N]; Z = xx + 1j * yy
    for k, r in list(read.items()):   # (read as labelled)
        if r is None or r["deep"] > FOOT_DEEP * r["w"]:   # nothing to turn, or the ankle sits up the shin
            info[k] = {"route": "kept", "note": "no foot pixels" if r is None else
                       f"the foot part reaches {r['deep'] / r['w']:.1f} ankle widths down the shin: its ankle sits up the leg"}
            read[k] = None
    ratio = {k: round(r["short"], 2) if r else None for k, r in read.items()}
    short = {k: r is not None and ratio[k] < FOOT_SHORT for k, r in read.items()}
    for k, r in list(read.items()):   # the shin's pixels just above the ankle but out beside it are the foot's (the
        if r is not None and short[k]:   # labels' ankle line leans with the fitted tip): they go with it. Only for a
            # foot that is replaced: a toes-on or heel-on foot's toes rise beside the shin (a turned one keeps the
            # shin's edge as the figure has it)
            a = J(f"{k}.end"); q = (Z - a) * np.conj(_unit(a - J(f"{k}.mid"))); lo = lab == order.index(f"{k}.lower")
            ly, lx = np.nonzero(lo); ql = (lx + 1j * ly - a) * np.conj(_unit(a - J(f"{k}.mid"))); e = []
            for y in np.arange(-3.5 * r["w"], -1.5 * r["w"], 3):   # the shin's two edges higher up, carried on down:
                b = ql.imag[(ql.real >= y) & (ql.real < y + 3)]    # what is out beside them by the ankle is the toes'
                if len(b) > 6:
                    e.append((y + 1.5, b.min(), b.max()))
            if len(e) >= 4:
                e = np.array(e); fl, fr = np.polyfit(e[:, 0], e[:, 1], 1), np.polyfit(e[:, 0], e[:, 2], 1)
                out_ = (q.imag < np.polyval(fl, q.real) - 1) | (q.imag > np.polyval(fr, q.real) + 1)
            else:
                out_ = np.abs(q.imag - r["off"]) > r["w"] / 2 + lw + 2
            beside = lo & (q.real > -2 * r["w"]) & out_
            if beside.any():
                lab[beside] = order.index(f"{k}.hand"); feet[k] = lab == order.index(f"{k}.hand")
                read[k] = foot_reading(feet[k], lab == order.index(f"{k}.lower"), a, J(f"{k}.mid"))
    plan = {}
    for k in (k for k in legs if read[k] and not short[k]):   # turned about the ankle; mirrored about the shin first
        d = read[k]["d"]; u = None                             # when that saves a turn past FOOT_MIRROR
        if abs(np.degrees(np.angle(aim / d))) > FOOT_MIRROR:
            u = _unit(J(f"{k}.end") - J(f"{k}.mid")); d = u * u * np.conj(d)
        kk = np.exp(1j * np.angle(aim / d))
        plan[k] = ("kept", 1 + 0j, None) if u is None and abs(np.degrees(np.angle(kk))) < FOOT_MIN else ("turned", kk, u)
    stubs = {}
    for k in legs:   # every foot to move off the figure first, but its stub: the foot's pixels within its width of the
        if read[k] is not None:   # ankle stay where the figure has them, so the ankle is the figure's
            a, w = J(f"{k}.end"), read[k]["w"]; q = (Z - a) * np.conj(_unit(a - J(f"{k}.mid")))   # (the shin's own
            stubs[k] = feet[k] & (np.abs(q.imag - read[k]["off"]) <= w / 2 + 1) & (q.real <= w / 3) & (q.real >= -1.5 * w)  # width)
    for k, (route, kk, u) in list(plan.items()):   # the stub stays and the trim takes a little: the foot as it will
        if route != "turned":                      # stand is read again and the turn corrected (twice at most)
            continue
        a = J(f"{k}.end"); m = _unit(a - J(f"{k}.mid")); box = _box(a, 3 * max(read[k]["spread"], read[k]["deep"], 60.0), N)
        keep = (((Z - a) * np.conj(m)).real >= 0) | (np.abs(Z - a) > read[k]["w"])
        for _ in range(2):
            F = _warp(feet[k], a, a, kk, u, box) & keep | stubs[k]
            now = foot_reading(F, lab == order.index(f"{k}.lower"), a, J(f"{k}.mid"))
            if now is None or abs(np.degrees(np.angle(aim / now["d"]))) < 1.5:
                break
            kk = kk * np.exp(1j * np.angle(aim / now["d"]))
        plan[k] = (route, kk, u)
    for k in legs:
        if read[k] is not None:
            if plan.get(k, ("",))[0] != "kept":
                lab[feet[k] & ~stubs[k]] = -1; rgb[feet[k] & ~stubs[k]] = 255; zone |= feet[k]
    done = {}
    rg = lambda z: [round(float(z.real) / S, 1), round(float(z.imag) / S, 1)]
    for k in sorted((k for k in legs if read[k]), key=lambda k: short[k]):   # turnable feet first: a short one copies them
        n = f"{k}.hand"; i = order.index(n); a = J(f"{k}.end"); rd = read[k]; foot = feet[k]; u = None
        other = next((o for o in legs if o != k and o in done and not short[o]), None)
        if not short[k]:
            route, kk, u = plan[k]; src = (foot, src_rgb, shapes[n], a, a, kk, u, J(f"{k}.tip"))
        elif other is not None:   # the other foot as it now stands (placed: its own pixels), scaled to this ankle's width
            _, _, sh2, a2, tip2 = done[other]
            sc = float(np.clip(rd["w"] / read[other]["w"], *FOOT_COPY))
            src = (lab == order.index(f"{other}.hand"), rgb.copy(), sh2, a2, a, complex(sc), None, tip2)
            route = "copied"
        else:                      # both short: the Template's foot, in this foot's own colours
            src = _template_foot(V0, base, n, src_rgb, foot, rd, aim, lw, line, lc, a); route = "template"
        f0, c0, sh0, a0, a1, kk, u, tip0 = src
        L = max(rd["spread"], rd["deep"], 60.0) * 2.5 * max(1.0, abs(kk)) + 40; box = _box(a1, L, N)
        F = _warp(f0, a0, a1, kk, u, box); C = _warp(c0, a0, a1, kk, u, box)
        SH = tuple(_warp(x, a0, a1, kk, u, box) if isinstance(x, np.ndarray) and x.shape[:2] == fg.shape else x for x in sh0)
        tip = a1 + kk * ((u * u * np.conj(tip0 - a0)) if u is not None else (tip0 - a0))
        done[k] = (F, C, SH, a1, tip)   # this foot as it now stands (a short one copies it)
        # the foot's hidden end: a disc about the ankle, as wide as the ankle (a round joint: turning, the foot neither
        # opens a gap under the shin nor swings a flap of its shape's cap out beside it)
        m = _unit(a - J(f"{k}.mid")); rz = rd["w"] / 2 + lw + 1; side = ((Z - a) * np.conj(m)).real >= 0
        # (as wide as the shin's end: every shin pixel by the ankle line has foot under it, wherever the ankle sits on it)
        ly, lx = np.nonzero(lab == order.index(f"{k}.lower")); zl = lx + 1j * ly - a; ql = zl * np.conj(m)
        end = np.abs(zl[(ql.real > -rd["w"] / 2) & (np.abs(zl) < 2.5 * rd["w"])])
        Rh = max(rd["w"] / 2, float(end.max()) + 1 if len(end) else 0.0)
        ankle = np.abs(Z - a) <= Rh; spread_w = ratio[k]
        disc = {"c": rg(a), "R": round(Rh / S, 1)}
        if route == "kept":
            s0 = shapes[n][0].copy(); s0[..., 3] = np.where(foot | ankle, 255, 0); shapes[n] = (s0,) + tuple(shapes[n][1:])
            info[k] = {"route": "kept", "was": rd["deg"], "now": rd["deg"], "turn": 0.0, "mirrored": False,
                       "spread_w": spread_w, "disc": disc}
            continue
        # the turned foot under the stub; beside the ankle it keeps to the foot's side of the line across the shin
        # (what the turn pushes up over the shin goes); a part drawn over the foot keeps its pixels (the foot continues
        # under it)
        stub = stubs[k]; F = F & (side | (np.abs(Z - a) > rd["w"] * (1.5 if route == "copied" else 1)))   # (toes rising
        # beyond it: kept; a copy keeps further off, its instep stood higher on the other ankle)
        zone |= F | (np.abs(Z - a) <= max(rz, 1.5 * rd["w"]) + 2 * lw + 3)
        take = F & ~stub & (lab < i)
        lab[take] = i; rgb[take] = C[take]
        # close what the turn opened by the ankle (a notch between the stub and the turned foot), in the foot's colours
        near = np.abs(Z - a) <= max(rz, 1.5 * rd["w"]) + 2 * lw + 3; cur = lab >= 0
        g = int(max(lw + 2, rd["w"] / 2)); closed = imageops.erode(imageops.grow(cur, g), g) & ~cur
        closed &= np.abs(Z - a) <= rd["w"] + 2 * lw   # only by the ankle (further out it would bridge the
        closed &= imageops.erode_cross(closed | cur, 1)       # shin's edge to the toes); no 1 px spurs (stray line)
        if closed.any():
            known = (lab == i) & imageops.erode_cross(cur, lw + 1)
            col = _flow(rgb.astype(float), known, closed, 3 * (lw + 4)); lab[closed] = i; rgb[closed] = np.clip(col[closed], 0, 255)
        # soften the seam between the stub and the moved foot: their shading rarely meets (a 2 px band each side
        # takes the mean of the foot's own colours around it, the line left alone)
        cur = lab >= 0; own_i = lab == i; inner_ = imageops.erode_cross(cur, lw + 1); dk = rgb.astype(int).sum(-1) < line + 60
        s_, p_ = own_i & stub, own_i & ~stub; band = ((imageops.grow(s_, 2) & p_) | (imageops.grow(p_, 2) & s_)) & inner_ & ~dk & near
        if band.any():
            x0, y0, x1, y1 = _box(a, 1.5 * rd["w"] + 3 * lw + 12, N); sl = np.s_[y0:y1, x0:x1]
            okm = (own_i & ~dk)[sl].astype(float); src = rgb[sl] * okm[..., None]; acc = np.zeros(src.shape); cnt = np.zeros(okm.shape)
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    acc += np.roll(src, (dy, dx), (0, 1)); cnt += np.roll(okm, (dy, dx), (0, 1))
            b_ = band[sl]; sub = rgb[sl]; sub[b_] = np.clip(acc[b_] / np.maximum(cnt[b_], 1)[:, None], 0, 255)
        nb = sum(np.roll(cur, (dy, dx), (0, 1)) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
        speck = cur & (nb <= 3) & near & (lab == i); lab[speck] = -1; rgb[speck] = 255; cur = lab >= 0   # stray pixels
        ring = cur & ~imageops.erode_cross(cur, lw) & near & ((lab == i) | (lab == order.index(f"{k}.lower")))
        rgb[ring & (rgb.astype(int).sum(-1) > line + 60)] = lc   # the figure's line round the new edge
        s0 = SH[0].copy(); s0[..., 3] = np.where((lab == i) | F | ankle, 255, 0)
        shapes[n] = (s0,) + tuple(SH[1:])
        V["joints"][k]["tip"] = rg(tip)
        if u is not None:   # mirrored: the outline's sides swap
            V["limbs"][n]["points"] = [[t, -q] for t, q in V["limbs"][n]["points"]][::-1]
        if route != "turned":
            pts = (V0 if route == "template" else V)["limbs"][f"{other}.hand" if route == "copied" else n]["points"]
            V["limbs"][n]["points"] = [[t, round(float(q * abs(kk)), 1)] for t, q in pts]
        now = foot_reading(lab == i, lab == order.index(f"{k}.lower"), a, J(f"{k}.mid"))
        info[k] = {"route": route, "was": rd["deg"], "now": now["deg"] if now else None,
                   "turn": round(float(np.degrees(np.angle(kk if route == "turned" else aim / rd["d"]))), 1),
                   "mirrored": u is not None,
                   "spread_w": spread_w, "disc": disc, **({"from": other} if route == "copied" else {})}
    V["feet"] = {"aim": round(float(np.degrees(np.angle(aim))), 1), **info}
    return V, lab, lab >= 0, rgb, shapes, zone


def _line_rgb(rgb, fg, lw) -> tuple:
    """The figure's line colour: the median of its silhouette's outer ring."""
    ring = fg & ~imageops.erode_cross(fg, lw)
    return tuple(int(v) for v in np.median(rgb[ring], 0)) if ring.any() else (40, 40, 40)


def _template_foot(V0, base: dict, n, rgb, foot, rd, aim, lw, line, lc, a) -> tuple:
    """(mask, rgb, shape, a0, a1, k, None, tip) of the base Template's foot n (`base`: the base view rendered) for a foot
    that can't be turned: scaled to this ankle, turned to the aim, filled with the foot's own colour (shaded as the clay
    is) and the figure's line (`lc`) round it."""
    S = foot.shape[0] / rig.PX; k_ = n.split(".")[0]; sh = base[n]; m = sh[0][..., 3] > 127
    a0, t0 = (complex(*(rig.joint(V0, f"{k_}.{j}") * S)) for j in ("end", "tip"))
    lo = base[f"{k_}.lower"][0][..., 3] > 127; mid = complex(*(rig.joint(V0, f"{k_}.mid") * S))
    w0 = foot_reading(m & ~lo, lo, a0, mid)["w"]   # the ankle's width on the Template
    px = rgb[foot].astype(int); px = px[px.sum(1) > line + 120]; tone = np.median(px, 0) if len(px) else np.array([200, 170, 150])
    clay = sh[0][..., :3].astype(float).mean(-1); shade = clay / max(1.0, float(np.median(clay[m])))
    col = np.clip(tone[None, None] * shade[..., None], 0, 255).astype(np.uint8); col[m & ~imageops.erode_cross(m, lw)] = lc
    d0 = foot_reading(m & ~lo, lo, a0, mid)["d"]
    return m & ~lo, col, sh, a0, a, (rd["w"] / w0) * np.exp(1j * np.angle(aim / d0)), None, t0


def cut_view(spec: dict, view: str, img: Image.Image, height: float = 1.0, joints: dict | None = None,
             proposal: dict | None = None, flat: bool = False, feet: bool = True) -> Cut:
    """Fit and cut one view of a figure (CPU only). `spec` is the base template. With a `proposal` (a fit kept by
    proposal_for: the build's view as fitted) no fit runs: that view is cut again, its joints moved to `joints` when
    given (with_joints; joints_of's shape, rig px). `flat` (with a proposal): the shapes unshaded (flat_shapes), same
    parts and borders, for a quick preview. `feet`: the feet turned to the rig (turn_feet; off: cut as they stand).
    Returns a FeetCut: rgb / fg are the rest pose the parts give, figure_rgb / figure_fg the figure as approved."""
    if joints is not None and proposal is None:
        raise ValueError("a joints override moves a proposal's joints: give the proposal (proposal_for)")
    V0 = spec["views"][view]; order = V0["order"]; S = rig.S; flat = flat and proposal is not None
    render = flat_shapes if flat else pt.render
    base = render(spec, view, S)
    rgb, fg = place(img, figure_box(base, order), height)
    if proposal is None:
        fit_fg, extras = body(rgb, fg)
        fits = fit_view(V0, base, fit_fg)
        V = build_template(V0, fits, S); scores = {n: round(f.score, 2) for n, f in fits.items()}
    else:   # the fit's scores and figure check stay the proposal's: they say how the fit went, not the nudge
        V = copy.deepcopy(proposal["V"]) if joints is None else with_joints(proposal["V"], joints)
        fits, scores, extras, fit_fg = {}, dict(proposal["scores"]), dict(proposal["extras"]), proposal.get("body")
    V.pop("discs", None); V.pop("feet", None)   # both follow the joints: made again on every cut
    one = copy.deepcopy(spec); one["views"] = {view: V}
    shapes = render(one, view, S)
    lab, discs = round_joints(V, order, labels(order, shapes, fg, V), fg, rgb)
    fig_rgb, fig_fg, V_fit, zone = rgb, fg, copy.deepcopy(V), np.zeros(fg.shape, bool)
    if feet:
        V, lab, fg, rgb, shapes, zone = turn_feet(V, V0, base, order, lab, fg, rgb, shapes)
    own, alpha = parts_from(order, shapes, lab)
    alpha = round_alpha(order, lab, fg, alpha, discs)
    V["discs"] = {k: {"c": [round(d["c"].real / S, 1), round(d["c"].imag / S, 1)], "R": round(d["R"] / S, 1),
                      "over": d["over"], "under": d["under"]} for k, d in discs.items()}
    return FeetCut(view, V, rgb, fg, shapes, own, alpha, fits, scores, fit_fg, extras, fig_rgb, fig_fg, zone, V_fit)


def rebuilt_error(cut: Cut) -> float:
    """Share of the figure's pixels the parts' visible areas don't give back, or show where the figure has none (0 = the
    cut loses nothing), the feet left out where they were turned (feet_zone; feet_change says what changed there)."""
    got = np.any(list(cut.own.values()), 0); fig = getattr(cut, "figure_fg", None); fig = cut.fg if fig is None else fig
    zone = getattr(cut, "feet_zone", None); keep = ~zone if zone is not None else np.ones(fig.shape, bool)
    return float(((fig ^ got) & keep).sum() / max(1, fig.sum()))


def feet_change(cut: Cut) -> dict:
    """What turning the feet did to the rest pose: {"px": figure pixels that now differ (gone, added or another colour),
    "share": of the figure, per leg V["feet"]'s reading (route, was / now deg, ...), "aim"}."""
    fig = getattr(cut, "figure_fg", None)
    if fig is None or cut.feet_zone is None:
        return {"px": 0, "share": 0.0}
    diff = (fig ^ cut.fg) | (fig & cut.fg & (np.abs(cut.figure_rgb.astype(int) - cut.rgb.astype(int)).sum(-1) > 30))
    return {"px": int(diff.sum()), "share": round(float(diff.sum() / max(1, fig.sum())), 4), **(cut.V.get("feet") or {})}


def seams(V: dict) -> list:
    """[(joint, part, part)]: the parts that meet at each joint (the torso and an arm at the shoulder, ...)."""
    out = [("neck", "head", "torso")]
    for k in sorted({n.split(".")[0] for n in V["limbs"]}):
        out += [(f"{k}.pivot", "torso", f"{k}.upper"), (f"{k}.mid", f"{k}.upper", f"{k}.lower"),
                (f"{k}.end", f"{k}.lower", f"{k}.hand")]
    return out


def joint_miss(cut: Cut) -> dict:
    """{joint: canvas px}: how far each joint is from the border its two parts share (0 = the border runs through it,
    None = they don't touch). Shoulders and hips are listed too, though their border is a joint disc's rim (round
    joints: about the disc's radius off)."""
    out = {}
    for j, a, b in seams(cut.V):
        n = cut.own[b]; e = cut.own[a] & (np.roll(n, 1, 0) | np.roll(n, -1, 0) | np.roll(n, 1, 1) | np.roll(n, -1, 1))
        ys, xs = np.nonzero(e); q = rig.joint(cut.V, j) * rig.S
        out[j] = round(float(np.hypot(xs - q[0], ys - q[1]).min()), 1) if len(xs) else None
    return out


COLOURS = [(230, 60, 60), (60, 130, 230), (240, 160, 30), (150, 70, 210), (30, 170, 130), (220, 90, 170), (120, 150, 40)]


def overlay(cut: Cut, hidden: bool = True, borders: bool = False) -> Image.Image:
    """The cut drawn over the figure for review: each part's own pixels tinted, hidden ends hatched lighter, the fitted
    shapes' outlines, bones and joints; `borders`: the parts' borders as dark lines too (the joint check)."""
    order = cut.V["order"]; im = cut.rgb.astype(float); S = rig.S
    edge = lambda m: m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
    for i, n in enumerate(order):
        c = np.array(COLOURS[i % len(COLOURS)], float)
        im[cut.own[n]] = im[cut.own[n]] * 0.55 + c * 0.45
    for i, n in enumerate(order):
        c = np.array(COLOURS[i % len(COLOURS)], float)
        if hidden:
            h = cut.alpha[n] & ~cut.own[n]; yy, xx = np.mgrid[:h.shape[0], :h.shape[1]]
            im[h & ((xx + yy) % 6 < 2)] = c
        im[edge(cut.shapes[n][0][..., 3] > 127)] = c * 0.6
    if borders:   # a pixel whose right or lower neighbour has another owner, both sides drawn: a 2 px line
        lab = np.full(cut.fg.shape, -1, np.int16)
        for i, n in enumerate(order):
            lab[cut.own[n]] = i
        b = np.zeros(lab.shape, bool)
        for ax in (0, 1):
            d_ = (lab != np.roll(lab, -1, ax)) & (lab >= 0) & (np.roll(lab, -1, ax) >= 0); b |= d_ | np.roll(d_, 1, ax)
        im[b] = (15, 15, 15)
    out = Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(out)
    for n, L in cut.V["limbs"].items():
        a, b = rig.joint(cut.V, L["from"]) * S, rig.joint(cut.V, L["to"]) * S
        d.line([tuple(a), tuple(b)], fill=(20, 20, 20), width=3)
        for q in (a, b):
            d.ellipse([q[0] - 6, q[1] - 6, q[0] + 6, q[1] + 6], fill=(255, 255, 255), outline=(20, 20, 20), width=2)
    nk, pv = rig.joint(cut.V, "neck") * S, rig.joint(cut.V, "pelvis") * S
    d.line([tuple(nk), tuple(pv)], fill=(20, 20, 20), width=3)
    for q in (nk, pv):
        d.ellipse([q[0] - 7, q[1] - 7, q[0] + 7, q[1] + 7], fill=(255, 220, 0), outline=(20, 20, 20), width=2)
    return out


# ----------------------------------------------------------------------------- joints (the joint check)

LIMB_JOINTS = ("pivot", "mid", "end", "tip")   # per limb, down its chain
BODY_JOINTS = ("neck", "pelvis", "crotch")
SEGS = (("upper", "pivot", "mid"), ("lower", "mid", "end"), ("hand", "end", "tip"))
MIN_BONE = 3.0   # rig px: a joint moved onto its chain neighbour would leave a bone without a direction


def _limbs(V) -> list:
    return sorted({n.split(".")[0] for n in V["limbs"]})


def joints_of(V: dict) -> dict:
    """The joints of a view the joint check may move, in rig px (as template.json has them): {limb: {pivot, mid, end,
    tip: [x, y]}, neck, pelvis, crotch: [x, y]}."""
    out = {k: {j: [float(v) for v in V["joints"][k][j]] for j in LIMB_JOINTS} for k in _limbs(V)}
    out.update({n: [float(v) for v in V["joints"][n]] for n in BODY_JOINTS})
    return out


def merged_joints(V: dict, joints: dict | None) -> dict:
    """joints_of(V) with `joints` laid over it: the same shape, or flat names as rig.joint takes them ("legB.end":
    [x, y]); only what is given moves. A name V doesn't have, a point off the rig canvas, or a joint on its chain
    neighbour is refused (ValueError)."""
    out = joints_of(V); flat = {}
    for k, v in (joints or {}).items():
        flat.update({f"{k}.{j}": q for j, q in v.items()} if isinstance(v, dict) else {k: v})
    for name, q in flat.items():
        k, _, j = name.partition(".")
        if not ((k in BODY_JOINTS and not j) or (k in out and k not in BODY_JOINTS and j in LIMB_JOINTS)):
            raise ValueError(f"no joint {name!r}: <limb>.<joint> ({', '.join(_limbs(V))}; {', '.join(LIMB_JOINTS)}) "
                             f"or {', '.join(BODY_JOINTS)}")
        try:
            x, y = (float(c) for c in q)
        except (TypeError, ValueError):
            raise ValueError(f"joint {name!r}: give [x, y] in rig px, not {q!r}") from None
        if not (0 <= x <= rig.PX and 0 <= y <= rig.PX):
            raise ValueError(f"joint {name!r} at {x:.0f}, {y:.0f} is off the rig canvas (0..{rig.PX} rig px)")
        if j:
            out[k][j] = [x, y]
        else:
            out[k] = [x, y]
    for k in _limbs(V):
        for seg, a, b in SEGS:
            if np.hypot(*np.subtract(out[k][b], out[k][a])) < MIN_BONE:
                raise ValueError(f"{k}.{a} and {k}.{b} are under {MIN_BONE:.0f} rig px apart: the {seg} bone needs a length")
    return out


def moved(V: dict, joints: dict) -> list:
    """The joints (flat names) where `joints` differs from V's by more than 0.1 rig px."""
    a, b = joints_of(V), merged_joints(V, joints); out = []
    for k in _limbs(V):
        out += [f"{k}.{j}" for j in LIMB_JOINTS if np.hypot(*np.subtract(a[k][j], b[k][j])) > 0.1]
    return out + [n for n in BODY_JOINTS if np.hypot(*np.subtract(a[n], b[n])) > 0.1]


def with_joints(V: dict, joints: dict) -> dict:
    """The build's view V (a proposal) with its joints moved to `joints` (merged_joints): no fit, only the rig moves.
    A limb's outline stays in its bone's frame, so it follows its bones; its width stays in rig px (the outline's
    offsets across the bone are px, not a share of the bone's length) and so does a cap's reach past its joints, so a
    moved knee keeps the leg as thick and its caps round. The torso's outline and waist seam go through a warp that
    takes its joints (neck, pelvis, crotch, the limbs' pivots) where they were moved, the identity when none moved; the
    head and its face move with the neck. Unmoved, V comes back as it is."""
    J = merged_joints(V, joints); out = copy.deepcopy(V); r1 = lambda z: [round(float(z.real), 1), round(float(z.imag), 1)]
    cx = lambda p: complex(float(p[0]), float(p[1]))
    for k in _limbs(V):
        old = V["joints"][k]
        for seg, a, b in SEGS:
            L0 = abs(cx(old[b]) - cx(old[a])) or 1.0; L1 = abs(cx(J[k][b]) - cx(J[k][a])) or 1.0
            if abs(L1 - L0) > 0.05:   # t is a share of the bone; a cap's reach past it (t < 0, t > 1) is kept in px
                r = L0 / L1
                out["limbs"][f"{k}.{seg}"]["points"] = [[round(float(t * r if t < 0 else 1 + (t - 1) * r if t > 1 else t), 3), n]
                                                        for t, n in V["limbs"][f"{k}.{seg}"]["points"]]
        for j in LIMB_JOINTS:
            if abs(cx(J[k][j]) - cx(old[j])) > 0.05:
                out["joints"][k][j] = r1(cx(J[k][j]))
    names = list(BODY_JOINTS) + [f"{k}.pivot" for k in _limbs(V)]
    at = lambda W, n: cx(W[n.split(".")[0]][n.split(".")[1]] if "." in n else W[n])
    src = np.array([at(V["joints"], n) for n in names]); dst = np.array([at(J, n) for n in names])
    if np.abs(dst - src).max() > 0.05:
        keep = []   # two joints on one spot would tear the warp: the first wins
        for i in range(len(src)):
            if all(abs(src[i] - src[j]) > 3 for j in keep):
                keep.append(i)
        s_, w_, a_ = _tps(src[keep], dst[keep])

        def warp(p):
            z = cx(p) / 1000
            return 1000 * complex(_tps_u(np.abs(z - s_)) @ w_ + a_[0] + a_[1] * z.real + a_[2] * z.imag)
        out["shapes"]["torso"]["points"] = [r1(warp(p)) for p in V["shapes"]["torso"]["points"]]
        w = V["seams"]["waist"]; out["seams"]["waist"] = {**w, "y": r1(warp([V["joints"]["pelvis"][0], w["y"]]))[1]}
    for n in BODY_JOINTS:
        if abs(cx(J[n]) - cx(V["joints"][n])) > 0.05:
            out["joints"][n] = r1(cx(J[n]))
    dn = cx(J["neck"]) - cx(V["joints"]["neck"])
    if abs(dn) > 0.05:
        sh = lambda p: r1(cx(p) + dn); hd = out["shapes"]["head"]
        hd["points"] = [sh(p) for p in V["shapes"]["head"]["points"]]
        fc_ = V["shapes"]["head"].get("face")
        if fc_:
            hd["face"] = {**fc_, "eyes": [sh(p) for p in fc_["eyes"]], "mouth": sh(fc_["mouth"]), "center": [sh(p) for p in fc_["center"]]}
    return out


def inits_of(c: Cut, dc: dict | None = None) -> dict:
    """{part: RGBA} a cut's parts before FLUX: the figure's own pixels, the hidden end in the part's own colour (the
    shape's shading, tinted from the pixels beside it): what the hidden-ends pass starts from. Inside the round
    joints' discs the disc colours (`dc`: disc_colours(c), made when not given)."""
    ramp = fc.figure_tint(c.rgb, c.fg); out = {}; dc = disc_colours(c) if dc is None else dc
    for n in c.V["order"]:
        sh = c.shapes[n][0].copy(); sh[..., 3] = 255
        ini = ppt.tinted(sh, part_tint(c.rgb, c.own[n], c.alpha[n] & ~c.own[n], ramp))
        ini[..., 3] = np.where(c.alpha[n], 255, 0).astype(np.uint8); ini[c.own[n], :3] = c.rgb[c.own[n]]
        if n in dc:
            ini[dc[n][0], :3] = dc[n][1][dc[n][0]]
        out[n] = ini
    return out


def flat_shapes(spec: dict, view: str, s: int = rig.S) -> dict:
    """puppet_template.render's parts without the clay shading and guides: {part: (rgba, None, pivot)}, the same alpha
    (so the same labels and hidden ends) in a tenth of the time, the rgb flat clay. For the joint check's previews."""
    V = spec["views"][view]; N = rig.PX * s; out = {}
    for n in V["order"]:
        if n in V["limbs"]:
            L = V["limbs"][n]; cov = pt.poly_cov(N, s, pt.catmull(pt.limb_world(V, L)), soft=0.6); piv = rig.joint(V, L["from"])
        else:
            sh = V["shapes"][n]; cov = pt.poly_cov(N, s, pt.catmull(sh["points"]) if "points" in sh else sh["poly"])
            piv = rig.joint(V, "pelvis" if n == "torso" else "neck")
        rgba = np.zeros((N, N, 4), np.uint8); rgba[..., :3] = pt.CLAY; rgba[..., 3] = (cov * 255).astype(np.uint8)
        out[n] = (rgba, None, piv)
    return out


def flat_parts(c: Cut) -> dict:
    """{part: RGBA}: the figure's own pixels, the hidden end one flat colour (the median of the part's own, outline
    left out), the round joints' discs as in inits_of. A quick stand-in for inits_of (whose tint reads around each
    end: seconds a part)."""
    out = {}; dc = disc_colours(c)
    for n in c.V["order"]:
        px = c.rgb[c.own[n]].astype(int); px = px[px.sum(1) > 300]
        im = np.zeros(c.rgb.shape[:2] + (4,), np.uint8); im[c.alpha[n]] = tuple(np.median(px, 0).astype(int)) + (255,) if len(px) else (200, 200, 200, 255)
        im[c.own[n], :3] = c.rgb[c.own[n]]
        if n in dc:
            im[dc[n][0], :3] = dc[n][1][dc[n][0]]
        out[n] = im
    return out


def posed(c: Cut, spec: dict, phase: float = 0.25, clip: str = "walk") -> Image.Image:
    """One frame of the walk (rig px, on the previews' grey) from a cut's parts before FLUX with flat caps
    (flat_parts), for the joint check: a moved joint shows where the part now bends."""
    one = copy.deepcopy(spec); one["views"] = {c.view: c.V}; order = c.V["order"]
    parts = rig.pivots(one, c.view, flat_parts(c))
    B2, pieces = pt.rig_from(pt.rig_from_spec(one, c.view), parts); B2["rigid"] = (pieces, order)
    return pp.on_bg(pp.render(B2, c.view, phase, clip))


# ----------------------------------------------------------------------------- the candidate

def part_tint(rgb: np.ndarray, own: np.ndarray, hidden: np.ndarray, fallback: tuple) -> tuple:
    """(dark, light) for a part's hidden end: around the colour of its own pixels beside that end (outline left out),
    so a thigh starts as thigh and a green arm as green; `fallback` when there are too few."""
    near = own & imageops.grow(hidden, 40) if hidden.any() else own
    c = rgb[near].astype(int); c = c[c.sum(1) > 300]
    if len(c) < 60:
        return fallback
    base = np.median(c, 0)
    return tuple(int(x) for x in base * 0.74), tuple(int(min(255, x)) for x in base * 1.08)


def figures(build: str) -> dict:
    """{view: path} of a build's approved figure front and back; raises when one is missing."""
    s = ws.load_state(); out = {}
    for v in ("front", "back"):
        f = races.approved(s, build, v)
        if not f or not (ws.ai_dir() / f).exists():
            raise ValueError(f"{build} has no approved {v} figure yet (Race tab, or the Lineup).")
        out[v] = ws.ai_dir() / f
    return out


def _height(build: str) -> float:
    return float(races.races_doc()["races"][build.split(".", 1)[0]].get("height", 1.0))


# ----------------------------------------------------------------------------- the fit's proposal, Eric's joints
# The cut in two steps with Eric in between: the fit (about 40 s a view) is kept as a proposal per figure file, so the
# joint check re-cuts without fitting (labels, 2-3 s); the joints he leaves are saved per approved figure file in
# workshop.json (builds.<build>.cut_joints.<figure file>), and cut() finishes with them.

CUT_MARK = "# " + "-" * 77 + " cut\n"   # the fit's code is this file down to here


@functools.lru_cache(maxsize=None)
def fit_code() -> str:
    """A hash of the fit's code (this file down to the cut section, and figure_check): a proposal made by other code
    is not used."""
    src = Path(__file__).read_text(encoding="utf-8").split(CUT_MARK)[0] + Path(fc.__file__).read_text(encoding="utf-8")
    return hashlib.sha1(src.encode("utf-8")).hexdigest()[:12]


def proposal_dir() -> Path:
    """<data>/work/cache/cut_proposal: one <key>.json (+ <key>_body.png) per fitted figure view."""
    return config.data_dir() / "work" / "cache" / "cut_proposal"


def proposal_key(spec: dict, view: str, path, height: float = 1.0) -> str:
    """What a proposal is good for: the figure file's bytes, the template's view, the race's height, the fit's code.
    Any change gives another key, so a stale proposal is never read (old files just stay)."""
    h = hashlib.sha1(Path(path).read_bytes())
    h.update(json.dumps(spec["views"][view], sort_keys=True).encode()); h.update(f"|{view}|{float(height)}|{fit_code()}".encode())
    return h.hexdigest()[:16]


def proposal_for(spec: dict, view: str, path, height: float = 1.0) -> dict | None:
    """The kept proposal of a figure file's view ({"key", "figure", "V" (the build's view as fitted), "scores",
    "extras", "how", "placed", ...; "body": the fitted silhouette}), or None when there is none for this key."""
    key = proposal_key(spec, view, path, height); f = proposal_dir() / f"{key}.json"
    p = store.read_json(f) if f.exists() else None
    if p is None:
        return None
    b = proposal_dir() / f"{key}_body.png"
    p["body"] = np.asarray(Image.open(b)) > 127 if b.exists() else None
    return p


def _keep_proposal(c: Cut, spec: dict, view: str, path, height: float, secs: float) -> dict:
    key = proposal_key(spec, view, path, height); d = proposal_dir(); d.mkdir(parents=True, exist_ok=True)
    crop, box, _ = placement(Image.open(path), figure_box(pt.render(spec, view, rig.S), c.V["order"]), height)
    try:
        fig = ws.rel(path)
    except ValueError:
        fig = str(path)
    p = {"key": key, "view": view, "figure": fig, "height": height, "fit_code": fit_code(),
         "made": datetime.datetime.now().isoformat(timespec="seconds"), "seconds": round(secs, 1),
         "placed": {"crop": list(crop), "box": list(box), "canvas": rig.N, "S": rig.S},
         # as fitted: the discs and the feet's turn are made again by every cut (a proposal holds no turned foot, so
         # the kept ones from before the feet turn are as good as new ones)
         "V": {k: v for k, v in (getattr(c, "V_fit", None) or c.V).items() if k not in ("discs", "feet")},
         "scores": c.scores, "extras": {k: v for k, v in c.extras.items() if k != "blobs"},
         "how": dict(getattr(c.fits.get("torso"), "how", {})),
         "fits": {n: {"s_len": round(f.s_len, 3), "s_wid": round(f.s_wid, 3)} for n, f in c.fits.items()}}
    store.write_json(d / f"{key}.json", p)
    if c.body is not None:
        Image.fromarray(np.where(c.body, 255, 0).astype(np.uint8)).save(d / f"{key}_body.png")
    return {**p, "body": c.body}


def view_cut(spec: dict, view: str, path, height: float = 1.0, joints: dict | None = None,
             proposal: dict | None = None, flat: bool = False, feet: bool = True) -> tuple:
    """(Cut, proposal) of a figure file's view: the kept proposal (or `proposal`) cut again without a fit, its joints
    moved to `joints` when given; with none kept, the fit runs first and is kept. `flat`, `feet`: as cut_view."""
    p = proposal or proposal_for(spec, view, path, height); img = Image.open(path)
    if p is None:
        t = time.time(); c = cut_view(spec, view, img, height, feet=feet); p = _keep_proposal(c, spec, view, path, height, time.time() - t)
        if joints is None:
            return c, p
    return cut_view(spec, view, img, height, joints, p, flat, feet), p


def propose(build: str) -> dict:
    """Fit a build's approved figures where no proposal is kept yet; {view: proposal key}."""
    spec = pt.load(); h = _height(build); out = {}
    for v, path in figures(build).items():
        p = proposal_for(spec, v, path, h) or view_cut(spec, v, path, h)[1]; out[v] = p["key"]
    return out


@jobs.kind("cut_fit", gpu=False)   # an approved figure -> the fit's proposal, for the joint check
def _job_cut_fit(a):
    return propose(a["build"])


def saved_joints(build: str, view: str, s: dict | None = None) -> dict | None:
    """Eric's joints for the approved figure of a build's view ({"view", "figure", "joints" (joints_of's shape),
    "moved", "proposal" (the key they were set on), "saved"}), or None: none saved for that file."""
    s = s or ws.load_state(); f = races.approved(s, build, view)
    e = s["builds"].get(build, {}).get("cut_joints", {}).get(f) if f else None
    return e if e and e.get("view") == view else None


def other_joints(build: str, view: str, s: dict | None = None) -> list:
    """Figure files of a build's view with saved joints that are not the approved one (a re-approved figure)."""
    s = s or ws.load_state(); f = races.approved(s, build, view)
    return sorted(k for k, e in s["builds"].get(build, {}).get("cut_joints", {}).items() if e.get("view") == view and k != f)


def _proposal_of(build: str, view: str) -> tuple:
    if view not in ("front", "back"):
        raise ValueError(f"view {view!r}: front or back")
    spec = pt.load(); path = figures(build)[view]; h = _height(build); p = proposal_for(spec, view, path, h)
    if p is None:
        raise ValueError(f"{build} {view}: no proposal yet (character.cut_proposal queues the fit)")
    return spec, path, h, p


def save_joints(build: str, view: str, joints: dict) -> dict:
    """Save Eric's joints for the approved figure of a build's view (laid over the proposal's: merged_joints), so
    every later cut of that file uses them. Returns the saved entry."""
    _, path, _, p = _proposal_of(build, view); J = merged_joints(p["V"], joints)
    e = {"view": view, "figure": ws.rel(path), "joints": J, "moved": moved(p["V"], J), "proposal": p["key"],
         "saved": datetime.datetime.now().isoformat(timespec="seconds")}
    with ws.edit_state() as s:
        s["builds"].setdefault(build, {}).setdefault("cut_joints", {})[e["figure"]] = e
    return e


def clear_joints(build: str, view: str | None = None) -> list:
    """Forget Eric's joints for the approved figure of one view (or both): the next cut is fitted. Returns the views
    cleared."""
    out = []
    with ws.edit_state() as s:
        cj = s["builds"].get(build, {}).get("cut_joints", {})
        for v in ([view] if view else ["front", "back"]):
            f = races.approved(s, build, v)
            if f in cj and cj[f].get("view") == v:
                del cj[f]; out.append(v)
    return out


def proposal_doc(build: str) -> dict:
    """{view: ...} for the joint check: per view the approved figure file and, once fitted, the proposal's joints
    (rig px), how the figure sits on the canvas (placed: crop in the file's px, box on the canvas, canvas px, S canvas
    px per rig px), the fit's scores and torso `how`, and the saved joints if any ("saved", "saved_on_this": made on
    this proposal, "others": files of this view with joints that aren't approved)."""
    spec = pt.load(); h = _height(build); s = ws.load_state(); out = {}
    for v, path in figures(build).items():
        p = proposal_for(spec, v, path, h); sv = saved_joints(build, v, s)
        out[v] = {"figure": ws.rel(path), "ready": p is not None, "saved": sv, "others": other_joints(build, v, s)}
        if p:
            out[v].update(key=p["key"], joints=joints_of(p["V"]), placed=p["placed"], scores=p["scores"], how=p["how"],
                          made=p["made"], seconds=p["seconds"], saved_on_this=bool(sv and sv.get("proposal") == p["key"]))
    return out


def preview_joints(build: str, view: str, joints: dict | None = None) -> dict:
    """The joint check's preview of one view, without saving (CPU, no fit): the proposal cut again with `joints` laid
    over its joints (None: the saved joints, else the proposal's). {"overlay": the cut on the canvas (PIL image,
    part borders drawn), "posed": a walk frame from the parts with flat caps, "joint_miss", "rebuilt_error", "joints"
    (the whole set used), "moved"}."""
    spec, path, h, p = _proposal_of(build, view)
    if joints is None:
        sv = saved_joints(build, view); joints = sv["joints"] if sv else {}
    J = merged_joints(p["V"], joints)
    c, _ = view_cut(spec, view, path, h, J, p, flat=True)
    return {"overlay": overlay(c, borders=True), "posed": posed(c, spec), "joint_miss": joint_miss(c),
            "rebuilt_error": round(rebuilt_error(c), 4), "joints": J, "moved": moved(p["V"], J)}


def cut(build: str, seed: int = 1, blank: bool = True, feet: bool = True) -> str:
    """Cut a build's approved figure (front + back) into a paint candidate; returns its id. Per view: fit + cut on the
    CPU, then one FLUX pass paints the hidden ends. With `blank`, the front head's face is taken off first
    (puppet_paint.blank_head), since faces are their own layers (Face tab); figure_<view>.png keeps the approved art.
    `feet`: the feet turned to the rig (turn_feet; the rest pose then differs from the figure there, on purpose)."""
    race, sex = build.split(".", 1); src = figures(build)
    spec = pt.load(); S = rig.S; P = ppt.composed(build)
    height = float(races.races_doc()["races"][race].get("height", 1.0))
    cid, d = store.new(ppt.out_dir(build), seed); (d / "parts").mkdir()
    out_spec = copy.deepcopy(spec); fit = {}; prompts = {}; checks = {}; how_j = {}; notes = {}; turned = {}; st = ws.load_state()
    out_spec["from"] = {"build": build, "fitted": True, **{v: ws.rel(p) for v, p in src.items()}}
    try:
        for i, view in enumerate(("front", "back")):
            # Eric's joints for this very figure file, else the proposal as fitted (kept, or fitted now and kept)
            sv = saved_joints(build, view, st); prop = proposal_for(spec, view, src[view], height)
            how_j[view] = "nudged" if sv else "fitted"
            if not sv and other_joints(build, view, st):
                notes[view] = f"joints saved for {', '.join(other_joints(build, view, st))}, not the approved figure: fitted"
            store.progress(d, 1 + 2 * i, 5, f"{'cutting on the kept fit' if prop else 'fitting the rig to the figure'} ({view})", seed)
            c, _ = view_cut(spec, view, src[view], height, sv["joints"] if sv else None, prop, feet=feet)
            V = c.V; order = V["order"]; out_spec["views"][view] = V; fit[view] = c.scores; turned[view] = feet_change(c)
            checks[view] = {k: c.extras[k] for k in ("flag", "hair_px", "other_px", "left_out", "note") if k in c.extras}
            overlay(c).save(d / f"cut_{view}.png")   # the figure as approved (the parts' rest pose may turn its feet)
            Image.fromarray(c.figure_rgb if getattr(c, "figure_rgb", None) is not None else c.rgb).save(d / f"figure_{view}.png")
            dc = disc_colours(c); inits = inits_of(c, dc); parts = {}   # the hidden ends start from the figure's colours
            for n in order:
                h = c.shapes[n][0].copy(); h[..., 3] = inits[n][..., 3]; parts[n] = (h,) + tuple(c.shapes[n][1:])
            px = c.rgb
            store.progress(d, 2 + 2 * i, 5, f"hidden ends ({view})", seed)
            if blank and view == "front":
                px, face, trim = ppt.blank_head(parts, out_spec, px, P["blank"], seed, f"{build}_{cid}_blank")
                if trim.any():   # tusks (and lashes) past the outline leave the head: its shape, its own pixels
                    c.own["head"] = c.own["head"] & ~trim
                    parts["head"][0][trim, 3] = 0; inits["head"][trim, 3] = 0
                Image.fromarray(px).save(d / "blank_front.png")
                face |= trim; face_px = np.zeros(c.rgb.shape[:2] + (4,), np.uint8)
                face_px[face, :3] = c.rgb[face]; face_px[face, 3] = 255
                Image.fromarray(face_px).save(d / "face_front.png")   # the removed face (tusks too), for a face layer
            csheet, raw = ppt.complete_pass(order, ppt.layout(parts, order, V), inits, px, c.own, P[view]["complete"], seed,
                                            f"{build}_{cid}_{view}_cmp", [d / f"figure_{view}.png"], denoise=D_HIDDEN)
            csheet.save(d / f"sheet_{view}.png")
            for n in order:   # a limb's hidden end is a plain rounded cap in its own colour: FLUX likes to draw those as
                if "." in n:  # flesh-coloured cut surfaces. The torso and head keep FLUX's paint (cloth carries on there)
                    hid = c.alpha[n] & ~c.own[n]; raw[n][hid, :3] = inits[n][hid, :3]
            for n, (m, col) in dc.items():   # inside a round joint's disc: the art's own colours, never FLUX's or a tint
                raw[n][m, :3] = col[m]
            clean = {n: ppt.main_piece(ppt.clear_white(raw[n])) for n in order}; zones = ppt.joint_zones(V, clean)
            (d / "parts" / view).mkdir(exist_ok=True); (d / "template" / view).mkdir(parents=True, exist_ok=True)
            for n in order:
                o = ppt.outline(clean[n], zones[n])              # an even line around the painted hidden ends only:
                keep = c.own[n] & (clean[n][..., 3] > 127)       # the figure's own pixels stay as approved
                o[keep] = clean[n][keep]
                Image.fromarray(o).save(d / "parts" / view / f"{n}.png")
                Image.fromarray(parts[n][0]).save(d / "template" / view / f"{n}.png")
            prompts[view] = {"complete": P[view]["complete"]}
        store.write_meta(d, "paint", seed=seed, prompts=prompts, inputs={v: ws.rel(p) for v, p in src.items()},
                         params={"cut": True, "height": height, "blank": blank, "feet": feet}, build=build, fit=fit,
                         feet=turned,           # per view: what turning the feet changed (feet_change)
                         figure_check=checks,   # per view: hair found on the figure and left out of the fit
                         joints=how_j,          # per view: "fitted" (the proposal) or "nudged" (Eric's, joint check)
                         **({"joints_note": notes} if notes else {}),
                         template_edited=spec.get("edited"), template_made=spec.get("made"))
        (d / "template.json").write_text(json.dumps(out_spec, indent=1), encoding="utf-8")
        store.progress(d, 5, 5, "walk previews + skin bands", seed)
        ppt.render_previews(d, out_spec); ppt.bake_bands(build, cid)
    except Exception as e:
        store.progress(d, 0, 5, "failed", seed, str(e)); raise
    (d / "progress.json").unlink(missing_ok=True)
    try:   # the figure's own face becomes a swappable face of the race (Face tab); a cut without it is still a cut
        from hdart.tools.character import puppet_face
        puppet_face.face_from_cut(build, cid)
    except Exception as e:
        print(f"face harvest of {build} {cid} failed: {e}")
    return cid


@jobs.kind("cut")   # an approved figure -> a paint candidate
def _job_cut(a):
    return cut(a["build"], int(a.get("seed", 1)), bool(a.get("blank", True)))
