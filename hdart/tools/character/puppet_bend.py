"""Bending limbs (A11.15; preview only, the game export doesn't use it yet): each limb's upper + lower drawn as one
skinned triangle mesh that bends at the elbow / knee, instead of two rigid pieces. Hands and feet stay their own stiff
parts (rotating at the wrist / ankle, at their own place in the template's draw order).

Per limb: upper and lower joined into one rest-pose image (`joined`), a mesh over its alpha (`Limb`), and per vertex
weights for the bones torso / upper / lower (`weights`): a point near the elbow / knee follows both bones, blended over
`blend` joint radii (two-bone linear blend skinning; the weight depends only on the signed distance from the joint's
plane); the top of the upper arm / thigh can follow the torso by up to `root` ("soft root", 0 by default). The zone
is narrower on the inside of the fold than on the outside (INNER / OUTER x blend, picked per pose by `Limb.side`): an
even zone squeezes the figure's own crease lines on the inside into broken dark bits and pinches the inner corner.

The mesh is a sparse strip by default (`mesh="strip"`): cross-sections parallel to the joint's plane, two vertices
each on the limb's outline bounds, `sections` of them across the blend zone and `stiff` bands on either side (about
40 vertices / 80 triangles per limb). `mesh="dense"` is the prototype's grid (one cell per 3 rig px), kept to compare.
Everything comes from the candidate's own `template.json` (per limb pivot, mid, end, R) and its part images.

`Puppet.render(T, bend)` poses a view with any pose table (`puppet.pose`, `flex_pose`, `hard_pose`); `bend=False` is
today's stiff walk preview pixel for pixel. `bend_preview(build, cid, view, clip)` writes the Studio's stiff | bending
gif (cached under <data>/work/cache/bend_preview/<build>/<cid>/, keyed by the part images and this code).
The bench (`bend_bench.py`) writes review gifs and the strip-vs-dense numbers.

Pinned (pass 3, `pinned=True`: a third panel): `PinnedLimb` keeps each limb's top with the torso in its rest pose
(`pin_weight`, dials in PIN) and turns the rest about the pivot by a weighted angle; its mesh (`pin_strip_mesh`) has
sections square to the upper bone near the pivot and three vertices per section. The "raise" clip lifts both arms
sideways to 120 degrees and the near thigh forward to 60. Review: work/review/2026-11-30-a11-bend-pinned."""
import hashlib
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from hdart.core import config
from hdart.imaging import imageops
from hdart.tools.character import rig
from hdart.tools.character import puppet as pp
from hdart.tools.character import puppet_paint as ppaint
from hdart.tools.character import puppet_template as pt

LIMBS = ("armA", "armB", "legA", "legB")
SEGS = ("upper", "lower")
BONES = ("torso", "upper", "lower")   # weight columns
FRAMES = 8
CLIPS = ("walk", "flex", "raise")
INNER, OUTER = 0.4, 1.2  # the blend zone's width on the inside / outside of the fold, x blend (A11.15 pass 2)
FOLD_TOP = "upper"        # which bone's triangles win where the bent limb overlaps itself
# The pinned panel (A11.15 pass 3): the top of each limb stays with the torso in its rest pose and the limb turns away
# from it over a zone below the pivot (`pin_weight`). pin: the torso's share at the pivot; reach: how far the zone
# runs down the bone, in pivot radii; side: "turn" (the zone narrower, inner x reach, on the side the limb turns
# toward and wider, outer x reach, on the stretched side), "body" (narrow on the armpit / crotch side) or None;
# fall: how much of the pin is let go at 120 degrees; grow: how much longer the zone gets per 90 degrees; mode:
# "angle" (the limb's top turns about the pivot by a weighted angle: the radius holds, so a far raise doesn't smear)
# or "linear" (plain blend of the positions, like the old soft root); patch: the radius (x the disc's R) of the
# torso's own pixels around the pivot that the limb carries over the stiff torso (0 = limb pixels only).
# Pass 4: radial / hold / combine (the round zone, `pin_weight`); cover: the radius (x the joint's R) of a disc of the
# torso's own pixels, those the torso shows at rest, drawn again over a limb that is drawn after the torso (so that
# limb's top goes under the buttock / briefs as it swings; at rest it changes nothing); soft: that disc's soft edge
# (x R); under: the preview draws the whole limb just before the torso instead of at its template place.
PIN = dict(pin=1.0, reach=1.0, side="body", inner=0.4, outer=1.2, fall=0.7, fall_from=45.0, grow=0.0, mode="angle",
           patch=0.0, radial=0.0, combine="max", hold=0.0, cover=0.0, soft=0.35, under=False)
# The legs' dials over PIN (the shoulders keep PIN), by view and by whether the leg is drawn under (before) or over
# (after) the torso in the template. Front: the near thigh comes toward the viewer, so it stays over the briefs and
# its briefs leg turns with it (a small round zone only). Back: a leg drawn under the torso swings under the buttock
# with no cover (bend-order experiment, 2026-11-30: with the back view's legB under the torso AND the figure cut with
# that order, the cut gives the buttock and the briefs to the torso, so nothing has to be redrawn). A back leg still
# drawn over the torso (today's template, cut with legB on top) holds its top round the pivot; the torso cover (pass 4)
# stays in the code, switched off (cover=0; set_pin(hip=dict(cover=2.0)) brings it back).
PIN_LEG = {("front", "under"): dict(radial=1.5), ("front", "over"): dict(radial=1.5),
           ("back", "under"): dict(radial=1.5), ("back", "over"): dict(radial=2.0, hold=0.4, cover=0.0)}


def hard_alpha(rgba):
    a = np.asarray(rgba).copy(); a[..., 3] = np.where(a[..., 3] > 127, 255, 0); a[a[..., 3] == 0] = 0
    return a


def at_rig(rgba):
    """A paint-canvas image at the rig size the walk preview uses (LANCZOS + hard alpha, like puppet_template.rig_from)."""
    im = Image.fromarray(np.asarray(rgba))
    if im.size != (rig.PX, rig.PX):
        im = im.resize((rig.PX, rig.PX), Image.LANCZOS)
    return hard_alpha(im)


# ----------------------------------------------------------------------------- 1. one limb image

def joined(pieces: dict, figure=None, tol=30):
    """One rest-pose picture of a limb from its pieces {upper, lower: rgba} (same canvas): lower under upper, as the
    stiff preview layers them. Where the two overlap (the painted hidden end at the elbow / knee), the figure's own
    pixel wins when it is one of theirs; where the figure shows something else there, the upper's pixel stays."""
    al = {g: np.asarray(pieces[g])[..., 3] > 127 for g in SEGS}
    out = np.zeros_like(np.asarray(pieces["upper"]))
    for g in ("lower", "upper"):
        out[al[g]] = np.asarray(pieces[g])[al[g]]
    if figure is not None:
        fig = np.asarray(figure)
        ov = al["upper"] & al["lower"] & (fig[..., 3] > 127)
        near = {g: al[g] & (np.abs(np.asarray(pieces[g])[..., :3].astype(int) - fig[..., :3]).sum(-1) < tol)
                for g in SEGS}
        # the upper's own pixel (it matches the figure) stays as the stiff preview draws it; only its painted hidden
        # end over the lower's own pixels gives way to the figure
        take = ov & near["lower"] & ~near["upper"]
        out[take, :3] = fig[take, :3]; out[take, 3] = 255
    return out


# ----------------------------------------------------------------------------- 2. bones and weights

def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def chain(V: dict, k: str) -> dict:
    """A limb's bones from a template view (rig px): points [pivot, mid, end], directions, the elbow / knee plane's
    normal n (the bisector of the two bones, or the upper bone at a sharp corner) and the pivot's R."""
    P = np.array([V["joints"][k][n] for n in ("pivot", "mid", "end")], float)
    d = [unit(P[i + 1] - P[i]) for i in range(2)]
    n = unit(d[0] + d[1]) if float(d[0] @ d[1]) > 0.5 else d[0]
    return {"P": P, "d": d, "n": n, "R": float(V["joints"][k]["R"])}


def half_width(alpha, p, n, most=80):
    """The limb's half width at joint p across the joint plane's normal n (rig px), measured on its alpha."""
    perp = np.array([-n[1], n[0]]); H, W = alpha.shape; out = []
    for sg in (1, -1):
        r = 0
        for r in range(1, most):
            q = p + sg * perp * r
            x, y = int(round(q[0])), int(round(q[1]))
            if not (0 <= x < W and 0 <= y < H) or not alpha[y, x]:
                break
        out.append(r)
    return float(np.mean(out))


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def weights(Vt, ch, radius, blend=1.0, root=0.0, inner=1.0, outer=1.0, side=0):
    """(n, 3) weights [torso, upper, lower] for rest-pose vertices Vt (rig px). `blend`: the blend zone around the
    elbow / knee in joint radii (0 = a hard cut, like the stiff pieces); `root`: how much the limb's top (at and above
    the pivot, fading out one pivot radius down the bone) follows the torso. With `side` (+1 / -1: which side of the
    joint, along perp(n), is the inside of the fold in this pose) the zone is `inner` x blend wide on the inside and
    `outer` x blend on the outside, interpolated across the limb's width."""
    q = Vt - ch["P"][1]
    s_ = q @ ch["n"]
    w = max(blend * radius, 1e-3)
    if side and blend > 0:
        perp = np.array([-ch["n"][1], ch["n"][0]])
        t = np.clip(side * (q @ perp) / radius, -1, 1) * 0.5 + 0.5      # 1 = inside of the fold, 0 = outside
        w = np.maximum(w * (outer + (inner - outer) * t), 1e-3)
    h = smooth(s_ / w + 0.5) if blend > 0 else (s_ >= 0).astype(float)
    W = np.zeros((len(Vt), 3))
    W[:, 1] = 1 - h; W[:, 2] = h
    if root > 0:
        s0 = (Vt - ch["P"][0]) @ ch["d"][0]
        g = root * (1 - smooth(s0 / ch["R"]))
        W[:, 1:] *= (1 - g)[:, None]; W[:, 0] = g
    return W


# ----------------------------------------------------------------------------- the mesh

def dense_mesh(al, cell=3.0):
    """The prototype's grid: one cell per `cell` rig px, meshed where a limb pixel falls (grown one cell)."""
    ys, xs = np.nonzero(al)
    x0, x1, y0, y1 = xs.min() - cell, xs.max() + cell, ys.min() - cell, ys.max() + cell
    gx = np.arange(x0, x1 + cell, cell); gy = np.arange(y0, y1 + cell, cell); nx = len(gx)
    V = np.array([(x, y) for y in gy for x in gx], float)
    cov = np.zeros((len(gy) - 1, nx - 1), bool)
    cj = np.clip(((ys - gy[0]) // cell).astype(int), 0, len(gy) - 2)
    ci = np.clip(((xs - gx[0]) // cell).astype(int), 0, nx - 2)
    cov[cj, ci] = True
    g = cov.copy(); g[1:] |= cov[:-1]; g[:-1] |= cov[1:]; g[:, 1:] |= g[:, :-1].copy(); g[:, :-1] |= g[:, 1:].copy()
    J, I = np.nonzero(g)
    a = J * nx + I; b = a + 1; c = a + nx; e = c + 1
    return V, np.concatenate([np.stack([a, b, c], 1), np.stack([b, e, c], 1)])


def strip_sections(s_lo, s_hi, w, sections=8, stiff=6):
    """The cross-sections' signed distances from the joint plane: `sections` across the blend zone [-w/2, w/2] and
    `stiff` bands on either side out to the limb's ends."""
    zone = np.linspace(-w / 2, w / 2, max(2, sections))
    up = np.linspace(s_lo, -w / 2, stiff + 1)[:-1] if s_lo < -w / 2 else np.array([])
    lo = np.linspace(w / 2, s_hi, stiff + 1)[1:] if s_hi > w / 2 else np.array([])
    s = np.concatenate([up, zone[(zone > s_lo) & (zone < s_hi)], lo])
    return np.unique(np.concatenate([[s_lo], s, [s_hi]]))


def strip_mesh(al, ch, w, sections=8, stiff=6, margin=1.0):
    """Cross-sections parallel to the elbow / knee plane, two vertices each on the limb's outline bounds; each band
    between two sections is one quad (two triangles). Every limb pixel's square lies inside the strip."""
    n = ch["n"]; perp = np.array([-n[1], n[0]]); P1 = ch["P"][1]
    ys, xs = np.nonzero(al)
    q = np.stack([xs + 0.5, ys + 0.5], 1) - P1
    s, u = q @ n, q @ perp
    S = strip_sections(s.min() - margin, s.max() + margin, w, sections, stiff)
    nb = len(S) - 1
    lo, hi = np.full(nb, np.inf), np.full(nb, -np.inf)
    for k in (-1, 0, 1):   # a pixel's square reaches up to 0.71 px into the next band
        bb = np.clip(np.searchsorted(S, s + k * 0.75, side="right") - 1, 0, nb - 1)
        np.minimum.at(lo, bb, u); np.maximum.at(hi, bb, u)
    empty = ~np.isfinite(lo)
    lo[empty], hi[empty] = u.min(), u.max()
    lo -= margin; hi += margin
    # a section's extent covers both bands beside it, so each trapezoid holds its band's box
    slo = np.minimum(np.r_[lo[:1], lo], np.r_[lo, lo[-1:]]); shi = np.maximum(np.r_[hi[:1], hi], np.r_[hi, hi[-1:]])
    V = np.stack([P1 + S[:, None] * n + slo[:, None] * perp, P1 + S[:, None] * n + shi[:, None] * perp], 1).reshape(-1, 2)
    i = np.arange(nb) * 2
    T = np.concatenate([np.stack([i, i + 1, i + 2], 1), np.stack([i + 1, i + 3, i + 2], 1)])
    return V, T


class Limb:
    """A limb's upper + lower as one mesh over its joined image, with skin weights per vertex."""
    def __init__(self, img, ch, mesh="strip", blend=1.0, root=0.0, cell=3.0, sections=8, stiff=6,
                 inner=None, outer=None):
        self.img, self.ch, self.mesh = img, ch, mesh
        self.inner = INNER if inner is None else inner
        self.outer = OUTER if outer is None else outer
        outer = self.outer
        al = img[..., 3] > 0
        self.radius = max(4.0, half_width(al, ch["P"][1], ch["n"]))
        if mesh == "dense":
            self.V, self.T = dense_mesh(al, cell)
        else:
            self.V, self.T = strip_mesh(al, ch, max(blend, 0.05) * max(1.0, outer) * self.radius, sections, stiff)
        self.set_weights(blend, root)

    def set_weights(self, blend, root):
        self.blend, self.root = blend, root
        self.W, self.rank = self._weights(0)

    def _weights(self, side):
        """Weights and the triangles' draw rank for a fold on `side` (0 = straight / symmetric)."""
        W = weights(self.V, self.ch, self.radius, self.blend, self.root, self.inner, self.outer, side)
        # draw order inside the limb: lower under upper, by each triangle's mean lower weight
        tw = W[self.T].mean(1)[:, 2] * (1 if FOLD_TOP == "lower" else -1)
        return W, np.argsort(np.argsort(tw, kind="stable"), kind="stable")

    def side(self, X: dict) -> int:
        """Which side of the joint (along perp(n)) is the inside of the fold in pose X: the side the lower bone turns
        toward, against the upper (0 when straight)."""
        P1, d1 = self.ch["P"][1], self.ch["d"][1]
        a = {b: X[b](np.stack([P1, P1 + d1])) for b in ("upper", "lower")}
        du, dl = a["upper"][1] - a["upper"][0], a["lower"][1] - a["lower"][0]
        turn = du[0] * dl[1] - du[1] * dl[0]            # + : turned toward rot90(d) (y down)
        if abs(turn) < 1e-3 or self.inner == self.outer:
            return 0
        n = self.ch["n"]; perp = np.array([-n[1], n[0]]); r90 = np.array([-d1[1], d1[0]])
        return int(np.sign(turn) * np.sign(r90 @ perp or 1.0))

    def deform(self, X: dict, W=None):
        """Posed vertices (rig px): sum over bones of weight x that bone's rigid transform."""
        W = self.W if W is None else W
        out = np.zeros_like(self.V)
        for i, b in enumerate(BONES):
            w = W[:, i]
            if w.any():
                out += w[:, None] * X[b](self.V)
        return out

    def draw(self, canvas, X):
        W, rank = self._weights(self.side(X))
        raster(canvas, self.img, self.V, self.deform(X, W), self.T, rank)


# ----------------------------------------------------------------------------- the pinned limb (A11.15 pass 3)

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def pin_weight(Vt, ch, hw, angle, pin=1.0, reach=1.0, side=None, inner=1.0, outer=1.0, fall=0.0, grow=0.0,
               body=None, fall_from=45.0, radial=0.0, combine="max", hold=0.0, **_):
    """The torso's share g per rest-pose vertex: `pin` at and above the pivot, fading to 0 at `reach` pivot radii down
    the upper bone (each scaled by the pose: `angle` = the upper's turn against the torso, radians). With a side rule
    the zone is inner x reach wide on the inside (the side the limb turns toward for "turn", the side facing `body`,
    the torso's centre, for "body") and outer x reach on the other side, interpolated across the limb's width hw.
    `fall` of the pin is let go between `fall_from` and 120 degrees (a walk's swing keeps the whole pin).
    `radial` > 0 (A11.15 pass 4): a round zone, `pin` at the pivot fading to 0 at `radial` pivot radii from it (the side
    rule scales it the same way), the whole pin held out to `hold` x that radius; `combine` "max" keeps the larger of
    the two zones, "radial" uses the round one only."""
    P0, d0 = ch["P"][0], ch["d"][0]
    q = Vt - P0
    s0 = q @ d0
    a = abs(angle)
    a0 = math.radians(fall_from)
    p = pin * (1 - fall * smooth((a - a0) / max(2 * math.pi / 3 - a0, 1e-3)))
    r = reach * ch["R"] * (1 + grow * min(a, math.pi) / (math.pi / 2))
    sg = 0
    r90 = np.array([-d0[1], d0[0]])
    if side == "turn" and a > 1e-3:
        sg = 1 if angle > 0 else -1          # rotating by +a turns d0 toward r90 (y down)
    elif side == "body" and body is not None:
        sg = 1 if (np.asarray(body) - P0) @ r90 > 0 else -1
    k = 1.0
    if sg:
        t = np.clip(sg * (q @ r90) / hw, -1, 1) * 0.5 + 0.5          # 1 = inside
        k = outer + (inner - outer) * t
    g = p * (1 - smooth(s0 / np.maximum(r * k, 1e-3)))
    if radial and radial > 0:
        rr = radial * ch["R"] * (1 + grow * min(a, math.pi) / (math.pi / 2)) * k
        h = min(max(hold, 0.0), 0.95)
        gr = p * (1 - smooth((np.linalg.norm(q, axis=1) - h * rr) / np.maximum((1 - h) * rr, 1e-3)))
        g = gr if combine == "radial" else np.maximum(g, gr)
    return g


def pin_strip_mesh(al, ch, w, z1, sections=8, stiff=6, across=3, pin_sections=6, margin=1.5):
    """A strip whose top `z1` px below the pivot is cut by sections square to the upper bone (`pin_sections` of them,
    from the limb's top), the rest by the elbow strip's sections (parallel to the joint plane); `across` vertices per
    section so a weight can change across the limb's width."""
    P0, P1, d0, n = ch["P"][0], ch["P"][1], ch["d"][0], ch["n"]
    ys, xs = np.nonzero(al)
    pts = np.stack([xs + 0.5, ys + 0.5], 1)
    s0 = (pts - P0) @ d0
    s = (pts - P1) @ n
    hw = float(np.abs((pts - P0) @ np.array([-d0[1], d0[0]])).max())
    tilt = math.acos(float(np.clip(d0 @ n, -1, 1)))
    gap = hw * math.tan(tilt) + 2.0
    S = strip_sections(s.min() - margin, s.max() + margin, w, sections, stiff)
    z1 = min(z1, float((P1 - P0) @ d0) - w / 2 - gap)          # stay above the elbow's zone
    top = np.linspace(s0.min() - margin, max(z1, s0.min() + 1), pin_sections)
    s_z1 = float((P0 + top[-1] * d0 - P1) @ n)
    S = S[S > s_z1 + gap]
    C = [P0 + t * d0 for t in top] + [P1 + v * n for v in S]
    N = [d0] * len(top) + [n] * len(S)
    C, N = np.array(C), np.array(N)
    D = np.einsum("pk,sk->sp", pts, N) - (C * N).sum(1)[:, None]      # (sections, pixels) signed distances
    ns = len(C); nb = ns - 1
    lo, hi = np.full(ns, np.inf), np.full(ns, -np.inf)
    perp = np.stack([-N[:, 1], N[:, 0]], 1)
    U = np.einsum("pk,sk->sp", pts, perp) - (C * perp).sum(1)[:, None]
    for k in (-1, 0, 1):
        bb = np.clip((D + k * 0.75 >= 0).sum(0) - 1, 0, nb - 1)        # the band each pixel (nudged) falls in
        for side_ in (0, 1):                                            # a band's pixels bound both its sections
            si = bb + side_
            np.minimum.at(lo, si, U[si, np.arange(len(pts))]); np.maximum.at(hi, si, U[si, np.arange(len(pts))])
    empty = ~np.isfinite(lo)
    lo[empty], hi[empty] = -hw, hw
    lo -= margin; hi += margin
    f = np.linspace(0, 1, across)
    V = (C[:, None] + (lo[:, None] + f[None] * (hi - lo)[:, None])[..., None] * perp[:, None]).reshape(-1, 2)
    T = []
    for i in range(nb):
        for j in range(across - 1):
            a, b, c, e = i * across + j, i * across + j + 1, (i + 1) * across + j, (i + 1) * across + j + 1
            T += [(a, b, c), (b, e, c)]
    return V, np.array(T)


def bone_par(T: dict, k: str) -> dict:
    return {"torso": T["torso"], "upper": T[f"{k}.upper"], "lower": T[f"{k}.lower"]}


def turn_about(par, P0, v):
    """(image of the rest pivot, angle) of a rigid (p0, p1, theta)."""
    p0, p1, th = par
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return p1 + (np.asarray(P0, float) - p0) @ R.T, th


class PinnedLimb(Limb):
    """A limb whose top stays with the torso (`pin_weight`), bent at the elbow / knee like `Limb`; with `patch` > 0 it
    also carries the torso's own pixels around the pivot (a small grid, drawn over the stiff torso, pinned to the torso
    at its far edge) so the cloth over the hip / shoulder stretches with the limb instead of ending at a hard edge."""
    def __init__(self, img, ch, torso=None, disc_R=None, body=None, pin=None, blend=1.0, sections=8, stiff=6,
                 across=3, pcell=6.0, **_):
        self.img, self.ch, self.mesh = img, ch, "pinned"
        self.inner, self.outer = INNER, OUTER
        self.pin = dict(PIN, **(pin or {}))
        self.body = body
        al = img[..., 3] > 0
        self.radius = max(4.0, half_width(al, ch["P"][1], ch["n"]))
        self.hw = max(4.0, half_width(al, ch["P"][0], ch["d"][0]))
        pz = self.pin
        z1 = max(pz["reach"], pz.get("radial") or 0.0) * ch["R"] * max(1.0, pz["outer"] if pz["side"] else 1.0) \
            * (1 + pz["grow"])
        self.V, self.T = pin_strip_mesh(al, ch, max(blend, 0.05) * max(1.0, self.outer) * self.radius, z1, sections,
                                        stiff, across)
        self.blend, self.root = blend, 0.0
        self.W, self.rank = self._weights(0)
        self.patch = None
        if torso is not None and pz["patch"] > 0:
            yy, xx = np.mgrid[0:al.shape[0], 0:al.shape[1]]
            rr = float(disc_R or ch["R"]) * pz["patch"]
            reg = (torso[..., 3] > 0) & ((xx + 0.5 - ch["P"][0][0]) ** 2 + (yy + 0.5 - ch["P"][0][1]) ** 2 < rr ** 2)
            if reg.any():
                pimg = np.zeros_like(torso); pimg[reg] = torso[reg]
                PV, PT = dense_mesh(reg, pcell)
                ys, xs = np.nonzero(al)
                lp = np.stack([xs + 0.5, ys + 0.5], 1)[::3]
                dl = np.sqrt(((PV[:, None] - lp[None]) ** 2).sum(-1)).min(1)       # px to the nearest limb pixel
                dr = np.linalg.norm(PV - ch["P"][0], axis=1)
                # torso weight from the far edge: away from the limb's outline, and at the patch's rim
                self.patch = {"img": pimg, "V": PV, "T": PT, "rr": rr,
                              "edge": np.maximum(smooth(dl / (0.5 * ch["R"])), smooth((dr - rr + 0.5 * ch["R"]) / (0.5 * ch["R"])))}

    def _angle(self, par):
        return wrap(par["upper"][2] - par["torso"][2])

    def _pinned_weights(self, Vt, par):
        return pin_weight(Vt, self.ch, self.hw, self._angle(par), body=self.body, **self.pin)

    def deform_pinned(self, Vt, g, h, par):
        """(1 - h) x (torso and upper blended by g) + h x lower. "angle": about the pivot, the weighted angle and the
        weighted pivot position; "linear": the weighted positions."""
        P0 = self.ch["P"][0]
        X = {b: transforms_par(par[b]) for b in BONES}
        if self.pin["mode"] == "linear":
            top = g[:, None] * X["torso"](Vt) + (1 - g)[:, None] * X["upper"](Vt)
        else:
            (ct, tt), (cu, tu) = turn_about(par["torso"], P0, Vt), turn_about(par["upper"], P0, Vt)
            th = tt + (1 - g) * wrap(tu - tt)
            c = g[:, None] * ct + (1 - g)[:, None] * cu
            q = Vt - P0
            top = c + np.stack([np.cos(th) * q[:, 0] - np.sin(th) * q[:, 1], np.sin(th) * q[:, 0] + np.cos(th) * q[:, 1]], 1)
        return (1 - h)[:, None] * top + h[:, None] * X["lower"](Vt)

    def draw_pinned(self, canvas, par):
        X = {b: transforms_par(par[b]) for b in BONES}
        W, _ = self._weights(self.side(X))
        h = W[:, 2]
        g = self._pinned_weights(self.V, par)
        tw = W[self.T].mean(1)[:, 2] * (1 if FOLD_TOP == "lower" else -1)
        ts = (1 - g)[self.T].mean(1)                                    # the limb's body over its pinned top
        rank = np.empty(len(self.T), np.int64); rank[np.lexsort((ts, tw))] = np.arange(len(self.T))
        raster(canvas, self.img, self.V, self.deform_pinned(self.V, g, h, par), self.T, rank)

    def draw_patch(self, canvas, par):
        if self.patch is None:
            return
        pc = self.patch; V = pc["V"]
        g = self._pinned_weights(V, par)
        g = g + (1 - g) * pc["edge"]
        ts = (1 - g)[pc["T"]].mean(1)
        rank = np.argsort(np.argsort(ts, kind="stable"), kind="stable")
        raster(canvas, pc["img"], V, self.deform_pinned(V, g, np.zeros(len(V)), par), pc["T"], rank)

    def counts(self):
        out = {"verts": len(self.V), "tris": len(self.T)}
        if self.patch is not None:
            out.update(patch_verts=len(self.patch["V"]), patch_tris=len(self.patch["T"]))
        return out


def transforms_par(par):
    p0, p1, th = par
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return lambda v: p1 + (v - p0) @ R.T


def draw_soft(canvas, rgba, p0, p1, theta):
    """`pp.draw_rigid` with the piece's alpha as a blend (the torso cover's soft edge): canvas = a x piece + (1 - a) x
    canvas; where the canvas is empty the piece's pixel is taken when a > 0.5."""
    c, s = math.cos(theta), math.sin(theta)
    tx = p0[0] - (c * p1[0] + s * p1[1]); ty = p0[1] - (-s * p1[0] + c * p1[1])
    arr = np.asarray(Image.fromarray(rgba).transform((rig.PX, rig.PX), Image.AFFINE, (c, s, tx, -s, c, ty),
                                                     resample=Image.NEAREST))
    a = arr[..., 3:].astype(np.float32) / 255.0
    full = canvas[..., 3:] > 0
    mix = np.where(full, a * arr[..., :3] + (1 - a) * canvas[..., :3], np.where(a > 0.5, arr[..., :3], canvas[..., :3]))
    canvas[..., :3] = np.round(mix).astype(np.uint8)
    canvas[..., 3] = np.where(full[..., 0] | (a[..., 0] > 0.5), 255, canvas[..., 3])


def raster(canvas, src, Vs, Vd, T, rank):
    """Inverse-map every triangle (source verts Vs -> posed verts Vd, canvas px) with nearest sampling; where triangles
    overlap (the inside of a bent joint), the higher rank wins; transparent source pixels never cover anything."""
    H, W = canvas.shape[:2]
    q = Vd[T]; sv = Vs[T]                                # (t, 3, 2)
    M = np.stack([q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]], -1)   # (t, 2, 2) columns = edges
    det = M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
    keep = np.abs(det) > 1e-6
    q, sv, M, det, rank = q[keep], sv[keep], M[keep], det[keep], rank[keep]
    Mi = np.stack([np.stack([M[:, 1, 1], -M[:, 0, 1]], -1), np.stack([-M[:, 1, 0], M[:, 0, 0]], -1)], 1) / det[:, None, None]
    x0 = np.clip(np.floor(q[..., 0].min(1)).astype(int), 0, W - 1); x1 = np.clip(np.ceil(q[..., 0].max(1)).astype(int), 0, W - 1)
    y0 = np.clip(np.floor(q[..., 1].min(1)).astype(int), 0, H - 1); y1 = np.clip(np.ceil(q[..., 1].max(1)).astype(int), 0, H - 1)
    w = x1 - x0 + 1; h = y1 - y0 + 1; n = w * h
    tid = np.repeat(np.arange(len(q)), n)
    loc = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    x = x0[tid] + loc % w[tid]; y = y0[tid] + loc // w[tid]
    rx = x + 0.5 - q[tid, 0, 0]; ry = y + 0.5 - q[tid, 0, 1]
    u = Mi[tid, 0, 0] * rx + Mi[tid, 0, 1] * ry; v = Mi[tid, 1, 0] * rx + Mi[tid, 1, 1] * ry
    e = 0.02
    ins = (u >= -e) & (v >= -e) & (u + v <= 1 + e)
    tid, x, y, u, v = tid[ins], x[ins], y[ins], u[ins], v[ins]
    s0 = sv[tid, 0]
    sx = s0[:, 0] + u * (sv[tid, 1, 0] - s0[:, 0]) + v * (sv[tid, 2, 0] - s0[:, 0])
    sy = s0[:, 1] + u * (sv[tid, 1, 1] - s0[:, 1]) + v * (sv[tid, 2, 1] - s0[:, 1])
    sxi = np.clip(np.floor(sx).astype(int), 0, src.shape[1] - 1); syi = np.clip(np.floor(sy).astype(int), 0, src.shape[0] - 1)
    px = src[syi, sxi]
    ok = px[:, 3] > 0
    tid, x, y, px = tid[ok], x[ok], y[ok], px[ok]
    best = np.full((H, W), -1, np.int64)
    r = rank[tid]
    np.maximum.at(best, (y, x), r)
    win = best[y, x] == r
    canvas[y[win], x[win]] = px[win]


# ----------------------------------------------------------------------------- 3. render

def transforms(T: dict, k: str) -> dict:
    """The rigid transforms (rig px, vectorised over (n, 2) points) a limb's weights refer to."""
    def X(p0, p1, th):
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        return lambda v: p1 + (v - p0) @ R.T
    return {"torso": X(*T["torso"]), **{g: X(*T[f"{k}.{g}"]) for g in SEGS}}


class Puppet:
    """One view of a candidate, drawn stiff (today's preview) or with bending limbs. `imgs` = {part: rgba} on the
    paint canvas, `figure` the view's figure (or None)."""
    def __init__(self, spec, view, imgs, figure=None, mesh="strip", blend=1.0, root=0.0, **mesh_kw):
        self.spec, self.view = spec, view
        V = spec["views"][view]; self.order = list(V["order"])
        self.B, pieces = pt.rig_from(pt.rig_from_spec(spec, view), rig.pivots(spec, view, imgs))   # = ppaint.walk_rig
        self.rigid = {n: pieces[n][0] for n in self.order}
        fig = at_rig(figure) if figure is not None else None
        self.limbs = {k: Limb(joined({g: self.rigid[f"{k}.{g}"] for g in SEGS}, fig), chain(V, k), mesh, blend, root,
                              **mesh_kw) for k in LIMBS}
        self.notes = []
        self.layers = self._draw_order()
        self._joined = {k: L.img for k, L in self.limbs.items()}
        self.plimbs = None
        self.covers = {}

    def set(self, blend, root):
        for L in self.limbs.values():
            L.set_weights(blend, root)

    def set_pin(self, arm=None, hip=None, **pin):
        """Build the pinned limbs: the arms with PIN + `pin` + `arm`, the legs with PIN + PIN_LEG[view, under / over]
        + `pin` + `hip`."""
        V = self.spec["views"][self.view]; discs = V.get("discs", {})
        torso = self.rigid.get("torso")
        body = None
        if torso is not None:
            ys, xs = np.nonzero(torso[..., 3] > 0); body = (float(xs.mean()), float(ys.mean()))
        names = [p for _, p in self.layers]
        ti = names.index("torso") if "torso" in names else -1
        leg = {k: PIN_LEG.get((self.view, "over" if names.index(k) > ti else "under"), {}) for k in LIMBS}
        dials = {k: {**PIN, **(leg[k] if k.startswith("leg") else {}), **pin,
                     **((hip if k.startswith("leg") else arm) or {})} for k in LIMBS}
        self.plimbs = {k: PinnedLimb(self._joined[k], chain(V, k), torso, discs.get(k, {}).get("R"), body, dials[k])
                       for k in LIMBS}
        self.covers = {}
        if torso is not None and any(L.pin["cover"] > 0 for L in self.plimbs.values()):
            vis = self.layer_map(flex_pose(self.B, self.view, 0.0), pinned=False) == self._layer_id("torso")
            yy, xx = np.mgrid[0:vis.shape[0], 0:vis.shape[1]]
            ti = [i for i, (kind, p) in enumerate(self.layers) if p == "torso"][0]
            for k, L in self.plimbs.items():
                li = [i for i, (kind, p) in enumerate(self.layers) if p == k][0]
                if L.pin["cover"] <= 0 or li < ti or L.pin["under"]:
                    continue
                R = L.ch["R"]; P0 = L.ch["P"][0]
                d = np.sqrt((xx + 0.5 - P0[0]) ** 2 + (yy + 0.5 - P0[1]) ** 2)
                soft = max(L.pin["soft"] * R, 1e-3)
                m = (1 - smooth((d - (L.pin["cover"] * R - soft)) / soft)) * vis
                if m.any():
                    img = torso.copy(); img[..., 3] = (m * 255).astype(np.uint8)
                    self.covers[k] = img
        return self

    def _layer_id(self, p):
        return 1 + [q for _, q in self.layers].index(p)

    def layer_map(self, T, pinned=True):
        """Which layer (1 + its index in `layers`, 0 = none) shows at each canvas px in pose T."""
        if pinned and self.plimbs is None:
            self.set_pin()
        def tag(img, i):
            out = np.zeros_like(img); a = img[..., 3] > 0; out[a] = (i, 0, 0, 255); return out
        saved = (dict(self.rigid), {k: L.img for k, L in self.limbs.items()},
                 {k: L.img for k, L in (self.plimbs or {}).items()}, dict(getattr(self, "covers", {})))
        try:
            for i, (kind, p) in enumerate(self.layers):
                if kind == "part":
                    self.rigid[p] = tag(self.rigid[p], i + 1)
                else:
                    self.limbs[p].img = tag(self.limbs[p].img, i + 1)
                    if self.plimbs:
                        self.plimbs[p].img = tag(self.plimbs[p].img, i + 1)
            ti = self._layer_id("torso") if "torso" in self.rigid else 0
            for k, c in saved[3].items():
                self.covers[k] = np.where((c[..., 3:] > 127), np.array([ti, 0, 0, 255], np.uint8), 0).astype(np.uint8)
            cv = self.render(T, pinned=pinned)
        finally:
            self.rigid = saved[0]
            for k, im in saved[1].items():
                self.limbs[k].img = im
            for k, im in saved[2].items():
                self.plimbs[k].img = im
            if saved[3]:
                self.covers = saved[3]
        return np.where(cv[..., 3] > 0, cv[..., 0], 0).astype(int)

    def _draw_order(self):
        """The template's order with each limb's upper + lower replaced by its mesh. When the two are neighbours (as
        in every template so far: hand, lower, upper) the mesh takes their place; otherwise it takes the upper's place
        (its overlap with the torso at the shoulder / hip is what the stiff look keeps) and a note says so."""
        out = []
        for n in self.order:
            k, _, seg = n.partition(".")
            if k in self.limbs and seg in SEGS:
                iu, il = self.order.index(f"{k}.upper"), self.order.index(f"{k}.lower")
                if abs(iu - il) == 1:
                    if n == self.order[min(iu, il)]:
                        out.append(("limb", k))
                elif seg == "upper":
                    out.append(("limb", k))
                    self.notes.append(f"{self.view} {k}: upper and lower are not neighbours in the draw order; the mesh "
                                      f"is drawn at the upper's place")
            else:
                out.append(("part", n))
        return out

    def render(self, T, bend=True, pinned=False):
        """stiff (bend=False), bending, or pinned (the pinned limbs, `set_pin`; built with PIN's dials on first use;
        their torso patches are drawn right over the stiff torso)."""
        cv = np.zeros((rig.PX, rig.PX, 4), np.uint8)
        if not bend:
            for p in self.order:
                pp.draw_rigid(cv, self.rigid[p], *T[p])
            return cv
        if pinned and self.plimbs is None:
            self.set_pin()
        layers = self.layers
        if pinned and any(L.pin["under"] for L in self.plimbs.values()) and ("part", "torso") in layers:
            moved = [("limb", k) for k, L in self.plimbs.items() if L.pin["under"]]
            layers = []
            for e in self.layers:
                if e == ("part", "torso"):
                    layers += moved
                if e not in moved:
                    layers.append(e)
        for kind, p in layers:
            if kind == "part":
                pp.draw_rigid(cv, self.rigid[p], *T[p])
                if pinned and p == "torso":
                    for k, L in self.plimbs.items():
                        L.draw_patch(cv, bone_par(T, k))
            elif pinned:
                self.plimbs[p].draw_pinned(cv, bone_par(T, p))
                if p in self.covers:
                    draw_soft(cv, self.covers[p], *T["torso"])
            else:
                self.limbs[p].draw(cv, transforms(T, p))
        return cv

    def walk(self, phase, clip="walk"):
        return pp.pose(self.B, self.view, phase, clip)[0]

    def flex(self, deg):
        return flex_pose(self.B, self.view, deg)


def flex_pose(B, view, deg):
    """The rest pose with every elbow and knee bent by `deg` (forearm forward, shin back); hands and feet follow the
    lower bone. Same (p0, p1, theta) table as puppet.pose."""
    J, C, jt = B["J"], B["C"], B["joints"]; f = pp.FWD[view]
    T = {"torso": (J["pelvis"], J["pelvis"], 0.0), "head": (J["neck"], J["neck"], 0.0)}
    for k in LIMBS:
        p0, m0, e0 = jt[k]["pivot"], C[k]["mid"], C[k]["end"]
        side = 1.0 if k.startswith("arm") else -1.0
        def moved(th):
            return m0 + np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) @ (e0 - m0)
        a = math.radians(deg)
        th = max((a, -a), key=lambda t: side * float((moved(t) - e0) @ f))
        T[f"{k}.upper"] = (p0, p0, 0.0)
        T[f"{k}.lower"] = (m0, m0, th)
        T[f"{k}.hand"] = (e0, moved(th), th)
    return T


def raise_pose(B, view, arm_deg, thigh_deg=None, knee=0.75):
    """Both arms raised sideways (out and up, elbows straight) by `arm_deg` from rest; the near leg (as `hard_pose`)
    lifted forward by `thigh_deg` (default arm_deg / 2) with the knee bent `knee` x that, shin back. Same (p0, p1,
    theta) table as puppet.pose."""
    J, C, jt = B["J"], B["C"], B["joints"]; f = pp.FWD[view]
    thigh_deg = arm_deg / 2 if thigh_deg is None else thigh_deg
    T = {"torso": (J["pelvis"], J["pelvis"], 0.0), "head": (J["neck"], J["neck"], 0.0)}
    rot = lambda v, a: np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ v
    for k in LIMBS:
        p0, m0, e0 = jt[k]["pivot"], C[k]["mid"], C[k]["end"]
        if k.startswith("arm"):
            out_ = 1.0 if p0[0] > J["pelvis"][0] else -1.0
            sg = 1.0 if (rot(m0 - p0, 0.1) - (m0 - p0))[0] * out_ > 0 else -1.0    # the turn that swings it outward
            a_up = a_lo = sg * math.radians(arm_deg)
        elif k == B["order"][1]:
            side = math.copysign(1.0, f[0])
            a_up = -side * math.radians(thigh_deg)
            a_lo = a_up + side * knee * math.radians(thigh_deg)
        else:
            a_up = a_lo = 0.0
        m1 = p0 + rot(m0 - p0, a_up)
        e1 = m1 + rot(e0 - m0, a_lo)
        T[f"{k}.upper"] = (p0, p0, a_up)
        T[f"{k}.lower"] = (m0, m1, a_lo)
        T[f"{k}.hand"] = (e0, e1, a_lo)
    return T


def clip_poses(P, clip, frames=FRAMES):
    """[(pose table, label suffix)] for a clip: the walk (as the stiff preview), flex (elbow / knee 0 -> 90 -> 0), or
    raise (arms sideways 0 -> 120 -> 0, the near thigh forward 0 -> 60 -> 0)."""
    if clip == "walk":
        return [(P.walk(i / frames), "") for i in range(frames)]
    out = []
    for i in range(frames):
        e = (1 - math.cos(2 * math.pi * i / frames)) / 2
        if clip == "raise":
            out.append((raise_pose(P.B, P.view, 120.0 * e), f" {120 * e:.0f}°"))
        else:
            out.append((P.flex(90.0 * e), f" {90 * e:.0f}°"))
    return out


def hardest(P, clip, frames=FRAMES):
    """The clip's hardest frame: the walk's widest stride, flex / raise at their peak."""
    if clip != "walk":
        return frames // 2
    a = [abs(wrap(T["legA.upper"][2] - T["legB.upper"][2])) for T, _ in clip_poses(P, clip, frames)]
    return int(np.argmax(a))


# ----------------------------------------------------------------------------- 4. the preview gif

FONT = ImageFont.load_default(size=15)


def panel(rgba, box, label):
    im = pp.on_bg(rgba).crop(box)
    t = Image.new("RGB", (im.width, im.height + 22), (50, 50, 55)); t.paste(im, (0, 22))
    ImageDraw.Draw(t).text((5, 3), label, fill=(255, 255, 255), font=FONT)
    return t


def row(tiles, gap=4):
    W = sum(t.width for t in tiles) + gap * (len(tiles) - 1); H = max(t.height for t in tiles)
    out = Image.new("RGB", (W, H), (30, 30, 30)); x = 0
    for t in tiles:
        out.paste(t, (x, 0)); x += t.width + gap
    return out


def bbox(frames, pad=10):
    a = np.zeros(frames[0].shape[:2], bool)
    for f in frames:
        a |= f[..., 3] > 0
    ys, xs = np.nonzero(a); n = a.shape[0]
    return (max(0, xs.min() - pad), max(0, ys.min() - pad), min(n, xs.max() + pad), min(n, ys.max() + pad))


def load(d: Path, view):
    """A candidate folder's template, part images {part: rgba} and figure (or None) for one view."""
    spec = ppaint.template_for(d)
    imgs = {n: np.asarray(Image.open(d / "parts" / view / f"{n}.png").convert("RGBA")) for n in spec["views"][view]["order"]}
    fig = d / f"figure_{view}.png"
    return spec, imgs, (np.asarray(Image.open(fig).convert("RGBA")) if fig.exists() else None)


def preview_frames(P, clip, frames=FRAMES, pinned=False):
    """The gif's frames (stiff | bending, labelled; with `pinned` a third panel, the pinned limbs) and the raw rgba
    renders {"stiff": [...], "bend": [...], "pinned": [...]}."""
    poses = clip_poses(P, clip, frames)
    raw = {"stiff": [P.render(T, bend=False) for T, _ in poses], "bend": [P.render(T) for T, _ in poses]}
    if pinned:
        raw["pinned"] = [P.render(T, pinned=True) for T, _ in poses]
    box = bbox(raw["stiff"] + raw["bend"] + raw.get("pinned", []))
    lab = "stiff (today)" if clip == "walk" else "stiff"
    out = [row([panel(raw["stiff"][i], box, lab + poses[i][1]),
                panel(raw["bend"][i], box, f"bending{poses[i][1]}")]
               + ([panel(raw["pinned"][i], box, f"pinned{poses[i][1]}")] if pinned else [])) for i in range(frames)]
    return out, raw


def cache_key(d: Path, spec, view, clip, pinned=False) -> str:
    """Changes when the template, a part image, the figure or the bend / pose code changes."""
    h = hashlib.sha1(f"{view}|{clip}|{FRAMES}{'|pinned' if pinned else ''}".encode())
    files = [d / "template.json", d / f"figure_{view}.png", Path(__file__), Path(pp.__file__)]
    files += [d / "parts" / view / f"{n}.png" for n in spec["views"][view]["order"]]
    for f in files:
        h.update(f.name.encode()); h.update(f.read_bytes() if f.exists() else b"-")
    return h.hexdigest()[:16]


def cache_dir(build, cid) -> Path:
    return config.data_dir() / "work" / "cache" / "bend_preview" / build / cid


def bend_preview(build: str, cid: str, view: str = "front", clip: str = "walk", out: Path | None = None,
                 pinned: bool = False) -> Path:
    """The stiff | bending gif of one candidate and view ("walk": the preview's walk, "flex": elbows and knees
    0 -> 90 -> 0 degrees, "raise": arms sideways to 120 degrees and a thigh lift); `pinned` adds a third panel, the
    pinned limbs (PIN; the legs PIN_LEG). Rendered on first request into `out` (default: the cache), never into the candidate folder.
    Returns the gif's path."""
    if view not in ("front", "back") or clip not in CLIPS:
        raise ValueError(f"view must be front/back and clip one of {CLIPS}")
    d = ppaint.out_dir(build) / cid
    if not (d / "template.json").exists():
        raise FileNotFoundError(f"no candidate {build} {cid}")
    spec = ppaint.template_for(d)
    key = cache_key(d, spec, view, clip, pinned)
    out = Path(out) if out else cache_dir(build, cid)
    tag = f"{view}_{clip}_pinned_" if pinned else f"{view}_{clip}_"
    path = out / f"{tag}{key}.gif"
    if path.exists():
        return path
    spec, imgs, fig = load(d, view)
    frames, _ = preview_frames(Puppet(spec, view, imgs, fig), clip, pinned=pinned)
    out.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.gif")
    imageops.save(frames[0], tmp, save_all=True, append_images=frames[1:], duration=120, loop=0)
    tmp.replace(path)
    if out == cache_dir(build, cid):
        for old in out.glob(f"{tag}*.gif"):
            if old != path and len(old.stem) == len(path.stem):      # the 2-panel and pinned gifs keep each other
                old.unlink(missing_ok=True)
    return path


def hard_pose(B, view, raise_deg=35.0, elbow_deg=90.0, thigh_deg=55.0, knee_deg=90.0):
    """A stress pose: both arms raised (upper arm out and up by raise_deg above horizontal) with the elbow bent
    elbow_deg so the forearm points up; the near leg (B order's 2nd) lifted (thigh forward thigh_deg) with the knee
    bent knee_deg; the other leg as at rest. Same (p0, p1, theta) table as puppet.pose."""
    J, C, jt = B["J"], B["C"], B["joints"]; f = pp.FWD[view]
    T = {"torso": (J["pelvis"], J["pelvis"], 0.0), "head": (J["neck"], J["neck"], 0.0)}
    rot = lambda v, a: np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ v
    for k in LIMBS:
        p0, m0, e0 = jt[k]["pivot"], C[k]["mid"], C[k]["end"]
        rest_up, rest_lo = pp.ang(m0 - p0), pp.ang(e0 - m0)
        if k.startswith("arm"):
            out_ = 1.0 if p0[0] > J["pelvis"][0] else -1.0
            th_up = math.atan2(-math.sin(math.radians(raise_deg)), out_ * math.cos(math.radians(raise_deg)))
            cands = [th_up + sg * math.radians(elbow_deg) for sg in (1, -1)]
            pick = lambda a: math.sin(a)                     # forearm up: the most negative y
        else:
            if k != B["order"][1]:
                th_up, cands, pick = rest_up, [rest_lo], (lambda a: 0)
            else:
                down = math.pi / 2; side = math.copysign(1.0, f[0])
                th_up = down - side * math.radians(thigh_deg)   # thigh swung toward the facing side
                cands = [th_up + sg * math.radians(knee_deg) for sg in (1, -1)]
                pick = lambda a: -math.sin(a)                # shin down: the most positive y
        th_lo = min(cands, key=pick)
        m1 = p0 + rot(m0 - p0, th_up - rest_up)
        e1 = m1 + rot(e0 - m0, th_lo - rest_lo)
        T[f"{k}.upper"] = (p0, p0, th_up - rest_up)
        T[f"{k}.lower"] = (m0, m1, th_lo - rest_lo)
        T[f"{k}.hand"] = (e0, e1, th_lo - rest_lo)
    return T
