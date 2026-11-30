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
The bench (`bend_bench.py`) writes review gifs and the strip-vs-dense numbers."""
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
CLIPS = ("walk", "flex")
INNER, OUTER = 0.4, 1.2  # the blend zone's width on the inside / outside of the fold, x blend (A11.15 pass 2)
FOLD_TOP = "upper"        # which bone's triangles win where the bent limb overlaps itself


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

    def set(self, blend, root):
        for L in self.limbs.values():
            L.set_weights(blend, root)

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

    def render(self, T, bend=True):
        cv = np.zeros((rig.PX, rig.PX, 4), np.uint8)
        if not bend:
            for p in self.order:
                pp.draw_rigid(cv, self.rigid[p], *T[p])
            return cv
        for kind, p in self.layers:
            if kind == "part":
                pp.draw_rigid(cv, self.rigid[p], *T[p])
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


def clip_poses(P, clip, frames=FRAMES):
    """[(pose table, label suffix)] for a clip: the walk (as the stiff preview), or flex (elbow / knee 0 -> 90 -> 0)."""
    if clip == "walk":
        return [(P.walk(i / frames), "") for i in range(frames)]
    out = []
    for i in range(frames):
        deg = 90.0 * (1 - math.cos(2 * math.pi * i / frames)) / 2
        out.append((P.flex(deg), f" {deg:.0f}°"))
    return out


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


def preview_frames(P, clip, frames=FRAMES):
    """The gif's frames (stiff | bending, labelled) and the raw rgba renders {"stiff": [...], "bend": [...]}."""
    poses = clip_poses(P, clip, frames)
    raw = {"stiff": [P.render(T, bend=False) for T, _ in poses], "bend": [P.render(T) for T, _ in poses]}
    box = bbox(raw["stiff"] + raw["bend"])
    lab = "stiff (today)" if clip == "walk" else "stiff"
    out = [row([panel(raw["stiff"][i], box, lab + poses[i][1]),
                panel(raw["bend"][i], box, f"bending{poses[i][1]}")]) for i in range(frames)]
    return out, raw


def cache_key(d: Path, spec, view, clip) -> str:
    """Changes when the template, a part image, the figure or the bend / pose code changes."""
    h = hashlib.sha1(f"{view}|{clip}|{FRAMES}".encode())
    files = [d / "template.json", d / f"figure_{view}.png", Path(__file__), Path(pp.__file__)]
    files += [d / "parts" / view / f"{n}.png" for n in spec["views"][view]["order"]]
    for f in files:
        h.update(f.name.encode()); h.update(f.read_bytes() if f.exists() else b"-")
    return h.hexdigest()[:16]


def cache_dir(build, cid) -> Path:
    return config.data_dir() / "work" / "cache" / "bend_preview" / build / cid


def bend_preview(build: str, cid: str, view: str = "front", clip: str = "walk", out: Path | None = None) -> Path:
    """The stiff | bending gif of one candidate and view ("walk": the preview's walk, "flex": elbows and knees
    0 -> 90 -> 0 degrees). Rendered on first request into `out` (default: the cache), never into the candidate folder.
    Returns the gif's path."""
    if view not in ("front", "back") or clip not in CLIPS:
        raise ValueError(f"view must be front/back and clip one of {CLIPS}")
    d = ppaint.out_dir(build) / cid
    if not (d / "template.json").exists():
        raise FileNotFoundError(f"no candidate {build} {cid}")
    spec = ppaint.template_for(d)
    key = cache_key(d, spec, view, clip)
    out = Path(out) if out else cache_dir(build, cid)
    path = out / f"{view}_{clip}_{key}.gif"
    if path.exists():
        return path
    spec, imgs, fig = load(d, view)
    frames, _ = preview_frames(Puppet(spec, view, imgs, fig), clip)
    out.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.gif")
    imageops.save(frames[0], tmp, save_all=True, append_images=frames[1:], duration=120, loop=0)
    tmp.replace(path)
    if out == cache_dir(build, cid):
        for old in out.glob(f"{view}_{clip}_*.gif"):
            if old != path:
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
