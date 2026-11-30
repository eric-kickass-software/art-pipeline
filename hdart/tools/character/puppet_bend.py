"""Bending limbs (prototype, A11.14; preview only, nothing imports it): each limb drawn as one skinned triangle mesh
instead of three rigid pieces.

Per limb: the three pieces (upper, lower, hand) joined into one rest-pose image (`joined`), a triangle grid over its
alpha (`Limb`), and per vertex weights for the bones torso / upper / lower / hand (`weights`): a point near the elbow /
knee / wrist / ankle follows both bones, blended over `blend` joint radii (two-bone linear blend skinning); the top of
the upper arm / thigh follows the torso by up to `root` ("soft root"). Everything comes from the candidate's own
`template.json` (per limb pivot, mid, end, tip, R) and its part images: no hand-made data. `render` poses a view with
any pose table (`puppet.pose`, the walk the previews use, or `hard_pose`), limbs bent, torso and head rigid.
The bench (`bend_bench.py`) writes the review gifs."""
import math
import numpy as np
from PIL import Image
from hdart.tools.character import rig
from hdart.tools.character import puppet as pp
from hdart.tools.character import puppet_template as pt

LIMBS = ("armA", "armB", "legA", "legB")
SEGS = ("upper", "lower", "hand")
BONES = ("torso", "upper", "lower", "hand")   # weight columns


def hard_alpha(rgba):
    a = np.asarray(rgba).copy(); a[..., 3] = np.where(a[..., 3] > 127, 255, 0); a[a[..., 3] == 0] = 0
    return a


def at_scale(rgba, s):
    """A paint-canvas (1152 px) image at s x the rig (s = 1: the rig size the walk preview uses, LANCZOS + hard alpha
    like puppet_template.rig_from; s = 2: as is, hard alpha)."""
    n = rig.PX * s
    im = Image.fromarray(np.asarray(rgba))
    if im.size != (n, n):
        im = im.resize((n, n), Image.LANCZOS)
    return hard_alpha(im)


# ----------------------------------------------------------------------------- 1. one limb image

def joined(pieces: dict, figure=None, tol=30):
    """One rest-pose picture of a limb from its pieces {seg: rgba} (all on the same canvas): drawn child under parent
    (hand, lower, upper), as the stiff preview layers them. Where two pieces overlap (the painted hidden ends at elbow /
    wrist), the figure's own pixel wins when it is one of theirs (so a hand drawn over the wrist in the art stays on
    top); where the figure shows something else there (the torso over a far arm), the top piece's pixel stays."""
    al = {g: np.asarray(pieces[g])[..., 3] > 127 for g in SEGS}
    out = np.zeros_like(np.asarray(pieces["upper"]))
    for g in ("hand", "lower", "upper"):
        out[al[g]] = np.asarray(pieces[g])[al[g]]
    if figure is not None:
        fig = np.asarray(figure)
        cnt = sum(al[g].astype(int) for g in SEGS)
        ov = (cnt > 1) & (fig[..., 3] > 127)
        match = np.zeros_like(ov)
        for g in SEGS:
            match |= al[g] & (np.abs(np.asarray(pieces[g])[..., :3].astype(int) - fig[..., :3]).sum(-1) < tol)
        take = ov & match
        out[take, :3] = fig[take, :3]; out[take, 3] = 255
    return out


# ----------------------------------------------------------------------------- 2./3. bones and weights

def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def chain(V: dict, k: str) -> dict:
    """A limb's bone chain from a template view (rig px): points [pivot, mid, end, tip], directions, pivot R."""
    P = np.array([V["joints"][k][n] for n in ("pivot", "mid", "end", "tip")], float)
    d = [unit(P[i + 1] - P[i]) for i in range(3)]
    n = {}
    for j in (1, 2):   # the joint plane's normal: the bisector of the two bones, or the parent bone at a sharp corner (ankle)
        cosang = float(d[j - 1] @ d[j])
        n[j] = unit(d[j - 1] + d[j]) if cosang > 0.5 else d[j - 1]
    return {"P": P, "d": d, "n": n, "R": float(V["joints"][k]["R"])}


def half_width(alpha, p, n, s=1, most=80):
    """The limb's half width at joint p across the joint plane's normal n (rig px), measured on its alpha (scale s)."""
    perp = np.array([-n[1], n[0]]); H, W = alpha.shape; out = []
    for sg in (1, -1):
        r = 0
        for r in range(1, most * s):
            q = p * s + sg * perp * r
            x, y = int(round(q[0])), int(round(q[1]))
            if not (0 <= x < W and 0 <= y < H) or not alpha[y, x]:
                break
        out.append(r / s)
    return float(np.mean(out))


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def weights(Vt, ch, radii, blend=1.0, root=0.3):
    """(n, 4) weights [torso, upper, lower, hand] for rest-pose vertices Vt (rig px). `blend` is the blend zone around
    the elbow / knee and wrist / ankle in joint radii (0 = a hard cut, like the stiff pieces); `root` how much the
    limb's top (at and above the pivot, fading out one pivot radius down the bone) follows the torso."""
    h = {}
    for j in (1, 2):
        s_ = (Vt - ch["P"][j]) @ ch["n"][j]
        w = max(blend * radii[j], 1e-3)
        h[j] = smooth(s_ / w + 0.5) if blend > 0 else (s_ >= 0).astype(float)
    W = np.zeros((len(Vt), 4))
    W[:, 1] = 1 - h[1]; W[:, 2] = h[1] * (1 - h[2]); W[:, 3] = h[1] * h[2]
    if root > 0:
        s0 = (Vt - ch["P"][0]) @ ch["d"][0]
        g = root * (1 - smooth(s0 / ch["R"]))
        W[:, 1:] *= (1 - g)[:, None]; W[:, 0] = g
    return W


# ----------------------------------------------------------------------------- the mesh

class Limb:
    """A limb as one triangle grid over its joined image (scale s), with skin weights per vertex. `cell` in rig px."""
    def __init__(self, img, ch, s=1, cell=3.0, blend=1.0, root=0.3):
        self.img, self.ch, self.s = img, ch, s
        al = img[..., 3] > 0
        self.radii = {j: max(4.0, half_width(al, ch["P"][j], ch["n"][j], s)) for j in (1, 2)}
        ys, xs = np.nonzero(al)
        x0, x1, y0, y1 = xs.min() / s - cell, xs.max() / s + cell, ys.min() / s - cell, ys.max() / s + cell
        gx = np.arange(x0, x1 + cell, cell); gy = np.arange(y0, y1 + cell, cell); nx = len(gx)
        self.V = np.array([(x, y) for y in gy for x in gx], float)   # rig px
        # a cell is meshed when any limb pixel falls in it (grown one cell, so no edge pixel is left out)
        cov = np.zeros((len(gy) - 1, nx - 1), bool)
        cj = np.clip(((ys / s - gy[0]) // cell).astype(int), 0, len(gy) - 2)
        ci = np.clip(((xs / s - gx[0]) // cell).astype(int), 0, nx - 2)
        cov[cj, ci] = True
        g = cov.copy(); g[1:] |= cov[:-1]; g[:-1] |= cov[1:]; g[:, 1:] |= g[:, :-1].copy(); g[:, :-1] |= g[:, 1:].copy()
        J, I = np.nonzero(g)
        a = J * nx + I; b = a + 1; c = a + nx; e = c + 1
        self.T = np.concatenate([np.stack([a, b, c], 1), np.stack([b, e, c], 1)])
        self.set_weights(blend, root)

    def set_weights(self, blend, root):
        self.blend, self.root = blend, root
        self.W = weights(self.V, self.ch, self.radii, blend, root)
        # draw order inside the limb: child under parent (hand, lower, upper), by each triangle's mean weights
        tw = self.W[self.T].mean(1)
        self.rank = np.argsort(np.argsort(-(tw[:, 3] * 2 + tw[:, 2]), kind="stable"), kind="stable")

    def deform(self, X: dict):
        """Posed vertices (rig px): sum over bones of weight x that bone's rigid transform."""
        out = np.zeros_like(self.V)
        for i, b in enumerate(BONES):
            w = self.W[:, i]
            if w.any():
                out += w[:, None] * X[b](self.V)
        return out

    def draw(self, canvas, X):
        raster(canvas, self.img, self.V * self.s, self.deform(X) * self.s, self.T, self.rank)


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


# ----------------------------------------------------------------------------- 4. render

def transforms(T: dict, k: str) -> dict:
    """The rigid transforms (rig px, vectorised over (n, 2) points) a limb's weights refer to."""
    def X(p0, p1, th):
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        return lambda v: p1 + (v - p0) @ R.T
    return {"torso": X(*T["torso"]), **{g: X(*T[f"{k}.{g}"]) for g in SEGS}}


def draw_rigid(canvas, rgba, p0, p1, th, s):
    """puppet.draw_rigid at scale s (the canvas is PX * s)."""
    c, sn = math.cos(th), math.sin(th); n = canvas.shape[0]
    P0, P1 = np.asarray(p0) * s, np.asarray(p1) * s
    tx = P0[0] - (c * P1[0] + sn * P1[1]); ty = P0[1] - (-sn * P1[0] + c * P1[1])
    arr = np.asarray(Image.fromarray(rgba).transform((n, n), Image.AFFINE, (c, sn, tx, -sn, c, ty), resample=Image.NEAREST))
    sel = arr[..., 3] > 0
    canvas[sel] = arr[sel]


class Puppet:
    """One view of a candidate, ready to draw stiff or bent at scale s. `imgs` = {part: rgba} on the paint canvas."""
    def __init__(self, spec, view, imgs, figure=None, s=1, cell=3.0, blend=1.0, root=0.3):
        self.spec, self.view, self.s = spec, view, s
        V = spec["views"][view]; self.order = list(V["order"])
        self.B = pt.rig_from_spec(spec, view)
        self.piv = {n: p for n, (_, _, p) in rig.pivots(spec, view, imgs).items()}
        self.bone = {n: n for n in self.order}
        self.rigid = {n: at_scale(imgs[n], s) for n in self.order}
        fig = at_scale(figure, s) if figure is not None else None
        self.limbs = {}
        for k in LIMBS:
            img = joined({g: self.rigid[f"{k}.{g}"] for g in SEGS}, fig)
            self.limbs[k] = Limb(img, chain(V, k), s, cell, blend, root)

    def set(self, blend, root):
        for L in self.limbs.values():
            L.set_weights(blend, root)

    def draw_order(self):
        """The template's order with each limb's three pieces replaced by its mesh (at its first piece's place)."""
        out, seen = [], set()
        for n in self.order:
            k = n.split(".")[0]
            if k in self.limbs:
                if k not in seen:
                    out.append(("limb", k)); seen.add(k)
            else:
                out.append(("part", n))
        return out

    def render(self, T, bend=True):
        n = rig.PX * self.s
        cv = np.zeros((n, n, 4), np.uint8)
        if not bend:
            for p in self.order:
                draw_rigid(cv, self.rigid[p], *T[p], self.s)
            return cv
        for kind, p in self.draw_order():
            if kind == "part":
                draw_rigid(cv, self.rigid[p], *T[p], self.s)
            else:
                self.limbs[p].draw(cv, transforms(T, p))
        return cv

    def walk(self, phase, clip="walk"):
        return pp.pose(self.B, self.view, phase, clip)[0]


def hard_pose(B, view, raise_deg=35.0, elbow_deg=90.0, thigh_deg=55.0, knee_deg=90.0):
    """A stress pose: both arms raised (upper arm out and up by raise_deg above horizontal) with the elbow bent
    elbow_deg so the forearm points up; the near leg (B order's 2nd) lifted (thigh forward thigh_deg) with the knee
    bent knee_deg; the other leg as at rest. Same (p0, p1, theta) table as puppet.pose."""
    J, C, jt = B["J"], B["C"], B["joints"]; f = pp.FWD[view]
    T = {"torso": (J["pelvis"], J["pelvis"], 0.0), "head": (J["neck"], J["neck"], 0.0)}
    rot = lambda v, a: np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ v
    for k in ("armA", "armB", "legA", "legB"):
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
