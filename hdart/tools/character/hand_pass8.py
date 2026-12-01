"""Generic hands, pass 8 (A11.16): why the hands read blobby (rendering or mesh?) and a drawn silhouette in 2D.
Nothing imports this module.

    python -m hdart.tools.character.hand_pass8 [--builds ...] [--steps causes drawn summary walk]

Writes to <data>/work/review/2026-12-01-a11-hands-pass8/:
  causes_human.male.png  front / back near hand, one change per column against LOOK7B (a as is, b the raw render's
                         silhouette flat with a 1 px line at 768 and at 1x, c no close_gaps, d lines one 1x step thinner,
                         e male.average, f subsurf 0 / 2, g more joint bend), the own hand last; numbers under each cell
  drawn_human.male.png   the four hands: 7b | (i) simplified outline | (ii) tapered fingers | (iii) deeper gaps |
                         (iv) the combination (LOOK8) | own
  summary.png            per build own | pass 7b | pass 8, 3x and 1x;  walk_<build>_<view>.gif, frames_<build>_<view>.png
  numbers.json           per cell: fingers (separate solid pieces past the knuckles at 1x), width / length at 1x, gap
                         depth (silhouette notches and line separations, 1x px), tip roundness (largest circle in the
                         tip / finger width, paint px: 0.5 round, about 0.3 pointed); the own hands' line widths at 1x

Code map: cause_raw (the e / f / g renders), one_hand (hand_pass7's with lw_delta), flat_hand (b), shape_numbers,
line_widths, causes_sheet, drawn_sheet, main.
"""
import argparse, json, math

import numpy as np
from PIL import Image

from hdart.core import config
from hdart.imaging import imageops
from hdart.tools.character import hand_proto as hp, hand_walk as hw, hand_pass5 as h5, hand_pass5b as h5b
from hdart.tools.character import hand_pass6 as h6, hand_pass7 as h7
from hdart.tools.character import rig

OUT = "work/review/2026-12-01-a11-hands-pass8"
BUILDS = ("halforc.male", "human.male", "elf.female")
POSE = "relaxed_hang"
Z = 4
NEAR = (("front", "armB", "near"), ("back", "armB", "near"))
LOOK7B = hw.HAND_LOOK7B
LOOK8 = hw.HAND_LOOK8
BEND = {"_01_r": 8.0, "_02_r": 12.0}       # g: knuckle +8, middle joint +12 degrees (the four fingers)


# ----------------------------------------------------------------------------- renders
def bent_q(extra=BEND, pose=POSE):
    """The pose's bone quaternions with more flex at the knuckle / middle joint of the four fingers (about each bone's
    own rotation axis)."""
    Q = hp.mpfb_meta()["poses"][pose]
    out = {}
    for f in ("index", "middle", "ring", "pinky"):
        for suf, deg in extra.items():
            n = f + suf
            w, x, y, z = Q[n]
            ang = 2 * math.acos(max(-1.0, min(1.0, w)))
            v = np.array([x, y, z]); nv = np.linalg.norm(v)
            ax = v / nv if nv > 1e-6 else np.array([1.0, 0, 0])
            a2 = ang + math.radians(deg)
            out[n] = [math.cos(a2 / 2)] + (ax * math.sin(a2 / 2)).tolist()
    return out


def cause_raw(build, look, tag, var=None, subsurf=1, Q=None):
    """The near hands' renders of a build in a look with one change (variant / subsurf level / bone quaternions)."""
    look = dict(hw.HAND_LOOK4, **look)
    var = var or h5b.var_for(build, look)
    roll, pitch = hw.per_build(look.get("roll"), build), hw.per_build(look.get("pitch"), build)
    jobs = []
    for view, arm, _ in NEAR:
        s = hp.side_of(view, arm)
        j = dict(name=f"{view}_{POSE}_{s}", pose=POSE, side=s, az=hp.CAMS[view][0], el=hp.CAMS[view][1],
                 roll=float(roll.get(f"{view}_{s}", 0.0)), pitch=float(pitch.get(f"{view}_{s}", 0.0)))
        if Q:
            j["Q"] = Q
        jobs.append(j)
    raw = hw.cache_dir() / "mpfb" / f"pass8_{build}_{tag}"
    hp.render_passes(raw, jobs=jobs, model="mpfb", variant=var, handle=hp.GRIP_MODE, subsurf=subsurf)
    return raw


def render_of(raw, view, arm):
    return hp.passes(raw, f"{view}_{POSE}_{hp.side_of(view, arm)}")


# ----------------------------------------------------------------------------- hands
_M = {}


def one_hand(B, view, arm, R, look, dbg=None):
    """hand_pass7.one_hand with look["lw_delta"] (paint px added to the outline width, d)."""
    look = dict(hw.HAND_LOOK4, **look)
    k = (B["build"], view, arm, repr(look["tones"]), look["contrast"], look["deep"], look["lw"], look.get("lw_delta", 0))
    if k not in _M:
        m = hp.measure(B, view, arm)
        m.update(hw.hand_tones(B, view, arm, look["tones"], look["contrast"], look["deep"]))
        m["lw"] = max(1.0, max(1.5, look["lw"] * m["lw"]) + look.get("lw_delta", 0.0))
        _M[k] = m
    m = dict(_M[k], pose=R["info"]["pose"])
    F = hp.fit(R, m)
    across = hw.per_build(look["across"], B["build"])
    if not isinstance(across, dict) and across != 1.0:
        hp.widen(F, across, 0.45 * m["own_l"])
    line = hw.cut_line(B, view, arm)
    lower = keep = None
    if line is not None:
        lower = hw.trim_lower(B["parts"][view][f"{arm}.lower"], line, look["trim"])
        keep = hw.keep_mask(lower, line)
    L = hp.toon(B, view, arm, m, R, F, details=True, wrist_blend=True, keep=keep, inner=look["inner"],
                valley=look["valley"], look5b=look["look5b"], dbg=dbg)
    return dict(hand=L["hand"], lower=lower, m=m, F=F, line=line)


def flat_hand(B, view, arm, R, look):
    """b: the render's own silhouette (no close_gaps, no 2D step) fitted as the others, filled flat lit with a 1 puppet
    px line, clipped at the forearm cut as the others."""
    res = one_hand(B, view, arm, R, look)               # for m, F, lower, the keep mask
    m, F = res["m"], res["F"]
    rr = R["info"]["res"]
    mask = R["hand"][0]
    pts = np.argwhere(mask)[:, ::-1]
    lo, hi = pts.min(0), pts.max(0)
    corners = hp.to_canvas(F, np.array([[lo[0], lo[1]], [hi[0], lo[1]], [lo[0], hi[1]], [hi[0], hi[1]]], float))
    x0, y0 = np.floor(corners.min(0)).astype(int) - 6
    x1, y1 = np.ceil(corners.max(0)).astype(int) + 6
    H, = hp._sample(F, (x0, y0, x1, y1), [mask], rr)
    gx, gy = np.meshgrid(x0 + (np.arange((x1 - x0) * hp.SS) + 0.5) / hp.SS, y0 + (np.arange((y1 - y0) * hp.SS) + 0.5) / hp.SS)
    along = (gx - F["end"][0]) * F["t"][0] + (gy - F["end"][1]) * F["t"][1]
    H &= along > -1.2 * m["wrist"]
    img = np.zeros(H.shape + (4,), np.float32)
    img[..., :3] = m["lit"]; img[..., 3] = H * 255
    edge = H & ~hp._ero(H, rig.S * hp.SS)
    img[edge, :3] = m["line"]
    line = res["line"]
    if line is not None:
        keep = hw.keep_mask(res["lower"], line)
        kx = np.clip(np.floor(gx).astype(int), 0, keep.shape[1] - 1)
        ky = np.clip(np.floor(gy).astype(int), 0, keep.shape[0] - 1)
        img[~(keep[ky, kx] & (along > -0.6 * m["wrist"])), 3] = 0
    small = Image.fromarray(img.clip(0, 255).astype(np.uint8)).resize((x1 - x0, y1 - y0), Image.BOX)
    cv = Image.new("RGBA", (rig.N, rig.N)); cv.paste(small, (int(x0), int(y0)))
    return dict(res, hand=np.asarray(cv))


def raw_panel(R, m, size):
    """b at full render resolution: the render's mask cropped, flat lit with a 1 px line, fitted into size x size."""
    mask = R["hand"][0]
    ys, xs = np.nonzero(mask)
    pad = 8
    y0, y1, x0, x1 = max(0, ys.min() - pad), ys.max() + pad, max(0, xs.min() - pad), xs.max() + pad
    mk = mask[y0:y1, x0:x1]
    img = np.zeros(mk.shape + (3,), np.uint8); img[:] = (236, 233, 228)
    img[mk] = m["lit"]
    img[mk & ~hp._ero(mk, 1)] = m["line"]
    im = Image.fromarray(img)
    s = size / max(im.size)
    im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    out = Image.new("RGB", (size, size), (236, 233, 228)); out.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return out


def cell(B, view, arm, res, z=Z):
    return h7.cell(B, view, arm, res, z)


def own_cell(B, view, m, z=Z):
    return h5.crop_paint(h5.compose(B, view, hw.own_parts(B, view)), h5.hand_centre(m), z=z)


# ----------------------------------------------------------------------------- numbers
def _lum(c):
    c = np.asarray(c, float)
    return c[..., 0] * 0.299 + c[..., 1] * 0.587 + c[..., 2] * 0.114


def _frame(rgba, m, scale):
    """alpha, dark (line-coloured) and along (paint px past the wrist) of a hand image at `scale` x paint size."""
    a = rgba[..., 3] > 127
    thr = (_lum(m["line"]) + _lum(m["shadow"])) / 2
    dark = a & (_lum(rgba[..., :3]) < thr)
    h, w = a.shape
    ys, xs = np.mgrid[0:h, 0:w]
    px, py = (xs + 0.5) / scale, (ys + 0.5) / scale
    along = (px - m["end"][0]) * m["t"][0] + (py - m["end"][1]) * m["t"][1]
    return a, dark, along


def to1x(rgba):
    im = Image.fromarray(rgba)
    return np.asarray(im.resize((im.width // rig.S, im.height // rig.S), Image.BOX))


def shape_numbers(rgba, m):
    """The blobbiness numbers of a hand image (paint canvas RGBA): see the module doc."""
    out = {}
    r1 = to1x(rgba)
    a, dark, al = _frame(r1, m, 1.0 / rig.S)
    solid = a & ~dark
    kn = 0.42 * m["own_l"]
    a2, d2, al2 = _frame(rgba, m, 1.0)
    tip_al = float(np.percentile(al2[a2], 99.5)) if a2.any() else kn
    flen = max(1.0, (tip_al - kn) / rig.S)                  # finger length at 1x (knuckle line to the tips)
    # slices across the hand axis over the fingers (paint size, 0.5 px steps): runs of skin between lines / background
    t = np.asarray(m["t"], float); n_ = np.array([-t[1], t[0]])
    counts, widths = [], []
    for f in np.linspace(0.3, 0.8, 6):
        p = np.asarray(m["end"], float) + t * (kn + f * (tip_al - kn))
        s = np.arange(-150, 150.5, 0.5)
        q = p[None] + s[:, None] * n_[None]
        x, y = np.round(q[:, 0]).astype(int), np.round(q[:, 1]).astype(int)
        ok = (x >= 0) & (y >= 0) & (x < a2.shape[1]) & (y < a2.shape[0])
        on = np.zeros(len(s), bool); on[ok] = (a2 & ~d2)[y[ok], x[ok]]
        runs, r = [], 0
        for v in list(on) + [False]:
            if v:
                r += 1
            elif r:
                runs.append(r * 0.5); r = 0
        runs = [w for w in runs if w >= 1.5]                # under 1.5 paint px: not a finger
        counts.append(len(runs)); widths += runs
    wmed = float(np.median(widths)) / rig.S if widths else 0.0
    out["fingers_seen"] = float(np.median(counts)) if counts else 0
    out["width_1x"] = round(wmed, 2)
    out["width_over_length"] = round(wmed / flen, 3)
    out["length_1x"] = round(flen, 1)
    for name in ("gap_depth_sil", "gap_depth_lines"):
        if name == "gap_depth_sil":
            notch = hp._closing(a, 2) & ~a & (al > 0.3 * m["own_l"])
        else:
            notch = (hp._closing(solid, 2) & ~solid & a & (al > 0.3 * m["own_l"])) | (dark & a & (al > 0.45 * m["own_l"]) & ~_near_edge(a))
        ds = []
        ys, xs = np.nonzero(notch)
        if len(xs):
            y0, x0 = ys.min(), xs.min()
            for c in hp._components(notch[y0:ys.max() + 1, x0:xs.max() + 1]):
                if len(c) < 2:
                    continue
                c = c + [x0, y0]
                av = al[c[:, 1].astype(int), c[:, 0].astype(int)]
                ds.append(float(np.ptp(av)) / rig.S + 1)
        ds = sorted(ds, reverse=True)[:4]
        out[name] = dict(mean=round(float(np.mean(ds)), 1) if ds else 0.0, max=round(max(ds), 1) if ds else 0.0, n=len(ds))
    # tips at paint size (1x is 2-3 px across a fingertip: too coarse for a shape)
    # the tips: the outline points farthest along the hand (up to 4, at least 1.5 finger widths apart); per tip the
    # largest circle inside the silhouette's last finger width there, over the finger width
    w = max(2.0, wmed * rig.S)
    ys, xs = np.nonzero(a2)
    rr = []
    if len(xs):
        y0, x0 = max(0, ys.min() - 2), max(0, xs.min() - 2)
        sub = a2[y0:ys.max() + 3, x0:xs.max() + 3]
        alsub = al2[y0:ys.max() + 3, x0:xs.max() + 3]
        C = hp.trace_outline(sub).astype(int)
        ca = alsub[C[:, 1], C[:, 0]]
        tips = []
        for i in np.argsort(-ca):
            if ca[i] < kn + 0.5 * (tip_al - kn) or len(tips) >= 4:
                break
            if all(np.linalg.norm(C[i] - T) > 1.5 * w for T in tips):
                tips.append(C[i])
        gy, gx = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]
        for T in tips:
            cap = sub & (np.hypot(gx - T[0], gy - T[1]) < 1.5 * w) & (alsub > alsub[T[1], T[0]] - w)
            P = np.argwhere(cap)[:, ::-1].astype(float)
            if len(P) < 4:
                continue
            S_ = set(map(tuple, P.astype(int).tolist()))
            bd = np.array([p for p in S_ if any((p[0] + dx, p[1] + dy) not in S_
                                                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))], float)
            r = np.sqrt(((P[:, None] - bd[None]) ** 2).sum(-1)).min(1).max() + 0.5
            rr.append(r / w)
    out["tip_round"] = round(float(np.mean(rr)), 3) if rr else None
    out["tips"] = len(rr)
    return out


def _near_edge(a, r=1):
    return a & ~hp._ero(a, r)


def line_widths(rgba, m):
    """The outer outline's and the inner lines' width at 1x (puppet px): outline = line-coloured pixels joined to the
    silhouette edge within 3 px of it (past the wrist), its width = their count over the edge's length; inner = the
    other line pixels, count over their pieces' lengths."""
    r1 = to1x(rgba)
    a, dark, al = _frame(r1, m, 1.0 / rig.S)
    hand = al > 0.15 * m["own_l"]
    bd = a & ~hp._ero(a, 1) & hand
    band = a & ~hp._ero(a, 3)
    O = dark & bd
    for _ in range(3):
        O |= dark & band & imageops.grow_cross(O, 1)
    I = dark & ~O & hand
    out = dict(outer=round(float(O.sum()) / max(1, bd.sum()), 2))
    ys, xs = np.nonzero(I)
    lens = []
    if len(xs):
        y0, x0 = ys.min(), xs.min()
        lens = [int(np.ptp(c, 0).max()) + 1 for c in hp._components(I[y0:ys.max() + 1, x0:xs.max() + 1]) if len(c) >= 2]
    out["inner"] = round(float(I.sum()) / max(1, sum(lens)), 2) if lens else 0.0
    out["inner_len"] = int(sum(lens))
    return out


def _txt(n):
    if not n:
        return ""
    g1, g2 = n["gap_depth_sil"], n["gap_depth_lines"]
    return (f"fingers seen {n['fingers_seen']}  w {n['width_1x']}px  w/l {n['width_over_length']}\n"
            f"gap sil {g1['mean']}/{g1['max']}  lines {g2['mean']}/{g2['max']}\n"
            f"tip round {n['tip_round']}")


def _cells(ims, labels, subs, pad=6, bg=(250, 250, 250)):
    """A row of images with a label above and up to three lines of text below each."""
    lines = max([len(s.split("\n")) for s in subs] + [1])
    w = sum(i.width for i in ims) + pad * (len(ims) + 1); h = max(i.height for i in ims) + 22 + 14 * lines + 4
    out = Image.new("RGB", (w, h), bg); x = pad
    for im, lab, sub in zip(ims, labels, subs):
        out.paste(im, (x, 20)); hp._label(out, lab, (x, 4))
        for k, s in enumerate(sub.split("\n")):
            hp._label(out, s, (x, 22 + im.height + 14 * k))
        x += im.width + pad
    return out


# ----------------------------------------------------------------------------- sheets
def thin_look(look, own_lw):
    """d: outline and inner lines one 1x step (2 paint px) thinner."""
    L5 = dict(look["look5b"])
    L5["l7_line_px"] = max(1.0, L5["l7_line_px"] - rig.S)
    L5["l7_line_min"] = max(1.0, L5["l7_line_min"] - rig.S)
    return dict(look, look5b=L5, lw_delta=-float(rig.S))


def causes_sheet(B, out):
    b = B["build"]
    base_raw = hw.relaxed_raw(h5b.var_for(b, LOOK7B), hw.per_build(LOOK7B["roll"], b), POSE, hw.per_build(LOOK7B["pitch"], b))
    raws = dict(e=cause_raw(b, LOOK7B, "average", var="male.average"),
                f0=cause_raw(b, LOOK7B, "subsurf0", subsurf=0),
                f2=cause_raw(b, LOOK7B, "subsurf2", subsurf=2),
                g=cause_raw(b, LOOK7B, "bend", Q=bent_q()))
    nums = {}
    rows = []
    own_lines = {}
    for view, arm, hand in NEAR:
        hn = f"{view} {hand}"
        R0 = render_of(base_raw, view, arm)
        m0 = hp.measure(B, view, arm)
        own = B["parts"][view][f"{arm}.hand"]
        own_lines[hn] = line_widths(own, m0)
        cols = [("a as is (7b)", R0, LOOK7B, None),
                ("b raw silhouette 1x", R0, LOOK7B, "flat"),
                ("c no close_gaps", R0, dict(LOOK7B, look5b=dict(LOOK7B["look5b"], gap_px=0.0)), None),
                ("d lines 1 px thinner", R0, thin_look(LOOK7B, own_lines[hn]), None),
                ("e male.average", render_of(raws["e"], view, arm), LOOK7B, None),
                ("f subsurf 0", render_of(raws["f0"], view, arm), LOOK7B, None),
                ("f subsurf 2", render_of(raws["f2"], view, arm), LOOK7B, None),
                ("g knuckle +8 mid +12", render_of(raws["g"], view, arm), LOOK7B, None)]
        big, small, labs, subs = [], [], [], []
        n = nums.setdefault(hn, {})
        res_a = None
        for lab, R, look, mode in cols:
            res = flat_hand(B, view, arm, R, look) if mode == "flat" else one_hand(B, view, arm, R, look)
            res_a = res_a or res
            bg, sm = cell(B, view, arm, res)
            if mode == "flat":
                big.append(raw_panel(R, res["m"], bg.width)); small.append(None); labs.append(f"{hn}: b raw render 768")
                subs.append("the mesh as rendered,\nflat, 1 px line")
            nm = shape_numbers(res["hand"], res["m"])
            if lab.startswith("a"):
                nm["lines"] = line_widths(res["hand"], res["m"])
            n[lab] = nm
            big.append(bg); small.append(sm); labs.append(f"{hn}: {lab}"); subs.append(_txt(nm))
            print(f"[pass8] causes {hn} {lab}: {nm}", flush=True)
        ob, os_ = own_cell(B, view, res_a["m"])
        nm = shape_numbers(own, res_a["m"]); nm["lines"] = own_lines[hn]
        n["own"] = nm
        big.append(ob); small.append(os_); labs.append(f"{hn}: own"); subs.append(_txt(nm))
        rows.append(_cells(big, labs, subs))
        blank = Image.new("RGB", (small[2].width, small[2].height), (250, 250, 250))
        sm_row = [s if s is not None else blank for s in small]
        rows.append(_cells(sm_row, ["1x"] + [""] * (len(sm_row) - 1), [""] * len(sm_row)))
    la, lo = nums["front near"]["a as is (7b)"]["lines"], own_lines["front near"]
    lb, lo2 = nums["back near"]["a as is (7b)"]["lines"], own_lines["back near"]
    title = (f"{b}: one change per column against LOOK7B ({h5b.var_for(b, LOOK7B)}, subsurf 1), {Z}x and 1x.  "
             f"Line width at 1x (px), own vs 7b: front near outer {lo['outer']} vs {la['outer']}, inner {lo['inner']} vs "
             f"{la['inner']}; back near outer {lo2['outer']} vs {lb['outer']}, inner {lo2['inner']} vs {lb['inner']}.  "
             f"gap = depth of the notches between fingers (1x px, mean/max), tip round = circle in tip / width (paint px)")
    head = hw._row([Image.new("RGB", (1400, 1), (250, 250, 250))], [title])
    imageops.save(h5.stack([head] + rows), out / f"causes_{b}.png")
    return nums


DRAWN = (("7b", dict()),
         ("(i) simplify 1.5", dict(l8=True, l8_simplify=1.5)),
         ("(ii) taper 0.35 + point 0.4", dict(l8=True, l8_taper=0.35, l8_point=0.4)),
         ("(iii) gaps +10 px", dict(l8=True, l8_deepen=10.0, l8_deepen_w=2.0)),
         ("(v) close_gaps 4 px (7b: 10)", dict(gap_px=4.0)),
         ("(ii)+(v)", dict(l8=True, l8_taper=0.35, l8_point=0.4, gap_px=4.0)),
         ("(ii)+(v) milder: 0.3/0.3, gaps 6", dict(l8=True, l8_taper=0.3, l8_point=0.3, gap_px=6.0)),
         ("(iv) LOOK8", None))


def drawn_sheet(B, out, drawn=DRAWN, name="drawn", title=None):
    b = B["build"]
    nums, rows = {}, []
    for view, arm, hand in h5b.ARMS:
        hn = f"{view} {hand}"
        big, small, labs, subs = [], [], [], []
        res_a = None
        for lab, extra in drawn:
            look = (LOOK8 if extra is None else extra if "look5b" in extra    # a whole look, or look5b changes on 7b
                    else dict(LOOK7B, look5b=dict(LOOK7B["look5b"], **extra)))
            R = h7.render_for(B, look, view, arm)
            res = one_hand(B, view, arm, R, look)
            res_a = res_a or res
            bg, sm = cell(B, view, arm, res)
            nm = shape_numbers(res["hand"], res["m"])
            nums.setdefault(hn, {})[lab] = nm
            big.append(bg); small.append(sm); labs.append(f"{hn}: {lab}"); subs.append(_txt(nm))
        ob, os_ = own_cell(B, view, res_a["m"])
        nm = shape_numbers(B["parts"][view][f"{arm}.hand"], res_a["m"]); nums[hn]["own"] = nm
        big.append(ob); small.append(os_); labs.append(f"{hn}: own"); subs.append(_txt(nm))
        rows.append(_cells(big, labs, subs))
        rows.append(_cells(small, ["1x"] + [""] * (len(small) - 1), [""] * len(small)))
    head = hw._row([Image.new("RGB", (1200, 1), (250, 250, 250))],
                   [title or f"{b}: the drawn silhouette in 2D (the mesh as 7b), {Z}x and 1x"])
    imageops.save(h5.stack([head] + rows), out / f"{name}_{b}.png")
    return nums


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--builds", nargs="+", default=list(BUILDS))
    ap.add_argument("--steps", nargs="+", default=["causes", "drawn", "summary", "walk"])
    a = ap.parse_args(argv)
    out = config.data_dir() / OUT
    out.mkdir(parents=True, exist_ok=True)
    p = out / "numbers.json"
    nums = {}
    for b in a.builds:
        B = hp.load(b, hw.CIDS.get(b))
        n = nums.setdefault(b, {})
        var = h5b.var_for(b, LOOK8)
        if "causes" in a.steps and b == "human.male":
            n["causes"] = causes_sheet(B, out)
        if "drawn" in a.steps and b == "human.male":
            n["drawn"] = drawn_sheet(B, out)
        if "summary" in a.steps:
            sets = [("pass 7b", h5b.generic(B, h5b.var_for(b, LOOK7B), LOOK7B)), ("pass 8", h5b.generic(B, var, LOOK8))]
            imageops.save(h5.stack(h6.summary_rows(B, sets, var)), out / f"summary_{b}.png")
            n["look8"] = dict(hp.LOOK5B, **LOOK8["look5b"])
        if "walk" in a.steps:
            _, _, _, wn = hw.run_walk(b, hp.mpfb_meta(), out, look=dict(LOOK8, variant=var), ramp=False)
            n["walk"] = wn
        print(f"[pass8] {b} done", flush=True)
    if "summary" in a.steps:
        parts = [Image.open(out / f"summary_{b}.png").convert("RGB") for b in BUILDS if (out / f"summary_{b}.png").exists()]
        imageops.save(h5.stack(parts), out / "summary.png")
    cur = json.loads(p.read_text()) if p.exists() else {}
    for b, v in nums.items():
        cur.setdefault(b, {}).update(v)
    p.write_text(json.dumps(cur, indent=1, default=str))


if __name__ == "__main__":
    main()
