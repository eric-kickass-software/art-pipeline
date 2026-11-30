"""Outline at draw time (A11.10): a preview-only prototype, not wired into the tools, the game or the export.

A puppet's parts each carry the figure's baked dark outline; where parts overlap and turn (shoulders most of all) bits of
that line end up inside the body or go missing at the edge. The idea shown here: the OUTER line is not part of the art but
drawn at draw time from the whole posed silhouette. Four variants per frame, side by side:

  a  today: the baked lines as they are
  b  outer line at draw time, baked lines kept: the union of the posed parts' alpha, grown by the figure's line width,
     in the figure's line colour, drawn behind the puppet
  c  like b, but each part's baked silhouette line is taken off first (replaced by its neighbouring fill; inner detail
     lines stay), so the only outer line is the drawn one
  d  like c, plus a thin line where one part's edge lies over another part of a like colour (arm over torso), away from
     the joint the two share
  e  all baked lines kept (as a), then an INNER stroke of the posed silhouette on top: the pixels within w of the union's
     edge, in the line colour (alpha kept, so soft edges stay soft). Where a baked outer line is, it coincides with it;
     where there is none (joint discs, overlaps, line ends) it closes the gap. Same thickness as c's line, no part ids
  e2 like e, but the stroke only near edge pixels with no dark pixel within w (the baked line is missing there), so thin
     light shapes that carry their own line (fingers, toes, tusks, ear tips) are not filled solid

Line width and colour are measured from the figure (puppet_paint.line_width on the rest pose), never set by hand.
Run: python -m hdart.tools.character.outline_proto [out_dir]   (HD_DATA = the data folder; writes only to out_dir)
"""
import math, sys, time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hdart.imaging import imageops
from hdart.tools.character import puppet as pp, puppet_paint as ppt, puppet_template as pt, rig, workshop as ws

PX = pp.PX
VARIANTS = (("a", "today (baked lines)"), ("b", "drawn outer + baked"), ("c", "drawn outer, baked outer off"),
            ("d", "c + line where like parts overlap"), ("e", "baked + inner stroke"),
            ("e2", "e only where no baked line"))
RAISE = math.radians(70)   # the arm-raise frame: both arms swung this far out from the idle hang
LIKE = 120                 # (d) colours closer than this (sum of RGB differences) count as alike
GAME_H = 200               # the game draws the puppet about 150-250 px tall


# ----------------------------------------------------------------------------- the puppet

def load(build, cid):
    """{view: (pieces, order, B)} of a Paint/cut candidate: rig-size pieces and the rig the walk preview uses."""
    d = ws.ai_dir() / "paint" / build / cid; spec = ppt.template_for(d); out = {}
    for v in ppt.VIEWS:
        order = spec["views"][v]["order"]
        imgs = {n: np.asarray(Image.open(d / "parts" / v / f"{n}.png").convert("RGBA")) for n in order}
        B, pieces = pt.rig_from(ppt.walk_rig(spec, v), rig.pivots(spec, v, imgs))
        out[v] = (pieces, order, B)
    return out


def arm_raise(B, view):
    """The idle pose with both arms swung RAISE out from the body about the shoulder (the whole arm turns rigidly)."""
    T, bones = pp.pose(B, view, 0.0, "idle"); T = dict(T)
    for k in ("armA", "armB"):
        sh = T[f"{k}.upper"][1]; d = -RAISE if B["joints"][k]["pivot"][0] > B["J"]["pelvis"][0] else RAISE
        R = np.array([[math.cos(d), -math.sin(d)], [math.sin(d), math.cos(d)]])
        for seg in ("upper", "lower", "hand"):
            p0, p1, th = T[f"{k}.{seg}"]
            T[f"{k}.{seg}"] = (p0, sh + R @ (p1 - sh), th + d)
    return T


def layers(pieces, order, T):
    """Each part posed on its own PX x PX RGBA layer, in draw order (as puppet.render draws them)."""
    out = []
    for n in order:
        rgba, _, bone = pieces[n]; p0, p1, th = T[bone]
        L = np.zeros((PX, PX, 4), np.uint8); pp.draw_rigid(L, rgba, p0, p1, th); out.append((n, L))
    return out


def stack(lays):
    canvas = np.zeros((PX, PX, 4), np.uint8)
    for _, L in lays:
        sel = L[..., 3] > 0; canvas[sel] = L[sel]
    return canvas


# ----------------------------------------------------------------------------- measuring and stripping the line

def measure(pieces, order):
    """(line width px, line colour) of the figure: puppet_paint.line_width on the rest-pose union of the parts, the
    colour the median of those outer rings' dark pixels."""
    rest = stack([(n, pieces[n][0]) for n in order]); A = rest[..., 3] > 0; rgb = rest[..., :3]
    med = np.median(rgb[imageops.erode_cross(A, 8)], 0)
    w = max(1, ppt.line_width(A, rgb, med, most=8))
    ring = A & ~imageops.erode_cross(A, w); dark = rgb.astype(int).sum(-1) < 0.55 * med.sum()
    col = np.median(rgb[ring & dark], 0) if (ring & dark).sum() > 20 else np.array([40, 32, 30])
    return w, tuple(int(c) for c in col)


def strip_outer(rgba, w):
    """The part with its silhouette line taken off: dark pixels within w+1 of its alpha edge get the colour of the fill
    beside them (flowed in from the inside); inner detail lines stay."""
    A = rgba[..., 3] > 0
    if not A.any():
        return rgba
    ys, xs = np.nonzero(A); y0, y1, x0, x1 = max(0, ys.min() - 2), ys.max() + 3, max(0, xs.min() - 2), xs.max() + 3
    sub = rgba[y0:y1, x0:x1].copy(); a = A[y0:y1, x0:x1]; col = sub[..., :3].astype(float)
    core = imageops.erode_cross(a, w + 2)
    med = np.median(col[core], 0) if core.sum() > 20 else np.median(col[a], 0)
    lum = col.sum(-1); band = a & ~imageops.erode_cross(a, w + 1)
    # the whole band goes, not only its dark pixels: the line's soft fringe and the art's rim light beside it would
    # otherwise show as a pale halo just inside the drawn line (an inner line crossing the band is cut w+1 px short)
    line = band | (imageops.grow_cross(band, 1) & a & (lum < 0.6 * med.sum()))
    known = a & ~line
    for _ in range(3 * w + 6):
        todo = line & ~known
        if not todo.any():
            break
        acc = np.zeros_like(col); cnt = np.zeros(a.shape)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            k = np.roll(known, (dy, dx), (0, 1)); c = np.roll(col, (dy, dx), (0, 1))
            acc[k] += c[k]; cnt[k] += 1
        take = todo & (cnt > 0); col[take] = acc[take] / cnt[take][:, None]; known |= take
    sub[..., :3] = np.clip(col, 0, 255).astype(np.uint8)
    out = rgba.copy(); out[y0:y1, x0:x1] = sub
    return out


# ----------------------------------------------------------------------------- the variants

def outer_line(lays, w, colour):
    """The drawn outer line: the union of the posed parts' alpha, grown by w (a round-ish brush), in the line colour."""
    U = np.any([L[..., 3] > 0 for _, L in lays], 0)
    g = imageops.grow_cross(U, w) | imageops.grow(U, max(1, int(round(w * 0.7))))   # diamond | square: an octagon
    out = np.zeros((PX, PX, 4), np.uint8); out[g] = colour + (255,)
    return out


def joints_of(T, B):
    """{part: [(posed joint, radius)]}: the joints a part shares with its neighbours, where (d) draws no overlap line."""
    J = {}; jt = B["joints"]
    for k in pt.LIMBS:
        R = float(jt[k]["R"]); sh, el, wr = T[f"{k}.upper"][1], T[f"{k}.lower"][1], T[f"{k}.hand"][1]
        J.setdefault("torso", []).append((sh, 1.35 * R))
        J[f"{k}.upper"] = [(sh, 1.35 * R), (el, 1.0 * R)]
        J[f"{k}.lower"] = [(el, 1.0 * R), (wr, 0.9 * R)]
        J[f"{k}.hand"] = [(wr, 0.9 * R)]
    Rn = float(np.mean([jt[k]["R"] for k in ("armA", "armB")]))
    J["torso"].append((T["head"][1], 1.6 * Rn)); J["head"] = [(T["head"][1], 1.6 * Rn)]
    return J


def overlap_lines(lays, T, B, w, colour):
    """(d): draw the parts in order; where a part's edge lies over parts already drawn whose colour is like its own, and
    not at a joint the part shares, a thin line in the line colour on that edge."""
    yy, xx = pp.yy, pp.xx; tw = max(1, int(round(0.6 * w))); J = joints_of(T, B)
    canvas = np.zeros((PX, PX, 4), np.uint8)
    for n, L in lays:
        m = L[..., 3] > 0
        if m.any():
            edge = m & ~imageops.erode_cross(m, tw)
            under = edge & (canvas[..., 3] > 0)
            if under.any():
                near = np.zeros_like(m)
                for c, r in J.get(n, []):
                    near |= (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= r * r
                # the part's own edge colour (its baked line already taken off) against what lies under it
                dist = np.abs(L[..., :3].astype(float) - canvas[..., :3].astype(float)).sum(-1)
                draw = under & ~near & (dist < LIKE)
                L = L.copy(); L[draw, :3] = colour
        sel = L[..., 3] > 0; canvas[sel] = L[sel]
    return canvas


def dark_level(pieces, order):
    """The luminance (sum of RGB) under which a pixel counts as line: as measure does, 0.55 x the fill's median."""
    rest = stack([(n, pieces[n][0]) for n in order]); A = rest[..., 3] > 0
    return 0.55 * float(np.median(rest[..., :3][imageops.erode_cross(A, 8)], 0).sum())


def _grow_oct(M, w):
    return imageops.grow_cross(M, w) | imageops.grow(M, max(1, int(round(w * 0.7))))   # as outer_line's brush


def inner_stroke(frame, w, colour, lvl=None):
    """(e) the posed silhouette's inner stroke: every pixel of the union within w of its edge, in the line colour, the
    frame's alpha kept. With lvl (e2): only near edge pixels with no pixel darker than lvl within w."""
    U = frame[..., 3] > 0; ring = U & _grow_oct(~U, w)
    if lvl is not None:
        edge = U & _grow_oct(~U, 1); dark = U & (frame[..., :3].astype(int).sum(-1) < lvl)
        ring &= _grow_oct(edge & ~_grow_oct(dark, w), w)
    out = frame.copy(); out[ring, :3] = colour
    return out


def variants(pieces, stripped, order, T, B, w, colour, lvl):
    """{a, b, c, d, e, e2: RGBA frame} and the seconds each took (posing included)."""
    out, secs = {}, {}
    t = time.perf_counter(); la = layers(pieces, order, T); out["a"] = stack(la); secs["a"] = time.perf_counter() - t
    t = time.perf_counter(); la = layers(pieces, order, T); line = outer_line(la, w, colour)
    out["b"] = over(line, stack(la)); secs["b"] = time.perf_counter() - t
    t = time.perf_counter(); lc = layers(stripped, order, T)
    out["c"] = over(outer_line(lc, w, colour), stack(lc)); secs["c"] = time.perf_counter() - t
    t = time.perf_counter(); lc = layers(stripped, order, T)
    out["d"] = over(outer_line(lc, w, colour), overlap_lines(lc, T, B, w, colour)); secs["d"] = time.perf_counter() - t
    t = time.perf_counter(); out["e"] = inner_stroke(stack(layers(pieces, order, T)), w, colour)
    secs["e"] = time.perf_counter() - t
    t = time.perf_counter(); out["e2"] = inner_stroke(stack(layers(pieces, order, T)), w, colour, lvl)
    secs["e2"] = time.perf_counter() - t
    return out, secs


# ----------------------------------------------------------------------------- checks for e

def outer_runs(frame, lvl, rows=None):
    """Thickness of the outer line: from each side of each scanline (rows and columns, or only the given rows from left
    and right), the run of dark pixels from the first solid (alpha >= 128) pixel inward. Returns the run lengths."""
    A = frame[..., 3] >= 128; D = A & (frame[..., :3].astype(int).sum(-1) < lvl); runs = []
    scans = [(A[r], D[r]) for r in rows] if rows is not None else [(A[r], D[r]) for r in range(PX)] + [(A[:, c], D[:, c]) for c in range(PX)]
    for a, d in scans:
        for aa, dd in ((a, d), (a[::-1], d[::-1])):
            i = np.flatnonzero(aa)
            if len(i):
                s = dd[i[0]:]; k = np.flatnonzero(~s); runs.append(int(k[0]) if len(k) else len(s))
    return np.array(runs)


def gaps(frame, T, B, w, lvl):
    """{joint: edge pixels of the posed silhouette with no dark pixel within w//2} about each joint (1.6 R)."""
    U = frame[..., 3] > 0; edge = U & _grow_oct(~U, 1); dark = U & (frame[..., :3].astype(int).sum(-1) < lvl)
    open_ = edge & ~imageops.grow(dark, max(1, w // 2)); out = {}
    R = float(np.mean([B["joints"][k]["R"] for k in pt.LIMBS]))
    for name, c in joints_at(T):
        n = int((open_ & ((pp.xx - c[0]) ** 2 + (pp.yy - c[1]) ** 2 <= (1.6 * R) ** 2)).sum())
        if n:
            out[name] = n
    return out


def thickness_strip(fr, T, B, pieces, order, path, fr_r, T_r, C=24, Z=6):
    """Rows: a straight shin edge, a shoulder, a hand (arm-raise frame, clear of the body), a foot, the top of the head;
    every variant side by side, enlarged Z x."""
    R = float(B["joints"]["armA"]["R"]); A = fr["a"][..., 3] > 0

    def centre(bone, TT, top=False):   # the middle (or the top middle) of the posed parts on that bone
        la = dict(layers(pieces, order, TT))
        m = np.any([la[n][..., 3] > 0 for n in order if pieces[n][2] == bone], 0); ys, xs = np.nonzero(m)
        return np.array([xs.mean(), ys.min() + 40.0 if top else ys.mean()])
    kn, an = T["legA.lower"][1], T["legA.hand"][1]; mid = (kn + an) / 2; y = int(mid[1])
    xs = np.flatnonzero(A[y]); xs = xs[np.abs(xs - mid[0]) < 3 * R]
    side = (xs.min() if len(xs) and abs(xs.min() - mid[0]) > abs(xs.max() - mid[0]) else xs.max()) if len(xs) else mid[0]
    spots = [("shin edge", (side, y), fr), ("shoulder A", T["armA.upper"][1], fr),
             ("hand A (raise)", centre("armA.hand", T_r), fr_r), ("foot A", centre("legA.hand", T), fr),
             ("head top", centre("head", T, top=True), fr)]
    ims = []
    for name, c, f in spots:
        C = 48 if name == "head top" else 24
        x, yy = int(c[0]), int(c[1])
        tiles = [pp.on_bg(f[k]).crop((x - C, yy - C, x + C, yy + C)).resize((2 * C * Z, 2 * C * Z), Image.NEAREST) for k, _ in VARIANTS]
        ims.append(labelled(tiles, [f"{name} {k}" for k, _ in VARIANTS]))
    W = max(i.width for i in ims); sheet = Image.new("RGB", (W, sum(i.height for i in ims)), (30, 30, 30)); y0 = 0
    for i in ims:
        sheet.paste(i, (0, y0)); y0 += i.height
    imageops.save(sheet, path)


def over(back, front):
    out = back.copy(); sel = front[..., 3] > 0; out[sel] = front[sel]; return out


# ----------------------------------------------------------------------------- sheets

def bbox(frames):
    A = np.any([f[..., 3] > 0 for f in frames], 0); ys, xs = np.nonzero(A); m = 10
    return max(0, xs.min() - m), max(0, ys.min() - m), min(PX, xs.max() + m), min(PX, ys.max() + m)


def labelled(tiles, labels, pad=4, top=22):
    font = ImageFont.load_default(size=14); W = sum(t.width for t in tiles) + pad * (len(tiles) + 1)
    H = max(t.height for t in tiles) + top + pad; im = Image.new("RGB", (W, H), (50, 50, 50)); x = pad; dr = ImageDraw.Draw(im)
    for t, s in zip(tiles, labels):
        dr.text((x + 2, 4), s, fill="white", font=font); im.paste(t, (x, top)); x += t.width + pad
    return im


def walk_gif(per_frame, box, path, game_k):
    """One gif: the four variants side by side at rig size (top) and at game size (below, 1:1 and 2x nearest)."""
    frames = []
    for fr in per_frame:
        big = [pp.on_bg(fr[k]).crop(box) for k, _ in VARIANTS]
        small = [b.resize((max(1, round(b.width * game_k)), max(1, round(b.height * game_k))), Image.LANCZOS) for b in big]
        small2 = [s.resize((s.width * 2, s.height * 2), Image.NEAREST) for s in small]
        top = labelled(big, [f"{k}: {s}" for k, s in VARIANTS])
        bot = labelled(small, [f"{k} game size" for k, _ in VARIANTS]); bot2 = labelled(small2, [f"{k} game size x2" for k, _ in VARIANTS])
        im = Image.new("RGB", (max(top.width, bot2.width), top.height + bot.height + bot2.height), (50, 50, 50))
        im.paste(top, (0, 0)); im.paste(bot, (0, top.height)); im.paste(bot2, (0, top.height + bot.height)); frames.append(im)
    imageops.save(frames[0], path, save_all=True, append_images=frames[1:], duration=140, loop=0)
    return frames


def joint_strip(rows, path, C=34, Z=4):
    """Rows (label, {variant: RGBA}, joints [(name, xy)]): every variant's crop about each joint, enlarged Z x."""
    font = ImageFont.load_default(size=14); ims = []
    for label, fr, js in rows:
        for k, s in VARIANTS:
            im = pp.on_bg(fr[k]); tiles = []
            for name, c in js:
                x, y = int(c[0]), int(c[1])
                tiles.append(im.crop((x - C, y - C, x + C, y + C)).resize((2 * C * Z, 2 * C * Z), Image.NEAREST))
            row = labelled(tiles, [f"{name}" for name, _ in js]); lab = Image.new("RGB", (200, row.height), (50, 50, 50))
            ImageDraw.Draw(lab).text((6, 26), f"{label}\n{k}: {s}", fill="white", font=font)
            r = Image.new("RGB", (lab.width + row.width, row.height)); r.paste(lab, (0, 0)); r.paste(row, (lab.width, 0)); ims.append(r)
    W = max(i.width for i in ims); sheet = Image.new("RGB", (W, sum(i.height for i in ims)), (30, 30, 30)); y = 0
    for i in ims:
        sheet.paste(i, (0, y)); y += i.height
    imageops.save(sheet, path)


def joints_at(T):
    """The joints the still strip enlarges, posed: shoulders, elbows, hips, knees."""
    out = []
    for k, nm in (("armA", "shoulder A"), ("armB", "shoulder B")):
        out.append((nm, T[f"{k}.upper"][1]))
    for k, nm in (("armA", "elbow A"), ("armB", "elbow B")):
        out.append((nm, T[f"{k}.lower"][1]))
    for k, nm in (("legA", "hip A"), ("legB", "hip B")):
        out.append((nm, T[f"{k}.upper"][1]))
    for k, nm in (("legA", "knee A"), ("legB", "knee B")):
        out.append((nm, T[f"{k}.lower"][1]))
    return out


def bench(build, cid, out: Path, frames=8):
    """Walk gif + joint strip per view of one candidate; returns {view: (line width, colour, mean secs per variant)}."""
    res = {}
    for v, (pieces, order, B) in load(build, cid).items():
        w, colour = measure(pieces, order); lvl = dark_level(pieces, order)
        stripped = {n: (strip_outer(pieces[n][0], w),) + tuple(pieces[n][1:]) for n in order}
        poses = [pp.pose(B, v, i / frames, "walk")[0] for i in range(frames)]
        walk, secs = [], {k: 0.0 for k, _ in VARIANTS}
        for T in poses:
            fr, s = variants(pieces, stripped, order, T, B, w, colour, lvl); walk.append(fr)
            for k in s:
                secs[k] += s[k] / frames
        Tr = arm_raise(B, v); raised, _ = variants(pieces, stripped, order, Tr, B, w, colour, lvl)
        tag = f"{build}_{v}"
        # outer line thickness: whole silhouette (all frames) and straight shin stretches (middle half knee to ankle)
        th = {}
        for k, _ in VARIANTS:
            allr = np.concatenate([outer_runs(f[k], lvl) for f in walk + [raised]]); shin = []
            for f, T in zip(walk, poses):
                for leg in ("legA", "legB"):
                    y0, y1 = sorted((T[f"{leg}.lower"][1][1], T[f"{leg}.hand"][1][1])); q = (y1 - y0) / 4
                    shin.append(outer_runs(f[k], lvl, range(int(y0 + q), int(y1 - q))))
            shin = np.concatenate(shin)
            th[k] = (float(np.median(shin)), round(float((shin == 0).mean()) * 100), float(np.median(allr)),
                     round(float((allr == 0).mean()) * 100))
        print(tag, "thickness (shin median, shin % no line, silhouette median, silhouette % no line):", th, flush=True)
        for i, (f, T) in enumerate(zip(walk + [raised], poses + [Tr])):
            ga, ge = gaps(f["a"], T, B, w, lvl), gaps(f["e2"], T, B, w, lvl)
            print(tag, "frame", "raise" if i == frames else i, "open edge px a:", ga, "e2:", ge, flush=True)
        A = np.any([f["a"][..., 3] > 0 for f in walk], 0); ys = np.nonzero(A.any(1))[0]; fig_h = ys.max() - ys.min()
        walk_gif(walk, bbox([f["d"] for f in walk + [raised]]), out / f"walk_{tag}.gif", GAME_H / fig_h)
        # the walk's widest frames: the feet furthest apart
        spread = [abs(T["legA.hand"][1][0] - T["legB.hand"][1][0]) for T in poses]
        wide = sorted(range(frames), key=lambda i: -spread[i])[:2]
        rows = [(f"{tag} walk {i}", walk[i], joints_at(poses[i])) for i in sorted(wide)] + [(f"{tag} arm raise", raised, joints_at(Tr))]
        joint_strip(rows, out / f"joints_{tag}.png")
        thickness_strip(walk[wide[0]], poses[wide[0]], B, pieces, order, out / f"thickness_{tag}.png", raised, Tr)
        game = [pp.on_bg(raised[k]) for k, _ in VARIANTS] + [pp.on_bg(walk[wide[0]][k]) for k, _ in VARIANTS]
        box = bbox([raised["d"], walk[wide[0]]["d"]]); kk = GAME_H / fig_h
        game = [g.crop(box) for g in game]; game = [g.resize((round(g.width * kk), round(g.height * kk)), Image.LANCZOS) for g in game]
        imageops.save(labelled(game, [k for k, _ in VARIANTS] * 2), out / f"gamesize_{tag}.png")
        res[v] = (w, colour, {k: round(s * 1000, 1) for k, s in secs.items()}, int(fig_h), th)
        print(build, cid, v, "line", w, colour, "ms/frame", res[v][2], "figure px", int(fig_h), flush=True)
    return res


def newest_cut(build):
    """The newest Paint candidate of a build whose template is a cut (`from.fitted`), or None."""
    import json
    d = ws.ai_dir() / "paint" / build
    if not d.exists():
        return None
    cands = []
    for c in d.iterdir():
        f = c / "template.json"
        if f.exists() and (json.loads(f.read_text(encoding="utf-8")).get("from") or {}).get("fitted") and (c / "parts").exists():
            cands.append((f.stat().st_mtime, c.name))
    return max(cands)[1] if cands else None


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ws.ai_dir().parents[1] / "work" / "review" / "2026-11-30-a11-outline" / "e"
    out.mkdir(parents=True, exist_ok=True)
    for build in ("halforc.male", "elf.female", "human.female"):
        cid = newest_cut(build)
        if cid:
            print(build, "candidate", cid, flush=True); bench(build, cid, out)
        else:
            print(build, "has no cut candidate on disk")
