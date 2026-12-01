"""Generic hands, a prototype (A11.16): one hand model made by script in Blender (blender/hand_model.py), posed
(relaxed, grip), rendered from the puppet's two cameras, sized to a cut candidate from its own template.json and parts,
toon-shaded in the build's skin colours (route A) and optionally given a light FLUX pass with the figure as the
reference (route B), then swapped in for the hand parts in a rest pose and one walk frame. Nothing imports this module.

    python -m hdart.tools.character.hand_proto [--builds halforc.male elf.female] [--no-flux] [--out DIR]

Writes sheets + raw renders to <data>/work/review/2026-11-29-a11-hands/ (reads the data, writes only there).

Pass 2 (MakeHuman hands from blender/assets/hands_mpfb.blend, made once by blender/hand_mpfb_export.py; route A only):

    python -m hdart.tools.character.hand_proto --model mpfb [--builds halforc.male elf.female human.female]

writes variants.png, extremes.png and sheet_<build>_<view>.png to <data>/work/review/2026-11-30-a11-hands-mpfb/
(mpfb_meta, choose_variant: the per-build girth as a choice of variant, run_build_mpfb, extremes_mpfb, variants_sheet).

Pass 3 (grip types from reference + hand details; blender/hand_mpfb_export.py --poses-only solves the grips):

    python -m hdart.tools.character.hand_proto --model grips [--stages grips builds] [--builds ...] [--no-flux]

writes grips.png (grips_sheet), sheet_<build>_<view>.png + extremes.png + details.png (run_build_grips,
extremes_grips, details_sheet; the FLUX pass flux_pass on the front view of BUILDS) to
<data>/work/review/2026-11-30-a11-hands-grips/. Details: _details (nails, creases, knuckles from the d / k passes),
_wrist_blend (the stub in the forearm's colours); NEAR_ROLL / FAR_ROLL: the forearm roll per camera and hand.

Code map: candidate / load (the cut candidate), measure (wrist width, hand length, skin + line colours, line width),
render_passes (Blender), fit (the 2D map render px -> paint px), toon (passes -> RGBA layers on the canvas),
swap / walk_frame (puppet composites), flux_route (route B), sheets (the review images), main.
"""
import argparse, json, math, subprocess, tempfile, time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from hdart.core import config
from hdart.imaging import imageops
from hdart.tools.character import rig, puppet as pp, puppet_template as pt, puppet_paint as ppaint

S = rig.S
SS = 4                                   # supersampling of the toon pass (lines are drawn at SS x, then box-filtered)
CAMS = {"front": (35.0, 10.0), "back": (215.0, 10.0)}   # azimuth (deg, + = from the figure's left), elevation
POSES = ("relaxed", "grip")
LIGHT = np.array([-0.35, 0.55, 0.76])   # camera space (x right, y up, z to the viewer): from the upper left, in front
OUT_DEFAULT = "work/review/2026-11-29-a11-hands"
BUILDS = ("halforc.male", "elf.female")
LOOK = {"halforc.male": ("semichibi", "green-skinned half-orc"), "elf.female": ("semichibi", "pale-skinned elf"),
        "human.female": ("anime", "fair-skinned human")}
DENOISE = (0.3, 0.45, 0.6)
WEAPON = dict(lit=(168, 170, 176), shadow=(118, 120, 128), hl=(205, 207, 212))


# ----------------------------------------------------------------------------- the candidate
def candidate(build, cid=None):
    """The newest cut candidate of a build (its template.json has from.fitted), or the candidate `cid`."""
    root = config.data_dir() / "sprites" / "ai" / "paint" / build
    if cid:
        if not (root / cid / "template.json").exists():
            raise FileNotFoundError(f"no candidate {cid} for {build}")
        return root / cid
    for d in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True):
        t = d / "template.json"
        if t.exists() and json.loads(t.read_text(encoding="utf-8")).get("from", {}).get("fitted"):
            return d
    raise FileNotFoundError(f"no fitted cut candidate for {build}")


def load(build, cid=None):
    d = candidate(build, cid)
    spec = json.loads((d / "template.json").read_text(encoding="utf-8"))
    parts, figs = {}, {}
    for v in CAMS:
        order = spec["views"][v]["order"]
        parts[v] = {n: np.asarray(Image.open(d / "parts" / v / f"{n}.png").convert("RGBA")) for n in order}
        figs[v] = Image.open(d / f"figure_{v}.png").convert("RGBA")
    return dict(build=build, d=d, spec=spec, parts=parts, figs=figs)


def side_of(view, arm):
    """Which model hand ("L" / "R") a template arm is: armB is the image-right arm; the camera's right vector says
    whether image right is the figure's left (+X)."""
    az = math.radians(CAMS[view][0])
    right_is_left = math.cos(az) > 0
    return ("L" if right_is_left else "R") if arm == "armB" else ("R" if right_is_left else "L")


# ----------------------------------------------------------------------------- measuring the build
def _unit(v):
    v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-9)


def _perp(t):
    return np.array([-t[1], t[0]])


def _run_width(mask, p, dirn, reach=120.0, step=0.5):
    """Length of the run of `mask` through point p along dirn (px, paint canvas)."""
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
    a = i0
    while a > 0 and on[a - 1]:
        a -= 1
    b = i0
    while b < len(s) - 1 and on[b + 1]:
        b += 1
    return float((b - a + 1) * step)


def measure(B, view, arm):
    """Sizes and colours for one hand, from the candidate's template and parts only (paint px)."""
    V = B["spec"]["views"][view]; P = B["parts"][view]
    J = {k: np.array(V["joints"][arm][k], float) * S for k in ("pivot", "mid", "end", "tip")}
    t = _unit(J["tip"] - J["end"]); fa = _unit(J["end"] - J["mid"])
    lower, hand = P[f"{arm}.lower"][..., 3] > 128, P[f"{arm}.hand"][..., 3] > 128
    # the forearm's width just above the wrist (the lower part alone: the hand's thumb would widen the run)
    wrist = float(np.median([_run_width(lower, J["end"] - fa * k, _perp(fa)) for k in (5, 9, 13)]))
    ys, xs = np.nonzero(hand)
    rel = np.stack([xs, ys], 1) - J["end"]
    own_w = float(np.percentile(rel @ _perp(t), 98) - np.percentile(rel @ _perp(t), 2)) if len(xs) else 0.0
    # the template's `tip` sits mid-hand on cut figures (not at the fingertips): the hand's length is its own reach
    # along end -> tip
    own_l = float(np.percentile(rel @ t, 99)) if len(xs) else 0.0
    # skin from the arm (upper + lower), the line from its outline
    a = (P[f"{arm}.lower"][..., 3] > 200) | (P[f"{arm}.upper"][..., 3] > 200)
    px =np.where((P[f"{arm}.lower"][..., 3:] > 200), P[f"{arm}.lower"][..., :3], P[f"{arm}.upper"][..., :3])
    inner = imageops.erode_cross(a, 6)
    skin = px[inner].astype(float)
    lum = skin @ [0.299, 0.587, 0.114]
    o = np.argsort(lum); skin, lum = skin[o], lum[o]; n = len(lum)
    shadow = np.median(skin[int(n * 0.12): max(2, int(n * 0.38))], 0)   # not the darkest tail (lines, hair over the arm)
    lit = np.median(skin[int(n * 0.55): int(n * 0.92)], 0)
    hl = np.median(skin[int(n * 0.96):], 0)
    if shadow @ [0.299, 0.587, 0.114] > 0.86 * (lit @ [0.299, 0.587, 0.114]):   # an evenly lit arm: no shadow tone
        shadow = lit * np.array([0.8, 0.76, 0.8])                              # to sample, so darken the lit one
    med = np.median(skin, 0)
    lw = ppaint.line_width(a, px.astype(int), med, most=8)
    ring = a & ~imageops.erode_cross(a, max(1, lw))
    dark = ring & (px.astype(int).sum(-1) < 0.55 * med.sum())
    line = np.median(px[dark].astype(float), 0) if dark.any() else np.array([30, 30, 30.0])
    return dict(view=view, arm=arm, side=side_of(view, arm), end=J["end"].tolist(), tip=J["tip"].tolist(),
                t=t.tolist(), wrist=round(wrist, 1), length=round(float(np.linalg.norm(J["tip"] - J["end"])), 1),
                own_w=round(own_w, 1), own_l=round(own_l, 1), lw=int(max(2, lw)),
                lit=lit.round().tolist(), shadow=shadow.round().tolist(), hl=hl.round().tolist(), line=line.round().tolist())


# ----------------------------------------------------------------------------- Blender
def render_passes(raw, res=768, ortho=1.6, girth=1.0, force=False, jobs=None, **model):
    """All poses x sides x views in one Blender run (cached in `raw`). Returns the seconds it took (0 if cached).
    `model`: extra job-file keys for hand_model.py, e.g. model="mpfb", variant="male.chunky", handle="solved"."""
    raw.mkdir(parents=True, exist_ok=True)
    jobs = jobs or [dict(name=f"{v}_{p}_{s}", pose=p, side=s, az=CAMS[v][0], el=CAMS[v][1])
                    for v in CAMS for p in POSES for s in "LR"]
    need_f = model.get("model") == "mpfb" and model.get("details", True)    # pass 6: the finger-id pass too
    if not force and all((raw / f"{j['name']}.json").exists() and (not need_f or (raw / f"{j['name']}.hand_f.png").exists())
                         for j in jobs):
        return 0.0
    cfg = dict(out=str(raw), res=res, ortho=ortho, girth=girth, jobs=jobs, **model)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(cfg, f)
    t0 = time.time()
    r = subprocess.run([config.blender(), "-b", "-P", str(config.ROOT / "blender" / "hand_model.py"), "--", "--jobs", f.name],
                       capture_output=True, text=True)
    if r.returncode or not all((raw / f"{j['name']}.json").exists() for j in jobs):
        raise RuntimeError("Blender failed:\n" + (r.stdout or "")[-3000:] + (r.stderr or "")[-2000:])
    return time.time() - t0


def passes(raw, name):
    info = json.loads((raw / f"{name}.json").read_text())
    def nz(tag):
        n = np.asarray(Image.open(raw / f"{name}.{tag}_n.png").convert("RGBA")).astype(np.float32) / 255
        z = np.asarray(Image.open(raw / f"{name}.{tag}_z.png")).astype(np.float32)
        z = z / (65535.0 if z.max() > 255 else 255.0)
        return n[..., 3] > 0.5, n[..., :3] * 2 - 1, info["z_lo"] + z * info["z_span"]
    out = dict(info=info, hand=nz("hand"))
    if info["pose"] == "grip" or info["pose"].startswith("grip_"):
        out["cyl"] = nz("cyl")
    for tag in ("d", "k"):                      # pass 3 detail passes (hand_model.py detail_attrs)
        p = raw / f"{name}.hand_{tag}.png"
        if p.exists():
            out[tag] = np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255
    p = raw / f"{name}.hand_f.png"              # pass 6: finger ids (hand_model.py finger_ids: 0 palm, 1 thumb .. 5 pinky)
    if p.exists():
        out["f"] = np.floor(np.asarray(Image.open(p).convert("RGB"))[..., 0].astype(np.float32) / 255 * 8).astype(np.int16)
    p = raw / f"{name}.cyl_k.png"               # pass 4: a weapons.json weapon's material ids
    if p.exists():
        out["wid"] = np.floor(np.asarray(Image.open(p).convert("RGB"))[..., 0].astype(np.float32) / 255 * 8).astype(np.int16)
    return out


def split_layers(H, ZH, C, ZC):
    """The three layers of a held weapon (bool masks): under = the whole hand, weapon = the weapon, fingers = the hand
    where it is in front of the weapon or off it. Drawn under < weapon < fingers, every pixel shows the nearer surface."""
    behind = H & C & (ZH > ZC)
    return H, C, H & ~behind


# pass 4: weapon materials (weapons.json "mats" order): lit, shadow, highlight
WEAPON_MATS = [dict(lit=(196, 200, 208), shadow=(132, 138, 150), hl=(238, 240, 244)),     # steel
               dict(lit=(150, 138, 120), shadow=(96, 86, 76), hl=(196, 184, 160)),       # metal (iron, brass-dark)
               dict(lit=(122, 78, 52), shadow=(78, 48, 34), hl=(160, 110, 76)),          # grip (leather)
               dict(lit=(150, 104, 62), shadow=(102, 68, 40), hl=(188, 140, 90))]        # wood


def _shade_ids(mask, N, Z, ids, line, lw_ss, inner_ss):
    """The weapon's toon: _shade's lines on the whole weapon, the colours per material id, and a line where the
    material changes."""
    img = _shade(mask, N, Z, dict(WEAPON, line=line), lw_ss, inner_ss)
    isline = np.abs(img[..., :3] - np.array(line, np.float32)).sum(-1) < 1
    d = N @ (LIGHT / np.linalg.norm(LIGHT))
    for i, c in enumerate(WEAPON_MATS):
        m = mask & (ids == i) & ~isline
        lit, sh, hl = (np.array(c[k], np.float32) for k in ("lit", "shadow", "hl"))
        col = np.where((d > 0.08)[..., None], lit, sh)
        col = np.where((d > 0.86)[..., None], hl, col)
        img[m, :3] = col[m]
    k = max(1, SS // 2)
    seam = np.zeros_like(mask)
    for ax in (0, 1):
        seam |= mask & np.roll(mask, k, ax) & (ids != np.roll(ids, k, ax))
    img[_dil(seam, max(0.0, inner_ss - 1)) & mask, :3] = line
    return img


# ----------------------------------------------------------------------------- 2D fit
def fit(relaxed, m):
    """The map render px -> paint px for one hand: the wrist onto `end`, the hand's axis along end -> tip; scaled along
    the axis so the relaxed hand's reach matches the template's hand length, across so the wrist stub's width matches
    the forearm's width at the wrist. Returns dict(W, a, c, end, t, n, sa, sc, ...)."""
    pts = relaxed["info"]["pts"]
    W, A, Sb = (np.array(pts[k][:2]) for k in ("wrist", "axis", "stub"))
    a = _unit(A - W); c = _perp(a)
    mask = relaxed["hand"][0]
    ys, xs = np.nonzero(mask)
    reach = float(np.percentile((np.stack([xs, ys], 1) - W) @ a, 99.7))
    stub_w = _run_width(mask, Sb, c, reach=400)
    end, t = np.array(m["end"]), np.array(m["t"])
    sa, sc = m["own_l"] / reach, m["wrist"] / stub_w
    return dict(W=W, a=a, c=c, end=end, t=t, n=_perp(t), sa=sa, sc=sc, reach=reach, stub_w=stub_w)


def widen(F, k, span):
    """Pass 5b: the across scale grows from 1 at the wrist to k at `span` canvas px up the hand and stays there
    (a wider palm on the same wrist). In place; returns F."""
    F["wide"] = (float(k), float(span))
    return F


def _across(F, along):
    """The across factor at canvas distance `along` past the wrist (1 without widen)."""
    if "wide" not in F:
        return 1.0
    k, span = F["wide"]
    return 1.0 + (k - 1.0) * np.clip(along / span, 0.0, 1.0)


def to_canvas(F, p):
    p = np.asarray(p, float) - F["W"]
    al = (p @ F["a"]) * F["sa"]
    ac = (p @ F["c"]) * F["sc"] * _across(F, al)
    return F["end"] + np.outer(al, F["t"]) + np.outer(ac, F["n"]) if p.ndim == 2 else F["end"] + al * F["t"] + ac * F["n"]


def from_canvas(F, q):
    """Canvas px (N, 2) -> render px (N, 2)."""
    q = np.asarray(q, float) - F["end"]
    al = q @ F["t"]
    return F["W"] + np.outer(al / F["sa"], F["a"]) + np.outer((q @ F["n"]) / (F["sc"] * _across(F, al)), F["c"])


# ----------------------------------------------------------------------------- toon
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


def _sample(F, box, arr_list, res):
    """Warp render-space arrays onto the SS x grid of canvas box (x0, y0, x1, y1), nearest neighbour."""
    x0, y0, x1, y1 = box
    gx, gy = np.meshgrid(x0 + (np.arange((x1 - x0) * SS) + 0.5) / SS, y0 + (np.arange((y1 - y0) * SS) + 0.5) / SS)
    q = np.stack([gx.ravel(), gy.ravel()], 1)
    p = np.round(from_canvas(F, q)).astype(int)
    ok = (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < res) & (p[:, 1] < res)
    px, py = np.clip(p[:, 0], 0, res - 1), np.clip(p[:, 1], 0, res - 1)
    out = []
    for arr in arr_list:
        v = arr[py, px]
        if arr.dtype == bool:
            v = v & ok
        out.append(v.reshape(gx.shape + arr.shape[2:]))
    return out


def valleys(mask, N, k, th):
    """Grooves (pass 5): where the screen-space normal converges (its divergence below -th per px, measured k px
    apart), e.g. between fingers pressed together, which have neither a depth step nor a sharp crease."""
    nx, ny = N[..., 0], N[..., 1]
    dx = (np.roll(nx, -k, 1) - np.roll(nx, k, 1)) / (2 * k)
    dy = -(np.roll(ny, -k, 0) - np.roll(ny, k, 0)) / (2 * k)      # camera y is up, image rows go down
    ok = mask & np.roll(mask, k, 1) & np.roll(mask, -k, 1) & np.roll(mask, k, 0) & np.roll(mask, -k, 0)
    return ok & (dx + dy < -th)


def _shade(mask, N, Z, cols, lw_ss, inner_ss, D=None, K=None, valley=0.0, dbg=None, inner_mask=None):
    """Toon: 3 skin levels by N . LIGHT, a silhouette line inside the edge, thinner lines at depth steps and creases
    (and at grooves where the normal converges, if valley > 0: its threshold, see `valleys`).
    dbg (pass 6): a dict that gets each line source's mask (SS grid) and the fill before the lines.
    inner_mask (pass 6): the inner lines' seed pixels given (e.g. finger_lines), instead of depth steps / creases."""
    d = N @ (LIGHT / np.linalg.norm(LIGHT))
    img = np.zeros(mask.shape + (4,), np.float32)
    lit, sh, hl, line = (np.array(cols[k], np.float32) for k in ("lit", "shadow", "hl", "line"))
    img[..., :3] = np.where((d > 0.08)[..., None], lit, sh)
    img[..., :3] = np.where((d > 0.86)[..., None], hl, img[..., :3])
    img[..., 3] = mask * 255
    edge = mask & ~_ero(mask, lw_ss)
    # depth steps: mark the farther side, then widen
    Zm = np.where(mask, Z, np.inf)
    st = np.zeros_like(mask)
    for ax in (0, 1):
        for sgn in (1, -1):
            nb = np.roll(Zm, sgn, ax)
            st |= mask & np.isfinite(nb) & (Zm - nb > 0.035)
    # creases: neighbouring normals that turn sharply (fused fingers, the thumb against the palm)
    cr = np.zeros_like(mask)
    k = max(1, SS // 2)
    for ax in (0, 1):
        nb = np.roll(N, k, ax); nm = np.roll(mask, k, ax)
        cr |= mask & nm & ((N * nb).sum(-1) < 0.35)
    va = valleys(mask, N, SS, valley) if valley > 0 else np.zeros_like(mask)
    seed = (st | cr | va) if inner_mask is None else inner_mask
    inner = _dil(seed, inner_ss) & mask
    if dbg is not None:                         # only the lines drawn (inner_mask given: none of these three)
        on = (lambda x: _dil(x, inner_ss) & mask) if inner_mask is None else (lambda x: np.zeros_like(mask))
        dbg.update(fill=img[..., :3].copy(), edge=edge, step=on(st), crease=on(cr), valley=on(va), inner=inner)
    if K is not None or D is not None:
        _details(img, mask, d, cols, D, K, max(1.0, 0.55 * inner_ss), dbg)
    img[edge | inner, :3] = line
    return img


CREASE_STEP = 0.2       # back-of-finger creases at the joint and +- this (in the d pass's phase: 0.5 +- radius / 2)


def _crossings(phase, levels, k, valid):
    """Pixels where `phase` crosses one of `levels` between neighbours k apart (both of them `valid`)."""
    out = np.zeros(phase.shape, bool)
    for lv in levels:
        s = phase > lv
        for ax in (0, 1):
            vr = np.roll(valid, k, ax)
            if ax == 0:
                vr[:k] = False                  # no wrap-round across the image edge
            else:
                vr[:, :k] = False
            out |= (s != np.roll(s, k, ax)) & valid & vr
    return out


def _details(img, mask, d, cols, D, K, dlw, dbg=None):
    """Pass 3 hand details on a toon image (in place): knuckle bumps a tone lighter, fingernails a lighter tone with a
    thin outline, short crease lines across the finger joints on the back (stronger where straight) and inside bent
    ones; all thinner and softer than the figure's lines (a mix of the shadow and line colours)."""
    lit, sh, hl, line = (np.array(cols[k], np.float32) for k in ("lit", "shadow", "hl", "line"))
    crease = sh * 0.45 + line * 0.55
    k = max(1, SS // 2)
    if K is not None:
        nail = (K[..., 0] > 0.5) & mask
        bump = (K[..., 1] > 0.22) & mask & ~nail
        img[bump & (d > 0.08), :3] = hl
        img[bump & (d <= 0.08) & (d > -0.35), :3] = lit
        nail_lit, nail_sh = hl * 0.6 + np.array([255, 238, 236], np.float32) * 0.4, lit * 0.7 + hl * 0.3
        img[nail, :3] = np.where((d[nail] > 0.08)[:, None], nail_lit, nail_sh)
        img[nail & ~_ero(nail, dlw), :3] = crease
        if dbg is not None:
            dbg["nail"] = nail & ~_ero(nail, dlw)
    if D is not None:
        ph, wd, wp = D[..., 0], D[..., 1], D[..., 2]
        dor = _crossings(ph, (0.5 - CREASE_STEP, 0.5, 0.5 + CREASE_STEP), k, (wd > 0.2) & mask)
        pal = _crossings(ph, (0.5,), k, (wp > 0.3) & mask)
        for nm, m_, w in (("dorsal", dor, wd), ("palmar", pal, wp)):
            m_ = _dil(m_, max(0.0, dlw - 1)) & mask
            if dbg is not None:
                dbg[nm] = m_
            a = np.clip(w * 1.4, 0, 1)[m_][:, None]
            img[m_, :3] = img[m_, :3] * (1 - a) + crease * a


WRIST_SPAN = 0.35       # the wrist blend runs from the wrist to this x the wrist width up the hand


def _wrist_blend(img, H, fore, gx, gy, along, F, m, cols):
    """Close the wrist: the stub and the hand's first WRIST_SPAN wrist widths take on the forearm part's own colours
    (sampled just inside its end, at the same offset across), fading out up the hand; outline pixels are kept, so the
    forearm's outline runs on into the hand's. In place on the SS-grid RGBA float image."""
    if fore is None:
        return
    w = m["wrist"]
    wgt = np.clip(1.0 - along / (WRIST_SPAN * w), 0.0, 1.0)
    back = along + 0.12 * w
    sx = np.clip(np.round(gx - back * F["t"][0]).astype(int), 0, fore.shape[1] - 1)
    sy = np.clip(np.round(gy - back * F["t"][1]).astype(int), 0, fore.shape[0] - 1)
    fc = fore[sy, sx].astype(np.float32)
    ok = fc[..., 3] > 128
    line = np.array(cols["line"], np.float32)
    isline = np.abs(img[..., :3] - line).sum(-1) < 24
    a = (wgt * (ok & H & ~isline))[..., None]
    img[..., :3] = img[..., :3] * (1 - a) + fc[..., :3] * a


INNER_LW = 0.3          # the inner (depth step, crease) lines' width x the silhouette line's
VALLEY = 0.0            # groove lines between fingers off (pass 5 turns them on through toon(valley=...))
# pass 5b: the drawn-hand look (toon(look5b=...)); widths in paint px (the puppet shows half: 2 paint px = 1 puppet px)
LOOK5B = dict(gap_px=6.0,       # gaps between the fingers up to this wide are closed (close_gaps)
              notch_px=16.0,    # notches between the fingertips up to this wide start a finger line (notch_lines)
              fing_px=2.0,      # the finger separation lines' width
              fing_mix=0.8,     # their colour: shadow -> line
              knuckle=0.42,     # they run up to this x own_l past the wrist (the knuckles) ...
              tendon=0.16,      # ... and on toward the wrist this x own_l, half as wide and lighter (tendons)
              tendon_mix=0.45,
              far_px=4.0,       # a shadow band this wide along each finger line, on the shadowed finger's side
              shade_th=0.22,    # lit where N . LIGHT > this (toon: 0.08): the fingers' sides and tips go to shadow
              tip_line=0.0,     # pass 5c, 0 = off (5b: line and band start at the notch's mouth, over the fingertips):
              tip_band=0.0,     # the finger line starts this far past the notch's apex, the shadow band this far
                                # (tapering in over as much again), so the rounded fingertips keep their shape
              fing_ref=0.0)     # pass 5c, 0 = off: the finger width (wrist / 4, paint px) the widths above are made
                                # for; thinner hands get the finger lines, band and inner lines thinner (never thicker)
# pass 5c: blunt fingertips (lines and band stop short of the tips) and lines that scale with the hand (elf.female's
# slender hand had a dark wedge of lines at 1x)
LOOK5C = dict(tip_line=4.0, tip_band=5.0, fing_ref=14.0)
# pass 6: the finger lines from the render's finger ids (finger_lines) in place of notch_lines' straight lines, the
# tendons and the depth-step / crease inner lines (pass 5c's straight notch lines crossed the fingers of the open hand,
# and the depth steps drew a loop round every curled finger of the fist: lines_<build>.png in
# work/review/2026-11-30-a11-hands-pass6)
LOOK6 = dict(LOOK5C, fid=True,
             fid_dot=0.8,       # a break between two fingers: their normals k px apart turn more than this (cos) ...
             fid_step=0.02,     # ... or the depth steps by more than this (hand lengths), or a closed gap is there
             fid_min=3.0,       # line pieces shorter than this (paint px) are dropped
             fid_palm=False)    # lines between the palm and the four fingers too (off: a curled finger over the palm
                                # got a loop round it; the thumb against the palm keeps its line either way)
# pass 6b: a boundary between two of the four fingers seen in the picture is a real boundary: drawn along its whole
# visible length even where the normal / depth break is weak (pass 6 lost most of them at puppet size); shadow patches
# that touch neither the outline nor a finger line / band (the dark blot on the back of the far hand) go back to lit
LOOK6B = dict(LOOK6, fid_ff=True, speck=True, gap_px=10.0,
              speck_in=0.18)    # and shadow on the palm / back of the hand farther than this x the wrist width from the
                                # outline on the side away from the light goes too (the hollow by the thumb's root: an
                                # island joined to the edge on the lit side)
# pass 7: depth by line and shade (_look7). Every finger outlined as its own shape (finger | finger always, finger | palm
# where the surface really steps or turns, each line run on a little past its knuckle-side end onto the back of the hand,
# tapering), and the fill in up to five tones of the build's ramp (cols "hl" / "lit" / "mid" / "shadow" / "dark", from
# hand_walk.tones7): the form by N . LIGHT, each finger's shadow side and the curled-under parts one tone darker, a dark
# contact band on the farther surface along every line, and a median over the tone index so no band is thinner than about
# 2 puppet px. The l7_* switches build the step sheet (lines, form, contact). Widths in paint px.
LOOK7 = dict(LOOK6B, look7=True, l7_lines=True, l7_form=True, l7_contact=True,
             l7_th=(0.85, 0.5, 0.2),    # N . LIGHT above these: hl, lit, mid (else shadow)
             l7_fing_th=0.65,   # fingers: their shadow side goes one tone down below this (each finger a rounded form)
             l7_under_nz=0.35,  # finger pixels turning away from the camera (normal z below this) ...
             l7_palmar=True,    # ... or seen from the palm side (the d pass) go one tone down (the curled-under parts)
             l7_palm_dot=0.55,  # finger | palm lines: only where the normals turn this much (cos) ...
             l7_palm_step=0.03, # ... or the depth steps this much (hand lengths)
             l7_line_px=3.0,    # inner line width (the own hands' inner lines: about 2 paint px, line colour)
             l7_line_min=2.6,   # never thinner than this on a slender hand (line_scale)
             l7_ext_px=12.0,    # the run-on past the knuckle-side end of a finger | finger line, tapering out
             l7_dark_px=2.5,    # the contact band (dark tone) along each line, on the farther surface
             l7_shadow_px=6.0,  # then the shadow tone out to this
             l7_median=5,       # the tone index's median filter (paint px, odd; 0 = off)
             l7_creases=False)  # the joint crease marks (_details): off, at 1x they were grey specks on the fingertips
# pass 7b: LOOK7 without the mid-tone blotches on the back of the hand (mid_blotches: elf.female's front near hand, and
# the diagonal mid stripes across the near hands' backs)
LOOK7B = dict(LOOK7, l7_blotch=True,
              l7_blotch_band=True,  # mid on the palm / back only as a band along the lines and the shadow side (the
                                    # island rule alone kept the stripes: they touch a line somewhere)
              l7_blotch_px=4.0)     # the band's width from a line (paint px; 6 brought back a patch by the knuckles)
# pass 8: the drawn silhouette (drawn_pre, simplify_mask; work/review/2026-12-01-a11-hands-pass8): the mask edited in 2D
# before the toon, so shading and lines follow it. 0 = off. Widths in paint px.
LOOK8_KEYS = dict(l8=False,
                  l8_deepen=0.0,      # each gap between two of the four fingers carved this far on toward the knuckle
                  l8_deepen_w=1.5,    # ... this wide at the old gap's apex, narrowing to nothing
                  l8_taper=0.0,       # each finger narrowed across its axis by a share growing from 0 at the knuckle
                                      # to this at the tip (only its sides that face the background or another finger)
                  l8_point=0.0,       # and by up to this much more over the last l8_point_len of its length (a tip
                  l8_point_len=0.2,   # slightly pointed rather than round)
                  l8_round=0.0,       # pass 8b: the four fingers' tips opened round, radius this x each half-width
                  l8_simplify=0.0)    # the outline simplified (Douglas-Peucker) with this tolerance after close_gaps
# pass 8 (drawn_human.male.png): tapered, slightly pointed fingers and gaps closed only up to 6 paint px (7b: 10), so the
# fingers keep a little of their silhouette gaps as the own hands do; the outline simplified at 1.5 paint px and the
# gaps carved 10 px deeper (both barely visible at 1x, kept as harmless)
LOOK8 = dict(LOOK7B, **dict(LOOK8_KEYS, l8=True, l8_simplify=1.5, l8_taper=0.3, l8_point=0.3, l8_deepen=10.0,
                            l8_deepen_w=2.0), gap_px=6.0)
# pass 8b (taper_<build>.png): pass 8's taper + point made spikes (tip roundness 0.44, own hands 0.57): no point, a
# mild taper (per build: {"<build>": v, "*": v}, resolved in toon), the tips opened round (round_tips, radius 0.8 x
# each finger's half-width; costs about 1 px of finger length at 1x) and no gap carving (it read as separate spikes
# and did not raise the gap depth at 1x; the column "no carve" had the rounder tips on 5 of 8 hands)
LOOK8B = dict(LOOK8, l8_point=0.0, l8_taper={"halforc.male": 0.15, "*": 0.1}, l8_round=0.8, l8_deepen=0.0)


def line_scale(m, L):
    """The width factor of the finger lines / band / inner lines for a hand (pass 5c, LOOK5B fing_ref): finger width
    (m["wrist"] / 4) over fing_ref, in [0.5, 1]; 1 when fing_ref is 0."""
    if not L or not L.get("fing_ref"):
        return 1.0
    return float(np.clip(m["wrist"] / 4.0 / L["fing_ref"], 0.5, 1.0))


def _smear(mask, dx, dy, n):
    """mask OR its copies shifted 1..n px along (dx, dy) (unit vector)."""
    out = mask.copy()
    for s in range(1, int(n) + 1):
        out |= np.roll(np.roll(mask, int(round(dy * s)), 0), int(round(dx * s)), 1)
    return out


def _fill_from(vals, have, want, iters):
    """vals at `want` pixels copied from the nearest `have` pixel (4-neighbour growth, `iters` steps). In place."""
    have = have.copy()
    for _ in range(int(iters)):
        todo = want & ~have
        if not todo.any():
            break
        for ax, sgn in ((0, 1), (0, -1), (1, 1), (1, -1)):
            src = np.roll(have, sgn, ax) & todo & ~have
            vals[src] = np.roll(vals, sgn, ax)[src]
            have |= src
    return vals


def _closing(mask, r):
    """A morphological closing by about r px, padded so the image edge does not close onto the shape."""
    p = int(np.ceil(r)) + 2
    big = np.pad(mask, p)
    return _ero(_dil(big, r), r)[p:-p, p:-p]


def close_gaps(H, NH, ZH, along, F, m, L):
    """Pass 5b: the gaps between the fingers closed (a 2D closing of the mask past the knuckles, `gap_px` paint px),
    so the fingers lie together as drawn fingers do, separated by a line and a shadow plane rather than by gaps (the
    MakeHuman fingers are round and stand apart, more so on the chunky variants). The filled pixels take the normal and
    depth of the nearest hand pixel. Returns (H, N, Z, gap)."""
    r = L["gap_px"] * SS / 2
    if r <= 0:
        return H, NH, ZH, np.zeros_like(H)
    gap = _closing(H, r) & ~H & (along > (L["knuckle"] - 0.08) * m["own_l"])
    H2 = H | gap
    N2, Z2 = NH.copy(), np.where(H, ZH, 0.0)
    _fill_from(N2, H, gap, 2 * r + 2)
    _fill_from(Z2, H, gap, 2 * r + 2)
    return H2, N2, Z2, gap


def _look5b(img, H, NH, ZH, along, F, m, cols, L, gap=None, dbg=None, fid=None):
    """Pass 5b details on a toon image (in place, SS grid): a deeper shadow on the fingers' sides and tips, finger
    separation lines past the knuckles wide enough to survive the puppet's half size, thin tendon lines running on a
    short way up the back of the hand, and a shadow band along each line's side away from the light."""
    lit, sh, line = (np.array(cols[k], np.float32) for k in ("lit", "shadow", "line"))
    d = NH @ (LIGHT / np.linalg.norm(LIGHT))
    isline = (np.abs(img[..., :3] - line).sum(-1) < 1) & H
    body = H & ~isline
    # 1. the deeper toon threshold (only lit pixels go to shadow; highlights and details stay)
    islit = (np.abs(img[..., :3] - lit).sum(-1) < 1) & body
    img[islit & (d <= L["shade_th"]), :3] = sh
    if gap is not None and gap.any():
        img[gap & body, :3] = sh                            # the closed gap: the next finger's side, in shadow
    # 2. finger lines: from each notch between the fingertips (a wider closing of the silhouette) on up the finger gap
    # to the knuckles, then thinner and lighter up the back of the hand (tendons)
    kn = L["knuckle"] * m["own_l"]
    t = np.array(F["t"], float)
    lxy = _unit([LIGHT[0], -LIGHT[1]])                     # toward the light, image axes (y down)
    sc = line_scale(m, L)
    w = L["fing_px"] * SS * sc
    far = L["far_px"] * SS * sc
    if L.get("fid") and fid is not None:                    # pass 6: lines on the render's finger boundaries
        seeds = finger_lines(H, NH, ZH, fid, gap, L["fid_dot"], L["fid_step"], L["fid_min"], L.get("fid_palm", False),
                             ff=L.get("fid_ff", False))
        lines = _dil(seeds, max(0.0, w / 2 - 0.5)) & body
        band = np.zeros_like(H)
        for i in np.unique(fid[seeds]):                      # the shadow band: on the farther finger, within its id
            band |= _dil(seeds & (fid == i), far) & (fid == i)
        band &= body & ~lines
        img[band, :3] = sh
        if L.get("speck"):                                  # pass 6b: isolated shadow patches back to lit
            free = body & ~band & ~lines
            # the palm / back of the hand, except within speck_in x the wrist of the outline on the side away from the
            # light (the far side's shadow band); the hollow by the thumb's root lies toward the light: it goes
            r_in = L["speck_in"] * m["wrist"] * SS
            deep = ~_smear(~H, lxy[0], lxy[1], r_in) & (fid <= 1)      # palm and thumb (its root fills the hollow)
            spk = free & deep & (np.abs(img[..., :3] - sh).sum(-1) < 1)
            img[spk, :3] = lit
            spk |= shadow_specks(img, free, sh, isline)
            img[spk, :3] = lit
            if dbg is not None:
                dbg["speck"] = spk
        img[lines, :3] = sh * (1 - L["fing_mix"]) + line * L["fing_mix"]
        if dbg is not None:
            dbg.update(finger=lines, band=band, gap=gap if gap is not None else np.zeros_like(H))
        return []
    segs = notch_lines(H, along, t, m, L, with_apex=True)
    fl = np.zeros_like(H); tl = np.zeros_like(H); band = np.zeros_like(H)
    for (p0, p1, p2, dirn, apex) in segs:
        d_ss = np.array(dirn) * SS                          # one paint px along the line, SS grid
        reach = np.linalg.norm(np.subtract(p1, apex)) / SS  # apex -> knuckles, paint px
        l0 = apex + d_ss * min(L["tip_line"], reach) if L.get("tip_line") else p0
        fl |= _segment(H.shape, l0, p1)
        tl |= _segment(H.shape, p1, p2)
        side = _perp(dirn)
        side = side if side @ lxy > 0 else -side           # the shadowed finger side lies toward the light of the line
        if L.get("tip_band"):
            b0 = min(L["tip_band"], reach); b1 = min(2 * L["tip_band"], reach)
            for i in range(1, 4):                            # tapering in from b0 to b1, then full width
                q = apex + d_ss * (b0 + (b1 - b0) * (i - 1) / 3)
                band |= _smear(_segment(H.shape, q, apex + d_ss * b1), side[0], side[1], far * i / 3)
            band |= _smear(_segment(H.shape, apex + d_ss * b1, p1), side[0], side[1], far)
        else:
            band |= _smear(_segment(H.shape, p0, p1), side[0], side[1], far)
    lines = _dil(fl, max(0.0, w / 2 - 0.5)) & body
    tl = _dil(tl, max(0.0, w / 4 - 0.5)) & body & ~lines
    band &= body & ~lines
    img[band, :3] = sh
    img[tl, :3] = img[tl, :3] * (1 - L["tendon_mix"]) + (sh * 0.4 + line * 0.6) * L["tendon_mix"]
    img[lines, :3] = sh * (1 - L["fing_mix"]) + line * L["fing_mix"]
    if dbg is not None:
        dbg.update(notch=lines, tendon=tl, band=band, gap=gap if gap is not None else np.zeros_like(H))
    return segs


def _segment(shape, p, q):
    """A 1 px line from p to q (SS grid px, (x, y)) as a bool mask."""
    out = np.zeros(shape, bool)
    n = int(np.ceil(np.linalg.norm(np.subtract(q, p)))) + 1
    xs = np.round(np.linspace(p[0], q[0], n)).astype(int); ys = np.round(np.linspace(p[1], q[1], n)).astype(int)
    ok = (xs >= 0) & (ys >= 0) & (xs < shape[1]) & (ys < shape[0])
    out[ys[ok], xs[ok]] = True
    return out


def _components(mask):
    """4-connected components of a (small) bool mask: a list of (N, 2) arrays of (x, y)."""
    left = set(map(tuple, np.argwhere(mask)[:, ::-1].tolist()))
    comps = []
    while left:
        stack = [left.pop()]; comp = []
        while stack:
            x, y = stack.pop(); comp.append((x, y))
            for nb in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if nb in left:
                    left.remove(nb); stack.append(nb)
        comps.append(np.array(comp, float))
    return comps


def shadow_specks(img, body, sh, anchor):
    """Pass 6b: the shadow-coloured patches of a toon image (SS grid, within `body`) that touch nothing in `anchor`:
    shadow islands in the middle of a lit surface (the blot in the hollow of the far hand's palm / back). _look5b passes
    body without the finger lines and their bands (they stay) and the outline as the anchor, so the shadow along the far
    side of the hand stays. Returns their mask (SS grid)."""
    S = body & (np.abs(img[..., :3] - sh).sum(-1) < 1)
    if not S.any():
        return S
    small = S[::SS, ::SS]
    near = _dil(anchor, 1.5 * SS)[::SS, ::SS]
    drop = np.zeros_like(small)
    for c in _components(small):
        xi, yi = c[:, 0].astype(int), c[:, 1].astype(int)
        if not near[yi, xi].any():
            drop[yi, xi] = True
    big = np.repeat(np.repeat(drop, SS, 0), SS, 1)[:S.shape[0], :S.shape[1]]
    return _dil(big, SS) & S


def finger_lines(H, NH, ZH, fid, gap=None, dot=0.8, step=0.02, min_px=3.0, palm=False, ff=False):
    """Pass 6: the seed pixels (SS grid) of the lines between fingers, from the render's finger ids (passes()["f"]):
    two hand pixels SS/2 apart with different ids (a finger and the next one, or a finger and the palm) where the
    surface really breaks: the normals turn (cos < dot), the depth steps (> step), or one of them is a closed gap
    (close_gaps). The farther pixel of the pair is marked, so the nearer finger keeps its full shape. Where two fingers'
    ids meet on a smooth surface (the web between them, the knuckles' row) there is no line, so a line stops where the
    gap stops, and it can never run across a finger: it is always on an id boundary. Pieces under min_px paint px go."""
    k = max(1, SS // 2)
    gap = np.zeros_like(H) if gap is None else gap
    out = np.zeros_like(H)
    for ax in (0, 1):
        sl_a = [slice(None)] * 2; sl_b = [slice(None)] * 2
        sl_a[ax] = slice(0, -k); sl_b[ax] = slice(k, None)
        a, b = tuple(sl_a), tuple(sl_b)
        pair = H[a] & H[b] & (fid[a] != fid[b])
        if not palm:                                        # no palm | finger lines (the thumb keeps its own)
            pair &= ~(((fid[a] == 0) & (fid[b] >= 2)) | ((fid[b] == 0) & (fid[a] >= 2)))
        brk = ((NH[a] * NH[b]).sum(-1) < dot) | (np.abs(ZH[a] - ZH[b]) > step) | gap[a] | gap[b]
        if ff:                                              # pass 6b: two of the four fingers meet: always a line
            brk |= (fid[a] >= 2) & (fid[b] >= 2)
        hit = pair & brk
        far_a = ZH[a] >= ZH[b]
        out[a] |= hit & far_a
        out[b] |= hit & ~far_a
    if min_px > 0 and out.any():
        small = _dil(out, 1)[::SS, ::SS] & H[::SS, ::SS]
        keep = np.zeros_like(small)
        for c in _components(small):
            ext = np.ptp(c, 0).max() + 1
            if ext >= min_px:
                keep[c[:, 1].astype(int), c[:, 0].astype(int)] = True
        big = np.repeat(np.repeat(keep, SS, 0), SS, 1)[:H.shape[0], :H.shape[1]]
        out &= _dil(big, SS)
    return out


TONES7 = ("dark", "shadow", "mid", "lit", "hl")


def palm_lines(H, NH, ZH, fid, dot, step):
    """Pass 7: the finger | palm seeds (SS grid) where the surface really breaks (normals turn below `dot` or the depth
    steps over `step`); the farther pixel is marked, so the finger in front keeps its shape and the line lies on the
    palm / back of the hand beside it."""
    k = max(1, SS // 2)
    out = np.zeros_like(H)
    for ax in (0, 1):
        sl_a = [slice(None)] * 2; sl_b = [slice(None)] * 2
        sl_a[ax] = slice(0, -k); sl_b[ax] = slice(k, None)
        a, b = tuple(sl_a), tuple(sl_b)
        pair = H[a] & H[b] & (((fid[a] == 0) & (fid[b] >= 2)) | ((fid[b] == 0) & (fid[a] >= 2)))
        brk = ((NH[a] * NH[b]).sum(-1) < dot) | (np.abs(ZH[a] - ZH[b]) > step)
        hit = pair & brk
        far_a = ZH[a] >= ZH[b]
        out[a] |= hit & far_a
        out[b] |= hit & ~far_a
    return out


def line_runons(seeds, H, fid, along, t, ext_ss, w_ss):
    """Pass 7: each finger | finger line (seed components, SS grid) run on past its knuckle-side end (the end nearest the
    wrist) by ext_ss along the line's own direction bent toward the wrist, onto the palm / back of the hand only
    (fid 0), tapering from w_ss to nothing. Only ends that reach the palm get one. Returns the run-on mask (SS grid)."""
    out = np.zeros_like(H)
    if ext_ss <= 0 or not seeds.any():
        return out
    small = _dil(seeds, 1)[::SS, ::SS]
    al = along[::SS, ::SS]
    palm = (fid == 0) & H
    palm_s = _dil(palm, SS * 1.5)[::SS, ::SS]
    t = np.asarray(t, float)
    for c in _components(small):
        if len(c) < 3:
            continue
        xi, yi = c[:, 0].astype(int), c[:, 1].astype(int)
        e = c[np.argmin(al[yi, xi])]
        if not palm_s[int(e[1]), int(e[0])]:
            continue
        near = c[np.linalg.norm(c - e, axis=1) < 6]
        dirn = _unit(e - near.mean(0)) if len(near) > 1 and np.linalg.norm(e - near.mean(0)) > 0.5 else -t
        dirn = _unit(0.5 * dirn + 0.5 * (-t))
        e_ss = (e + 0.5) * SS - 0.5
        n = 4
        for i in range(n):                              # tapering pieces
            p = e_ss + dirn * ext_ss * i / n; q = e_ss + dirn * ext_ss * (i + 1) / n
            r = max(0.0, w_ss / 2 * (1 - i / n) - 0.5)
            out |= _dil(_segment(H.shape, p, q), r)
    return out & palm


def _median_idx(idx, body, size):
    """The tone index's median over size x size paint px (SS grid in, SS grid out), inside `body`: slivers and specks
    thinner than about size / 2 go to the tones round them (the index is ordered, so the median keeps the ramp)."""
    if size <= 1:
        return idx
    v = idx.astype(np.float32).copy()
    _fill_from(v, body, ~body, 3 * SS)
    small = v[::SS, ::SS]
    im = Image.fromarray(np.clip(small * 50, 0, 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(int(size)))
    med = np.round(np.asarray(im).astype(np.float32) / 50).astype(idx.dtype)
    big = np.repeat(np.repeat(med, SS, 0), SS, 1)[:idx.shape[0], :idx.shape[1]]
    return np.where(body, big, idx)


def mid_blotches(idx, H, body, fid, lines, m, L):
    """Pass 7b: the mid-tone (idx 2) islands on the palm / back of the hand (fid <= 1) that touch neither an inner line
    (grown l7_blotch_px) nor the hand's shadow side (within speck_in x the wrist of the outline away from LIGHT) go to
    lit (3): the blotches the form shading left in the middle of a lit back of the hand. Returns the new index."""
    lxy = _unit([LIGHT[0], -LIGHT[1]])
    shade_side = _smear(~H, lxy[0], lxy[1], L["speck_in"] * m["wrist"] * SS) & H
    anchor = _dil(lines, L["l7_blotch_px"] * SS) | shade_side
    mid = body & (idx == 2) & (fid <= 1)
    if L.get("l7_blotch_band"):                         # mid only as a band along the lines and the shadow side
        return np.where(mid & ~anchor, 3, idx)
    small = mid[::SS, ::SS]
    near = anchor[::SS, ::SS]
    drop = np.zeros_like(small)
    for c in _components(small):
        xi, yi = c[:, 0].astype(int), c[:, 1].astype(int)
        if not near[yi, xi].any():
            drop[yi, xi] = True
    big = np.repeat(np.repeat(drop, SS, 0), SS, 1)[:H.shape[0], :H.shape[1]]
    return np.where(_dil(big, SS) & mid, 3, idx)


def _look7(img, H, NH, ZH, along, F, m, cols, L, gap, fid, D=None, K=None, dbg=None):
    """Pass 7 (LOOK7) on a toon image (in place, SS grid; _shade has drawn the fill, the details and the outline): the
    fill redone in up to five tones (TONES7 in cols, missing ones fall to the next), the details redrawn, then the inner
    lines (finger_lines + palm_lines + run-ons) in the line colour."""
    line = np.array(cols["line"], np.float32)
    have = set(cols.get("tones", cols))                # hand_walk.tones7 says which tones are real
    ramp = []
    for i, k in enumerate(TONES7):                     # a missing tone takes the nearest one toward lit
        order = TONES7[i:] if i < 3 else TONES7[i::-1]
        kk = next((x for x in order if x in have), "lit")
        ramp.append(np.array(cols[kk], np.float32))
    ramp = np.stack(ramp)
    d = NH @ (LIGHT / np.linalg.norm(LIGHT))
    isline = (np.abs(img[..., :3] - line).sum(-1) < 1) & H
    body = H & ~isline
    finger = fid >= 1
    if gap is None:
        gap = np.zeros_like(H)
    sc = line_scale(m, L)
    # --- the fill
    th_hl, th_lit, th_mid = L["l7_th"]
    if cols.get("share") and body.any():               # pass 7b far hands: the own hand's lit / mid shares of the fill
        f_lit = cols["share"].get("lit", 0.5); f_mid = cols["share"].get("mid", 0.0)
        dq = d[body & (fid <= 1)] if (body & (fid <= 1)).any() else d[body]
        th_lit = float(np.quantile(dq, float(np.clip(1 - f_lit, 0, 1))))
        th_mid = float(np.quantile(dq, float(np.clip(1 - f_lit - f_mid, 0, 1))))
        th_hl = max(th_hl, th_lit)
    if L.get("l7_form", True):
        idx = np.where(d > th_lit, 3, np.where(d > th_mid, 2, 1)).astype(np.int16)
        if "hl" in have:
            idx[d > th_hl] = 4
        under = np.zeros_like(H)
        under |= finger & (d < L["l7_fing_th"]) & (idx >= 2)        # the finger's shadow side
        under |= finger & (NH[..., 2] < L["l7_under_nz"])           # turning away (the tips, the curled-under sides)
        if L.get("l7_palmar") and D is not None:
            under |= finger & (D[..., 2] > 0.3) & (D[..., 2] > D[..., 1])
        idx = np.where(under, np.maximum(idx - 1, 1), idx)
    else:                                                           # the 6b fill: lit / shadow (and hl) by d
        idx = np.where(d > L.get("shade_th", 0.22), 3, 1).astype(np.int16)
        idx[d > 0.86] = 4 if "hl" in have else 3
    if L.get("speck"):                                  # as 6b: no shadow islands on the palm / back of the hand
        lxy = _unit([LIGHT[0], -LIGHT[1]])
        deep = ~_smear(~H, lxy[0], lxy[1], L["speck_in"] * m["wrist"] * SS) & (fid <= 1) & body
        idx = np.where(deep & (idx <= 1), 3, idx)
        small = (body & (idx <= 2) & (fid <= 1))[::SS, ::SS]    # mid and shadow together (else a mid ring stays)
        near = _dil(~body & H, 1.5 * SS)[::SS, ::SS]
        drop = np.zeros_like(small)
        for c in _components(small):
            xi, yi = c[:, 0].astype(int), c[:, 1].astype(int)
            if not near[yi, xi].any():
                drop[yi, xi] = True
        big = np.repeat(np.repeat(drop, SS, 0), SS, 1)[:H.shape[0], :H.shape[1]]
        idx = np.where(_dil(big, SS) & body & (idx <= 2) & (fid <= 1), 3, idx)
    idx[gap & body] = 1
    idx = _median_idx(idx, body, L.get("l7_median", 0))
    # --- the lines' seeds
    seeds = finger_lines(H, NH, ZH, fid, gap, L["fid_dot"], L["fid_step"], L["fid_min"], False, ff=True)
    pl = np.zeros_like(H)
    if L.get("l7_lines", True):
        pl = palm_lines(H, NH, ZH, fid, L["l7_palm_dot"], L["l7_palm_step"]) & ~_dil(seeds, SS)
    w = max(L["l7_line_min"], L["l7_line_px"] * sc) * SS if L.get("l7_lines", True) else L["fing_px"] * SS * sc
    ff = seeds & (fid >= 2)
    run = line_runons(ff, H, fid, along, F["t"], L["l7_ext_px"] * SS, w) if L.get("l7_lines", True) else np.zeros_like(H)
    allseed = seeds | pl
    lines = (_dil(allseed, max(0.0, w / 2 - 0.5)) | run) & body
    if L.get("l7_blotch"):                              # pass 7b: mid islands on the palm / back of the hand go to lit
        idx = mid_blotches(idx, H, body, fid, lines, m, L)
    # --- contact shadow: on the farther surface (the seed's own id) along every line, and in the closed gaps
    if L.get("l7_contact", True):
        dk = np.zeros_like(H); shb = np.zeros_like(H)
        r1 = w / 2 + L["l7_dark_px"] * SS * max(sc, 0.75)
        r2 = w / 2 + L["l7_shadow_px"] * SS * max(sc, 0.75)
        for i in np.unique(fid[allseed]):
            s_i = allseed & (fid == i)
            dk |= _dil(s_i, r1) & (fid == i)
            shb |= _dil(s_i, r2) & (fid == i)
        dk |= gap
        dk &= body; shb &= body
        idx = np.where(shb, np.minimum(idx, 1), idx)
        idx = np.where(dk, 0, idx)
    else:                                                           # the 6b band: shadow along the finger lines
        band = np.zeros_like(H)
        far = L["far_px"] * SS * sc
        for i in np.unique(fid[seeds]):
            band |= _dil(seeds & (fid == i), far) & (fid == i)
        idx = np.where(band & body, np.minimum(idx, 1), idx)
    img[body, :3] = ramp[idx[body]]
    if K is not None or D is not None:                              # the nails and creases again, over the new fill
        tmp = img.copy()
        c2 = dict(cols); c2.setdefault("hl", cols["lit"])
        _details(tmp, H, d, c2, D if L.get("l7_creases", True) else None, K, max(1.0, 0.55 * max(1.5, INNER_LW * m["lw"] * SS)))
        img[body, :3] = tmp[body, :3]
    img[lines, :3] = line if L.get("l7_lines", True) else (np.array(cols["shadow"], np.float32) * (1 - L["fing_mix"])
                                                           + line * L["fing_mix"])
    if dbg is not None:
        dbg.update(finger=lines & ~run, runon=run, palmline=_dil(pl, max(0.0, w / 2 - 0.5)) & body, tone=idx,
                   gap=gap)
    return idx


def notch_lines(H, along, t, m, L, with_apex=False):
    """The finger separation lines (SS grid px): [(p0, p1, p2, dirn)]: from the notch's mouth p0 through its apex to
    the knuckles p1, then on (the tendon) to p2. A notch is a part of a closing of the silhouette (notch_px wide) past
    the knuckles that opens toward the fingertips (its apex toward the wrist); the thumb's crotch is too far back or
    opens sideways. with_apex (pass 5c): each tuple gets the apex (SS grid px) as a fifth item."""
    k = SS
    small = H[::k, ::k]
    r = L["notch_px"] / 2
    notch = _closing(small, r) & ~small
    al = along[::k, ::k]
    kn = L["knuckle"] * m["own_l"]
    out = []
    for c in _components(notch & (al > kn - 0.1 * m["own_l"])):
        if len(c) < 3:
            continue
        a = al[c[:, 1].astype(int), c[:, 0].astype(int)]
        apex = c[np.argmin(a)]; cen = c.mean(0)
        dirn = _unit(apex - cen)
        if np.linalg.norm(apex - cen) < 1.0 or dirn @ (-t) < 0.55:
            continue
        a0 = a.min()
        s1 = max(0.0, (a0 - kn) / max(0.3, -(dirn @ t)))
        s2 = s1 + L["tendon"] * m["own_l"]
        to_ss = lambda p: (np.asarray(p) + 0.5) * k - 0.5
        out.append((to_ss(cen), to_ss(apex + dirn * s1), to_ss(apex + dirn * s2), dirn) + ((to_ss(apex),) if with_apex else ()))
    return out


# ----------------------------------------------------------------------------- pass 8: the drawn silhouette
_DIRS8 = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))     # E SE S SW W NW N NE (y down)
_DIDX8 = {d: i for i, d in enumerate(_DIRS8)}


def _outside(mask):
    """The background pixels connected to the image border (bool), by a flood fill of the padded mask."""
    im = Image.fromarray(np.pad(~mask, 1, constant_values=True).astype(np.uint8) * 255).copy()
    ImageDraw.floodfill(im, (0, 0), 128)
    return (np.asarray(im) == 128)[1:-1, 1:-1]


def trace_outline(mask):
    """The outer boundary of the component of `mask` that holds its first pixel (row-major): (N, 2) float pixel
    centres (x, y) in order (Moore-neighbour tracing)."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return np.zeros((0, 2))
    h, w = mask.shape
    i = int(np.argmin(ys * w + xs))
    start = (int(xs[i]), int(ys[i]))
    c, b = start, 4                                     # entered from the west (the row-major first pixel's west is empty)
    out = [start]
    first = None
    for _ in range(8 * mask.size):
        nxt = None
        for k in range(1, 9):
            d = (b + k) % 8
            q = (c[0] + _DIRS8[d][0], c[1] + _DIRS8[d][1])
            if 0 <= q[0] < w and 0 <= q[1] < h and mask[q[1], q[0]]:
                pd = _DIRS8[(b + k - 1) % 8]
                prev = (c[0] + pd[0], c[1] + pd[1])
                nxt = (q, _DIDX8[(prev[0] - q[0], prev[1] - q[1])])
                break
        if nxt is None:                                 # a single pixel
            break
        if c == start and first is not None and nxt[0] == first:
            break
        if c == start and first is None:
            first = nxt[0]
        c, b = nxt
        out.append(c)
    return np.array(out[:-1] if len(out) > 1 and out[-1] == start else out, float)


def douglas_peucker(pts, tol):
    """The kept indices of a closed polyline (N, 2) simplified to within tol px (Douglas-Peucker)."""
    n = len(pts)
    if n < 4:
        return list(range(n))
    i1 = int(np.argmax(np.linalg.norm(pts - pts[0], axis=1)))
    P = np.vstack([pts, pts[:1]])
    keep = {0, i1, n}
    stack = [(0, i1), (i1, n)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        p, q = P[a], P[b]
        seg = P[a + 1:b]
        v = q - p
        L = np.linalg.norm(v)
        d = (np.abs(v[0] * (seg[:, 1] - p[1]) - v[1] * (seg[:, 0] - p[0])) / L if L > 1e-9
             else np.linalg.norm(seg - p, axis=1))
        j = int(np.argmax(d))
        if d[j] > tol:
            keep.add(a + 1 + j)
            stack += [(a, a + 1 + j), (a + 1 + j, b)]
    return sorted(k for k in keep if k < n)


def _poly_fill(shape, pts):
    im = Image.new("1", (shape[1], shape[0]), 0)
    if len(pts) >= 3:
        ImageDraw.Draw(im).polygon([tuple(p) for p in pts.tolist()], fill=1, outline=1)
    return np.asarray(im).astype(bool)


def simplify_mask(H, tol):
    """Pass 8 (l8_simplify): the mask's outline (and its holes' outlines) as Douglas-Peucker polygons within tol px,
    refilled: finger sides become straight segments with a corner at each bend. Other pieces of H stay as they are."""
    pts = trace_outline(H)
    if len(pts) < 8:
        return H
    poly = pts[douglas_peucker(pts, tol)]
    out = _poly_fill(H.shape, poly)
    reach = _dil(out, tol + 2)
    out |= H & ~reach                                   # pieces apart from the main one
    holes = ~H & ~_outside(H) & out
    small = holes[::SS, ::SS]
    if small.any():
        for c in _components(small):
            if len(c) < 2:
                continue
            hm = np.zeros_like(small); hm[c[:, 1].astype(int), c[:, 0].astype(int)] = True
            hb = _dil(np.repeat(np.repeat(hm, SS, 0), SS, 1)[:H.shape[0], :H.shape[1]], SS) & holes
            hp_ = trace_outline(hb) if hb.any() else np.zeros((0, 2))
            if len(hp_) >= 4:
                out &= ~_poly_fill(H.shape, hp_[douglas_peucker(hp_, tol)])
    return out


def _finger_frame(P, palm_c):
    """A finger's pixel set P ((N, 2) x, y) -> (centre, unit axis from the knuckle toward the tip, unit across)."""
    c0 = P.mean(0)
    w, V = np.linalg.eigh(np.cov((P - c0).T))
    ax = V[:, np.argmax(w)]
    s = (P - c0) @ ax
    if palm_c is not None and np.linalg.norm(P[np.argmax(s)] - palm_c) < np.linalg.norm(P[np.argmin(s)] - palm_c):
        ax = -ax
    return c0, ax, np.array([-ax[1], ax[0]])


def taper_fingers(H, fid, k_tip, point=0.0, point_len=0.2, ids=(2, 3, 4, 5)):
    """Pass 8 (l8_taper): the pixels (SS grid) to take off each finger so it narrows from 0 at its knuckle end to k_tip
    (share of its half-width) at its tip, plus up to `point` more over the last point_len of its length; per slice
    across the finger's axis, only a side whose edge faces the background or another finger gives (a side against the
    palm stays, else the palm would show a gap)."""
    rm = np.zeros_like(H)
    palm = H & (fid == 0)
    palm_c = np.argwhere(palm)[:, ::-1].mean(0) if palm.any() else None
    h, w = H.shape
    step = 2 * SS
    for i in ids:
        ys, xs = np.nonzero(H & (fid == i))
        if len(xs) < 40 * SS:
            continue
        P = np.stack([xs, ys], 1).astype(float)
        c0, ax, cr = _finger_frame(P, palm_c)
        s = (P - c0) @ ax; c = (P - c0) @ cr
        s0, s1 = s.min(), s.max()
        u = (s - s0) / max(1e-6, s1 - s0)
        k = k_tip * u + point * np.clip((u - (1 - point_len)) / max(1e-6, point_len), 0, 1) ** 2
        bins = np.floor((s - s0) / step).astype(int)
        for bi in np.unique(bins):
            sel = bins == bi
            lo, hi = c[sel].min(), c[sel].max()
            mid, half = (lo + hi) / 2, (hi - lo) / 2
            if half < SS:
                continue
            for side, edge in ((1, hi), (-1, lo)):
                sm = s[sel].mean()
                q = c0 + ax * sm + cr * (edge + side * 1.5 * SS)
                qx, qy = int(round(q[0])), int(round(q[1]))
                if 0 <= qx < w and 0 <= qy < h and H[qy, qx] and fid[qy, qx] in (0,):
                    continue                            # against the palm: this side stays
                on = sel & ((c - mid) * side > 0) & (np.abs(c - mid) > half * (1 - k))
                rm[ys[on], xs[on]] = True
    return rm


def deepen_gaps(H, fid, along, m, px, w_px, kn=0.42):
    """Pass 8 (l8_deepen): the pixels (SS grid) to carve so each gap between two neighbouring fingers runs px paint px
    farther toward the knuckle along their id boundary, w_px wide at the old apex narrowing to nothing."""
    rm = np.zeros_like(H)
    bg = _dil(~H, 1.5 * SS)
    for i, j in ((2, 3), (3, 4), (4, 5)):
        fi, fj = H & (fid == i), H & (fid == j)
        Bd = (fi & _dil(fj, SS)) | (fj & _dil(fi, SS))
        Bd &= along > 0.8 * kn * m["own_l"]
        mouth = Bd & bg
        if not mouth.any():
            continue
        a0 = float(along[mouth].min())
        n = 4
        for t in range(n):                              # tapering bands from the apex toward the knuckle
            lo_a, hi_a = a0 - px * (t + 1) / n, a0 - px * t / n + (1.0 if t == 0 else 0.0)
            seg = Bd & (along >= lo_a) & (along <= hi_a)
            r = max(0.0, w_px * SS / 2 * (1 - t / n) - 0.5)
            rm |= _dil(seg, r) & (fi | fj)
    return rm


def round_tips(H, fid, along, m, k, kn=0.42, ids=(2, 3, 4, 5)):
    """Pass 8b (l8_round): the pixels (SS grid) to take off each of the four fingers past the knuckles so its convex
    corners (the tip above all) are round with a radius of k x its half-width (area / length along its axis): a
    morphological opening of that finger alone, removing only pixels near the background (not where it touches the
    palm or another finger). k about 0.8: a nearly half-round tip; a finger is never opened away (radius < half-width)."""
    rm = np.zeros_like(H)
    palm = H & (fid == 0)
    palm_c = np.argwhere(palm)[:, ::-1].mean(0) if palm.any() else None
    zone = (along > kn * m["own_l"])
    for i in ids:
        Fi = H & (fid == i)
        ys, xs = np.nonzero(Fi)
        if len(xs) < 40 * SS:
            continue
        P = np.stack([xs, ys], 1).astype(float)
        c0, ax, _ = _finger_frame(P, palm_c)
        s = (P - c0) @ ax
        half = len(xs) / max(1.0, s.max() - s.min()) / 2
        r = min(k, 0.9) * half
        if r < 1.5:
            continue
        y0, x0 = max(0, ys.min() - 2), max(0, xs.min() - 2)
        y1, x1 = ys.max() + 3, xs.max() + 3
        sub = Fi[y0:y1, x0:x1]
        opened = _dil(_ero(sub, r), r)
        near_bg = _dil(~H[y0:y1, x0:x1], r)
        rm[y0:y1, x0:x1] |= sub & ~opened & near_bg & zone[y0:y1, x0:x1]
    return rm


def drawn_pre(H, fid, along, m, L, dbg=None):
    """Pass 8: the drawn-silhouette edits before close_gaps (deepened gaps, tapered fingers), removals only; pixels a
    removal would leave enclosed (not reaching the background) stay. Returns the new H."""
    rm = np.zeros_like(H)
    if L.get("l8_deepen", 0) > 0:
        rm |= deepen_gaps(H, fid, along, m, L["l8_deepen"], L.get("l8_deepen_w", 1.5), L.get("knuckle", 0.42))
    if L.get("l8_taper", 0) > 0 or L.get("l8_point", 0) > 0:
        rm |= taper_fingers(H, fid, L.get("l8_taper", 0.0), L.get("l8_point", 0.0), L.get("l8_point_len", 0.2))
    H2 = H & ~rm
    if L.get("l8_round", 0) > 0:                        # pass 8b: round the (tapered) tips last
        H2 &= ~round_tips(H2, fid, along, m, L["l8_round"], L.get("knuckle", 0.42))
    H2 |= H & ~_outside(H2)                             # enclosed: back
    if dbg is not None:
        dbg["l8_removed"] = H & ~H2
    return H2


def toon(B, view, arm, m, R, F, cols=None, details=True, wrist_blend=False, keep=None, inner=INNER_LW, valley=VALLEY,
         look5b=None, dbg=None):
    """One hand's layers on the paint canvas (RGBA uint8 each): hand (whole), and for a grip: under, weapon, fingers
    (draw under < weapon < fingers; fingers = the hand minus where it is behind the weapon).
    keep (pass 4): a canvas bool mask of where the hand may show (the hand side of the forearm's cut, and under the
    forearm); the stub is then shaded longer and clipped after shading, so it has no outline across its end.
    inner: the inner lines' width x the silhouette's; valley: the groove-line threshold (0 = off, see `valleys`).
    look5b (pass 5b): None = off, else LOOK5B overrides ({} = LOOK5B): close_gaps before shading, _look5b after."""
    cols = cols or m
    res = R["info"]["res"]
    masks = [R["hand"][0]] + ([R["cyl"][0]] if "cyl" in R else [])
    pts = np.concatenate([np.argwhere(mk)[:, ::-1] for mk in masks])
    lo, hi = pts.min(0), pts.max(0)
    corners = to_canvas(F, np.array([[lo[0], lo[1]], [hi[0], lo[1]], [lo[0], hi[1]], [hi[0], hi[1]]], float))
    x0, y0 = np.floor(corners.min(0)).astype(int) - 6
    x1, y1 = np.ceil(corners.max(0)).astype(int) + 6
    box = (x0, y0, x1, y1)
    lw_ss = m["lw"] * SS; in_ss = max(1.5, inner * m["lw"] * SS)
    H, NH, ZH = _sample(F, box, list(R["hand"]), res)
    # clip the wrist stub a little above the wrist (the forearm is drawn over the hand anyway)
    gx, gy = np.meshgrid(x0 + (np.arange((x1 - x0) * SS) + 0.5) / SS, y0 + (np.arange((y1 - y0) * SS) + 0.5) / SS)
    along = (gx - F["end"][0]) * F["t"][0] + (gy - F["end"][1]) * F["t"][1]
    H = H & (along > -(0.6 if keep is None else 1.2) * m["wrist"])
    D = K = None
    if details and "d" in R:
        D, K = _sample(F, box, [R["d"], R["k"]], res)
    L5 = fid = None
    if look5b is not None and look5b is not False:
        L5 = dict(LOOK5B, **look5b) if isinstance(look5b, dict) else LOOK5B
        L5 = {k: (v.get(B["build"], v["*"]) if k.startswith("l8_") and isinstance(v, dict) and "*" in v else v)
              for k, v in L5.items()}                   # pass 8b: l8_* values may be per build ({"<build>": v, "*": v})
        H0 = H
        if L5.get("l8") and "f" in R:                       # pass 8: deepened gaps, tapered fingers (removals)
            fid0, = _sample(F, box, [R["f"]], res)
            H = drawn_pre(H, fid0, along, m, L5, dbg)
        H, NH, ZH, gap = close_gaps(H, NH, ZH, along, F, m, L5)
        if D is not None:
            for arr in (D, K):
                _fill_from(arr, H & ~gap, gap, 2 * L5["gap_px"] * SS)
        if L5.get("fid") and "f" in R:
            fid, = _sample(F, box, [R["f"]], res)
            _fill_from(fid, H & ~gap, gap, 2 * L5["gap_px"] * SS + 2)
        if L5.get("l8") and L5.get("l8_simplify", 0) > 0:  # pass 8: the outline as straight segments
            H2 = simplify_mask(H, L5["l8_simplify"] * SS)
            add = H2 & ~H
            if add.any():
                ZH = np.where(H, ZH, 0.0)
                for arr in [NH, ZH] + [a for a in (D, K, fid) if a is not None]:
                    _fill_from(arr, H, add, 4 * L5["l8_simplify"] * SS + 4)
            gap = gap & H2
            H = H2
        if L5.get("l8"):                                    # pass 8: no new holes (a tapered finger side enclosed)
            new = ~H & ~_outside(_dil(H, 2)) & _outside(H0)       # (grown: a hole leaking out diagonally counts)
            if new.any():
                ZH = np.where(H, ZH, 0.0)
                for arr in [NH, ZH] + [a for a in (D, K, fid) if a is not None]:
                    _fill_from(arr, H, new, 8 * SS)
                H = H | new
        in_ss = max(1.5, in_ss * line_scale(m, L5))         # pass 5c: thinner inner lines on a thinner hand
    no_inner = np.zeros_like(H) if fid is not None else None   # pass 6: finger_lines replace them
    layers = {"hand": _shade(H, NH, ZH, cols, lw_ss, in_ss, D=D, K=K, valley=valley, dbg=dbg, inner_mask=no_inner)}
    if L5 is not None and L5.get("look7") and fid is not None:     # pass 7
        _look7(layers["hand"], H, NH, ZH, along, F, m, cols, L5, gap, fid, D=D, K=K, dbg=dbg)
    elif L5 is not None:
        _look5b(layers["hand"], H, NH, ZH, along, F, m, cols, L5, gap, dbg=dbg, fid=fid)
    if dbg is not None:
        dbg.update(H=H, box=box, final=layers["hand"].copy(), fid=fid)
    if wrist_blend:
        _wrist_blend(layers["hand"], H, B["parts"][view].get(f"{arm}.lower"), gx, gy, along, F, m, cols)
    if keep is not None:
        kx = np.clip(np.floor(gx).astype(int), 0, keep.shape[1] - 1)
        ky = np.clip(np.floor(gy).astype(int), 0, keep.shape[0] - 1)
        cut = ~(keep[ky, kx] & (along > -0.6 * m["wrist"]))
        layers["hand"][cut, 3] = 0
        H = H & ~cut
    if "cyl" in R:
        C, NC, ZC = _sample(F, box, list(R["cyl"]), res)
        if "wid" in R:
            ids, = _sample(F, box, [R["wid"]], res)
            layers["weapon"] = _shade_ids(C, NC, ZC, ids, cols["line"], lw_ss, in_ss)
        else:
            layers["weapon"] = _shade(C, NC, ZC, dict(WEAPON, line=cols["line"]), lw_ss, in_ss)
        _, _, front = split_layers(H, ZH, C, ZC)
        fing = layers["hand"].copy(); fing[~front, 3] = 0
        layers["under"], layers["fingers"] = layers["hand"], fing
    out = {}
    for k, im in layers.items():
        small = Image.fromarray(im.clip(0, 255).astype(np.uint8)).resize((x1 - x0, y1 - y0), Image.BOX)
        cv = Image.new("RGBA", (rig.N, rig.N)); cv.paste(small, (int(x0), int(y0)))
        out[k] = np.asarray(cv)
    if "cyl" in R:
        cv = Image.new("RGBA", (rig.N, rig.N))
        for k in ("under", "weapon", "fingers"):
            cv.alpha_composite(Image.fromarray(out[k]))
        out["held"] = np.asarray(cv)
    out["box"] = box
    return out


# ----------------------------------------------------------------------------- composites
def swap(B, view, hands):
    """The parts of a view with hand parts replaced ({part: rgba}); returns the composed rest pose (RGBA, 1152)."""
    order = B["spec"]["views"][view]["order"]
    parts = dict(B["parts"][view]); parts.update(hands)
    return np.asarray(rig.compose({n: (parts[n], None, None) for n in order}, order)), parts


def walk_frame(B, view, parts, phase=0.25):
    order = B["spec"]["views"][view]["order"]
    P = rig.pivots(B["spec"], view, parts)
    B2, pieces = pt.rig_from(pt.rig_from_spec(B["spec"], view), P); B2["rigid"] = (pieces, order)
    return pp.render(B2, view, phase)


# ----------------------------------------------------------------------------- route B
def _tile_box(c, half=112):
    c = np.round(c).astype(int)
    return (c[0] - half, c[1] - half, c[0] + half, c[1] + half)


def flux_route(B, view, comps, hand_alpha, centres, denoise, seed=7, tile=512, cache=None):
    """Route B: the four swapped hands of a view (relaxed / grip x far / near) tiled 2 x 2, one FLUX img2img with the
    figure as the reference, mask = the hands grown a little. Returns {pose: rgba composite} with the repainted colour
    inside the route-A silhouettes (the silhouette itself stays)."""
    from hdart.core import comfy
    look, who = LOOK[B["build"]]
    keys = [(p, a) for p in POSES for a in ("far", "near")]
    init = Image.new("RGB", (2 * tile, 2 * tile), (255, 255, 255)); mask = np.zeros((2 * tile, 2 * tile), np.float32)
    for i, (p, a) in enumerate(keys):
        bx = _tile_box(centres[a])
        crop = Image.new("RGBA", (bx[2] - bx[0],) * 2, (255, 255, 255, 255))
        crop.alpha_composite(Image.fromarray(comps[p]).crop(bx))
        init.paste(crop.convert("RGB").resize((tile, tile), Image.LANCZOS), ((i % 2) * tile, (i // 2) * tile))
        ha = Image.fromarray(hand_alpha[(p, a)]).crop(bx).resize((tile, tile), Image.BILINEAR)
        hm = np.asarray(ha) > 100
        hm = np.asarray(Image.fromarray((_dil(hm, 10) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4))) / 255
        mask[(i // 2) * tile:(i // 2 + 1) * tile, (i % 2) * tile:(i % 2 + 1) * tile] = hm
    prompt = (f"four close-ups of a {look} cartoon {who}'s hand, clean dark ink outline, simple cel shading in two "
              f"tones, painted in exactly the same style and colours as the reference character, plain white background")
    ref = Image.new("RGB", B["figs"][view].size, (255, 255, 255)); ref.paste(B["figs"][view], mask=B["figs"][view].split()[3])
    if cache is not None and Path(cache).exists():   # a FLUX output kept from an earlier run (GPU is shared)
        out = Image.open(cache)
    else:
        out = comfy.img2img(init, prompt, seed=seed, denoise=denoise, refs=[ref], mask=mask, prefix="hdart/a11_hands")
    out = np.asarray(out.convert("RGB").resize((2 * tile, 2 * tile), Image.LANCZOS))
    res = {p: comps[p].copy() for p in POSES}
    for i, (p, a) in enumerate(keys):
        bx = _tile_box(centres[a]); w = bx[2] - bx[0]
        t = out[(i // 2) * tile:(i // 2 + 1) * tile, (i % 2) * tile:(i % 2 + 1) * tile]
        t = np.asarray(Image.fromarray(t).resize((w, w), Image.LANCZOS))
        ha = hand_alpha[(p, a)][bx[1]:bx[3], bx[0]:bx[2]] > 0
        sub = res[p][bx[1]:bx[3], bx[0]:bx[2]]
        sub[..., :3] = np.where(ha[..., None], t, sub[..., :3])
    return res, Image.fromarray(out), init, Image.fromarray((mask * 255).astype(np.uint8))


# ----------------------------------------------------------------------------- sheets
def _on(rgba, bg=(236, 233, 228)):
    im = Image.fromarray(rgba) if isinstance(rgba, np.ndarray) else rgba
    b = Image.new("RGBA", im.size, bg + (255,)); b.alpha_composite(im.convert("RGBA")); return b.convert("RGB")


def _zoom(img, c, half, z):
    bx = _tile_box(c, half)
    return _on(np.asarray(img)).crop(bx).resize((int(2 * half * z),) * 2, Image.LANCZOS)


def _label(im, text, xy=(6, 4), fill=(20, 20, 20)):
    ImageDraw.Draw(im).multiline_text(xy, text, fill=fill, spacing=2)
    return im


def _grid(cells, cols, pad=8, bg=(250, 250, 250)):
    w = max(c.width for c in cells); h = max(c.height for c in cells); rows = (len(cells) + cols - 1) // cols
    sh = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + pad) + pad), bg)
    for i, c in enumerate(cells):
        sh.paste(c, (pad + (i % cols) * (w + pad), pad + (i // cols) * (h + pad)))
    return sh


def _figbox(rgba, pad=20):
    a = np.asarray(rgba)[..., 3] > 0; ys, xs = np.nonzero(a)
    return (xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad)


# ----------------------------------------------------------------------------- main
def route_a(B, v, raw, **tk):
    """Route A for one view from the passes in `raw`: both hands measured, fitted, toon-shaded and swapped in.
    tk: toon() options (details, wrist_blend)."""
    ms = {arm: measure(B, v, arm) for arm in ("armA", "armB")}
    near = {"armB": "near", "armA": "far"}
    hands, held, alpha, centres, nums = {p: {} for p in POSES}, {}, {}, {}, {}
    for arm, m in ms.items():
        Rr = passes(raw, f"{v}_relaxed_{m['side']}")
        F = fit(Rr, m)
        centres[near[arm]] = np.array(m["end"]) + np.array(m["t"]) * m["own_l"] * 0.45
        for p in POSES:
            R = Rr if p == "relaxed" else passes(raw, f"{v}_{p}_{m['side']}")
            L = toon(B, v, arm, m, R, F, **tk)
            hands[p][f"{arm}.hand"] = L["held"] if p == "grip" else L["hand"]
            alpha[(p, near[arm])] = L["hand"][..., 3]
            if p == "grip":
                held[arm] = L
        nums[arm] = dict({k: m[k] for k in ("side", "wrist", "length", "own_w", "own_l", "lw", "lit", "shadow", "line")},
                         near=near[arm], sa=round(F["sa"], 4), sc=round(F["sc"], 4),
                         stub_w_render=round(F["stub_w"], 1), reach_render=round(F["reach"], 1))
    comps, partsets = {}, {}
    for p in POSES:
        comps[p], partsets[p] = swap(B, v, hands[p])
    return dict(comps=comps, partsets=partsets, alpha=alpha, centres=centres, held=held, nums=nums)


def run_build(B, raw, out, flux=True, half=75, z=2.4):
    """Everything for one build: returns its numbers and the cells the extremes sheet needs."""
    nums, ext = {}, {}
    # one model, stretched: the girth-1 render fitted in 2D; then the girth that makes the 2D stretch about even
    base = {v: route_a(B, v, raw / "g1.00") for v in CAMS}
    ratio = float(np.median([n["sc"] / n["sa"] for v in CAMS for n in base[v]["nums"].values()]))
    g = round(float(np.clip(ratio, 0.8, 2.0)) * 20) / 20
    rawg = raw / f"g{g:.2f}"
    secs = render_passes(rawg, girth=g)
    nums["girth"] = dict(ratio_at_g1=round(ratio, 3), girth=g, blender_s=round(secs, 1))
    print(f"[hands] {B['build']}: across / along at girth 1 = {ratio:.2f} -> girth {g}", flush=True)
    for v in CAMS:
        RA = route_a(B, v, rawg)
        comps, partsets, alpha, centres, held = (RA[k] for k in ("comps", "partsets", "alpha", "centres", "held"))
        for arm, n in RA["nums"].items():
            nums[f"{v}.{arm}"] = dict(n, stretched_g1=dict(sa=base[v]["nums"][arm]["sa"], sc=base[v]["nums"][arm]["sc"]))
        own = np.asarray(rig.compose({n: (B["parts"][v][n], None, None) for n in B["spec"]["views"][v]["order"]},
                                     B["spec"]["views"][v]["order"]))
        # grip layers, saved for later use (under < weapon < fingers)
        (out / "layers").mkdir(parents=True, exist_ok=True)
        for arm, L in held.items():
            for k in ("under", "weapon", "fingers"):
                imageops.save(Image.fromarray(L[k]).crop(L["box"]), out / "layers" / f"{B['build']}_{v}_{arm}_{k}.png")
        bres = {}
        if flux:
            for dn in DENOISE:
                r, raw_out, init, mk = flux_route(B, v, comps, alpha, centres, dn,
                                                  cache=out / "raw" / f"{B['build']}_{v}_flux_{dn:.2f}.png")
                bres[dn] = r
                raw_out.save(out / "raw" / f"{B['build']}_{v}_flux_{dn:.2f}.png")
                if dn == DENOISE[0]:
                    init.save(out / "raw" / f"{B['build']}_{v}_flux_init.png"); mk.save(out / "raw" / f"{B['build']}_{v}_flux_mask.png")
        # sheet: rows relaxed / grip; cells own | A | B..; each cell = far over near
        cells = []
        heads = ["own (figure)", "route A (toon)"] + [f"route B (FLUX {dn})" for dn in bres]
        for p in POSES:
            cols_ = [B["figs"][v], comps[p]] + [bres[dn][p] for dn in bres]
            for i, src in enumerate(cols_):
                far, nr = _zoom(src, centres["far"], half, z), _zoom(src, centres["near"], half, z)
                cell = Image.new("RGB", (far.width, far.height * 2 + 4), (255, 255, 255))
                cell.paste(far, (0, 0)); cell.paste(nr, (0, far.height + 4))
                cells.append(_label(cell, f"{p}: {heads[i]}\nfar (top) / near"))
        top = _grid(cells, len(heads))
        fb = _figbox(B["figs"][v])
        whole = [(B["figs"][v], "figure"), (own, "own parts, rest"), (comps["relaxed"], "A relaxed, rest"),
                 (comps["grip"], "A grip, rest")]
        if bres:
            whole.append((bres[DENOISE[1]]["grip"], f"B {DENOISE[1]} grip, rest"))
        whole += [(walk_frame(B, v, B["parts"][v]), "own, walk frame"), (walk_frame(B, v, partsets["grip"]), "A grip, walk frame")]
        wc = []
        for im, lab in whole:
            imr = im if isinstance(im, Image.Image) else Image.fromarray(im)
            if imr.width != rig.N:
                imr = imr.resize((rig.N, rig.N), Image.LANCZOS)
            c = _on(imr).crop(fb); c = c.resize((300, int(300 * c.height / c.width)), Image.LANCZOS)
            wc.append(_label(c, lab))
        bottom = _grid(wc, len(wc))
        sheet = Image.new("RGB", (max(top.width, bottom.width), top.height + bottom.height + 30), (250, 250, 250))
        sheet.paste(top, (0, 0)); sheet.paste(bottom, (0, top.height + 30))
        n = nums[f"{v}.armB"]; f_ = nums[f"{v}.armA"]
        _label(sheet, f"{B['build']} {v} ({B['d'].name}) | near: wrist {n['wrist']} px, length {n['length']} px, scale along {n['sa']:.3f} "
                      f"across {n['sc']:.3f} | far: wrist {f_['wrist']}, length {f_['length']}, {f_['sa']:.3f} / {f_['sc']:.3f} | line {n['lw']} px",
               (8, top.height + 8))
        imageops.save(sheet, out / f"sheet_{B['build']}_{v}.png")
        if v == "front":
            ext = dict(own=B["figs"][v], A1=base[v]["comps"], A=comps, B=bres.get(DENOISE[1]), c=centres["near"],
                       n=nums[f"{v}.armB"], f=nums[f"{v}.armA"], g=nums["girth"])
    return nums, ext


def extremes(exts, out, half=75, z=2.4):
    cols = []
    for build, e in exts.items():
        cells = []
        for p in POSES:
            srcs = [("own", e["own"]), ("A, one model stretched", e["A1"][p]), (f"A, girth {e['g']['girth']}", e["A"][p])] + \
                ([(f"B {DENOISE[1]} (on girth)", e["B"][p])] if e["B"] else [])
            for lab, src in srcs:
                cells.append(_label(_zoom(src, e["c"], half, z), f"{build} {p}: {lab}"))
        g = _grid(cells, len(cells) // 2)
        txt = Image.new("RGB", (g.width, 60), (250, 250, 250))
        n, f = e["n"], e["f"]
        s1 = n["stretched_g1"]
        _label(txt, f"{build}, near hand (front): wrist {n['wrist']} px, hand length {n['own_l']} px (end->tip {n['length']}), "
                    f"own hand {n['own_w']} px wide, line {n['lw']} px\n"
                    f"one model (girth 1): scale along {s1['sa']:.3f}, across {s1['sc']:.3f} (across/along {s1['sc'] / s1['sa']:.2f})\n"
                    f"girth {e['g']['girth']} model: along {n['sa']:.3f}, across {n['sc']:.3f} (across/along {n['sc'] / n['sa']:.2f}); "
                    f"far hand: wrist {f['wrist']}, length {f['own_l']}", (8, 6))
        col = Image.new("RGB", (g.width, g.height + txt.height), (250, 250, 250)); col.paste(g, (0, 0)); col.paste(txt, (0, g.height))
        cols.append(col)
    sh = _grid(cols, len(cols), pad=16)
    imageops.save(sh, out / "extremes.png")


# ----------------------------------------------------------------------------- pass 2: the MakeHuman hands (MPFB)
OUT_MPFB = "work/review/2026-11-30-a11-hands-mpfb"
MPFB_POSES = ("rest", "relaxed", "fist", "grip")
GRIP_MODE = "solved"     # the build sheets' grip: the shared radius, the grip solved per variant (see hand_model.py)
VAR_COLS = dict(lit=(232, 196, 168), shadow=(196, 150, 128), hl=(246, 222, 200), line=(70, 44, 36))


def mpfb_meta():
    return json.loads((config.ROOT / "blender" / "assets" / "hands_mpfb.json").read_text(encoding="utf-8"))


def sex_of(build):
    return "female" if "female" in build else "male"


def choose_variant(meta, build, ratio):
    """The per-build girth as a choice of variant: the build's sex, and of its variants the one whose wrist width
    (across the stub, hand lengths: what the 2D fit scales by) is nearest the reference (sex.average) one x `ratio`
    (the across / along stretch the 2D fit needed for the reference). Returns (variant, the stretch still left)."""
    sex = sex_of(build)
    V = meta["variants"]
    want = V[f"{sex}.average"]["wrist_w"] * ratio
    name = min((n for n in V if n.startswith(sex + ".")), key=lambda n: abs(math.log(V[n]["wrist_w"] / want)))
    return name, want / V[name]["wrist_w"]


def _ratio(RA_by_view):
    return float(np.median([n["sc"] / n["sa"] for RA in RA_by_view.values() for n in RA["nums"].values()]))


def run_build_mpfb(B, raw, out, meta, half=75, z=2.4):
    """One build: the capsule model (girth as pass 1) and the MakeHuman hand (variant chosen by the same stretch
    test), route A, sheets per view. Returns numbers and the extremes cells."""
    nums = {}
    # capsule model, as pass 1
    base = {v: route_a(B, v, raw / "capsule" / "g1.00") for v in CAMS}
    r0 = _ratio(base)
    g = round(float(np.clip(r0, 0.8, 2.0)) * 20) / 20
    render_passes(raw / "capsule" / f"g{g:.2f}", girth=g)
    cap = {v: route_a(B, v, raw / "capsule" / f"g{g:.2f}") for v in CAMS}
    # the MakeHuman hand: the reference variant first, then the chosen one
    ref = f"{sex_of(B['build'])}.average"
    secs = render_passes(raw / "mpfb" / ref, model="mpfb", variant=ref, handle=GRIP_MODE)
    rr = _ratio({v: route_a(B, v, raw / "mpfb" / ref) for v in CAMS})
    var, left = choose_variant(meta, B["build"], rr)
    secs += render_passes(raw / "mpfb" / var, model="mpfb", variant=var, handle=GRIP_MODE)
    mp = {v: route_a(B, v, raw / "mpfb" / var) for v in CAMS}
    nums["capsule"] = dict(ratio_at_g1=round(r0, 3), girth=g)
    nums["mpfb"] = dict(ref=ref, ratio_at_ref=round(rr, 3), variant=var, stretch_left=round(left, 3),
                        ratio_after=round(_ratio(mp), 3), blender_s=round(secs, 1))
    print(f"[hands] {B['build']}: capsule girth {g}; mpfb ratio {rr:.2f} at {ref} -> {var} (left {left:.2f})", flush=True)
    ext = None
    for v in CAMS:
        comps, partsets, centres = mp[v]["comps"], mp[v]["partsets"], mp[v]["centres"]
        for arm, n in mp[v]["nums"].items():
            nums[f"{v}.{arm}"] = n
        cells, heads = [], ["own (figure)", f"capsule (girth {g})", f"MakeHuman: {var}"]
        for p in POSES:
            for i, src in enumerate([B["figs"][v], cap[v]["comps"][p], comps[p]]):
                far, nr = _zoom(src, centres["far"], half, z), _zoom(src, centres["near"], half, z)
                cell = Image.new("RGB", (far.width, far.height * 2 + 4), (255, 255, 255))
                cell.paste(far, (0, 0)); cell.paste(nr, (0, far.height + 4))
                cells.append(_label(cell, f"{p}: {heads[i]}\nfar (top) / near"))
        top = _grid(cells, len(heads))
        fb = _figbox(B["figs"][v])
        whole = [(B["figs"][v], "figure (own hands)"), (comps["relaxed"], "MakeHuman relaxed, rest"),
                 (comps["grip"], "MakeHuman grip, rest"), (walk_frame(B, v, B["parts"][v]), "own, walk frame"),
                 (walk_frame(B, v, partsets["relaxed"]), "relaxed, walk frame"),
                 (walk_frame(B, v, partsets["grip"]), "grip, walk frame")]
        wc = []
        for im, lab in whole:
            imr = im if isinstance(im, Image.Image) else Image.fromarray(im)
            if imr.width != rig.N:
                imr = imr.resize((rig.N, rig.N), Image.LANCZOS)
            c = _on(imr).crop(fb); c = c.resize((300, int(300 * c.height / c.width)), Image.LANCZOS)
            wc.append(_label(c, lab))
        bottom = _grid(wc, len(wc))
        sheet = Image.new("RGB", (max(top.width, bottom.width), top.height + bottom.height + 30), (250, 250, 250))
        sheet.paste(top, (0, 0)); sheet.paste(bottom, (0, top.height + 30))
        n, f_ = nums[f"{v}.armB"], nums[f"{v}.armA"]
        _label(sheet, f"{B['build']} {v} ({B['d'].name}) | {var} (ratio at {ref} {rr:.2f}) | near: wrist {n['wrist']} px, "
                      f"hand {n['own_l']} px, along {n['sa']:.3f} across {n['sc']:.3f} | far: {f_['sa']:.3f} / {f_['sc']:.3f}",
               (8, top.height + 8))
        imageops.save(sheet, out / f"sheet_{B['build']}_{v}.png")
        if v == "front":
            ext = dict(own=B["figs"][v], cap=cap[v]["comps"], mp=comps, c=centres["near"], n=nums[f"{v}.armB"],
                       cn=cap[v]["nums"]["armB"], g=g, var=var, rr=rr)
    return nums, ext


def extremes_mpfb(exts, out, half=75, z=2.4):
    cols = []
    for build, e in exts.items():
        cells = []
        for p in POSES:
            for lab, src in (("own", e["own"]), (f"capsule g{e['g']}", e["cap"][p]), (f"MakeHuman {e['var']}", e["mp"][p])):
                cells.append(_label(_zoom(src, e["c"], half, z), f"{build} {p}: {lab}"))
        gr = _grid(cells, 3)
        txt = Image.new("RGB", (gr.width, 48), (250, 250, 250))
        n, cn = e["n"], e["cn"]
        _label(txt, f"{build}, near hand (front): wrist {n['wrist']} px, hand {n['own_l']} px, own hand {n['own_w']} px wide\n"
                    f"capsule g{e['g']}: along {cn['sa']:.3f} across {cn['sc']:.3f} (across/along {cn['sc'] / cn['sa']:.2f})\n"
                    f"MakeHuman {e['var']} (ratio {e['rr']:.2f} at the average): along {n['sa']:.3f} across {n['sc']:.3f} "
                    f"(across/along {n['sc'] / n['sa']:.2f})", (8, 4))
        col = Image.new("RGB", (gr.width, gr.height + txt.height), (250, 250, 250))
        col.paste(gr, (0, 0)); col.paste(txt, (0, gr.height)); cols.append(col)
    imageops.save(_grid(cols, len(cols), pad=16), out / "extremes.png")


def _toon_raw(R, cols, lw=3, details=True):
    """A render toon-shaded in render space (hand and handle by depth), on a light ground."""
    H = _shade(R["hand"][0], R["hand"][1], R["hand"][2], cols, lw, 1.5,
               D=R.get("d") if details else None, K=R.get("k") if details else None)
    if "cyl" in R:
        C = _shade(R["cyl"][0], R["cyl"][1], R["cyl"][2], dict(WEAPON, line=cols["line"]), lw, 1.5)
        front = R["cyl"][0] & (~R["hand"][0] | (R["cyl"][2] < R["hand"][2]))
        H[front] = C[front]
    return _on(H.clip(0, 255).astype(np.uint8))


def variants_sheet(meta, raw, out, cam="front", res=512):
    """All variants x the poses (the same bone values on each), raw toon renders from one camera, near hand (L);
    the last column is the grip solved on that variant, for comparison."""
    V = list(meta["variants"])
    cols = list(MPFB_POSES) + ["grip (solved)"]
    jobs = []
    for var in V:
        for p in cols:
            jobs.append(dict(name=f"{var}_{p.split()[0]}{'_s' if 'solved' in p else ''}", pose=p.split()[0], side="L",
                             az=CAMS[cam][0], el=CAMS[cam][1], variant=var, handle="solved" if "solved" in p else "fit"))
    t0 = time.time()
    secs = render_passes(raw, res=res, ortho=1.5, jobs=jobs, model="mpfb")
    cells = []
    for j in jobs:
        R = passes(raw, j["name"])
        im = _toon_raw(R, VAR_COLS)
        r = R["info"].get("cyl_r")
        cells.append(_label(im, f"{j['variant']}  {j['name'].split('_', 1)[1].replace('_s', ' (solved)')}"
                                + (f"  handle r {r:.3f}" if r else "")))
    sheet = _grid(cells, len(cols))
    head = Image.new("RGB", (sheet.width, 36), (250, 250, 250))
    _label(head, f"MakeHuman hands (MPFB {meta['mpfb']}), {cam} camera, the same bone values on every variant "
                 f"(solved once on {meta['ref']}); grip: handle radius fitted to where those values close; last column: "
                 f"grip solved on the variant at r {meta['handle']['r']}. Blender {secs:.0f} s for {len(jobs)} renders.", (8, 4))
    full = Image.new("RGB", (sheet.width, sheet.height + 36), (250, 250, 250))
    full.paste(head, (0, 0)); full.paste(sheet, (0, 36))
    imageops.save(full, out / "variants.png")
    return dict(blender_s=round(secs, 1), renders=len(jobs), per_render_s=round(secs / len(jobs), 2) if secs else 0.0,
                total_s=round(time.time() - t0, 1))


def main_mpfb(a):
    out = Path(a.out) if a.out else config.data_dir() / OUT_MPFB
    raw = out / "raw" / "passes"
    raw.mkdir(parents=True, exist_ok=True)
    meta = mpfb_meta()
    allnums = {"variants_sheet": variants_sheet(meta, raw / "variants", out)}
    secs = render_passes(raw / "capsule" / "g1.00", force=a.rerender)
    exts = {}
    for b in a.builds:
        B = load(b)
        nums, ext = run_build_mpfb(B, raw, out, meta)
        allnums[b] = dict(candidate=B["d"].name, **nums); exts[b] = ext
    extremes_mpfb(exts, out)
    allnums["capsule_blender_s"] = round(secs, 1)
    (out / "numbers.json").write_text(json.dumps(allnums, indent=1))


# ----------------------------------------------------------------------------- pass 3: grip types and details
OUT_GRIPS = "work/review/2026-11-30-a11-hands-grips"
GRIP_TYPES = ("grip_hammer", "grip_saber", "grip_staff", "grip_two_hand", "grip_shield")
NEAR_SIDE = {"front": "L", "back": "R"}         # the hand nearer the camera (front: from the figure's left)
# the forearm roll (deg, about its own axis) per camera and hand, chosen from renders at -80..80 so the grip reads as
# held: front near +30 (thumb and wrapped fingers both visible), front far +70 (else the camera sees the palm with the
# handle across it), back: as solved
NEAR_ROLL = {"front": 30.0, "back": 0.0}
FAR_ROLL = {"front": 70.0, "back": 0.0}
SHEET_GRIP = "grip_hammer"                      # the grip the build sheets show


def grip_jobs(variants, types, res=384, extra=None):
    """Raw renders for the grips sheet: per variant x type x camera, near and far hand (+ pass 2's grip and a relaxed
    hand for comparison)."""
    jobs = []
    for var in variants:
        for v in CAMS:
            for hand in ("near", "far"):
                s = NEAR_SIDE[v] if hand == "near" else ("R" if NEAR_SIDE[v] == "L" else "L")
                for p in list(types) + ["grip"]:
                    j = dict(name=f"{var}_{p}_{v}_{hand}", pose=p, side=s, az=CAMS[v][0], el=CAMS[v][1], variant=var,
                             handle="solved")
                    pitch = mpfb_grip_def(p).get("pitch", 0) if p.startswith("grip_") else 0
                    if pitch:
                        j["pitch"] = pitch
                    j["roll"] = (NEAR_ROLL if hand == "near" else FAR_ROLL)[v] if p.startswith("grip_") and not pitch else 0.0
                    jobs.append(j)
    return jobs + (extra or [])


_META = {}


def mpfb_grip_def(p):
    if "m" not in _META:
        _META["m"] = mpfb_meta()
    return _META["m"].get("grips", {}).get(p, {})


def grips_sheet(meta, raw, out, variants=("male.average", "male.chunky"), types=GRIP_TYPES, res=384, force=False):
    """grips.png: rows = variant x camera x hand, columns = pass 2's grip (before) then each grip type."""
    jobs = grip_jobs(variants, types, res)
    secs = render_passes(raw, res=res, ortho=1.9, jobs=jobs, model="mpfb", force=force)
    cols = ["grip"] + list(types)
    cells = []
    for var in variants:
        for v in CAMS:
            for hand in ("near", "far"):
                for p in cols:
                    R = passes(raw, f"{var}_{p}_{v}_{hand}")
                    im = _toon_raw(R, VAR_COLS, details=p != "grip")
                    lab = "pass 2 grip (before)" if p == "grip" else p.replace("grip_", "")
                    cells.append(_label(im, f"{var} {v} {hand}\n{lab}"))
    sheet = _grid(cells, len(cols))
    head = Image.new("RGB", (sheet.width, 40), (250, 250, 250))
    _label(head, "Pass 3 grips (A11.16): grip types solved per MakeHuman variant from reference (grip_notes.md); the "
                 "puppet's two cameras, near and far hand; first column = pass 2's grip. Stand-in weapons. "
                 f"Blender {secs:.0f} s for {len(jobs)} renders.", (8, 4))
    full = Image.new("RGB", (sheet.width, sheet.height + 40), (250, 250, 250))
    full.paste(head, (0, 0)); full.paste(sheet, (0, 40))
    imageops.save(full, out / "grips.png")
    return dict(blender_s=round(secs, 1), renders=len(jobs))


def grip_build_jobs(grip=SHEET_GRIP):
    """The build sheets' renders: relaxed and the grip type per camera and side, named like pass 1 / 2 (so route_a
    reads them); the grip's forearm roll per near / far hand."""
    jobs = []
    for v in CAMS:
        for s in "LR":
            near = s == NEAR_SIDE[v]
            jobs.append(dict(name=f"{v}_relaxed_{s}", pose="relaxed", side=s, az=CAMS[v][0], el=CAMS[v][1]))
            jobs.append(dict(name=f"{v}_grip_{s}", pose=grip, side=s, az=CAMS[v][0], el=CAMS[v][1],
                             roll=(NEAR_ROLL if near else FAR_ROLL)[v]))
    return jobs


def build_grips_passes(B, raw, meta, force=False):
    """Pass 2 (as it was: no details) and pass 3 renders for a build, the variant chosen as in pass 2. Returns
    (variant, numbers, {v: route A pass 2}, {v: route A pass 3})."""
    ref = f"{sex_of(B['build'])}.average"
    render_passes(raw / "p2" / ref, model="mpfb", variant=ref, handle=GRIP_MODE, details=False)
    rr = _ratio({v: route_a(B, v, raw / "p2" / ref) for v in CAMS})
    var, left = choose_variant(meta, B["build"], rr)
    render_passes(raw / "p2" / var, model="mpfb", variant=var, handle=GRIP_MODE, details=False)
    secs = render_passes(raw / "p3" / var, jobs=grip_build_jobs(), model="mpfb", variant=var, force=force)
    p2 = {v: route_a(B, v, raw / "p2" / var, details=False) for v in CAMS}
    p3 = {v: route_a(B, v, raw / "p3" / var, details=True, wrist_blend=True) for v in CAMS}
    return var, dict(ref=ref, ratio_at_ref=round(rr, 3), variant=var, stretch_left=round(left, 3),
                     grip=SHEET_GRIP, rolls=dict(near=NEAR_ROLL, far=FAR_ROLL), blender_s=round(secs, 1)), p2, p3


def run_build_grips(B, raw, out, meta, half=75, z=2.4, flux=False, force=False):
    """One build's sheets (per view): own | pass 2 | pass 3 (+ the FLUX pass on the front view when flux), relaxed
    and grip, far over near; then whole figures: rest and a walk frame with both hands swapped."""
    var, nums, p2, p3 = build_grips_passes(B, raw, meta, force)
    flux = {"front": flux_pass(B, p3, out)} if flux else None
    ext = None
    for v in CAMS:
        comps, partsets, centres = p3[v]["comps"], p3[v]["partsets"], p3[v]["centres"]
        fl = (flux or {}).get(v)
        heads = ["own (figure)", "pass 2", f"pass 3: {var}, {SHEET_GRIP.replace('grip_', '')} grip + details"] + \
            (["pass 3 + FLUX 0.45"] if fl else [])
        cells = []
        for p in POSES:
            srcs = [B["figs"][v], p2[v]["comps"][p], comps[p]] + ([fl[p]] if fl else [])
            for i, src in enumerate(srcs):
                far, nr = _zoom(src, centres["far"], half, z), _zoom(src, centres["near"], half, z)
                cell = Image.new("RGB", (far.width, far.height * 2 + 4), (255, 255, 255))
                cell.paste(far, (0, 0)); cell.paste(nr, (0, far.height + 4))
                cells.append(_label(cell, f"{p}: {heads[i]}\nfar (top) / near"))
        top = _grid(cells, len(heads))
        fb = _figbox(B["figs"][v])
        whole = [(B["figs"][v], "figure (own hands)"), (comps["relaxed"], "pass 3 relaxed, rest"),
                 (comps["grip"], "pass 3 grip, rest"), (walk_frame(B, v, B["parts"][v]), "own, walk frame"),
                 (walk_frame(B, v, partsets["relaxed"]), "pass 3 relaxed, walk"),
                 (walk_frame(B, v, partsets["grip"]), "pass 3 grip, walk")]
        wc = []
        for im, lab in whole:
            imr = im if isinstance(im, Image.Image) else Image.fromarray(im)
            if imr.width != rig.N:
                imr = imr.resize((rig.N, rig.N), Image.LANCZOS)
            c = _on(imr).crop(fb); c = c.resize((300, int(300 * c.height / c.width)), Image.LANCZOS)
            wc.append(_label(c, lab))
        bottom = _grid(wc, len(wc))
        sheet = Image.new("RGB", (max(top.width, bottom.width), top.height + bottom.height + 30), (250, 250, 250))
        sheet.paste(top, (0, 0)); sheet.paste(bottom, (0, top.height + 30))
        n, f_ = p3[v]["nums"]["armB"], p3[v]["nums"]["armA"]
        _label(sheet, f"{B['build']} {v} ({B['d'].name}) | {var} | near: wrist {n['wrist']} px, hand {n['own_l']} px, "
                      f"line {n['lw']} px | far: wrist {f_['wrist']} px | grip {SHEET_GRIP}, forearm roll near "
                      f"{NEAR_ROLL[v]:.0f} / far {FAR_ROLL[v]:.0f} deg", (8, top.height + 8))
        imageops.save(sheet, out / f"sheet_{B['build']}_{v}.png")
        nums[v] = {arm: p3[v]["nums"][arm] for arm in ("armA", "armB")}
        if v == "front":
            ext = dict(own=B["figs"][v], p2=p2[v]["comps"], p3=comps, fl=fl, c=centres["near"], var=var,
                       n=p3[v]["nums"]["armB"])
    return nums, ext, dict(B=B, p2=p2, p3=p3, flux=flux, raw=raw / "p3" / var)


def extremes_grips(exts, out, half=75, z=2.4):
    cols = []
    for build, e in exts.items():
        cells = []
        for p in POSES:
            srcs = [("own", e["own"]), ("pass 2", e["p2"][p]), (f"pass 3 {e['var']}", e["p3"][p])] + \
                ([("pass 3 + FLUX", e["fl"][p])] if e.get("fl") else [])
            for lab, src in srcs:
                cells.append(_label(_zoom(src, e["c"], half, z), f"{build} {p}: {lab}"))
        gr = _grid(cells, len(cells) // 2)
        txt = Image.new("RGB", (gr.width, 30), (250, 250, 250))
        n = e["n"]
        _label(txt, f"{build}, near hand (front): wrist {n['wrist']} px, hand {n['own_l']} px, line {n['lw']} px; "
                    f"grip = {SHEET_GRIP}", (8, 4))
        col = Image.new("RGB", (gr.width, gr.height + txt.height), (250, 250, 250))
        col.paste(gr, (0, 0)); col.paste(txt, (0, gr.height)); cols.append(col)
    imageops.save(_grid(cols, len(cols), pad=16), out / "extremes.png")


GAME_SCALE = 0.23       # a 110 px puppet hand -> about 25 px in game


def details_sheet(runs, out, half=60, z=3.0):
    """details.png: per build (front, near hand) relaxed and grip, enlarged: pass 2 toon | pass 3 grip, no details |
    pass 3 with nails, creases, knuckles and the wrist blend | + FLUX; then the same at game size (1x and 4x
    nearest neighbour)."""
    rows = []
    for build, r in runs.items():
        v = "front"
        c = r["p3"][v]["centres"]["near"]
        B = r["B"]
        plain = route_a(B, v, r["raw"], details=False, wrist_blend=False)["comps"]
        for p in POSES:
            srcs = [("pass 2 toon", r["p2"][v]["comps"][p]), ("pass 3, no details", plain[p]),
                    ("pass 3 + nails, creases, wrist", r["p3"][v]["comps"][p])]
            if r.get("flux"):
                srcs.append(("pass 3 + FLUX 0.45", r["flux"][v][p]))
            big = [_label(_zoom(s, c, half, z), f"{build} {p}: {lab}") for lab, s in srcs]
            small = []
            for lab, s in srcs:
                im = _on(np.asarray(s) if not isinstance(s, Image.Image) else np.asarray(s))
                g = im.resize((int(im.width * GAME_SCALE), int(im.height * GAME_SCALE)), Image.LANCZOS)
                cg = c * GAME_SCALE
                hb = int(half * GAME_SCALE * 1.6)
                crop = g.crop((int(cg[0]) - hb, int(cg[1]) - hb, int(cg[0]) + hb, int(cg[1]) + hb))
                tile = Image.new("RGB", big[0].size, (250, 250, 250))
                tile.paste(crop, (6, 30))
                tile.paste(crop.resize((crop.width * 4, crop.height * 4), Image.NEAREST), (crop.width + 16, 30))
                small.append(_label(tile, f"game size (x{GAME_SCALE}): 1x | 4x nearest"))
            rows.append(_grid(big, len(big)))
            rows.append(_grid(small, len(small)))
    w = max(r_.width for r_ in rows)
    sheet = Image.new("RGB", (w, sum(r_.height for r_ in rows)), (250, 250, 250))
    y = 0
    for r_ in rows:
        sheet.paste(r_, (0, y)); y += r_.height
    imageops.save(sheet, out / "details.png")


def flux_pass(B, p3, out, denoise=0.45, view="front"):
    """Route B on the pass 3 hands (one FLUX image per build and view: relaxed / grip x far / near tiled)."""
    RA = p3[view]
    cache = out / "raw" / f"{B['build']}_{view}_flux3_{denoise:.2f}.png"
    res, raw_out, init, mk = flux_route(B, view, RA["comps"], RA["alpha"], RA["centres"], denoise, cache=cache)
    raw_out.save(cache)
    init.save(out / "raw" / f"{B['build']}_{view}_flux3_init.png"); mk.save(out / "raw" / f"{B['build']}_{view}_flux3_mask.png")
    return res


def main_grips(a):
    out = Path(a.out) if a.out else config.data_dir() / OUT_GRIPS
    raw = out / "raw" / "passes"
    raw.mkdir(parents=True, exist_ok=True)
    meta = mpfb_meta()
    nums = {}
    stages = a.stages or ["grips", "details", "builds"]
    if "grips" in stages:
        nums["grips"] = grips_sheet(meta, raw / "grips", out, variants=a.variants or ("male.average", "male.chunky"),
                                    res=a.res, force=a.rerender)
    if "builds" in stages:
        exts, runs = {}, {}
        (out / "raw").mkdir(parents=True, exist_ok=True)
        for b in a.builds:
            B = load(b)
            n, ext, run = run_build_grips(B, raw / b, out, meta, flux=not a.no_flux and b in BUILDS, force=a.rerender)
            nums[b] = dict(candidate=B["d"].name, flux=run["flux"] is not None, **n); exts[b] = ext; runs[b] = run
            print(f"[hands] {b} done", flush=True)
        extremes_grips({b: e for b, e in exts.items() if b in BUILDS}, out)
        details_sheet({b: r for b, r in runs.items() if b in BUILDS}, out)
    p = out / "numbers.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(nums)
    p.write_text(json.dumps(old, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--builds", nargs="*", default=list(BUILDS))
    ap.add_argument("--no-flux", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--rerender", action="store_true")
    ap.add_argument("--model", choices=("capsule", "mpfb", "grips"), default="capsule",
                    help="mpfb: pass 2, the MakeHuman hands from blender/assets/hands_mpfb.blend (route A only); "
                         "grips: pass 3, grip types + hand details (grips.png, details.png, extremes.png, sheets)")
    ap.add_argument("--stages", nargs="*", default=None, help="grips: any of grips details builds (default all)")
    ap.add_argument("--variants", nargs="*", default=None, help="grips: the variants on grips.png")
    ap.add_argument("--res", type=int, default=384)
    a = ap.parse_args(argv)
    if a.model == "mpfb":
        return main_mpfb(a)
    if a.model == "grips":
        return main_grips(a)
    out = Path(a.out) if a.out else config.data_dir() / OUT_DEFAULT
    (out / "raw").mkdir(parents=True, exist_ok=True)
    secs = render_passes(out / "raw" / "passes" / "g1.00", force=a.rerender)
    print(f"[hands] blender {secs:.1f} s for {len(CAMS) * len(POSES) * 2} hands", flush=True)
    allnums, exts = {"blender_s": round(secs, 1)}, {}
    for b in a.builds:
        B = load(b)
        nums, ext = run_build(B, out / "raw" / "passes", out, flux=not a.no_flux and b in BUILDS)
        allnums[b] = dict(candidate=B["d"].name, **nums); exts[b] = ext
        print(f"[hands] {b} done", flush=True)
    if any(b in BUILDS for b in exts):
        extremes({b: e for b, e in exts.items() if b in BUILDS}, out)
    (out / "numbers.json").write_text(json.dumps(allnums, indent=1))


if __name__ == "__main__":
    main()
