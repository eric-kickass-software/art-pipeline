"""Figure check: art on a figure that isn't body (a ponytail, long hair, other extras), found before the figure is cut
into a puppet.

A figure is bald, barefoot, in grey underwear, with a dark outline, on white. Every pixel is sorted (`classes`): skin
(the figure's own hue, in light or shadow, or a pale shine), grey (the clothes), line (outline-dark), dark (darker than
the clothes' shading and off the skin hue: hair-dark), other (clearly coloured off the skin hue). Two passes find
masses that are thicker than the outline (they survive an opening by half the measured line width and keep a core
under an erosion by twice it) and reach the background (`bg_min` of the ring round them: part of the silhouette, not
a face feature or a fold): (1) dark / other masses, strands a line apart joined; (2) any non-skin mass apart from the
clothes (grey masses that start below the neck), that starts above the neck and is darker than the clothes: hair the
colour of the clothes. A mass that starts above the neck (`neck_y`) or just below it (`shoulders`) is `hair`, else
`other`.

Sizes scale with the figure: the work is done at `TUNE["work_h"]` px of figure height at most, the opening by the
measured line width, areas as shares of the figure height squared, so 1024 px candidates and the 576 px rig canvas
tune alike. Thresholds live in `TUNE`.

Sits before `puppet_cut` in the import order (the cut fits `body_mask`), and `races` calls it for the lineup, so it
imports only `hdart.imaging` and nothing from the character package.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from hdart.imaging import imageops

TUNE = dict(
    work_h=360,         # the check runs at most this many px of figure height (a bigger figure is scaled down)
    skin_tol=28,        # a skin pixel's hue lies this close (degrees) to the figure's skin hue,
    skin_sat=0.08,      # with at least this saturation;
    shine_v=0.8, shine_sat=0.3,   # a light, pale pixel (shine, rim light) counts as skin too
    grey_sat=0.16,      # clothes: near-neutral (below this saturation) and not dark
    shade_sat=0.25,     # a dark pixel on the skin hue with this saturation is skin in shadow, not hair
    other_hue=56,       # other: a clearly coloured pixel this far off the skin hue (degrees)
    core_k=2.0,         # an extra is thicker than any outline: some of it survives an erosion this x the line width
    line=0.55,          # outline-dark: below this share of the skin's brightness (rgb sum)
    dark=0.5,           # hair-dark: below this share of the clothes' grey (or 3/4 of the skin, the darker)
    open_k=0.5,         # the opening that drops the outline: radius = this x the measured line width (min 1 px)
    min_area=0.0025,    # a blob counts from this size (share of figure height squared)
    min_core=0.0003,    # and that core is at least this big (share of figure height squared)
    bg_min=0.2,         # an extra reaches the background on at least this share of the ring round it (on the test
                        # sets: hair 0.21-0.70; eyes 0.0-0.2, but a big chibi eye at the face's edge 0.28-0.35)
    neck=(0.45, 1.6),   # the neck: at most this far down the figure, where the run through the head is narrowest
                        # before it widens this much (the shoulders)
    grey_hair=0.9,      # hair the clothes' colour counts when darker on average than this x the clothes' grey
    shoulders=0.06,     # hair: the blob starts above the neck or at most this far (share of figure height) below it
    line_most=8)        # the outline is at most this wide (px at work size)


# ----------------------------------------------------------------------------- shared measures

def figure_tint(rgb: np.ndarray, fg: np.ndarray) -> tuple:
    """(dark, light) of a figure's colours: the medians of its darkest and lightest quarter, outline left out. The
    cut's hidden ends start from it (this is its public home)."""
    c = rgb[fg].astype(int); c = c[(c.sum(1) > 150) & (c.min(1) < 215)]
    if not len(c):
        return (150, 92, 66), (232, 176, 138)
    lum = c.sum(1); lo, hi = np.percentile(lum, (25, 75))
    return tuple(int(x) for x in np.median(c[lum <= lo], 0)), tuple(int(x) for x in np.median(c[lum >= hi], 0))


def foreground(rgb: np.ndarray) -> np.ndarray:
    """The figure's pixels in an image on white: not white, specks away from the figure (under 1 % of it) left out."""
    fg = imageops.foreground(rgb)
    if not fg.any():
        return fg
    H, W = fg.shape; k = min(1.0, 256 / max(H, W))           # the specks are judged on a small copy (fast)
    size = (max(1, round(W * k)), max(1, round(H * k)))
    sm = np.asarray(Image.fromarray(fg.astype(np.uint8) * 255).resize(size, Image.BOX)) > 0
    lab = label(sm)
    ids, n = np.unique(lab[sm], return_counts=True)
    keep = imageops.grow(np.isin(lab, ids[n >= max(4, int(sm.sum() * 0.01))]) & sm, 1)
    return (np.asarray(Image.fromarray(keep.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127) & fg


def label(m: np.ndarray) -> np.ndarray:
    """Connected pieces of `m` (8 neighbours): each pixel gets its piece's smallest flat index, others -1."""
    H, W = m.shape; big = H * W; lab = np.where(m, np.arange(H * W).reshape(H, W), big)
    while True:
        p = np.pad(lab, 1, constant_values=big); n = lab
        for dy in range(3):
            for dx in range(3):
                n = np.minimum(n, p[dy:dy + H, dx:dx + W])
        n = np.where(m, n, big); n = np.where(m, np.append(n.ravel(), big)[n], big)   # jump to the label's label
        if (n == lab).all():
            return np.where(m, lab, -1)
        lab = n


def skin_hue(h: np.ndarray, s: np.ndarray, v: np.ndarray, fg: np.ndarray) -> float:
    """The figure's skin hue (degrees): the most common hue among its saturated, not dark pixels."""
    m = fg & (s > 0.15) & (v > 0.35)
    if m.sum() < 20:
        return 25.0
    hist, _ = np.histogram(h[m], bins=36, range=(0, 360))
    hist = hist + np.roll(hist, 1) + np.roll(hist, -1)   # smoothed, round the circle
    return float(np.argmax(hist) * 10 + 5)


def line_width(fg: np.ndarray, dark: np.ndarray, most: int) -> int:
    """How thick the outline is (px): how many rings in from the silhouette are mostly dark."""
    a = fg
    for d in range(most):
        nxt = imageops.erode_cross(a, 1); ring = a & ~nxt
        if not ring.any() or dark[ring].mean() < 0.5:
            return max(1, d)
        a = nxt
    return most


def filled(fg: np.ndarray) -> np.ndarray:
    """fg with its holes filled (eye whites, catchlights, shine): everything the background can't reach from outside."""
    im = Image.fromarray(np.pad(fg, 1).astype(np.uint8) * 255).copy()   # (a copy: fromarray may share the buffer)
    ImageDraw.floodfill(im, (0, 0), 128)
    return (np.asarray(im) != 128)[1:-1, 1:-1]


def neck_y(fg: np.ndarray, top: int, fh: float, t: dict = TUNE) -> int:
    """The neck's row: going down from the top of the head, the run of figure through the head's middle grows (the
    head), narrows (chin, neck) and then widens again (the shoulders, more than `t["neck"][1]` x the narrowest); the
    neck is the narrowest row before that, at most `t["neck"][0]` of the figure height down. Hair starts above it.
    fg: the figure with its holes filled (`filled`)."""
    head = fg[top:top + max(2, int(0.03 * fh))]
    cx = int(round(np.nonzero(head.any(0))[0].mean())) if head.any() else fg.shape[1] // 2
    widest, best, at = 0, None, top + int(t["neck"][0] * fh)
    for y in range(top + 1, min(fg.shape[0], top + int(t["neck"][0] * fh))):
        row = fg[y]
        if not row[cx]:
            continue
        gaps = np.nonzero(~row)[0]
        lo, hi = gaps[gaps < cx], gaps[gaps > cx]
        a, b = (lo[-1] + 1 if len(lo) else 0), (hi[0] if len(hi) else len(row))
        wdt = b - a
        if best is not None and wdt > t["neck"][1] * best:
            break                                          # the shoulders
        if best is None and wdt >= 0.9 * widest:
            widest = max(widest, wdt)                      # still the head
        elif best is None or wdt <= best:
            best, at = wdt, y
        cx = (a + b) // 2                                  # follow the run as the head turns
    return at


# ----------------------------------------------------------------------------- the check

def classes(rgb: np.ndarray, fg: np.ndarray, t: dict = TUNE) -> dict:
    """Per-pixel classes of a figure: bool masks (each within fg) skin, grey (the clothes), line (outline-dark), dark
    (hair-dark), other (clearly coloured off the skin hue), neutral (grey short of hair-dark); hue (the skin hue), lum
    (rgb sum per pixel), g (the clothes' median lum)."""
    h, s, v = imageops.hsv(rgb)
    hue = skin_hue(h, s, v, fg)
    dh = np.abs((h - hue + 180) % 360 - 180)
    skin = fg & (((dh < t["skin_tol"]) & (s >= t["skin_sat"])) | ((v >= t["shine_v"]) & (s < t["shine_sat"])))
    lum = rgb.astype(int).sum(-1)
    ref = float(np.median(lum[skin & (v > 0.35)])) if (skin & (v > 0.35)).sum() > 20 else 560.0
    line = fg & (lum < t["line"] * ref)                  # outline-dark (what the line width is measured on)
    skin &= ~line
    grey = fg & ~skin & (s < t["grey_sat"]) & ~line
    g = float(np.median(lum[grey])) if grey.sum() > 20 else 0.75 * ref
    tinted = (dh < t["skin_tol"]) & (s >= t["shade_sat"])   # skin in shadow keeps its hue
    dark = fg & (lum < t["dark"] * min(g, 0.75 * ref)) & ~tinted   # darker than the clothes' shading: hair-dark
    other = fg & ~skin & ~grey & ~line & (dh >= t["other_hue"]) & (s >= t["shade_sat"]) & (v > 0.3)
    neutral = fg & ~skin & ~dark & (s < t["grey_sat"])   # grey of any shade short of hair-dark (outline greys too)
    return dict(skin=skin, grey=grey, line=line, dark=dark, other=other, neutral=neutral, hue=hue, lum=lum, g=g)


def extras(rgb: np.ndarray, fg: np.ndarray, t: dict = TUNE) -> dict:
    """The art on a figure that isn't body. rgb: (H, W, 3) uint8 on white; fg: the figure's pixels.
    Returns {mask: bool (H, W) of the extra pixels, hair_mask: those of the hair blobs only, blobs: [{kind: hair |
    other, px, box: [x0, y0, x1, y1] (input px), tone (the pass: dark | grey), bg, skin (shares of the ring round it),
    core, top (shares of the figure height)}], hair_px, other_px, flag (any hair), line (outline width, input px), hue
    (skin hue), scale (work size / input size), neck (share of the figure height below its top)}."""
    rgb = np.asarray(rgb)[..., :3].astype(np.uint8); fg = np.asarray(fg, bool)
    out = dict(mask=np.zeros(fg.shape, bool), hair_mask=np.zeros(fg.shape, bool), blobs=[], hair_px=0, other_px=0,
               flag=False, line=0, hue=0.0, scale=1.0, neck=0.0)
    if fg.sum() < 50:
        return out
    ys, xs = np.nonzero(fg); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = 4; Y0, Y1, X0, X1 = max(0, y0 - pad), min(fg.shape[0], y1 + pad), max(0, x0 - pad), min(fg.shape[1], x1 + pad)
    k = min(1.0, t["work_h"] / (y1 - y0))
    crop, fcrop = rgb[Y0:Y1, X0:X1], fg[Y0:Y1, X0:X1]
    if k < 1:
        size = (max(1, round((X1 - X0) * k)), max(1, round((Y1 - Y0) * k)))
        a = np.asarray(Image.fromarray(crop).resize(size, Image.LANCZOS))
        f = np.asarray(Image.fromarray(fcrop.astype(np.uint8) * 255).resize(size, Image.BILINEAR)) > 127
    else:
        a, f = crop, fcrop
    c = classes(a, f, t)
    fh = (y1 - y0) * k                                     # figure height at work size
    w = line_width(f, c["line"], t["line_most"])
    r = max(1, int(round(t["open_k"] * w)))
    top = (y0 - Y0) * k
    neck = neck_y(filled(f), int(round(top)), fh, t)
    small = np.zeros(f.shape, bool); blobs = []
    nonskin = f & ~c["skin"]
    gt = imageops.grow(imageops.erode(c["grey"], r), r) & c["grey"]
    glab = label(gt); clothes = np.zeros(f.shape, bool)
    for i in np.unique(glab[gt]):
        m = glab == i
        if np.nonzero(m)[0].min() >= neck:
            clothes |= m                                   # grey masses that start below the neck: the clothes
    clothes_out = imageops.grow(clothes, w + r) & ~c["skin"]   # with their own outline

    def find(cand, merge, tone):
        thick = imageops.grow(imageops.erode(cand, r), r) & cand
        near = imageops.grow(thick, w) & f if merge else thick   # strands a sheen or a line apart make one blob
        lab = label(near)
        ids = np.unique(lab[thick])
        cnt = np.bincount(np.searchsorted(ids, lab[thick]), minlength=len(ids))
        for i, n in zip(ids, cnt):
            if n < t["min_area"] * fh * fh:
                continue
            g = lab == i; b = g & thick
            by, bx = np.nonzero(b)
            kind = "hair" if by.min() < neck + t["shoulders"] * fh else "other"
            if tone == "grey" and (by.min() >= neck or c["lum"][b].mean() > t["grey_hair"] * c["g"]):
                continue                                   # grey below the neck, or as light as the clothes
            core = imageops.erode(b, max(1, int(round(t["core_k"] * w))))
            if core.sum() < t["min_core"] * fh * fh:
                continue                                   # a thick stretch of outline, not a mass
            ring = imageops.grow(g, 2 * w + 3) & ~g      # past its own outline
            bg = float((~f[ring]).mean()) if ring.any() else 0.0
            sk = float(c["skin"][ring].mean()) if ring.any() else 0.0
            if bg < t["bg_min"]:
                continue                                   # inside the body: a face feature, a fold
            whole = (g | (imageops.grow(g, w) & nonskin)) & ~clothes   # its sheen and its own outline go with it
            box = [bx.min(), by.min(), bx.max() + 1, by.max() + 1]
            same = next((x for x in blobs if (x["_m"] & whole).any()), None)
            if same:                                       # the same extra found by both passes: one blob
                same["_m"] |= whole; same["kind"] = "hair" if "hair" in (kind, same["kind"]) else "other"
                same["_b"] = [min(same["_b"][0], box[0]), min(same["_b"][1], box[1]), max(same["_b"][2], box[2]),
                              max(same["_b"][3], box[3])]
                continue
            blobs.append(dict(kind=kind, tone=tone, px=0, bg=round(bg, 3), skin=round(sk, 3),
                              core=round(float(core.sum()) / fh / fh, 5), top=round((by.min() - top) / fh, 3),
                              _m=whole, _b=box))

    find(c["dark"] | c["other"], True, "dark")
    # hair the colour of the clothes (dark strands in grey): any non-skin mass apart from the clothes, but only one
    # that starts above the neck and is darker than the clothes
    find((c["neutral"] | c["dark"] | c["other"]) & ~clothes_out, False, "grey")
    hairs = np.zeros(f.shape, bool)
    for bl in blobs:
        small |= bl["_m"]; b = bl.pop("_b")
        if bl["kind"] == "hair":
            hairs |= bl["_m"]
        bl["box"] = [int(X0 + b[0] / k), int(Y0 + b[1] / k), int(X0 + b[2] / k), int(Y0 + b[3] / k)]
    up = lambda m: (np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((X1 - X0, Y1 - Y0), Image.NEAREST))
                    > 127) if k < 1 else m
    out["mask"][Y0:Y1, X0:X1] = up(small) & fcrop
    out["hair_mask"][Y0:Y1, X0:X1] = up(hairs) & fcrop
    for bl in blobs:
        m = bl.pop("_m"); bl["px"] = int(round(m.sum() / (k * k)))
        out["hair_px" if bl["kind"] == "hair" else "other_px"] += bl["px"]
    out.update(blobs=sorted(blobs, key=lambda b: -b["px"]), flag=out["hair_px"] > 0, line=round(w / k, 1),
               hue=round(c["hue"], 1), scale=round(k, 3), neck=round((neck - top) / fh, 3))
    return out


def body_mask(rgb: np.ndarray, fg: np.ndarray, kinds=("hair",), t: dict = TUNE) -> np.ndarray:
    """The figure without its extras of `kinds`: the silhouette the cut should fit. Only hair by default: `other`
    masses lower down are as often a look's own solid shadows as something to take off."""
    e = extras(rgb, fg, t)
    return np.asarray(fg, bool) & ~(e["mask"] if "other" in kinds else e["hair_mask"])


def summary(e: dict, fg_px: int) -> dict:
    """A JSON-able summary of an extras() result (no mask): flag, hair / other px and share of the figure, the blobs,
    and a one-line note for a tooltip."""
    hair = [b for b in e["blobs"] if b["kind"] == "hair"]; other = [b for b in e["blobs"] if b["kind"] == "other"]
    share = lambda n: round(n / max(1, fg_px), 4)
    parts = []
    if hair:
        parts.append(f"hair: {len(hair)} blob{'s' if len(hair) > 1 else ''} at the head / shoulders, "
                     f"{share(e['hair_px']) * 100:.1f} % of the figure")
    if other:
        parts.append(f"other: {len(other)} blob{'s' if len(other) > 1 else ''} lower down, "
                     f"{share(e['other_px']) * 100:.1f} % of the figure")
    return dict(flag=bool(e["flag"]), hair_px=int(e["hair_px"]), other_px=int(e["other_px"]),
                hair=share(e["hair_px"]), other=share(e["other_px"]),
                blobs=[dict(b) for b in e["blobs"]],
                note="; ".join(parts) or "clean")


def check(path) -> dict:
    """Load a figure image (on white) and check it: summary() of its extras."""
    rgb = np.asarray(Image.open(path).convert("RGB"))
    fg = foreground(rgb)
    return summary(extras(rgb, fg), int(fg.sum()))


# ----------------------------------------------------------------------------- cache

CHECK_V = 1   # bump when the check or TUNE changes what it finds


def cached(paths, cache_dir) -> dict:
    """{str(path): check(path)} for each path, remembered in `cache_dir/figure_check.json` keyed by the path, its size
    and mtime (and CHECK_V): only new or changed images are checked. The file keeps the paths of this call only (a
    candidate that's gone drops out). A path that can't be read maps to None."""
    cf = Path(cache_dir) / "figure_check.json"
    old = _load(cf)
    items = old.get("items", {}) if old.get("v") == CHECK_V else {}
    new, out, changed = {}, {}, False
    for p in paths:
        p = Path(p)
        try:
            st = p.stat()
        except OSError:
            out[str(p)] = None; continue
        h = hashlib.sha1(f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()
        if h not in items:
            try:
                items[h] = {"path": str(p), "r": check(p)}
            except (OSError, ValueError):
                out[str(p)] = None; continue
            changed = True
        new[h] = items[h]; out[str(p)] = items[h]["r"]
    if changed or len(new) != len(items):
        _save(cf, {"v": CHECK_V, "items": new})
    return out


def _load(cf: Path) -> dict:
    try:
        return json.loads(cf.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(cf: Path, store: dict) -> None:
    cf.parent.mkdir(parents=True, exist_ok=True)
    tmp = cf.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(store), encoding="utf-8"); os.replace(tmp, cf)
