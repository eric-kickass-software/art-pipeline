"""Generic hands, pass 5a (A11.16): where the generic hand loses its fingers, as review sheets, and the walk outputs
again with the fix. Nothing imports this module.

    python -m hdart.tools.character.hand_pass5 [--builds halforc.male human.male] [--steps compare suspects fixed walk]

Writes to <data>/work/review/2026-11-30-a11-hands-pass5/: compare_<build>.png (raw render | toon alone | joined on
the forearm (pass 4) | own hand), suspects_<build>.png (one on/off row per suspect), fixed_<build>.png (compare +
"pass 5"), numbers.json, and frames_ / walk_ files from hand_walk.run_walk. Renders are cached in
<code root>/work/cache/a11_hands4/.
"""
import argparse, json
from pathlib import Path

import numpy as np
from PIL import Image

from hdart.core import config
from hdart.imaging import imageops
from hdart.tools.character import rig
from hdart.tools.character import hand_proto as hp, hand_walk as hw

OUT = "work/review/2026-11-30-a11-hands-pass5"
VARIANT = {"halforc.male": "male.chunky", "human.male": "male.broad", "elf.female": "female.average"}
ARM = "armB"            # the near hand in both views (NEAR_SIDE: front L, back R; side_of(view, "armB"))
Z = 3                   # the zoom of the big panels (paint px x Z / 2: puppet px x Z)
HALF = 44               # half the crop (puppet px) round the hand


def raw_for(var, roll=0.0, sides="LR"):
    """The relaxed renders of a variant (both views, both sides), optionally with the forearm rolled."""
    if not roll:
        return hw.relaxed_raw(var)
    tag = f"{var}_roll{int(roll)}"
    raw = hw.cache_dir() / "mpfb" / tag
    jobs = [dict(j, roll=float(roll)) for j in hw.relaxed_jobs() if j["side"] in sides]
    hp.render_passes(raw, jobs=jobs, model="mpfb", variant=var, handle=hp.GRIP_MODE)
    return raw


def hand_centre(m, F=None):
    """Mid-hand on the paint canvas (the wrist plus half the own hand's reach along the hand axis)."""
    return np.array(m["end"]) + np.array(m["t"]) * 0.6 * m["own_l"]


def crop_paint(rgba, c, half=HALF, z=Z, bg=(236, 233, 228)):
    """A puppet-scale crop round c (paint px), shown z x puppet size (nearest), on a light ground."""
    im = hp._on(rgba, bg)
    hs = half * rig.S
    box = tuple(int(round(v)) for v in (c[0] - hs, c[1] - hs, c[0] + hs, c[1] + hs))
    sm = im.crop(box).resize((2 * half, 2 * half), Image.BOX)        # puppet size (rig px)
    return sm.resize((2 * half * z, 2 * half * z), Image.NEAREST), sm


def compose(B, view, parts):
    order = B["spec"]["views"][view]["order"]
    return np.asarray(rig.compose({n: (parts[n], None, None) for n in order}, order))


def label(im, text):
    im = im.copy(); hp._label(im, text, (4, 2), fill=(200, 20, 20)); return im


def strip(cells, labels, pad=6):
    return hw._row([label(c, "") for c in cells], labels, pad)


def stack(rows, bg=(250, 250, 250)):
    w = max(r.width for r in rows)
    sh = Image.new("RGB", (w, sum(r.height for r in rows)), bg); y = 0
    for r in rows:
        sh.paste(r, (0, y)); y += r.height
    return sh


def hand_len(hand_rgba, m, alpha=127):
    """The hand's reach past the wrist along the hand axis (paint px, 99.5th percentile of its opaque pixels)."""
    ys, xs = np.nonzero(hand_rgba[..., 3] > alpha)
    if not len(xs):
        return 0.0
    rel = np.stack([xs, ys], 1) - np.array(m["end"])
    return float(np.percentile(rel @ np.array(m["t"]), 99.5))


def raw_panel(R, size):
    """The raw normal pass of a render, cropped to the hand, as rendered (RGB = normal), on a light ground."""
    mask, N, _ = R["hand"]
    rgb = ((N + 1) * 127.5).clip(0, 255).astype(np.uint8)
    a = np.dstack([rgb, mask.astype(np.uint8) * 255])
    ys, xs = np.nonzero(mask)
    pad = 10
    box = (xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad)
    im = hp._on(a).crop(box)
    s = size / max(im.size)
    return im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)


def pad_to(im, size, bg=(250, 250, 250)):
    out = Image.new("RGB", (size, size), bg); out.paste(im, ((size - im.width) // 2, (size - im.height) // 2)); return out


def compare_cells(B, view, raw, G, extra=None):
    """[(label, big, small)] for the near hand of one view: raw | toon alone | joined (pass 4) | own (+ extra)."""
    info = G[view]["info"][ARM]; m, F = info["m"], info["F"]
    R = hp.passes(raw, f"{view}_relaxed_{m['side']}")
    c = hand_centre(m)
    size = 2 * HALF * Z
    cells = [("raw render (normals)", pad_to(raw_panel(R, size), size), None)]
    L = hp.toon(B, view, ARM, m, R, F, details=True, wrist_blend=False, keep=None)
    big, sm = crop_paint(L["hand"], c); cells.append(("toon alone (no join)", big, sm))
    own = hw.own_parts(B, view)
    gen = dict(own); gen.update(G[view]["hands"])
    big, sm = crop_paint(compose(B, view, gen), c); cells.append(("joined on forearm (pass 4)", big, sm))
    if extra is not None:
        big, sm = crop_paint(compose(B, view, dict(own, **extra[view]["hands"])), c)
        cells.append(("pass 5", big, sm))
    big, sm = crop_paint(compose(B, view, own), c); cells.append(("own hand", big, sm))
    return cells


def compare_sheet(B, raw, G, name, out, views=hp.CAMS, extra=None):
    rows = []
    for v in views:
        cells = compare_cells(B, v, raw, G, extra)
        rows.append(hw._row([b for _, b, _ in cells], [f"{v}: {l} ({Z}x)" for l, _, _ in cells]))
        smalls = [s for _, _, s in cells if s is not None]
        rows.append(hw._row(smalls, ["1x"] + [""] * (len(smalls) - 1)))
    sh = stack(rows)
    imageops.save(sh, out / f"{name}_{B['build']}.png")
    return sh


def near_cell(B, view, G, arm=ARM):
    """The near (or `arm`) hand of a generic set joined on the puppet (big, small)."""
    m = G[view]["info"][arm]["m"]
    return crop_paint(compose(B, view, dict(hw.own_parts(B, view), **G[view]["hands"])), hand_centre(m))


def widths(rgba, m, alpha=127):
    """(length past the wrist, width across) of a hand part (paint px; 99.5 / 1-99 percentiles)."""
    ys, xs = np.nonzero(rgba[..., 3] > alpha)
    rel = np.stack([xs, ys], 1) - np.array(m["end"])
    t = np.array(m["t"]); n = hp._perp(t)
    a = rel @ t; keep = a > 0
    w = rel[keep] @ n
    return round(float(np.percentile(a, 99.5)), 1), round(float(np.percentile(w, 99) - np.percentile(w, 1)), 1)


def suspect_rows(B, var, view="front"):
    """[(row title, [(label, G)])] and the numbers for each suspect, pass 4 first in each row."""
    raw = raw_for(var)
    base = dict(lw=hw.HAND_LW, inner=hp.INNER_LW, valley=hp.VALLEY, trim=hw.TRIM)
    G4 = hw.generic_hands(B, raw, **base)
    nums = {}
    rows = []
    # 1. the clip and trim
    info = G4[view]["info"][ARM]; m, F = info["m"], info["F"]
    R = hp.passes(raw, f"{view}_relaxed_{m['side']}")
    line = hw.cut_line(B, view, ARM)
    lower = hw.trim_lower(B["parts"][view][f"{ARM}.lower"], line)
    free = hp.toon(B, view, ARM, m, R, F, details=True, wrist_blend=True, keep=None)["hand"]
    kept = G4[view]["hands"][f"{ARM}.hand"]
    side = hw._side(free.shape[:2], line) > 0
    own_hand = B["parts"][view][f"{ARM}.hand"]
    nums["clip"] = dict(hand_px_unclipped=int((free[..., 3] > 127).sum()), hand_px_clipped=int((kept[..., 3] > 127).sum()),
                        hand_side_px_removed=int(((free[..., 3] > 127) & side & ~(kept[..., 3] > 127)).sum()),
                        trim_px_removed=int(((B["parts"][view][f"{ARM}.lower"][..., 3] > 127) & ~(lower[..., 3] > 127)).sum()),
                        own_len_w=widths(own_hand, m), generic_len_w_unclipped=widths(free, m),
                        generic_len_w_clipped=widths(kept, m), own_l=m["own_l"], wrist=m["wrist"], own_w=m["own_w"],
                        fit=dict(sa=round(F["sa"], 4), sc=round(F["sc"], 4), stretch=round(F["sc"] / F["sa"], 3)))
    rows.append(("1. clip at the cut / trim", [("pass 4 (join, trim 2)", G4),
                                               ("no join (no clip, no trim)", hw.generic_hands(B, raw, join=False, **base)),
                                               ("trim 6", hw.generic_hands(B, raw, **dict(base, trim=6.0))),
                                               ("no wrist blend", hw.generic_hands(B, raw, wrist_blend=False, **base))]))
    # 2. line widths
    lws = [("pass 4: lw .65, inner .3", base), ("inner .15", dict(base, inner=0.15)), ("inner .5", dict(base, inner=0.5)),
           ("lw 1.0", dict(base, lw=1.0)), ("lw .45, inner .5", dict(base, lw=0.45, inner=0.5)),
           ("+ grooves .03", dict(base, valley=0.03))]
    rows.append(("2. line widths", [(l, G4 if k is base else hw.generic_hands(B, raw, **k)) for l, k in lws]))
    nums["lines"] = {l: dict(hand_lw=round(max(1.5, k["lw"] * hp.measure(B, view, ARM)["lw"]), 2),
                             inner_ss=round(max(1.5, k["inner"] * max(1.5, k["lw"] * hp.measure(B, view, ARM)["lw"]) * hp.SS), 2))
                     for l, k in lws}
    nums["lines"]["arm_lw"] = hp.measure(B, view, ARM)["lw"]
    # 3. variants
    vs = [var] + [v for v in ("male.broad", "male.average", "male.chunky") if v != var]
    rows.append(("3. variant", [(("pass 4: " if v == var else "") + v, G4 if v == var else hw.generic_hands(B, raw_for(v), **base))
                                for v in vs]))
    # 4. forearm roll of the near hand
    side4 = hp.NEAR_SIDE[view]
    rl = []
    for r in (0, 30, 60, 90, -30, -60):
        Gr = G4 if r == 0 else hw.generic_hands(B, hw.relaxed_raw(var, {f"{view}_{side4}": r}), **base)
        rl.append((("pass 4: " if r == 0 else "") + f"roll {r}", Gr))
    rows.append((f"4. forearm roll ({view} near)", rl))
    # 5. colours
    Gm = hw.generic_hands(B, raw, skin=False, **base)
    key = hw.skin_key(B)
    rec = {v: dict(G4[v]) for v in G4}
    rec[view] = dict(G4[view], hands=dict(G4[view]["hands"]))
    hk = f"{ARM}.hand"
    rec[view]["hands"][hk] = hw.recolour(G4[view]["hands"][hk], G4[view]["bands"][hk], key)
    rows.append(("5. colours", [("pass 4: level colours", G4), ("measured arm colours", Gm), ("through the band (game)", rec),
                                ("shadow >= 12 % darker", hw.generic_hands(B, raw, **dict(base, contrast=0.12)))]))
    a = G4[view]["hands"][hk]; op = a[..., 3] > 250
    nums["colours"] = dict(levels=m["levels"], level_cols=[m["shadow"], m["lit"], m["hl"]],
                           measured=[hp.measure(B, view, ARM)[k] for k in ("shadow", "lit", "hl")],
                           distinct_opaque_cols=int(len(np.unique(a[op][:, :3], axis=0))))
    return rows, nums


def suspects_sheet(B, var, out, view="front"):
    rows, nums = suspect_rows(B, var, view)
    ims = []
    for title, cells in rows:
        bs = [near_cell(B, view, G) for _, G in cells]
        ims.append(hw._row([b for b, _ in bs], [f"{title}: {l}" if i == 0 else l for i, (l, _) in enumerate(cells)]))
        ims.append(hw._row([s for _, s in bs], ["1x"] + [""] * (len(bs) - 1)))
    imageops.save(stack(ims), out / f"suspects_{B['build']}.png")
    return nums


ROLLS = (-90, -60, -30, 0, 30, 60, 90)


def roll_sheet(B, var, out, rolls=ROLLS):
    """rolls_<build>.png: every hand (view x near / far) joined on the puppet at each forearm roll (row 4, wider)."""
    Gs = {r: hw.generic_hands(B, hw.relaxed_raw(var, {f"{v}_{s}": r for v in hp.CAMS for s in "LR"})) for r in rolls}
    rows = []
    for v in hp.CAMS:
        for arm in ("armB", "armA"):
            hand = "near" if hp.side_of(v, arm) == hp.NEAR_SIDE[v] else "far"
            bs = [near_cell(B, v, Gs[r], arm) for r in rolls]
            side = hp.side_of(v, arm)
            rows.append(hw._row([b for b, _ in bs], [f"{v} {hand} ({v}_{side}) roll {r}" for r in rolls]))
            rows.append(hw._row([s for _, s in bs], ["1x"] + [""] * (len(bs) - 1)))
    imageops.save(stack(rows), out / f"rolls_{B['build']}.png")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--builds", nargs="+", default=["halforc.male", "human.male"])
    ap.add_argument("--steps", nargs="+", default=["compare"])
    a = ap.parse_args(argv)
    out = config.data_dir() / OUT
    out.mkdir(parents=True, exist_ok=True)
    p = out / "numbers.json"
    nums = json.loads(p.read_text()) if p.exists() else {}
    for b in a.builds:
        B = hp.load(b, hw.CIDS.get(b))
        raw = raw_for(VARIANT[b])
        n = nums.setdefault(b, {})
        if "compare" in a.steps:
            G = hw.generic_hands(B, raw)
            compare_sheet(B, raw, G, "compare", out)
        if "fixed" in a.steps:
            L5 = hw.HAND_LOOK5
            G4 = hw.generic_hands(B, raw)
            G5 = hw.generic_hands(B, hw.relaxed_raw(VARIANT[b], L5["roll"]), **{k: L5[k] for k in hw.LOOK_KEYS})
            compare_sheet(B, raw, G4, "fixed", out, extra=G5)
            n["fixed"] = {v: {arm: dict(own=widths(B["parts"][v][f"{arm}.hand"], G5[v]["info"][arm]["m"]),
                                        pass4=widths(G4[v]["hands"][f"{arm}.hand"], G4[v]["info"][arm]["m"]),
                                        pass5=widths(G5[v]["hands"][f"{arm}.hand"], G5[v]["info"][arm]["m"]),
                                        levels4=G4[v]["info"][arm]["m"]["levels"], levels5=G5[v]["info"][arm]["m"]["levels"])
                              for arm in ("armA", "armB")} for v in hp.CAMS}
            n["fixed"]["note"] = "(length past the wrist, width across) in paint px; levels = (shadow, lit, highlight)"
        if "walk" in a.steps:
            _, _, var, wn = hw.run_walk(b, hp.mpfb_meta(), out, look=hw.HAND_LOOK5)
            n["walk"] = wn
        if "rolls" in a.steps:
            roll_sheet(B, VARIANT[b], out)
        if "suspects" in a.steps:
            n["suspects"] = suspects_sheet(B, VARIANT[b], out)
        print(f"[pass5] {b} done", flush=True)
    p.write_text(json.dumps(nums, indent=1))


if __name__ == "__main__":
    main()
