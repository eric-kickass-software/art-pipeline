"""Generic hands, pass 6 (A11.16): where the lines that cut through the fingers come from (a sheet per build with each
line source in its own colour), the inner lines taken from the render's finger ids (hand_proto.finger_lines), and the
pose relaxed_curl for both hands (hand_walk.HAND_LOOK6). Nothing imports this module.

    python -m hdart.tools.character.hand_pass6 [--builds halforc.male human.male elf.female] [--steps lines summary walk]

Writes to <data>/work/review/2026-11-30-a11-hands-pass6/: lines_<build>.png (the line sources, pass 5c above, pass 6
below, at the toon's 4x grid), summary.png (per build the four hands: own | pass 5c | pass 6, 3x and 1x),
walk_<build>_<view>.gif, walk64_<build>_<view>.gif, frames_<build>_<view>.png (hand_walk.run_walk), numbers.json.
"""
import argparse, json

import numpy as np
from PIL import Image

from hdart.core import config
from hdart.imaging import imageops
from hdart.tools.character import hand_proto as hp, hand_walk as hw, hand_pass5 as h5, hand_pass5b as h5b

OUT = "work/review/2026-11-30-a11-hands-pass6"
BUILDS = ("halforc.male", "human.male", "elf.female")
# the line sources, drawn in this order (later ones on top), and their colours
SOURCES = (("band", (200, 60, 200), 0.45), ("gap", (255, 255, 255), 0.5), ("dorsal", (0, 150, 60), 1.0),
           ("palmar", (0, 90, 40), 1.0), ("nail", (255, 120, 170), 1.0), ("edge", (20, 20, 20), 1.0),
           ("valley", (230, 200, 0), 1.0), ("crease", (255, 140, 0), 1.0), ("step", (230, 30, 30), 1.0),
           ("tendon", (0, 200, 230), 1.0), ("notch", (40, 60, 255), 1.0), ("finger", (0, 170, 140), 1.0))


def source_map(D):
    """The toon's fill (SS grid) with each line source of a toon(dbg=...) dict painted over it in its colour."""
    img = D["fill"].copy()
    H = D["H"]
    img[~H] = (236, 233, 228)
    for name, col, a in SOURCES:
        m = D.get(name)
        if m is None or not m.any():
            continue
        img[m] = img[m] * (1 - a) + np.array(col, np.float32) * a
    return Image.fromarray(img.clip(0, 255).astype(np.uint8))


def final_img(D):
    f = D["final"]
    im = Image.fromarray(f.clip(0, 255).astype(np.uint8))
    bg = Image.new("RGBA", im.size, (236, 233, 228, 255)); bg.alpha_composite(im)
    return bg.convert("RGB")


def _crop(D, ims):
    ys, xs = np.nonzero(D["H"])
    box = (max(0, xs.min() - 8), max(0, ys.min() - 8), xs.max() + 8, ys.max() + 8)
    return [im.crop(box) for im in ims]


def legend():
    im = Image.new("RGB", (1500, 20), (250, 250, 250))
    x = 6
    for name, col, _ in SOURCES:
        im.paste(Image.new("RGB", (14, 14), col), (x, 3)); hp._label(im, name, (x + 18, 3)); x += 18 + 8 * len(name) + 16
    return im


def lines_rows(B, var, look, title):
    """One sheet row for a look: per hand (front near / far, back near / far) the toon at 4x and its line sources."""
    dbg = {}
    look = dict(hw.HAND_LOOK4, **look)
    raw = hw.relaxed_raw(var, hw.per_build(look.get("roll"), B["build"]), look["pose"],
                         hw.per_build(look.get("pitch"), B["build"]))
    hw.generic_hands(B, raw, dbg=dbg, **{k: look[k] for k in hw.LOOK_KEYS})
    ims, labs = [], []
    for view, arm, hand in h5b.ARMS:
        D = dbg[(view, arm)]
        a, b = _crop(D, [final_img(D), source_map(D)])
        pose = hw.by_hand(look["pose"], view, hp.side_of(view, arm))
        ims += [a, b]; labs += [f"{view} {hand} ({pose}): toon 4x", "line sources"]
    return [hw._row([Image.new("RGB", (900, 1), (250, 250, 250))], [title]), hw._row(ims, labs)]


def summary_rows(B, sets, var):
    """A build's rows of summary.png: the four hands (front near / far, back near / far), each own | sets..., at
    h5.Z x (puppet px), then the same at 1x."""
    big, small, labs = [], [], []
    for (view, arm), row in h5b.cells_for(B, sets).items():
        hand = "near" if hp.side_of(view, arm) == hp.NEAR_SIDE[view] else "far"
        for lab, bg, sm in row:
            big.append(bg); small.append(sm); labs.append(f"{view} {hand}: {'own' if lab == 'own hand' else lab}")
    title = f"{B['build']} ({B['d'].name}, {var}), {h5.Z}x"
    head = hw._row([Image.new("RGB", (900, 1), (250, 250, 250))], [title])
    return [head, hw._row(big, labs), hw._row(small, ["1x"] + [""] * (len(small) - 1))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--builds", nargs="+", default=list(BUILDS))
    ap.add_argument("--steps", nargs="+", default=["lines", "summary", "walk"])
    ap.add_argument("--looks", nargs="+", default=["5c", "6"])
    a = ap.parse_args(argv)
    out = config.data_dir() / OUT
    out.mkdir(parents=True, exist_ok=True)
    p = out / "numbers.json"
    nums = json.loads(p.read_text()) if p.exists() else {}
    looks = {"5c": hw.HAND_LOOK5C, "5c+lines6": dict(hw.HAND_LOOK5C, look5b=dict(hp.LOOK6)), "6": hw.HAND_LOOK6}
    rows = []
    for b in a.builds:
        B = hp.load(b, hw.CIDS.get(b))
        n = nums.setdefault(b, {})
        if "sweep" in a.steps:          # sweep_relaxed_curl_<build>.png: the roll sweep the rolls were chosen from
            h5b.sweep(B, h5b.var_for(b, hw.HAND_LOOK6), "relaxed_curl", out, look=hw.HAND_LOOK6)
        if "lines" in a.steps:
            sheet = [legend()]
            for k in a.looks:
                if k in looks:
                    var = h5b.var_for(b, looks[k])
                    sheet += lines_rows(B, var, looks[k], f"{b} ({B['d'].name}, {var}), pass {k}")
            imageops.save(h5.stack(sheet), out / f"lines_{b}.png")
        look = looks["6"]
        var = h5b.var_for(b, look)
        n.update(candidate=B["d"].name, variant=var, roll=look["roll"], pose=look["pose"], fit_pose=look["fit_pose"],
                 look5b=dict(hp.LOOK5B, **look["look5b"]),
                 pose_def=hp.mpfb_meta()["pose_def"].get("relaxed_curl"))
        if "summary" in a.steps:
            sets = [("pass 5c", h5b.generic(B, var, looks["5c"])), ("pass 6", h5b.generic(B, var, look))]
            rows += summary_rows(B, sets, var)
            n["sizes"] = {f"{v} {h}": {lab: h5b.sizes(B, G, v, arm) for lab, G in sets} for v, arm, h in h5b.ARMS}
        if "walk" in a.steps:
            _, _, _, wn = hw.run_walk(b, hp.mpfb_meta(), out, look=dict(look, variant=var), ramp=False)
            n["walk"] = wn
        print(f"[pass6] {b} done", flush=True)
    if rows:
        imageops.save(h5.stack(rows), out / "summary.png")
    p.write_text(json.dumps(nums, indent=1, default=str))


if __name__ == "__main__":
    main()
