"""Generic hands, pass 5c (A11.16): the mixed hand set (near hand relaxed_open, far hand loose_fist, hand_walk.
HAND_LOOK5C) with blunt fingertips and line widths that scale with the hand (hand_proto.LOOK5C); the final review
files. Nothing imports this module.

    python -m hdart.tools.character.hand_pass5c [--builds halforc.male human.male elf.female] [--steps summary compare walk]

Writes to <data>/work/review/2026-11-30-a11-hands-pass5/final/: summary.png (per build one row: the four hands, own
beside generic, 3x and 1x), compare_<build>.png (own | 5b open | 5b fist | 5c mixed, the hand_pass5b sheet layout),
walk_<build>_<view>.gif, walk64_<build>_<view>.gif and frames_<build>_<view>.png (hand_walk.run_walk), numbers.json.
"""
import argparse, json

from PIL import Image

from hdart.core import config
from hdart.imaging import imageops
from hdart.tools.character import hand_proto as hp, hand_walk as hw, hand_pass5 as h5, hand_pass5b as h5b

OUT = "work/review/2026-11-30-a11-hands-pass5/final"
BUILDS = ("halforc.male", "human.male", "elf.female")


def summary_rows(B, G, var):
    """Two image rows for a build: the four hands (front near, front far, back near, back far), own beside generic,
    at 3x; then the same at 1x."""
    cells = h5b.cells_for(B, [("generic", G)])
    big, small, labs = [], [], []
    for (view, arm), row in cells.items():
        hand = "near" if hp.side_of(view, arm) == hp.NEAR_SIDE[view] else "far"
        pose = G[view]["info"][arm]["m"]["pose"]
        for lab, b, s in row:
            big.append(b); small.append(s)
            labs.append(f"{view} {hand}: " + ("own" if lab == "own hand" else f"{pose}"))
    title = f"{B['build']} ({B['d'].name}, {var}), {h5.Z}x"
    return [hw._row(big, labs), hw._row(small, ["1x"] + [""] * (len(small) - 1))], title


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--builds", nargs="+", default=list(BUILDS))
    ap.add_argument("--steps", nargs="+", default=["summary", "compare", "walk"])
    a = ap.parse_args(argv)
    out = config.data_dir() / OUT
    out.mkdir(parents=True, exist_ok=True)
    p = out / "numbers.json"
    nums = json.loads(p.read_text()) if p.exists() else {}
    look = hw.HAND_LOOK5C
    rows = []
    for b in a.builds:
        B = hp.load(b, hw.CIDS.get(b))
        var = h5b.var_for(b, look)
        n = nums.setdefault(b, {})
        n.update(candidate=B["d"].name, variant=var, roll=look["roll"], pose=look["pose"], fit_pose=look["fit_pose"],
                 look5b=dict(hp.LOOK5B, **look["look5b"]),
                 line_scale={f"{v} {h}": round(hp.line_scale(hp.measure(B, v, arm), dict(hp.LOOK5B, **look["look5b"])), 3)
                             for v, arm, h in h5b.ARMS})
        if "summary" in a.steps or "compare" in a.steps:
            G = h5b.generic(B, var, look)
            if "summary" in a.steps:
                r, title = summary_rows(B, G, var)
                head = hw._row([Image.new("RGB", (900, 1), (250, 250, 250))], [title])
                rows += [head] + r
            if "compare" in a.steps:
                sets = [("5b relaxed_open", h5b.generic(B, var, hw.HAND_LOOK5B_OPEN)),
                        ("5b loose_fist", h5b.generic(B, var, hw.HAND_LOOK5B_FIST)), ("5c mixed", G)]
                h5b.sheet(B, sets, "compare", out)
        if "walk" in a.steps:
            _, _, _, wn = hw.run_walk(b, hp.mpfb_meta(), out, look=dict(look, variant=var), ramp=False)
            n["walk"] = wn
        print(f"[pass5c] {b} done", flush=True)
    if rows:
        imageops.save(h5.stack(rows), out / "summary.png")
    p.write_text(json.dumps(nums, indent=1, default=str))


if __name__ == "__main__":
    main()
