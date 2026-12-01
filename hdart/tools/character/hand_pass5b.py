"""Generic hands, pass 5b (A11.16): hand poses that read as a drawn hand at puppet size (relaxed_open, loose_fist from
blender/hand_mpfb_export.py POSE_DEF), the forearm roll per view and hand, and the toon's finger lines / shadow
(hand_proto.LOOK5B). Nothing imports this module.

    python -m hdart.tools.character.hand_pass5b [--builds halforc.male human.male elf.female] [--steps poses walk sweep]

Writes to <data>/work/review/2026-11-30-a11-hands-pass5/poses/: poses_<build>.png (rows front near / front far /
back near / back far; columns own | relaxed (5a) | relaxed_open | loose_fist, 3x and 1x), walk_<pose>_<build>_<view>.gif
and frames_<pose>_<build>_<view>.png (hand_walk.run_walk), sweep_<pose>_<build>.png (the roll sweep the rolls were
chosen from) and numbers.json. Renders are cached in <code root>/work/cache/a11_hands4/.
"""
import argparse, json

import numpy as np

from hdart.core import config
from hdart.imaging import imageops
from hdart.tools.character import hand_proto as hp, hand_walk as hw, hand_pass5 as h5

OUT = "work/review/2026-11-30-a11-hands-pass5/poses"
VARIANT = h5.VARIANT
NEW_POSES = ("relaxed_open", "loose_fist")
ARMS = (("front", "armB", "near"), ("front", "armA", "far"), ("back", "armB", "near"), ("back", "armA", "far"))


def view_key(view, arm):
    return f"{view}_{hp.side_of(view, arm)}"


def var_for(build, look):
    """The variant of a build in a look (look["variant"]: a name or {build: name}), else VARIANT (pass 5a)."""
    v = look.get("variant")
    v = v.get(build) if isinstance(v, dict) else v
    return v or VARIANT[build]


def generic(B, var, look):
    """generic_hands for a look (hw.HAND_LOOK* dict) on build B and variant var (None: var_for)."""
    look = dict(hw.HAND_LOOK4, **look)
    var = var or var_for(B["build"], look)
    raw = hw.relaxed_raw(var, hw.per_build(look.get("roll"), B["build"]), look["pose"],
                         hw.per_build(look.get("pitch"), B["build"]))
    return hw.generic_hands(B, raw, **{k: look[k] for k in hw.LOOK_KEYS})


def palm_width(rgba, m, alpha=127, lo=0.22, hi=0.42):
    """The palm's width without the thumb (paint px): the median, over slices across the hand axis between lo and hi
    x own_l past the wrist, of the longest run of opaque pixels (a thumb standing clear is a separate run)."""
    a = rgba[..., 3] > alpha
    t = np.array(m["t"]); n = hp._perp(t); e = np.array(m["end"])
    ws = []
    for f in np.linspace(lo, hi, 9):
        p = e + t * f * m["own_l"]
        s = np.arange(-120, 120.5, 0.5)
        q = p[None] + s[:, None] * n[None]
        x, y = np.round(q[:, 0]).astype(int), np.round(q[:, 1]).astype(int)
        ok = (x >= 0) & (y >= 0) & (x < a.shape[1]) & (y < a.shape[0])
        on = np.zeros(len(s), bool); on[ok] = a[y[ok], x[ok]]
        best = run = 0
        for v in on:
            run = run + 1 if v else 0
            best = max(best, run)
        ws.append(best * 0.5)
    return round(float(np.median(ws)), 1)


def sizes(B, G, view, arm):
    m = G[view]["info"][arm]["m"]
    own = B["parts"][view][f"{arm}.hand"]; gen = G[view]["hands"][f"{arm}.hand"]
    return dict(own=dict(zip(("len", "width"), h5.widths(own, m)), palm=palm_width(own, m)),
                generic=dict(zip(("len", "width"), h5.widths(gen, m)), palm=palm_width(gen, m)))


def cells_for(B, sets):
    """{(view, arm): [(label, big, small)]}: own, then each (label, G) of sets, the hand on the puppet's forearm."""
    out = {}
    for view, arm, hand in ARMS:
        G0 = sets[0][1]
        m = G0[view]["info"][arm]["m"]
        big, sm = h5.crop_paint(h5.compose(B, view, hw.own_parts(B, view)), h5.hand_centre(m))
        row = [("own hand", big, sm)]
        for lab, G in sets:
            b, s = h5.near_cell(B, view, G, arm)
            row.append((lab, b, s))
        out[(view, arm)] = row
    return out


def sheet(B, sets, name, out):
    rows = []
    for (view, arm), cells in cells_for(B, sets).items():
        hand = "near" if hp.side_of(view, arm) == hp.NEAR_SIDE[view] else "far"
        rows.append(hw._row([b for _, b, _ in cells], [f"{view} {hand}: {l} ({h5.Z}x)" for l, _, _ in cells]))
        rows.append(hw._row([s for _, _, s in cells], ["1x"] + [""] * (len(cells) - 1)))
    sh = h5.stack(rows)
    imageops.save(sh, out / f"{name}_{B['build']}.png")
    return sh


ROLLS = (-60, -30, 0, 30, 60, 90)


def sweep(B, var, pose, out, rolls=ROLLS, look=None):
    """sweep_<pose>_<build>.png: each hand (view x near / far) at each forearm roll, the 5b look."""
    base = dict(look or LOOK_BASE, pose=pose)
    Gs = [(f"roll {r}", generic(B, var, dict(base, roll={f"{v}_{s}": r for v in hp.CAMS for s in "LR"}))) for r in rolls]
    sheet(B, Gs, f"sweep_{pose}", out)


# the shared part of the pass 5b looks (rolls and fit per pose in hw.HAND_LOOK5B_*)
LOOK_BASE = dict(hw.HAND_LOOK5, look5b={}, fit_pose="relaxed")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--builds", nargs="+", default=["halforc.male", "human.male", "elf.female"])
    ap.add_argument("--steps", nargs="+", default=["poses"])
    ap.add_argument("--poses", nargs="+", default=list(NEW_POSES))
    a = ap.parse_args(argv)
    out = config.data_dir() / OUT
    out.mkdir(parents=True, exist_ok=True)
    p = out / "numbers.json"
    nums = json.loads(p.read_text()) if p.exists() else {}
    looks = {"relaxed_open": hw.HAND_LOOK5B_OPEN, "loose_fist": hw.HAND_LOOK5B_FIST}
    for b in a.builds:
        B = hp.load(b, hw.CIDS.get(b))
        var = VARIANT[b]
        n = nums.setdefault(b, {})
        if "sweep" in a.steps:
            for pose in a.poses:
                sweep(B, var_for(b, looks[pose]), pose, out, look=looks[pose])
        if "poses" in a.steps:
            sets = [("relaxed (5a)", generic(B, var, hw.HAND_LOOK5))]
            sets += [(f"{pose} ({var_for(b, looks[pose])})", generic(B, None, looks[pose])) for pose in NEW_POSES]
            sheet(B, sets, "poses", out)
            n["candidate"] = B["d"].name
            n["variant"] = var
            n["sizes"] = {f"{v} {h}": {lab: sizes(B, G, v, arm) for lab, G in sets} for v, arm, h in ARMS}
            n["sizes"]["note"] = "paint px (puppet = half): len past the wrist, width across (thumb included), palm without thumb"
            n["looks"] = {pose: dict(variant=var_for(b, looks[pose]), roll=hw.per_build(looks[pose]["roll"], b), across=hw.per_build(looks[pose]["across"], b),
                                     fit_pose=looks[pose]["fit_pose"], look5b=dict(hp.LOOK5B, **looks[pose]["look5b"]))
                          for pose in NEW_POSES}
            n["lines"] = {f"{v} {h}": dict(arm_lw=hp.measure(B, v, arm)["lw"],
                                           hand_lw=round(max(1.5, hw.HAND_LW * hp.measure(B, v, arm)["lw"]), 2))
                          for v, arm, h in ARMS}
        if "walk" in a.steps:
            for pose in a.poses:
                _, _, _, wn = hw.run_walk(b, hp.mpfb_meta(), out, look=dict(looks[pose], variant=var_for(b, looks[pose])), tag=f"_{pose}",
                                          ramp=False)
                n.setdefault("walk", {})[pose] = wn
        print(f"[pass5b] {b} done", flush=True)
    nums["pose_def"] = {k: v for k, v in hp.mpfb_meta()["pose_def"].items() if k in ("relaxed",) + NEW_POSES}
    p.write_text(json.dumps(nums, indent=1))


if __name__ == "__main__":
    main()
