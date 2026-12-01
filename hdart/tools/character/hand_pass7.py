"""Generic hands, pass 7 (A11.16): depth and finger separation by line and shade, the finger length and the mesh as
they are. Every finger outlined as its own shape, the fill in up to five tones of the build's ramp (hp.LOOK7,
hw.tones7, hw.HAND_LOOK7). Nothing imports this module.

    python -m hdart.tools.character.hand_pass7 [--builds ...] [--steps steps sweep summary walk]

Writes to <data>/work/review/2026-11-30-a11-hands-pass7/: steps_<build>.png (per hand: own | 6b | + finger outlines |
+ form shading | + contact shadows, 4x and 1x), sweep_<hand>_<build>_relaxed_hang.png (elf.female's own view sweep),
summary.png (own | pass 6b | pass 7 | pass 7 look on the 5c poses, 3x and 1x), walk_<build>_<view>.gif,
frames_<build>_<view>.png, numbers.json (tones per hand, inner-line px at 1x, views).

Code map: one_hand (generic_hands for one hand on a given render, tones 3 or 7), STEP_LOOKS, steps_sheet, run_sweep
(hand_pass6b's sweep scored on one_hand here), line_px_1x, tones_used, main.
"""
import argparse, json

import numpy as np
from PIL import Image

from hdart.core import config
from hdart.imaging import imageops
from hdart.tools.character import hand_proto as hp, hand_walk as hw, hand_pass5 as h5, hand_pass5b as h5b
from hdart.tools.character import hand_pass6 as h6, hand_pass6b as h6b

OUT = "work/review/2026-11-30-a11-hands-pass7"
BUILDS = ("halforc.male", "human.male", "elf.female")
POSE = "relaxed_hang"
Z = 4

LOOK7 = hw.HAND_LOOK7
LOOK7B = hw.HAND_LOOK7B     # pass 7b: summary column "pass 7b" and the walk (see hw.HAND_LOOK7B)
LOOK7_5C = dict(hw.HAND_LOOK5C, look5b=dict(hp.LOOK7), tones=7)       # pass 7's look on pass 5c's poses and views
STEP_LOOKS = (("pass 6b", hw.HAND_LOOK6B),
              ("+ finger outlines", dict(LOOK7, look5b=dict(hp.LOOK7, l7_form=False, l7_contact=False))),
              ("+ form shading", dict(LOOK7, look5b=dict(hp.LOOK7, l7_contact=False))),
              ("+ contact shadows (pass 7)", LOOK7))
# the views chosen from the sweeps by eye ({build: {hand_name: (roll, pitch)}}; the rest: the top score). The choices are
# in hw.HAND_LOOK7's roll / pitch
SWEEP_PICK = {"elf.female": {"back_far": (-90, 20)}}

_M = {}


def one_hand(B, view, arm, R, look, dbg=None):
    """generic_hands' work for one hand on the render R (the fit made on R itself): dict(hand, lower, m, F, line)."""
    look = dict(hw.HAND_LOOK4, **look)
    k = (B["build"], view, arm, repr(look["tones"]), look["contrast"], look["deep"], look["lw"])
    if k not in _M:
        m = hp.measure(B, view, arm)
        m.update(hw.hand_tones(B, view, arm, look["tones"], look["contrast"], look["deep"]))
        m["lw"] = max(1.5, look["lw"] * m["lw"])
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


def render_for(B, look, view, arm):
    """The render of a hand in a look (its pose, roll and pitch for this build)."""
    look = dict(hw.HAND_LOOK4, **look)
    b = B["build"]
    raw = hw.relaxed_raw(h5b.var_for(b, look), hw.per_build(look.get("roll"), b), look["pose"], hw.per_build(look.get("pitch"), b))
    return hp.passes(raw, f"{view}_{hw.by_hand(look['pose'], view, hp.side_of(view, arm))}_{hp.side_of(view, arm)}")


def cell(B, view, arm, res, z=Z):
    parts = hw.own_parts(B, view)
    parts[f"{arm}.hand"] = res["hand"]
    if res["lower"] is not None:
        parts[f"{arm}.lower"] = res["lower"]
    return h5.crop_paint(h5.compose(B, view, parts), h5.hand_centre(res["m"]), z=z)


def line_px_1x(D, res):
    """The inner lines at 1x (puppet px): (mean width, total length) of the line mask (dbg finger + runon + palm line)
    box-filtered to puppet size and thresholded at half cover."""
    f = D.get("finger")
    if f is None:
        return None
    f = f | D.get("runon", np.zeros_like(f))
    z = 2 * hp.SS
    h, w = f.shape
    cov = f[:h - h % z, :w - w % z].reshape(h // z, z, w // z, z).mean((1, 3))
    on = cov >= 0.5
    if not on.any():
        return dict(width=0.0, length=0, dark_px=0)
    lens = [int(np.ptp(c, 0).max()) + 1 for c in hp._components(on)]
    return dict(width=round(float(on.sum()) / max(1, sum(lens)), 2), length=int(sum(lens)), dark_px=int(on.sum()),
                pieces=len(lens))


def tones_used(res, share=0.02):
    """The tones (key levels) the hand's skin shows at the paint size, as {level: share} (levels >= share)."""
    m = res["m"]
    names = [k for k in hp.TONES7 if k in m.get("tones", {k: 0 for k in ("shadow", "lit", "hl")})]
    a = res["hand"]
    sk = a[..., 3] > 200
    cols = np.array([m[k] for k in names], float)
    px = a[sk, :3].astype(float)
    if not len(px):
        return {}
    d = ((px[:, None] - cols[None]) ** 2).sum(-1)
    idx = d.argmin(1)[d.min(1) < 30]
    out = {}
    for i, n in zip(*np.unique(idx, return_counts=True)):
        s = n / max(1, len(px))
        if s >= share:
            out[names[i]] = round(float(s), 3)
    return out


def steps_sheet(B, out):
    """steps_<build>.png: per hand own | each STEP_LOOKS column, at Z x and 1x. Returns {hand: numbers}."""
    rows, nums = [], {}
    for view, arm, hand in h5b.ARMS:
        big, small, labs = [], [], []
        res0 = None
        for lab, look in STEP_LOOKS:
            R = render_for(B, look, view, arm)
            D = {}
            res = one_hand(B, view, arm, R, look, dbg=D)
            res0 = res0 or res
            b, s = cell(B, view, arm, res)
            big.append(b); small.append(s); labs.append(f"{view} {hand}: {lab}")
            if look is LOOK7:
                nums[f"{view} {hand}"] = dict(line_1x=line_px_1x(D, res), tones=tones_used(res),
                                              levels=res["m"].get("tones"))
        ob, os_ = h5.crop_paint(h5.compose(B, view, hw.own_parts(B, view)), h5.hand_centre(res0["m"]), z=Z)
        big.append(ob); small.append(os_); labs.append(f"{view} {hand}: own")
        rows.append(hw._row(big, labs))
        rows.append(hw._row(small, ["1x"] + [""] * (len(small) - 1)))
    head = hw._row([Image.new("RGB", (900, 1), (250, 250, 250))], [f"{B['build']} ({B['d'].name}), {Z}x and 1x"])
    imageops.save(h5.stack([head] + rows), out / f"steps_{B['build']}.png")
    return nums


def run_sweep(B, var, pose, look, out, choice=None):
    """hand_pass6b.run_sweep with this pass's one_hand (pass 7 look): sweep_<hand>_<build>_<pose>.png per hand."""
    raw = h6b.sweep_raw(var, pose)
    look = dict(look, pose=pose, fit_pose=pose)
    res_all = {}
    for view, arm, _ in h5b.ARMS:
        hn = h6b.hand_name(view, arm)
        s = hp.side_of(view, arm)
        cands = []
        for r in h6b.ROLLS:
            for p in h6b.PITCHES:
                R = hp.passes(raw, f"{view}_{pose}_{s}_r{r}_p{p}")
                D = {}
                res = one_hand(B, view, arm, R, look, dbg=D)
                sc = h6b.score(B, view, arm, res, D, R)
                cands.append(((r, p), sc, res))
        cands.sort(key=lambda c: -c[1]["score"])
        pick = tuple(choice[hn]) if choice and hn in choice else cands[0][0]
        top = cands[:h6b.TOP]
        if pick not in [c[0] for c in top]:
            top = top[:h6b.TOP - 1] + [c for c in cands if c[0] == pick]
        own_b, own_s = h5.crop_paint(h5.compose(B, view, hw.own_parts(B, view)), h5.hand_centre(top[0][2]["m"]))
        blocks = [hw._row([own_b, own_s], [f"own hand ({B['build']} {hn}, {pose})", "1x"])]
        for (r, p), sc, res in top:
            b, sm = cell(B, view, arm, res, z=h5.Z)
            ov, _ = h5.crop_paint(h6b.overlay(B, view, arm, res), h5.hand_centre(res["m"]))
            mark = "  << CHOSEN" if (r, p) == pick else ""
            lab = (f"roll {r} pitch {p}: score {sc['score']:.2f}{mark}\niou {sc['iou']:.2f} gaps {sc['gaps']} "
                   f"dorsal {sc.get('dorsal', 0):.2f} fingers {sc.get('fingers', 0):.2f}")
            blocks.append(hw._row([b, ov, sm], [lab, "red own / blue generic", "1x"]))
        rows = [hw._row(blocks[i:i + 3], [""] * len(blocks[i:i + 3])) for i in range(0, len(blocks), 3)]
        imageops.save(h5.stack(rows), out / f"sweep_{hn}_{B['build']}_{pose}.png")
        chosen = next(c for c in cands if c[0] == pick)
        res_all[hn] = dict(chosen=dict(roll=pick[0], pitch=pick[1], **chosen[1]),
                           top=[dict(roll=c[0][0], pitch=c[0][1], **c[1]) for c in cands[:5]])
        print(f"[pass7] {B['build']} {pose} {hn}: pick {pick} {chosen[1]}", flush=True)
    return res_all


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--builds", nargs="+", default=list(BUILDS))
    ap.add_argument("--steps", nargs="+", default=["steps", "summary", "walk"])
    a = ap.parse_args(argv)
    out = config.data_dir() / OUT
    out.mkdir(parents=True, exist_ok=True)
    p = out / "numbers.json"
    nums = {}
    looks = {"6b": hw.HAND_LOOK6B, "7": LOOK7, "7b": LOOK7B}      # pass 7b: the 5c-poses column gave way to 7b
    rows = []
    for b in a.builds:
        B = hp.load(b, hw.CIDS.get(b))
        n = nums.setdefault(b, {})
        var = h5b.var_for(b, LOOK7)
        if "sweep" in a.steps:
            n.setdefault("sweep", {})[POSE] = run_sweep(B, var, POSE, LOOK7, out, hw.per_build(SWEEP_PICK, b))
        if "steps" in a.steps:
            n["hands"] = steps_sheet(B, out)
        if "summary" in a.steps:
            sets = [(f"pass {k}", h5b.generic(B, h5b.var_for(b, looks[k]), looks[k])) for k in looks]
            rows += h6.summary_rows(B, sets, var)
            imageops.save(h5.stack(rows[-3:]), out / f"summary_{b}.png")
            n["roll"] = hw.per_build(LOOK7B["roll"], b); n["pitch"] = hw.per_build(LOOK7B["pitch"], b)
            n["pose"] = LOOK7B["pose"]; n["variant"] = var
            n["look7"] = dict(hp.LOOK5B, **LOOK7B["look5b"]); n["tones"] = LOOK7B["tones"]
        if "walk" in a.steps:
            _, _, _, wn = hw.run_walk(b, hp.mpfb_meta(), out, look=dict(LOOK7B, variant=var), ramp=False)
            n["walk"] = wn
        print(f"[pass7] {b} done", flush=True)
    if rows:
        parts = [Image.open(out / f"summary_{b}.png").convert("RGB") for b in BUILDS if (out / f"summary_{b}.png").exists()]
        imageops.save(h5.stack(parts), out / "summary.png")
    cur = json.loads(p.read_text()) if p.exists() else {}
    for b, v in nums.items():
        cur.setdefault(b, {}).update(v)
    p.write_text(json.dumps(cur, indent=1, default=str))


if __name__ == "__main__":
    main()
