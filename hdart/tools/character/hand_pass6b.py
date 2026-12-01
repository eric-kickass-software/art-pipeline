"""Generic hands, pass 6b (A11.16): the pose relaxed_hang (a relaxed hand, gently curved, the fingers still long) on both
hands, the view of each hand (forearm roll and pitch) fitted to the figure's own hand by a sweep scored against its
mask, the finger lines kept at puppet size (hp.LOOK6B) and hw.HAND_LOOK6B. Nothing imports this module.

    python -m hdart.tools.character.hand_pass6b [--builds ...] [--steps sweep lines summary walk] [--poses relaxed_hang]

Writes to <data>/work/review/2026-11-30-a11-hands-pass6b/: sweep_<hand>_<build>.png (the best view candidates with
their scores, the chosen one marked), lines_<build>.png, summary.png (own | pass 5c + lines6 | pass 6 | pass 6b, 3x and
1x), walk_<build>_<view>.gif, frames_<build>_<view>.png, numbers.json.

Code map: sweep_raw (one Blender run: a pose at every roll x pitch for the four hands), one_hand (generic_hands for one
hand on a given render), score (IoU against the own hand's mask past the wrist cut, gap lines at 1x, the share of the
fingers' backs seen, the fingers' share of the hand's length), gap_lines, sweep_sheet, main.
"""
import argparse, json

import numpy as np
from PIL import Image

from hdart.core import config
from hdart.imaging import imageops
from hdart.tools.character import hand_proto as hp, hand_walk as hw, hand_pass5 as h5, hand_pass5b as h5b
from hdart.tools.character import hand_pass6 as h6

OUT = "work/review/2026-11-30-a11-hands-pass6b"
BUILDS = ("halforc.male", "human.male", "elf.female")
POSE = "relaxed_hang"
ROLLS = tuple(range(-90, 91, 15))
PITCHES = (-20, 0, 20)
GAP_MIN = 6                     # a gap line counts at 1x (puppet px) from this long
TOP = 8                         # candidates per sweep sheet


def hand_name(view, arm):
    return f"{view}_{'near' if hp.side_of(view, arm) == hp.NEAR_SIDE[view] else 'far'}"


def sweep_raw(var, pose, rolls=ROLLS, pitches=PITCHES):
    """The four hands (front / back x near / far: one model side each) in `pose` at every roll x pitch, one Blender run
    (cached in <code root>/work/cache/a11_hands4/mpfb/sweep6b_<var>_<pose>). Render names <view>_<pose>_<side>_r<roll>_p<pitch>."""
    raw = hw.cache_dir() / "mpfb" / f"sweep6b_{var}_{pose}"
    jobs = []
    for view, arm, _ in h5b.ARMS:
        s = hp.side_of(view, arm)
        for r in rolls:
            for p in pitches:
                jobs.append(dict(name=f"{view}_{pose}_{s}_r{r}_p{p}", pose=pose, side=s, az=hp.CAMS[view][0],
                                 el=hp.CAMS[view][1], roll=float(r), pitch=float(p)))
    sec = hp.render_passes(raw, jobs=jobs, model="mpfb", variant=var, handle=hp.GRIP_MODE)
    if sec:
        print(f"[pass6b] rendered {len(jobs)} views of {var} {pose} in {sec:.0f}s", flush=True)
    return raw


_M = {}


def one_hand(B, view, arm, R, look, dbg=None):
    """generic_hands' work for one hand on the render R (the fit made on R itself): dict(hand, lower, m, F, line)."""
    look = dict(hw.HAND_LOOK4, **look)
    k = (B["build"], view, arm)
    if k not in _M:
        m = hp.measure(B, view, arm)
        m.update(hw.skin_cols(B, view, arm, look["contrast"], look["deep"]))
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


def gap_lines(D, z=2 * hp.SS):
    """The finger lines of a toon (dbg dict) at 1x (puppet px: SS grid / (2 SS)): the lengths (px) of the pieces at least
    GAP_MIN long, longest first, and of all pieces."""
    f = D.get("finger")
    if f is None or not f.any():
        return [], []
    h, w = f.shape
    small = f[:h - h % z, :w - w % z].reshape(h // z, z, w // z, z).any((1, 3))
    lens = sorted((int(np.ptp(c, 0).max()) + 1 for c in hp._components(small)), reverse=True)
    return [x for x in lens if x >= GAP_MIN], lens


def view_stats(R):
    """From the render alone: dorsal = share of the fingers' surface seen from the back (the d pass: back weight >
    palm weight), fingers = the four fingers' span along the hand axis over the hand's reach (render px)."""
    H = R["hand"][0]
    out = {}
    if "d" in R:
        wd, wp = R["d"][..., 1], R["d"][..., 2]
        fm = H & (np.maximum(wd, wp) > 0.2)
        out["dorsal"] = round(float((wd[fm] > wp[fm]).mean()), 2) if fm.any() else 0.0
    pts = R["info"]["pts"]
    W, A = (np.array(pts[k][:2]) for k in ("wrist", "axis"))
    a = hp._unit(A - W)
    ys, xs = np.nonzero(H)
    al = (np.stack([xs, ys], 1) - W) @ a
    reach = float(np.percentile(al, 99.7))
    if "f" in R:
        fy, fx = np.nonzero(H & (R["f"] >= 2))
        if len(fx):
            fa = (np.stack([fx, fy], 1) - W) @ a
            out["fingers"] = round(float((np.percentile(fa, 99.7) - np.percentile(fa, 1)) / reach), 2)
    return out


def score(B, view, arm, res, D, R):
    own = B["parts"][view][f"{arm}.hand"][..., 3] > 127
    gen = res["hand"][..., 3] > 127
    if res["line"] is not None:
        side = hw._side(own.shape, res["line"]) > 0
        own, gen = own & side, gen & side
    iou = float((own & gen).sum() / max(1, (own | gen).sum()))
    gaps, _ = gap_lines(D)
    st = view_stats(R)
    near = hp.side_of(view, arm) == hp.NEAR_SIDE[view]
    s = iou + 0.03 * min(len(gaps), 4) + 0.1 * st.get("fingers", 0.0)
    if near and st.get("dorsal", 1.0) < 0.5:          # the near hand shows the back of the hand
        s -= 0.15
    return dict(score=round(s, 3), iou=round(iou, 3), gaps=len(gaps), gap_px=gaps, **st)


def overlay(B, view, arm, res):
    """Own mask (red) and generic mask (blue) on the canvas, overlap purple."""
    own = B["parts"][view][f"{arm}.hand"][..., 3] > 127
    gen = res["hand"][..., 3] > 127
    im = np.full(own.shape + (4,), 0, np.uint8)
    im[own | gen, 3] = 255
    im[own & ~gen, :3] = (220, 60, 60); im[gen & ~own, :3] = (60, 90, 220); im[own & gen, :3] = (150, 90, 170)
    return im


def cell(B, view, arm, res):
    parts = hw.own_parts(B, view)
    parts[f"{arm}.hand"] = res["hand"]
    if res["lower"] is not None:
        parts[f"{arm}.lower"] = res["lower"]
    return h5.crop_paint(h5.compose(B, view, parts), h5.hand_centre(res["m"]))


def run_sweep(B, var, pose, look, out, choice=None):
    """Score every (roll, pitch) of a pose for the four hands of build B; sweep_<hand>_<build>.png per hand.
    choice: {hand_name: (roll, pitch)} picked by eye (else the top score). Returns {hand_name: dict(chosen, top)}."""
    raw = sweep_raw(var, pose)
    look = dict(look, pose=pose, fit_pose=pose)
    res_all = {}
    for view, arm, _ in h5b.ARMS:
        hn = hand_name(view, arm)
        s = hp.side_of(view, arm)
        cands = []
        for r in ROLLS:
            for p in PITCHES:
                R = hp.passes(raw, f"{view}_{pose}_{s}_r{r}_p{p}")
                D = {}
                res = one_hand(B, view, arm, R, look, dbg=D)
                sc = score(B, view, arm, res, D, R)
                cands.append(((r, p), sc, res))
        cands.sort(key=lambda c: -c[1]["score"])
        pick = tuple(choice[hn]) if choice and hn in choice else cands[0][0]
        top = cands[:TOP]
        if pick not in [c[0] for c in top]:
            top = top[:TOP - 1] + [c for c in cands if c[0] == pick]
        own_b, own_s = h5.crop_paint(h5.compose(B, view, hw.own_parts(B, view)), h5.hand_centre(top[0][2]["m"]))
        blocks = [hw._row([own_b, own_s], [f"own hand ({B['build']} {hn}, {pose})", "1x"])]
        for (r, p), sc, res in top:
            b, sm = cell(B, view, arm, res)
            ov, _ = h5.crop_paint(overlay(B, view, arm, res), h5.hand_centre(res["m"]))
            mark = "  << CHOSEN" if (r, p) == pick else ""
            lab = (f"roll {r} pitch {p}: score {sc['score']:.2f}{mark}\niou {sc['iou']:.2f} gaps {sc['gaps']} "
                   f"dorsal {sc.get('dorsal', 0):.2f} fingers {sc.get('fingers', 0):.2f}")
            blocks.append(hw._row([b, ov, sm], [lab, "red own / blue generic", "1x"]))
        rows = [hw._row(blocks[i:i + 3], [""] * len(blocks[i:i + 3])) for i in range(0, len(blocks), 3)]
        imageops.save(h5.stack(rows), out / f"sweep_{hn}_{B['build']}_{pose}.png")
        chosen = next(c for c in cands if c[0] == pick)
        res_all[hn] = dict(chosen=dict(roll=pick[0], pitch=pick[1], **chosen[1]),
                           top=[dict(roll=c[0][0], pitch=c[0][1], **c[1]) for c in cands[:3]])
        print(f"[pass6b] {B['build']} {pose} {hn}: pick {pick} {chosen[1]}", flush=True)
    return res_all


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--builds", nargs="+", default=list(BUILDS))
    ap.add_argument("--steps", nargs="+", default=["sweep", "lines", "summary", "walk"])
    ap.add_argument("--poses", nargs="+", default=[POSE])
    a = ap.parse_args(argv)
    out = config.data_dir() / OUT
    out.mkdir(parents=True, exist_ok=True)
    p = out / "numbers.json"
    nums = json.loads(p.read_text()) if p.exists() else {}
    look6b = hw.HAND_LOOK6B
    looks = {"5c+lines6": dict(hw.HAND_LOOK5C, look5b=dict(hp.LOOK6)), "6": hw.HAND_LOOK6, "6b": look6b}
    rows = []
    for b in a.builds:
        B = hp.load(b, hw.CIDS.get(b))
        n = nums.setdefault(b, {})
        var = h5b.var_for(b, look6b)
        if "sweep" in a.steps:
            for pose in a.poses:
                n.setdefault("sweep", {})[pose] = run_sweep(B, var, pose, look6b, out, hw.per_build(SWEEP_PICK, b))
        if "lines" in a.steps:
            sheet = [h6.legend()]
            for k in ("5c+lines6", "6b"):
                sheet += h6.lines_rows(B, h5b.var_for(b, looks[k]), looks[k], f"{b} ({B['d'].name}), pass {k}")
            imageops.save(h5.stack(sheet), out / f"lines_{b}.png")
        if "summary" in a.steps:
            sets = [(f"pass {k}", h5b.generic(B, h5b.var_for(b, looks[k]), looks[k])) for k in looks]
            rows += h6.summary_rows(B, sets, var)
            imageops.save(h5.stack(rows[-3:]), out / f"summary_{b}.png")
            G = sets[-1][1]
            n["roll"] = hw.per_build(look6b["roll"], b); n["pitch"] = hw.per_build(look6b["pitch"], b)
            n["pose"] = look6b["pose"]; n["look5b"] = dict(hp.LOOK5B, **look6b["look5b"])
            n["pose_def"] = hp.mpfb_meta()["pose_def"].get(look6b["pose"])
            n["sizes"] = {}
            for v, arm, h in h5b.ARMS:
                sz = {lab: h5b.sizes(B, Gs, v, arm) for lab, Gs in sets}
                own = sz["pass 6b"]["own"]
                sz["len_over_width"] = {"own": round(own["len"] / own["width"], 2),
                                        **{lab: round(s["generic"]["len"] / s["generic"]["width"], 2) for lab, s in sz.items()
                                           if isinstance(s, dict) and "generic" in s}}
                n["sizes"][f"{v} {h}"] = sz
            # gap lines at 1x of the chosen look
            D = {}
            raw = hw.relaxed_raw(var, hw.per_build(look6b["roll"], b), look6b["pose"], hw.per_build(look6b["pitch"], b))
            hw.generic_hands(B, raw, dbg=D, **{k: dict(hw.HAND_LOOK4, **look6b)[k] for k in hw.LOOK_KEYS})
            n["gap_lines_1x"] = {f"{v} {h}": gap_lines(D[(v, arm)])[0] for v, arm, h in h5b.ARMS}
            n["view_stats"] = {f"{v} {h}": view_stats(hp.passes(raw, f"{v}_{look6b['pose']}_{hp.side_of(v, arm)}"))
                               for v, arm, h in h5b.ARMS}
        if "walk" in a.steps:
            _, _, _, wn = hw.run_walk(b, hp.mpfb_meta(), out, look=dict(look6b, variant=var), ramp=False)
            n["walk"] = wn
        print(f"[pass6b] {b} done", flush=True)
    if rows:                                    # summary.png: every build's rows so far (runs per build allowed)
        parts = [Image.open(out / f"summary_{b}.png").convert("RGB") for b in BUILDS if (out / f"summary_{b}.png").exists()]
        imageops.save(h5.stack(parts), out / "summary.png")
    cur = json.loads(p.read_text()) if p.exists() else {}       # merged per build (runs may overlap)
    for b, v in nums.items():
        cur.setdefault(b, {}).update(v)
    p.write_text(json.dumps(cur, indent=1, default=str))


SWEEP_PICK = {}                 # {build: {hand_name: (roll, pitch)}}: the views picked by eye from the sweep sheets


if __name__ == "__main__":
    main()
