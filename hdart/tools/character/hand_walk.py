"""Generic hands, pass 4 (A11.16): the MakeHuman hand (hand_proto, pose `relaxed`, variant by choose_variant) on the
walking puppet of a cut candidate, in the colours of the build's own skin levels (its skin key and the levels its
forearm and hand bands use), with a skin index map (a band image) for the swapped hand; then the first weapons held in
the hand as three layers (part 3, see `weapons`). Nothing imports this module.

    python -m hdart.tools.character.hand_walk [--builds halforc.male elf.female human.male] [--stages walk weapons flux]

Writes gifs and sheets to <data>/work/review/2026-11-30-a11-hands-walk/; Blender renders are cached in
<code root>/work/cache/a11_hands4/ (never in the data folder's caches). Reads the candidates, writes nothing to them.

Code map: skin_cols (part 2: the build's levels -> toon colours), band_of (the hand's level map), generic_hands (the
swap per view), walk_frames (the walk as puppet_paint.render_previews poses it), walk_gifs / frames_sheet / ramp_sheet
(review files), weapons part: weapon_jobs, held_layers, weapon_sheet.
"""
import argparse, json
from pathlib import Path

import numpy as np
from PIL import Image

from hdart.core import config
from hdart.imaging import imageops
from hdart.tools.character import rig, puppet as pp, puppet_template as pt, puppet_paint as ppaint
from hdart.tools.character import hand_proto as hp

CIDS = {"halforc.male": "s1_1796031557", "elf.female": "s1_1796021610", "human.male": "s1_1796020891"}
OUT = "work/review/2026-11-30-a11-hands-walk"
FRAMES = 8
NOT_SKIN = ppaint.NOT_SKIN
LEVEL_SHARE = 0.06      # a level counts as used by an arm when it covers at least this share of its skin pixels
# a ramp of the race other than the painted one, to show the hand's level map recoloured like the game does
DEMO_RAMP = {"halforc": "pale_red", "elf": "pale_drow", "human": "tan"}


def cache_dir():
    return config.ROOT / "work" / "cache" / "a11_hands4"


def by_hand(x, view, side):
    """A look value that may differ for the near and far hand ({"near": a, "far": b}, pass 5c; NEAR_SIDE says which
    side is near per view); other values as they are."""
    if isinstance(x, dict) and set(x) == {"near", "far"}:
        return x["near" if side == hp.NEAR_SIDE[view] else "far"]
    return x


def pose_tag(pose):
    """The pose part of a render folder's name ("" for relaxed; pass 5c: near-<a>_far-<b> for a pose per hand)."""
    if isinstance(pose, dict):
        return f"_near-{pose['near']}_far-{pose['far']}"
    return "" if pose == "relaxed" else f"_{pose}"


def relaxed_jobs(roll=None, pose="relaxed", pitch=None):
    """The relaxed renders, both views and sides; roll: {"<view>_<side>": forearm roll (deg, hand_model roll_pitch)},
    missing = 0 (pass 4: no roll). pose (pass 5b): another plain pose of hands_mpfb.json (relaxed_open, loose_fist),
    rendered beside the relaxed one (generic_hands may fit on the relaxed render); pass 5c: {"near": a, "far": b}, a
    pose per hand (by_hand). pitch (pass 6b): {"<view>_<side>": forearm raised forward (deg)}, missing = 0."""
    roll = roll or {}; pitch = pitch or {}
    return [dict(name=f"{v}_{p}_{s}", pose=p, side=s, az=hp.CAMS[v][0], el=hp.CAMS[v][1],
                 roll=float(roll.get(f"{v}_{s}", 0.0)), pitch=float(pitch.get(f"{v}_{s}", 0.0)))
            for v in hp.CAMS for s in "LR" for p in dict.fromkeys(("relaxed", by_hand(pose, v, s)))]


def relaxed_raw(var, roll=None, pose="relaxed", pitch=None):
    """The relaxed (+ `pose`) renders of a variant (cached; one folder per roll set, pitch set and pose)."""
    roll = {k: r for k, r in (roll or {}).items() if r}
    pitch = {k: r for k, r in (pitch or {}).items() if r}
    tag = (var + pose_tag(pose) + "".join(f"_{k}{int(r)}" for k, r in sorted(roll.items()))
           + "".join(f"_p{k}{int(r)}" for k, r in sorted(pitch.items())))
    raw = cache_dir() / "mpfb" / tag
    hp.render_passes(raw, jobs=relaxed_jobs(roll, pose, pitch), model="mpfb", variant=var, handle=hp.GRIP_MODE)
    return raw


def pick_variant(B, meta):
    """choose_variant as pass 2/3: the across / along stretch the 2D fit needs for the reference variant."""
    ref = f"{hp.sex_of(B['build'])}.average"
    raw = cache_dir() / "mpfb" / ref
    hp.render_passes(raw, jobs=relaxed_jobs(), model="mpfb", variant=ref, handle=hp.GRIP_MODE)
    rs = []
    for v in hp.CAMS:
        for arm in ("armA", "armB"):
            m = hp.measure(B, v, arm)
            F = hp.fit(hp.passes(raw, f"{v}_relaxed_{m['side']}"), m)
            rs.append(F["sc"] / F["sa"])
    var, left = hp.choose_variant(meta, B["build"], float(np.median(rs)))
    return var, dict(ref=ref, ratio=round(float(np.median(rs)), 3), variant=var, stretch_left=round(left, 3))


# ----------------------------------------------------------------------------- part 2: skin from the levels
def skin_key(B):
    return [tuple(c) for c in json.loads((B["d"] / "meta.json").read_text(encoding="utf-8"))["skin_key"]]


def arm_levels(B, view, arm):
    """{level: pixel count} of an arm's forearm + own hand bands (skin only)."""
    cnt = {}
    for p in (f"{arm}.lower", f"{arm}.hand"):
        f = B["d"] / "bands" / view / f"{p}.png"
        a = np.asarray(Image.open(f).convert("RGBA"))
        r = a[..., 0][(a[..., 3] > 127) & (a[..., 0] != NOT_SKIN)]
        for lv, n in zip(*np.unique(r, return_counts=True)):
            cnt[int(lv)] = cnt.get(int(lv), 0) + int(n)
    return cnt


def _lum(c):
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


def pick_levels(cnt, n_levels=5, key=None, min_contrast=0.0, deep=False):
    """(shadow, lit, highlight) levels from an arm's level counts: lit = the most used level, shadow = the next darker
    used one (else one darker, but never level 0 unless the arm uses it: on light skins it is nearly the line colour),
    highlight = the next lighter used one (else lit: no highlight tone).
    min_contrast (pass 5, with the skin key): the shadow is the nearest used darker level at least this much darker
    than lit (luminance share), so the shading between the fingers shows (the half-orc's levels 2 and 3 differ ~7 %).
    deep (pass 5b): when no USED darker level is that much darker, any darker level of the key that is (never level
    0, nearly the line colour, unless the arm uses it); and when the shadow would equal lit (a mostly shadowed arm on
    its lowest usable level), lit moves up to the next lighter used level."""
    tot = sum(cnt.values()) or 1
    used = sorted(lv for lv, n in cnt.items() if n / tot >= LEVEL_SHARE)
    lit = max(cnt, key=cnt.get) if cnt else n_levels // 2
    darker = [lv for lv in used if lv < lit]
    lighter = [lv for lv in used if lv > lit]
    if deep and lighter and not darker and lit <= 1:
        lit, lighter = lighter[0], lighter[1:]
        darker = [lv for lv in used if lv < lit]
    shadow = darker[-1] if darker else (lit - 1 if lit >= 2 else lit)
    if min_contrast > 0 and key is not None:
        far = lambda lv: _lum(key[lv]) <= (1 - min_contrast) * _lum(key[lit])
        dp = [lv for lv in darker if far(lv)]
        if not dp and deep:
            dp = [lv for lv in range(1 if 0 not in used else 0, lit) if far(lv)]
        if dp:
            shadow = dp[-1]
    return shadow, lit, (lighter[0] if lighter else lit)


def skin_cols(B, view, arm, min_contrast=0.0, deep=False):
    """The toon colours of one hand from the build's skin key at the levels its arm uses (part 2)."""
    key = skin_key(B)
    sh, lit, hl = pick_levels(arm_levels(B, view, arm), len(key), key, min_contrast, deep)
    return dict(levels=(sh, lit, hl), shadow=list(key[sh]), lit=list(key[lit]), hl=list(key[hl]))


HAND_SHARE7 = 0.03      # pass 7: a level counts as used by the own hand from this share of its skin pixels


def hand_levels(B, view, arm):
    """{level: pixel count} of the figure's own hand band alone (skin only)."""
    a = np.asarray(Image.open(B["d"] / "bands" / view / f"{arm}.hand.png").convert("RGBA"))
    r = a[..., 0][(a[..., 3] > 127) & (a[..., 0] != NOT_SKIN)]
    return {int(lv): int(n) for lv, n in zip(*np.unique(r, return_counts=True))}


def tones7(B, view, arm, far_own=False, far_match=False, min_step=0.0):
    """Pass 7: the hand's tones from the build's skin key, as consecutive levels down from the own hand's main level:
    lit = the lighter of the levels the own hand and its arm use most, mid / shadow / dark = one, two, three levels darker, hl = one lighter when
    the own hand or its arm uses it. Level 0 (on light skins nearly the line colour) only when the arm or hand uses it.
    Returns skin_cols' dict with the tones present ("mid", "dark" may be missing: _look7 falls back) and every level in
    "levels" (lit's first three as skin_cols: shadow, lit, hl)."""
    key = skin_key(B)
    hc, ac = hand_levels(B, view, arm), arm_levels(B, view, arm)
    tot_h, tot_a = sum(hc.values()) or 1, sum(ac.values()) or 1
    used = {lv for lv, n in hc.items() if n / tot_h >= HAND_SHARE7} | {lv for lv, n in ac.items() if n / tot_a >= LEVEL_SHARE}
    # lit: the lighter of the own hand's and the arm's main levels (a far hand mostly in shadow keeps the forearm's lit
    # tone at the wrist; an arm mostly in shadow keeps the own hand's)
    lit = max(max(hc, key=hc.get) if hc else 0, max(ac, key=ac.get) if ac else 0)
    far = hp.side_of(view, arm) != hp.NEAR_SIDE[view]
    if far and far_own and hc:                      # pass 7b: a far hand's base from its own hand alone
        lit = max(hc, key=hc.get)
    floor = 0 if 0 in used else 1
    lit = max(lit, floor + 1)
    tones = {"lit": lit}
    kk = np.array(key, float)
    lv, prev = lit, lit
    for name in ("mid", "shadow", "dark"):          # one level down each, skipping a level too close to the last
        lv -= 1
        while min_step and lv >= floor and np.linalg.norm(kk[lv] - kk[prev]) < min_step:
            lv -= 1
        if lv < floor:
            break
        tones[name] = prev = lv
    if "shadow" not in tones:                       # always a shadow tone: the lowest usable level
        tones["shadow"] = tones.pop("mid", floor)
    if lit + 1 < len(key) and lit + 1 in used and np.linalg.norm(kk[lit + 1] - kk[lit]) >= min_step:
        tones["hl"] = lit + 1
    out = {k: list(key[lv]) for k, lv in tones.items()}
    lvls = sorted(set(tones.values()))
    out["levels"] = (tones["shadow"], lit, tones.get("hl", lit)) + tuple(lv for lv in lvls
                                                                       if lv not in (tones["shadow"], lit, tones.get("hl", lit)))
    out["tones"] = tones                            # which tones are real (_look7); "hl" below only feeds _shade
    if far and far_match and hc:                    # pass 7b: _look7 sets its form thresholds to the own hand's shares
        tot = sum(hc.values())
        out["share"] = {k: sum(n for l, n in hc.items() if (l >= lv if k == "lit" else l == lv)) / tot
                        for k, lv in tones.items() if k in ("lit", "mid")}
    out.setdefault("hl", out["lit"])
    return out


def hand_tones(B, view, arm, tones, contrast=0.0, deep=False):
    """A look's "tones" option: 3 (skin_cols), 7 (tones7) or a dict of tones7's pass 7b options (far_own, far_match,
    min_step)."""
    if isinstance(tones, dict):
        return tones7(B, view, arm, **tones)
    return tones7(B, view, arm) if tones == 7 else skin_cols(B, view, arm, contrast, deep)


def band_of(rgba, key, levels, line):
    """The swapped hand's band image (R = level, NOT_SKIN for the outline; A = coverage) from its toon colours: each
    pixel takes the nearest of its tones (the levels it was shaded in, and the line). The toon draws only those
    tones, so this is exact inside; the box-filtered rim and the detail lines (nails, creases: mixes) take the nearest."""
    a = rgba[..., 3] > 127
    cols = np.array([key[lv] for lv in levels] + [list(line)], float)
    d = ((rgba[..., :3].astype(float)[..., None, :] - cols[None, None]) ** 2).sum(-1)
    idx = d.argmin(-1)
    lv = np.array(list(levels) + [NOT_SKIN])[idx]
    out = np.zeros(rgba.shape[:2] + (4,), np.uint8)
    out[..., 0] = np.where(a, lv, 0); out[..., 3] = np.where(a, 255, 0)
    return out


def recolour(rgba, band, ramp):
    """A part recoloured in a ramp through its band (skin levels -> ramp colours; outline and clothes kept)."""
    out = rgba.copy()
    sk = (band[..., 3] > 127) & (band[..., 0] != NOT_SKIN) & (rgba[..., 3] > 0)
    ramp = np.array(ramp, np.uint8)
    out[sk, :3] = ramp[np.clip(band[sk, 0], 0, len(ramp) - 1)]
    return out


# ----------------------------------------------------------------------------- part 1: the swap and the walk
def cut_line(B, view, arm):
    """The forearm's cut at the wrist as a line (c0, normal toward the hand), fitted to where the forearm part meets the
    figure's own hand part; None if they don't touch."""
    P = B["parts"][view]
    lower, hand = P[f"{arm}.lower"][..., 3] > 127, P[f"{arm}.hand"][..., 3] > 127
    bnd = lower & hp._dil(hand, 2)
    if bnd.sum() < 4:
        return None
    pts = np.argwhere(bnd)[:, ::-1].astype(float)
    c0 = pts.mean(0)
    w, V = np.linalg.eigh(np.cov((pts - c0).T))
    nrm = V[:, 0]                                   # across the boundary's long direction
    hc = np.argwhere(hand)[:, ::-1].mean(0)
    if (hc - c0) @ nrm < 0:
        nrm = -nrm
    return c0, nrm


def _side(shape, line):
    gy, gx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    c0, n = line
    return (gx - c0[0]) * n[0] + (gy - c0[1]) * n[1]


HAND_LW = 0.65          # the hand's line width x the arm's: the figures draw their hands in thinner lines (at full size
                        # and in the 64 px walk the arm's full width made the generic hands dark claws)
TRIM = 2.0             # forearm pixels farther than this past its cut (the figure's line running on into the hand) go
# the generic hand's settings per pass (run_walk(look=...)): pass 4 as shipped, pass 5a after the side-by-side
HAND_LOOK4 = dict(roll=None, variant=None, lw=HAND_LW, inner=hp.INNER_LW, valley=hp.VALLEY, trim=TRIM, contrast=0.0,
                  pose="relaxed", fit_pose="relaxed", across=1.0, look5b=None, deep=False, tones=3)
LOOK_KEYS = ("lw", "inner", "valley", "trim", "contrast", "pose", "fit_pose", "across", "look5b", "deep", "tones")   # generic_hands options
# pass 5a (sheets in work/review/2026-11-30-a11-hands-pass5): the relaxed hand seen edge-on from the front camera was
# the main loss (the four fingers stacked behind each other: rolls_<build>.png), then the half-orc's near-equal shadow
# and lit levels and the inner lines that vanish at puppet size
HAND_LOOK5 = dict(HAND_LOOK4, roll={"front_L": 45.0, "front_R": 30.0, "back_R": -60.0, "back_L": 60.0},
             inner=0.5, valley=0.015, contrast=0.12)
# pass 5b (sheets in work/review/2026-11-30-a11-hands-pass5/poses): the poses relaxed_open / loose_fist, a roll per
# view and hand chosen from sweep_<pose>_<build>.png, the toon's finger lines and shadow (hp.LOOK5B)
HAND_LOOK5B_OPEN = dict(HAND_LOOK5, pose="relaxed_open", fit_pose="relaxed_open", look5b={}, valley=0.0, deep=True,
                        variant={"halforc.male": "male.broad"}, across={"halforc.male": 1.12},
                        roll={"front_L": 30.0, "front_R": 0.0, "back_R": -30.0, "back_L": 0.0})
HAND_LOOK5B_FIST = dict(HAND_LOOK5B_OPEN, pose="loose_fist", fit_pose="relaxed",
                        roll={"front_L": -30.0, "front_R": -30.0, "back_R": 60.0, "back_L": 30.0})
# pass 5c (work/review/2026-11-30-a11-hands-pass5/final): the near hand open, the far hand a loose fist (as the figures'
# own far hands), each with its 5b roll (the near / far roll keys don't overlap); blunt fingertips and line widths that
# scale with the hand (hp.LOOK5C)
HAND_LOOK5C = dict(HAND_LOOK5B_OPEN, pose={"near": "relaxed_open", "far": "loose_fist"},
                   fit_pose={"near": "relaxed_open", "far": "relaxed"}, look5b=dict(hp.LOOK5C),
                   roll={"front_L": 30.0, "back_R": -30.0, "front_R": -30.0, "back_L": 30.0})
# pass 6 (work/review/2026-11-30-a11-hands-pass6): both hands relaxed_curl (fitted on itself: on the relaxed render the
# curled hand came out a little shorter than the figures' own),
# the finger lines from the render's finger ids (hp.LOOK6: no straight notch lines, tendons or depth-step loops)
HAND_LOOK6 = dict(HAND_LOOK5C, pose="relaxed_curl", fit_pose="relaxed_curl", look5b=dict(hp.LOOK6),
                  roll={"front_L": 30.0, "back_R": -30.0, "front_R": -30.0, "back_L": 60.0})  # sweep_relaxed_curl_*.png
# (front far at 60: the thumb tip meets the index and leaves a ring; at -30 the curled fingers show as a row)
# pass 6b (work/review/2026-11-30-a11-hands-pass6b): both hands relaxed_hang (a relaxed hand, the fingers long and
# gently curved), the view per build and hand fitted to the own hand's mask (hand_pass6b sweep_*.png: roll and pitch),
# the four fingers' boundaries always lined and no shadow islands (hp.LOOK6B)
HAND_LOOK6B = dict(HAND_LOOK6, pose="relaxed_hang", fit_pose="relaxed_hang", look5b=dict(hp.LOOK6B),
                   # near hands: front_L, back_R; far hands: front_R, back_L
                   # (human.male's picks, front near from the top three: roll 30 pitch -20, three gap lines at 1x against
                   # two at roll 45 pitch 0; halforc.male: its own top picks; elf.female: human.male's views, its sweep
                   # not finished in pass 6b's time box)
                   roll={"*": {"front_L": 30.0, "front_R": -30.0, "back_R": -30.0, "back_L": 30.0},
                         "halforc.male": {"front_L": 45.0, "front_R": -30.0, "back_R": -30.0, "back_L": 75.0}},
                   pitch={"*": {"front_L": -20.0, "front_R": -20.0, "back_R": 20.0, "back_L": 0.0},
                          "halforc.male": {"front_L": -20.0, "front_R": 0.0, "back_R": 20.0, "back_L": 20.0}})
# pass 7 (work/review/2026-11-30-a11-hands-pass7): pass 6b's pose and views (elf.female's own sweep, see hand_pass7),
# the fingers outlined one by one and the fill in up to five tones of the ramp (hp.LOOK7, tones7)
HAND_LOOK7 = dict(HAND_LOOK6B, look5b=dict(hp.LOOK7), tones=7,
                  # near hands: front_L, back_R; far hands: front_R, back_L. elf.female: its own sweep's top picks
                  # (sweep_*_elf.female_relaxed_hang.png), except the back far hand: roll -90 pitch 20 by eye, the only
                  # view without the thumb hanging straight down and the fingers spread (every view with a better mask
                  # score has them); the same view for the other builds' back far hands
                  roll={"*": {"front_L": 30.0, "front_R": -30.0, "back_R": -30.0, "back_L": -90.0},
                        "halforc.male": {"front_L": 45.0, "front_R": -30.0, "back_R": -30.0, "back_L": -90.0},
                        "elf.female": {"front_L": 45.0, "front_R": -15.0, "back_R": -30.0, "back_L": -90.0}},
                  pitch={"*": {"front_L": -20.0, "front_R": -20.0, "back_R": 20.0, "back_L": 20.0},
                         "halforc.male": {"front_L": -20.0, "front_R": 0.0, "back_R": 20.0, "back_L": 20.0},
                         "elf.female": {"front_L": 20.0, "front_R": 20.0, "back_R": 20.0, "back_L": 20.0}})


# pass 7b (work/review/2026-11-30-a11-hands-pass7, summary.png column "pass 7b"): elf.female's front near hand back on
# pass 6b's view (roll 30 pitch -20; its sweep pick 45 / 20 left 14 px of finger lines at 1x), its other three views as
# pass 7 (front far -15 / 20 and back far -90 / 20 show the fingers as a row, 6b's views a fist; back near is the same);
# no mid-tone blotches (hp.LOOK7B); a ramp step under 18 RGB skipped (tones7 min_step: only halforc.male's levels 2 / 3,
# 15 apart, the next smallest step of the three ramps is 21). Far hands keep pass 7's tone base: far_own / far_match
# (far_tone_<build>.png) did not read closer to the own far hands (human.male's back far hand went dark and flipped at
# the wrist; the rest barely changed)
HAND_LOOK7B = dict(HAND_LOOK7, look5b=dict(hp.LOOK7B), tones=dict(min_step=18.0),
                   roll=dict(HAND_LOOK7["roll"], **{"elf.female": dict(HAND_LOOK7["roll"]["elf.female"], front_L=30.0)}),
                   pitch=dict(HAND_LOOK7["pitch"], **{"elf.female": dict(HAND_LOOK7["pitch"]["elf.female"], front_L=-20.0)}))


# pass 8 (work/review/2026-12-01-a11-hands-pass8): pass 7b with the drawn silhouette (hp.LOOK8: the mesh, pose, views and
# finger length as 7b)
HAND_LOOK8 = dict(HAND_LOOK7B, look5b=dict(hp.LOOK8))

# pass 8b (taper_<build>.png): pass 8 without the pointed tips (hp.LOOK8B)
HAND_LOOK8B = dict(HAND_LOOK7B, look5b=dict(hp.LOOK8B))


def per_build(x, build):
    """A look value that may be given per build ({"<build>": v, "*": default}); other values as they are."""
    if isinstance(x, dict) and (build in x or "*" in x):
        return x.get(build, x.get("*"))
    return x


def trim_lower(lower, line, trim=TRIM):
    """The forearm part without what runs past its cut toward the hand (outline spurs the own hand used to continue)."""
    out = lower.copy()
    out[_side(lower.shape, line) > trim, 3] = 0
    return out


def keep_mask(lower, line):
    """Where the generic hand may show: the hand side of the cut, and under the forearm (grown 1 px: no gap)."""
    return (_side(lower.shape, line) > 0) | hp._dil(lower[..., 3] > 127, 1)


def generic_hands(B, raw, skin=True, wrist_blend=True, join=True, lw=HAND_LW, inner=hp.INNER_LW, valley=hp.VALLEY,
                  trim=TRIM, contrast=0.0, pose="relaxed", fit_pose="relaxed", across=1.0, look5b=None, deep=False,
                  tones=3, dbg=None):
    """{view: dict(hands={part: rgba}, bands={part: band}, info={arm: ...})}: both hands of each view swapped for the
    relaxed generic hand, fitted to the template's wrist (hand_proto.fit) and toon-shaded.
    lw: the hand's line width x the arm's; inner, valley: hp.toon's inner-line width and groove lines; trim: TRIM;
    contrast: pick_levels' min_contrast. Pass 5b: pose (the render drawn), fit_pose (the render the fit is made on:
    "relaxed", or the pose itself), across (a palm wider than the fit by this, see hp.widen; dict per build allowed),
    look5b (hp.toon's finger lines / shadow options, None = off). Pass 5c: pose and fit_pose may be {"near", "far"}
    (by_hand), a pose per hand."""
    key = skin_key(B)
    res = {}
    across = per_build(across, B["build"])
    across = 1.0 if isinstance(across, dict) else across
    for v in hp.CAMS:
        hands, bands, info = {}, {}, {}
        for arm in ("armA", "armB"):
            m = hp.measure(B, v, arm)
            if skin:
                m.update(hand_tones(B, v, arm, tones, contrast, deep))
            m["lw"] = max(1.5, lw * m["lw"])
            p, fp = by_hand(pose, v, m["side"]), by_hand(fit_pose, v, m["side"])
            m["pose"] = p
            R = hp.passes(raw, f"{v}_{p}_{m['side']}")
            F = hp.fit(R if fp == p else hp.passes(raw, f"{v}_{fp}_{m['side']}"), m)
            if across != 1.0:
                hp.widen(F, across, 0.45 * m["own_l"])
            line = cut_line(B, v, arm) if join else None
            keep = None
            if line is not None:
                lower = trim_lower(B["parts"][v][f"{arm}.lower"], line, trim)
                hands[f"{arm}.lower"] = lower
                keep = keep_mask(lower, line)
            D = None if dbg is None else dbg.setdefault((v, arm), {})
            L = hp.toon(B, v, arm, m, R, F, details=True, wrist_blend=wrist_blend, keep=keep, inner=inner,
                        valley=valley, look5b=look5b, dbg=D)
            hands[f"{arm}.hand"] = L["hand"]
            if skin:
                bands[f"{arm}.hand"] = band_of(L["hand"], key, sorted(set(m["levels"])), m["line"])
            info[arm] = dict(m=m, F=F, box=L["box"], wrist_canvas=hp.to_canvas(F, F["W"]).tolist())
        res[v] = dict(hands=hands, bands=bands, info=info)
    return res


def own_parts(B, view):
    return dict(B["parts"][view])


def with_extra(order, extra):
    """The draw order with extra layers [(name, rgba, bone, after)] each inserted right after `after`."""
    order = list(order)
    for name, _, _, after in extra:
        order.insert(order.index(after) + 1, name)
    return order


def walk_frames(B, view, parts, frames=FRAMES, extra=()):
    """The walk of a part set, posed as puppet_paint.render_previews poses a candidate's walk gif (rig px, RGBA).
    extra: layers [(name, rgba, bone, after)] that move with `bone` (a held weapon and the fingers over it)."""
    spec = B["spec"]; base = spec["views"][view]["order"]
    P = rig.pivots(spec, view, {n: parts[n] for n in base})
    for name, rgba, bone, _ in extra:
        P[name] = (rgba, None, P[bone][2])
    order = with_extra(base, extra)
    B2, pieces = pt.rig_from(ppaint.walk_rig(spec, view), P)
    for name, _, bone, _ in extra:
        pieces[name] = (pieces[name][0], pieces[name][1], bone)
    B2["rigid"] = (pieces, order)
    return [pp.render(B2, view, i / frames) for i in range(frames)], B2


def _bbox(frames, pad=10):
    a = np.zeros(frames[0].shape[:2], bool)
    for f in frames:
        a |= f[..., 3] > 0
    ys, xs = np.nonzero(a)
    return (int(xs.min()) - pad, int(ys.min()) - pad, int(xs.max()) + pad, int(ys.max()) + pad)


def _row(ims, labels, pad=6, bg=(250, 250, 250)):
    w = sum(i.width for i in ims) + pad * (len(ims) + 1); h = max(i.height for i in ims) + 22
    out = Image.new("RGB", (w, h), bg); x = pad
    for im, lab in zip(ims, labels):
        out.paste(im, (x, 20)); hp._label(out, lab, (x, 4)); x += im.width + pad
    return out


def save_gif(frames, path, duration=120):
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration, loop=0)


def walk_gifs(build, view, sets, out, tag=""):
    """walk_<build>_<view>.gif (puppet size, rig px) and walk64_<build>_<view>.gif (the 64 px game size, shown 4x as
    puppet.py's walk_4dir_64.gif), the part sets side by side. sets: [(label, frames)]. tag: after "walk" / "walk64"
    in the names (pass 5b: "_<pose>")."""
    box = _bbox([f for _, fr in sets for f in fr])
    big, small = [], []
    for i in range(len(sets[0][1])):
        big.append(_row([pp.on_bg(fr[i]).crop(box) for _, fr in sets], [lab for lab, _ in sets]))
        small.append(_row([pp.on_bg(fr[i]).resize((64, 64), Image.BOX).resize((256, 256), Image.NEAREST)
                           for _, fr in sets], [lab for lab, _ in sets]))
    save_gif(big, out / f"walk{tag}_{build}_{view}.gif")
    save_gif(small, out / f"walk64{tag}_{build}_{view}.gif")
    return big, small


def frames_sheet(build, view, sets, rigB, out, half=40, z=3, tag=""):
    """frames_<build>_<view>.png: every walk frame, cropped round each hand (far, near) and enlarged, one row per set.
    tag: after "frames" in the name."""
    rows = []
    for arm, lab_arm in (("armA", "far"), ("armB", "near")):
        for lab, fr in sets:
            cells = []
            for i, f in enumerate(fr):
                _, bones = pp.pose(rigB, view, i / len(fr), "walk")
                sh_, el, wr = bones[arm]
                c = np.round(wr + hp._unit(wr - el) * 0.55 * half).astype(int)   # mid-hand, the wrist in view
                im = pp.on_bg(f).crop((c[0] - half, c[1] - half, c[0] + half, c[1] + half))
                cells.append(im.resize((im.width * z, im.height * z), Image.NEAREST))
            rows.append(_row(cells, [f"{lab_arm} hand, {lab}: frame {i}" for i in range(len(fr))]))
    w = max(r.width for r in rows)
    sh = Image.new("RGB", (w, sum(r.height for r in rows)), (250, 250, 250)); y = 0
    for r in rows:
        sh.paste(r, (0, y)); y += r.height
    imageops.save(sh, out / f"frames{tag}_{build}_{view}.png")
    return sh


def ramp_sheet(B, G, out):
    """ramp_<build>.png (front, rest pose): own | generic in the painted colours, then both recoloured through their
    bands in another ramp of the race (what the game does with the levels), then the generic hand's level map."""
    race = B["build"].split(".")[0]
    doc = ppaint.palette.palettes_doc()["groups"]["skin"]
    name = DEMO_RAMP.get(race)
    ramp = [tuple(int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)) for h in doc[name]["colors"]]
    cells, labs = [], []
    for v in hp.CAMS:
        order = B["spec"]["views"][v]["order"]
        bands = {n: np.asarray(Image.open(B["d"] / "bands" / v / f"{n}.png").convert("RGBA")) for n in order}
        own = own_parts(B, v)
        gen = dict(own); gen.update(G[v]["hands"])
        gb = dict(bands); gb.update(G[v]["bands"])
        comp = lambda P: np.asarray(rig.compose({n: (P[n], None, None) for n in order}, order))
        own_c = comp(own)
        fb = hp._figbox(own_c)
        crop = lambda a: hp._on(a).crop(fb).resize((320, int(320 * (fb[3] - fb[1]) / (fb[2] - fb[0]))), Image.LANCZOS)
        lv = np.zeros((rig.N, rig.N, 4), np.uint8)
        for n in order:
            b = gb[n]; a = b[..., 3] > 127
            lv[a] = 0
            sk = a & (b[..., 0] != NOT_SKIN)
            lv[sk, :3] = (np.clip(b[sk, 0], 0, 4)[:, None] * 50 + 30).astype(np.uint8); lv[a, 3] = 255
        own_r = comp({n: recolour(own[n], bands[n], ramp) for n in order})
        gen_r = comp({n: recolour(gen[n], gb[n], ramp) for n in order})
        m = G[v]["info"]["armB"]["m"]
        c = np.array(m["end"]) + np.array(m["t"]) * 0.5 * m["own_l"]
        zoom = lambda a: hp._zoom(a, c, 60, 320 / 120)
        cells += [crop(own_c), crop(comp(gen)), crop(own_r), crop(gen_r), crop(lv),
                  zoom(own_r), zoom(gen_r), zoom(lv)]
        labs += [f"{v}: own", f"{v}: generic", f"{v}: own in {name}", f"{v}: generic in {name}", f"{v}: generic levels",
                 f"near hand: own in {name}", f"near hand: generic in {name}", "near hand: generic levels"]
    sh = hp._grid([hp._label(c, l) for c, l in zip(cells, labs)], 8)
    imageops.save(sh, out / f"ramp_{B['build']}.png")


def run_walk(build, meta, out, look=None, tag="", ramp=True):
    """The walk outputs of a build (own | generic) into `out`. look: the generic hand's settings (HAND_LOOK4 = pass 4,
    the default; HAND_LOOK5, HAND_LOOK5B_OPEN / _FIST): roll (relaxed_jobs; a dict per build allowed), variant (None =
    pick_variant), and generic_hands' LOOK_KEYS. tag: in the walk / frames names. (Not LOOK4: that name is the FLUX
    part's look per build.)"""
    look = dict(HAND_LOOK4, **(look or {}))
    B = hp.load(build, CIDS.get(build))
    var, vinfo = pick_variant(B, meta)
    want = look.get("variant")
    want = want.get(build) if isinstance(want, dict) else want
    if want:
        var = vinfo["variant"] = want
    roll = per_build(look.get("roll"), build)
    raw = relaxed_raw(var, roll, look.get("pose", "relaxed"), per_build(look.get("pitch"), build))
    G = generic_hands(B, raw, **{k: look[k] for k in LOOK_KEYS})
    nums = dict(candidate=B["d"].name, roll=roll, **vinfo)
    for v in hp.CAMS:
        own = own_parts(B, v)
        gen = dict(own); gen.update(G[v]["hands"])
        fo, rigB = walk_frames(B, v, own)
        fg, _ = walk_frames(B, v, gen)
        sets = [("own hands", fo), (f"generic ({var})", fg)]
        walk_gifs(build, v, sets, out, tag)
        frames_sheet(build, v, sets, rigB, out, tag=tag)
        nums[v] = {arm: dict(levels=i["m"]["levels"], wrist=i["m"]["wrist"], own_l=i["m"]["own_l"],
                             sa=round(i["F"]["sa"], 4), sc=round(i["F"]["sc"], 4)) for arm, i in G[v]["info"].items()}
    if ramp:
        ramp_sheet(B, G, out)
    print(f"[hands4] {build}: {var}", flush=True)
    return B, G, var, nums


# ----------------------------------------------------------------------------- part 3: weapons held, three layers
WRES, WORTHO, WZSPAN = 1280, 6.0, 6.0      # the weapon renders: wide enough for a 2.3 hand-length blade
HELD = (("grip_hammer", "sword"), ("grip_saber", "sword"), ("grip_hammer", "mace"))


def weapons_doc():
    return json.loads((config.ROOT / "blender" / "assets" / "weapons.json").read_text(encoding="utf-8"))


def grip_radius_key(meta, grip, var, r):
    """The solved radius of a grip nearest a weapon's handle radius (the key in hands_mpfb.json) and the gap."""
    keys = list(meta["grips"][grip]["variants"][var])
    k = min(keys, key=lambda s: abs(float(s) - r))
    return k, round(r - float(k), 4)


def weapon_jobs(meta, var):
    """Relaxed (for the fit) and each held weapon per camera and side, at the weapon render size; the forearm roll as
    pass 3 (grip_build_jobs), the grip's pitch where it has one."""
    wd = weapons_doc()
    jobs = []
    for v in hp.CAMS:
        az, el = hp.CAMS[v]
        for s in "LR":
            near = s == hp.NEAR_SIDE[v]
            jobs.append(dict(name=f"{v}_relaxed_{s}", pose="relaxed", side=s, az=az, el=el))
            for grip, w in HELD:
                G = hp.mpfb_grip_def(grip)
                k, _ = grip_radius_key(meta, grip, var, wd[w]["r"])
                j = dict(name=f"{v}_{grip}_{w}_{s}", pose=grip, side=s, az=az, el=el, weapon=w, r=k)
                if G.get("pitch"):
                    j["pitch"] = G["pitch"]
                else:
                    j["roll"] = (hp.NEAR_ROLL if near else hp.FAR_ROLL)[v]
                jobs.append(j)
    return jobs


def grip_fit(F, Rg):
    """The relaxed hand's fit, re-anchored on the held render's own wrist and axis points (the roll / pitch move them
    in the render), same scales."""
    pts = Rg["info"]["pts"]
    W, A = np.array(pts["wrist"][:2]), np.array(pts["axis"][:2])
    a = hp._unit(A - W)
    return dict(F, W=W, a=a, c=hp._perp(a))


def held_layers(B, view, arm, raw, grip, weapon):
    """One hand holding a weapon: the toon layers under / weapon / fingers (+ held = the three composed) on the paint
    canvas, in the build's skin levels, with the cut-line join; and the trimmed forearm."""
    m = hp.measure(B, view, arm)
    m.update(skin_cols(B, view, arm)); m["lw"] = max(1.5, HAND_LW * m["lw"])
    Rr = hp.passes(raw, f"{view}_relaxed_{m['side']}")
    F = hp.fit(Rr, m)
    Rg = hp.passes(raw, f"{view}_{grip}_{weapon}_{m['side']}")
    line = cut_line(B, view, arm)
    lower = trim_lower(B["parts"][view][f"{arm}.lower"], line) if line is not None else B["parts"][view][f"{arm}.lower"]
    keep = keep_mask(lower, line) if line is not None else None
    L = hp.toon(B, view, arm, m, Rg, grip_fit(F, Rg), details=True, wrist_blend=True, keep=keep)
    L["lower"] = lower
    return L


def held_parts(B, view, arm, L):
    """(parts, extra) for a figure holding: the hand slot gets the under layer, the weapon and the fingers follow it in
    the draw order (so the forearm, drawn after, stays over both), moving with the hand."""
    parts = own_parts(B, view)
    parts[f"{arm}.hand"] = L["under"]; parts[f"{arm}.lower"] = L["lower"]
    h = f"{arm}.hand"
    extra = [(f"{arm}.weapon", L["weapon"], h, h), (f"{arm}.fingers", L["fingers"], h, f"{arm}.weapon")]
    return parts, extra


def _zoom_pad(rgba, c, half, size, bg=(236, 233, 228)):
    """A square crop round c (the ground colour where it runs off the canvas), scaled to size px."""
    im = Image.new("RGB", (2 * half, 2 * half), bg)
    x0, y0 = int(round(c[0])) - half, int(round(c[1])) - half
    im.paste(hp._on(rgba, bg), (-x0, -y0))
    return im.resize((size, size), Image.LANCZOS)


def compose_with(B, view, parts, extra):
    order = with_extra(B["spec"]["views"][view]["order"], extra)
    allp = dict(parts); allp.update({n: im for n, im, _, _ in extra})
    return np.asarray(rig.compose({n: (allp[n], None, None) for n in order}, order))


def weapon_sheet(B, raw, var, meta, out, gen_hands):
    """weapons_<build>.png: per held weapon, the near hand's three layers apart and composed (front), then on the
    puppet (front, back; near hand; the far hand front with the sword); and walk_weapon_<build>.gif (front | back, the
    sword in grip_hammer in the near hand, the other hand generic relaxed)."""
    wd = weapons_doc()
    build = B["build"]
    near, far = "armB", "armA"
    rows, nums = [], {}
    for grip, w in HELD:
        k, gap = grip_radius_key(meta, grip, var, wd[w]["r"])
        nums[f"{grip}+{w}"] = dict(r=wd[w]["r"], solved_r=float(k), gap=gap)
        L = held_layers(B, "front", near, raw, grip, w)
        x0, y0, x1, y1 = L["box"]
        cells = []
        for key in ("under", "weapon", "fingers", "held"):
            im = hp._on(Image.fromarray(L[key]).crop(L["box"]), (236, 233, 228))
            s = 300 / max(im.width, im.height)
            cells.append(hp._label(im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS),
                                   f"front near: {key}" + (f"\n{grip} + {w}" if key == "under" else "")))
        for v, arm in (("front", near), ("back", near)) + ((("front", far),) if w == "sword" and grip == "grip_hammer" else ()):
            Lv = L if (v, arm) == ("front", near) else held_layers(B, v, arm, raw, grip, w)
            parts, extra = held_parts(B, v, arm, Lv)
            other = far if arm == near else near
            parts[f"{other}.hand"] = gen_hands[v]["hands"][f"{other}.hand"]
            parts[f"{other}.lower"] = gen_hands[v]["hands"].get(f"{other}.lower", parts[f"{other}.lower"])
            comp = compose_with(B, v, parts, extra)
            bx = Lv["box"]; c = np.array([(bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2])
            half = int(max(bx[2] - bx[0], bx[3] - bx[1]) / 2 + 30)
            cells.append(hp._label(_zoom_pad(comp, c, half, 300), f"on the puppet: {v}, {'near' if arm == near else 'far'}"))
        rows.append(hp._grid(cells, 7))
    w_ = max(r.width for r in rows)
    sh = Image.new("RGB", (w_, sum(r.height for r in rows) + 30), (250, 250, 250)); y = 30
    hp._label(sh, f"{build} ({B['d'].name}), {var}: weapons from blender/assets/weapons.json held as three layers "
                  f"(under < weapon < fingers); " + "; ".join(f"{k}: handle r {n['r']} on the grip solved at {n['solved_r']}"
                                                                for k, n in nums.items()), (8, 8))
    for r in rows:
        sh.paste(r, (0, y)); y += r.height
    imageops.save(sh, out / f"weapons_{build}.png")
    # the walk, the sword in grip_hammer in the near hand
    sets = []
    for v in hp.CAMS:
        Lv = held_layers(B, v, near, raw, "grip_hammer", "sword")
        parts, extra = held_parts(B, v, near, Lv)
        parts[f"{far}.hand"] = gen_hands[v]["hands"][f"{far}.hand"]
        parts[f"{far}.lower"] = gen_hands[v]["hands"].get(f"{far}.lower", parts[f"{far}.lower"])
        fr, _ = walk_frames(B, v, parts, extra=extra)
        sets.append((v, fr))
    big = []
    for i in range(FRAMES):
        ims = [pp.on_bg(fr[i]).crop(_bbox(fr, 14)) for _, fr in sets]
        small = [pp.on_bg(fr[i]).resize((64, 64), Image.BOX).resize((256, 256), Image.NEAREST) for _, fr in sets]
        big.append(_row(ims + small, [f"{v}: sword, hammer grip" for v, _ in sets] + [f"{v}, 64 px x4" for v, _ in sets]))
    save_gif(big, out / f"walk_weapon_{build}.gif")
    return nums


def run_weapons(build, meta, out):
    B = hp.load(build, CIDS.get(build))
    var, _ = pick_variant(B, meta)
    raw = cache_dir() / "weapons" / var
    secs = hp.render_passes(raw, res=WRES, ortho=WORTHO, jobs=weapon_jobs(meta, var), model="mpfb", variant=var,
                            z_span=WZSPAN)
    G = generic_hands(B, cache_dir() / "mpfb" / var)
    nums = weapon_sheet(B, raw, var, meta, out, G)
    print(f"[hands4] {build}: weapons ({secs:.0f} s Blender)", flush=True)
    return dict(variant=var, blender_s=round(secs, 1), **nums)


# ----------------------------------------------------------------------------- part 4: one FLUX pass
LOOK4 = {"human.male": ("semichibi", "fair-skinned human")}


def run_flux(builds, meta, out, denoise=0.45):
    """flux.png: per build (front, rest pose, relaxed generic hands in the skin levels) own | generic | generic + FLUX
    (hand_proto.flux_route at `denoise`, one image per build: the far and near hand tiled, each twice)."""
    for k, v in LOOK4.items():
        hp.LOOK.setdefault(k, v)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    rows = []
    for build in builds:
        B = hp.load(build, CIDS.get(build))
        var, _ = pick_variant(B, meta)
        G = generic_hands(B, cache_dir() / "mpfb" / var)
        v = "front"; order = B["spec"]["views"][v]["order"]
        own = own_parts(B, v); gen = dict(own); gen.update(G[v]["hands"])
        comp = lambda P: np.asarray(rig.compose({n: (P[n], None, None) for n in order}, order))
        cg = comp(gen)
        centres, alpha = {}, {}
        for arm, a in (("armA", "far"), ("armB", "near")):
            m = G[v]["info"][arm]["m"]
            centres[a] = np.array(m["end"]) + np.array(m["t"]) * m["own_l"] * 0.45
            for p in hp.POSES:
                alpha[(p, a)] = G[v]["hands"][f"{arm}.hand"][..., 3]
        res, raw_out, init, mk = hp.flux_route(B, v, {p: cg for p in hp.POSES}, alpha, centres, denoise,
                                               cache=out / "raw" / f"{build}_flux4_{denoise:.2f}.png")
        raw_out.save(out / "raw" / f"{build}_flux4_{denoise:.2f}.png")
        cells = []
        for a in ("far", "near"):
            for src, lab in ((comp(own), "own"), (cg, "generic, skin levels"), (res["relaxed"], f"+ FLUX {denoise}")):
                cells.append(hp._label(_zoom_pad(src, centres[a], 70, 280), f"{build} {a}: {lab}"))
        rows.append(hp._grid(cells, 6))
    w = max(r.width for r in rows)
    sh = Image.new("RGB", (w, sum(r.height for r in rows)), (250, 250, 250)); y = 0
    for r in rows:
        sh.paste(r, (0, y)); y += r.height
    imageops.save(sh, out / "flux.png")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--builds", nargs="*", default=list(CIDS))
    ap.add_argument("--stages", nargs="*", default=["walk"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else config.data_dir() / OUT
    out.mkdir(parents=True, exist_ok=True)
    meta = hp.mpfb_meta()
    p = out / "numbers.json"
    nums = json.loads(p.read_text()) if p.exists() else {}
    for b in a.builds:
        if "walk" in a.stages:
            _, _, _, n = run_walk(b, meta, out)
            nums.setdefault(b, {})["walk"] = n
        if "weapons" in a.stages:
            nums.setdefault(b, {})["weapons"] = run_weapons(b, meta, out)
    if "flux" in a.stages:
        run_flux(a.builds, meta, out)
    p.write_text(json.dumps(nums, indent=1))


if __name__ == "__main__":
    main()
