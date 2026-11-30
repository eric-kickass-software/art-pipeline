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


def relaxed_jobs():
    return [dict(name=f"{v}_relaxed_{s}", pose="relaxed", side=s, az=hp.CAMS[v][0], el=hp.CAMS[v][1])
            for v in hp.CAMS for s in "LR"]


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


def pick_levels(cnt, n_levels=5):
    """(shadow, lit, highlight) levels from an arm's level counts: lit = the most used level, shadow = the next darker
    used one (else one darker, but never level 0 unless the arm uses it: on light skins it is nearly the line colour),
    highlight = the next lighter used one (else lit: no highlight tone)."""
    tot = sum(cnt.values()) or 1
    used = sorted(lv for lv, n in cnt.items() if n / tot >= LEVEL_SHARE)
    lit = max(cnt, key=cnt.get) if cnt else n_levels // 2
    darker = [lv for lv in used if lv < lit]
    lighter = [lv for lv in used if lv > lit]
    shadow = darker[-1] if darker else (lit - 1 if lit >= 2 else lit)
    return shadow, lit, (lighter[0] if lighter else lit)


def skin_cols(B, view, arm):
    """The toon colours of one hand from the build's skin key at the levels its arm uses (part 2)."""
    key = skin_key(B)
    sh, lit, hl = pick_levels(arm_levels(B, view, arm), len(key))
    return dict(levels=(sh, lit, hl), shadow=list(key[sh]), lit=list(key[lit]), hl=list(key[hl]))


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


def trim_lower(lower, line):
    """The forearm part without what runs past its cut toward the hand (outline spurs the own hand used to continue)."""
    out = lower.copy()
    out[_side(lower.shape, line) > TRIM, 3] = 0
    return out


def keep_mask(lower, line):
    """Where the generic hand may show: the hand side of the cut, and under the forearm (grown 1 px: no gap)."""
    return (_side(lower.shape, line) > 0) | hp._dil(lower[..., 3] > 127, 1)


def generic_hands(B, raw, skin=True, wrist_blend=True, join=True):
    """{view: dict(hands={part: rgba}, bands={part: band}, info={arm: ...})}: both hands of each view swapped for the
    relaxed generic hand, fitted to the template's wrist (hand_proto.fit) and toon-shaded."""
    key = skin_key(B)
    res = {}
    for v in hp.CAMS:
        hands, bands, info = {}, {}, {}
        for arm in ("armA", "armB"):
            m = hp.measure(B, v, arm)
            if skin:
                m.update(skin_cols(B, v, arm))
            m["lw"] = max(1.5, HAND_LW * m["lw"])
            R = hp.passes(raw, f"{v}_relaxed_{m['side']}")
            F = hp.fit(R, m)
            line = cut_line(B, v, arm) if join else None
            keep = None
            if line is not None:
                lower = trim_lower(B["parts"][v][f"{arm}.lower"], line)
                hands[f"{arm}.lower"] = lower
                keep = keep_mask(lower, line)
            L = hp.toon(B, v, arm, m, R, F, details=True, wrist_blend=wrist_blend, keep=keep)
            hands[f"{arm}.hand"] = L["hand"]
            if skin:
                bands[f"{arm}.hand"] = band_of(L["hand"], key, sorted(set(m["levels"])), m["line"])
            info[arm] = dict(m=m, F=F, box=L["box"], wrist_canvas=hp.to_canvas(F, F["W"]).tolist())
        res[v] = dict(hands=hands, bands=bands, info=info)
    return res


def own_parts(B, view):
    return dict(B["parts"][view])


def walk_frames(B, view, parts, frames=FRAMES):
    """The walk of a part set, posed as puppet_paint.render_previews poses a candidate's walk gif (rig px, RGBA)."""
    spec = B["spec"]; order = spec["views"][view]["order"]
    P = rig.pivots(spec, view, parts)
    B2, pieces = pt.rig_from(ppaint.walk_rig(spec, view), P); B2["rigid"] = (pieces, order)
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


def walk_gifs(build, view, sets, out):
    """walk_<build>_<view>.gif (puppet size, rig px) and walk64_<build>_<view>.gif (the 64 px game size, shown 4x as
    puppet.py's walk_4dir_64.gif), the part sets side by side. sets: [(label, frames)]."""
    box = _bbox([f for _, fr in sets for f in fr])
    big, small = [], []
    for i in range(len(sets[0][1])):
        big.append(_row([pp.on_bg(fr[i]).crop(box) for _, fr in sets], [lab for lab, _ in sets]))
        small.append(_row([pp.on_bg(fr[i]).resize((64, 64), Image.BOX).resize((256, 256), Image.NEAREST)
                           for _, fr in sets], [lab for lab, _ in sets]))
    save_gif(big, out / f"walk_{build}_{view}.gif")
    save_gif(small, out / f"walk64_{build}_{view}.gif")
    return big, small


def frames_sheet(build, view, sets, rigB, out, half=40, z=3):
    """frames_<build>_<view>.png: every walk frame, cropped round each hand (far, near) and enlarged, one row per set."""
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
    imageops.save(sh, out / f"frames_{build}_{view}.png")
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


def run_walk(build, meta, out):
    B = hp.load(build, CIDS.get(build))
    var, vinfo = pick_variant(B, meta)
    raw = cache_dir() / "mpfb" / var
    hp.render_passes(raw, jobs=relaxed_jobs(), model="mpfb", variant=var, handle=hp.GRIP_MODE)
    G = generic_hands(B, raw)
    nums = dict(candidate=B["d"].name, **vinfo)
    for v in hp.CAMS:
        own = own_parts(B, v)
        gen = dict(own); gen.update(G[v]["hands"])
        fo, rigB = walk_frames(B, v, own)
        fg, _ = walk_frames(B, v, gen)
        sets = [("own hands", fo), (f"generic ({var})", fg)]
        walk_gifs(build, v, sets, out)
        frames_sheet(build, v, sets, rigB, out)
        nums[v] = {arm: dict(levels=i["m"]["levels"], wrist=i["m"]["wrist"], own_l=i["m"]["own_l"],
                             sa=round(i["F"]["sa"], 4), sc=round(i["F"]["sc"], 4)) for arm, i in G[v]["info"].items()}
    ramp_sheet(B, G, out)
    print(f"[hands4] {build}: {var}", flush=True)
    return B, G, var, nums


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
    p.write_text(json.dumps(nums, indent=1))


if __name__ == "__main__":
    main()
