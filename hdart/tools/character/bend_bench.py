"""Bend bench (A11.14 prototype): before/after gifs and sheets of bending limbs (`puppet_bend`) against today's stiff
walk preview, on the CPU. Reads cut candidates (HD_DATA, read-only), writes only into `out`.

Run: python -m hdart.tools.character.bend_bench [out_dir]   (newest fitted cut candidate of each build in BUILDS)"""
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from hdart.tools.character import rig
from hdart.tools.character import puppet as pp
from hdart.tools.character import puppet_paint as ppaint
from hdart.tools.character import puppet_template as pt
from hdart.tools.character import puppet_bend as pb

BUILDS = ("halforc.male", "human.female")
BLENDS = (0.5, 1.0, 1.5)
ROOT = 0.3
BEST = 1.0          # the blend the soft-root pair and the hard pose use
FRAMES = 8
OUT = Path("P:/Tools/art-pipeline/work/review/2026-11-29-a11-bend")


def newest_fitted(build):
    root = ppaint.out_dir(build)
    for d in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True):
        f = d / "template.json"
        if f.exists() and (json.loads(f.read_text(encoding="utf-8")).get("from") or {}).get("fitted"):
            return d
    raise SystemExit(f"no fitted candidate for {build}")


def load(d, view):
    spec = ppaint.template_for(d)
    imgs = {n: np.asarray(Image.open(d / "parts" / view / f"{n}.png").convert("RGBA")) for n in spec["views"][view]["order"]}
    fig = d / f"figure_{view}.png"
    return spec, imgs, (np.asarray(Image.open(fig).convert("RGBA")) if fig.exists() else None)


FONT = ImageFont.load_default(size=15)


def panel(rgba, box, label):
    im = pp.on_bg(rgba).crop(box)
    t = Image.new("RGB", (im.width, im.height + 22), (50, 50, 55)); t.paste(im, (0, 22))
    ImageDraw.Draw(t).text((5, 3), label, fill=(255, 255, 255), font=FONT)
    return t


def row(tiles, gap=4):
    W = sum(t.width for t in tiles) + gap * (len(tiles) - 1); H = max(t.height for t in tiles)
    out = Image.new("RGB", (W, H), (30, 30, 30)); x = 0
    for t in tiles:
        out.paste(t, (x, 0)); x += t.width + gap
    return out


def col(tiles, gap=4):
    W = max(t.width for t in tiles); H = sum(t.height for t in tiles) + gap * (len(tiles) - 1)
    out = Image.new("RGB", (W, H), (30, 30, 30)); y = 0
    for t in tiles:
        out.paste(t, (0, y)); y += t.height + gap
    return out


def bbox(frames, pad=10):
    a = np.zeros(frames[0].shape[:2], bool)
    for f in frames:
        a |= f[..., 3] > 0
    ys, xs = np.nonzero(a); n = a.shape[0]
    return (max(0, xs.min() - pad), max(0, ys.min() - pad), min(n, xs.max() + pad), min(n, ys.max() + pad))


def gif(path, frames):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=120, loop=0)


def walk_gif(P, variants, path):
    """variants: [(label, blend or None for stiff, root)] -> one side-by-side gif; returns the frames' rgba per variant."""
    poses = [P.walk(i / FRAMES) for i in range(FRAMES)]
    out = {}
    for lab, bl, rt in variants:
        if bl is not None:
            P.set(bl, rt)
        out[lab] = [P.render(T, bend=bl is not None) for T in poses]
    box = bbox([f for fr in out.values() for f in fr])
    gif(path, [row([panel(out[lab][i], box, lab) for lab, _, _ in variants]) for i in range(FRAMES)])
    return out, poses


def mesh_still(P, T, path, box_pad=10):
    """A posed frame at scale s with the limb meshes drawn over it, edges coloured by weight (red upper, green lower,
    blue hand, white torso)."""
    cv = P.render(T); im = pp.on_bg(cv); dr = ImageDraw.Draw(im); s = P.s
    for k, L in P.limbs.items():
        D = L.deform(pb.transforms(T, k)) * s
        col_ = (L.W[:, [1, 2, 3]] * 255 + L.W[:, [0]] * 255).clip(0, 255).astype(int)
        for t in L.T[::1]:
            c = tuple(int(x) for x in col_[t].mean(0))
            dr.line([tuple(D[t[0]]), tuple(D[t[1]]), tuple(D[t[2]]), tuple(D[t[0]])], fill=c, width=1)
        for j in (1, 2):   # the joint planes and their blend zones
            p = (pb.transforms(T, k)["upper" if j == 1 else "lower"](L.ch["P"][j][None])[0]) * s
            r = L.radii[j] * s
            dr.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], outline=(255, 255, 0), width=2)
    b = bbox([cv], box_pad * s)
    im = im.crop(b)
    ImageDraw.Draw(im).text((6, 4), f"mesh: cell {3:g} rig px, blend {L.blend:g}, root {L.root:g}; yellow = joint radius",
                            fill=(0, 0, 0), font=FONT)
    im.save(path)


def joint_crops(P2, poses, path, build, view):
    """Zoomed shoulder / elbow / knee of the near limbs (armB, the near leg) at the walk's widest frames, scale 2:
    rows = stiff, blend 0.5 / 1.0 / 1.5."""
    near_leg = P2.B["order"][1]
    arm_i = int(np.argmax([abs(T["armB.upper"][2]) for T in poses]))
    leg_i = int(np.argmax([abs(T[f"{near_leg}.lower"][2] - T[f"{near_leg}.upper"][2]) for T in poses]))
    def at(T, k, j):
        jt = P2.B["joints"][k]; C = P2.B["C"][k]
        if j == 0:
            return T[f"{k}.upper"][1], jt["R"] * 2.0
        p0, p1, th = T[f"{k}.lower"]
        return p1, P2.limbs[k].radii[1] * 3.0
    spots = [("shoulder armB", arm_i, "armB", 0), ("elbow armB", arm_i, "armB", 1), (f"knee {near_leg}", leg_i, near_leg, 1)]
    rows = []
    for lab, bl in [("stiff", None)] + [(f"blend {b:g}", b) for b in BLENDS]:
        if bl is not None:
            P2.set(bl, ROOT)
        cache = {}
        tiles = []
        for name, fi, k, j in spots:
            if fi not in cache:
                cache[fi] = P2.render(poses[fi], bend=bl is not None)
            c, r = at(poses[fi], k, j); c = np.asarray(c) * 2; r = r * 2
            box = tuple(int(v) for v in (c[0] - r, c[1] - r, c[0] + r, c[1] + r))
            im = pp.on_bg(cache[fi]).crop(box).resize((240, 240), Image.NEAREST)
            tiles.append(panel(np.asarray(im.convert("RGBA")), (0, 0, 240, 240), f"{lab} | {name} f{fi}"))
        rows.append(row(tiles))
    col(rows).save(path)


def bench(out=OUT, peek=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); peek = Path(peek or out / "frames"); peek.mkdir(parents=True, exist_ok=True)
    times = {}
    for build in BUILDS:
        d = newest_fitted(build)
        hard_rows = []
        for view in ("front", "back"):
            spec, imgs, fig = load(d, view)
            P = pb.Puppet(spec, view, imgs, fig, s=1, blend=BEST, root=ROOT)
            # sanity: the stiff render is today's preview (puppet_paint.render_previews)
            B2, pieces = pt.rig_from(pt.rig_from_spec(spec, view), rig.pivots(spec, view, imgs))
            B2["rigid"] = (pieces, spec["views"][view]["order"])
            ref = pp.render(B2, view, 0.25)
            mine = P.render(P.walk(0.25), bend=False)
            mism = int(((ref[..., 3] > 0) != (mine[..., 3] > 0)).sum())
            variants = [("stiff (today)", None, 0)] + [(f"bend {b:g}, root {ROOT:g}", b, ROOT) for b in BLENDS]
            fr, poses = walk_gif(P, variants, out / f"{build}_{view}_walk_blend.gif")
            walk_gif(P, [("stiff (today)", None, 0), (f"bend {BEST:g}, root 0", BEST, 0.0), (f"bend {BEST:g}, root {ROOT:g}", BEST, ROOT)],
                     out / f"{build}_{view}_root.gif")
            P.set(BEST, ROOT)
            t0 = time.perf_counter()
            for T in poses:
                P.render(T)
            times[f"{build} {view} s1"] = (time.perf_counter() - t0) / len(poses)
            # zoom crops and the mesh still at the paint scale
            P2 = pb.Puppet(spec, view, imgs, fig, s=2, blend=BEST, root=ROOT)
            t0 = time.perf_counter(); P2.render(poses[0]); times[f"{build} {view} s2"] = time.perf_counter() - t0
            joint_crops(P2, poses, out / f"{build}_{view}_joints.png", build, view)
            if view == "front":
                P2.set(BEST, ROOT)
                mesh_still(P2, poses[2], out / f"{build}_front_mesh.png")
            # hard pose
            H = pb.hard_pose(P.B, view)
            hs = P.render(H, bend=False); hb = P.render(H)
            P.set(BEST, 0.0); hb0 = P.render(H); P.set(BEST, ROOT)
            box = bbox([hs, hb, hb0], 12)
            hard_rows.append(row([panel(hs, box, f"{view}: stiff"), panel(hb0, box, f"bend {BEST:g}, root 0"),
                                  panel(hb, box, f"bend {BEST:g}, root {ROOT:g}")]))
            for i in (1, 3, 5):   # frames to look at
                row([panel(fr[l][i], bbox([fr[l][i]]), l) for l in fr]).save(peek / f"frame_{build}_{view}_{i}.png")
            print(build, view, "stiff mismatch px vs preview:", mism, "radii", {k: {j: round(r, 1) for j, r in L.radii.items()} for k, L in P.limbs.items()})
        col(hard_rows).save(out / f"{build}_hardpose.png")
    print("render s per frame:", {k: round(v, 3) for k, v in times.items()})
    return times


if __name__ == "__main__":
    bench(*(sys.argv[1:3] or [OUT]))
