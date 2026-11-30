"""Bend bench (A11.15): review gifs of bending limbs (`puppet_bend`) for chosen cut candidates, a few frames as PNGs,
the strip-vs-dense difference and render times, on the CPU. Reads cut candidates (HD_DATA, read-only), writes only
into `out`.

Run: python -m hdart.tools.character.bend_bench [out_dir]"""
import sys
import time
from pathlib import Path
import numpy as np
from hdart.tools.character import puppet_bend as pb
from hdart.tools.character import puppet_paint as ppaint

CANDS = (("human.male", "s1_1796020891"), ("human.female", "s1_1796021136"), ("elf.male", "s1_1796021371"),
         ("elf.female", "s1_1796021610"), ("halforc.male", "s1_1796031557"))
OUT = Path("P:/Tools/art-pipeline/work/review/2026-11-30-a11-bend-preview")
PEEK = (("walk", 2), ("flex", 4))   # frames written as PNGs (flex 4 = 90 degrees)


def strip_vs_dense(P, Pd, clip):
    """Per frame: pixels that differ, how many of the figure's pixels that is, silhouette (alpha) mismatches and the
    mean channel difference over the figure's pixels."""
    rows = []
    for T, _ in pb.clip_poses(P, clip):
        a, b = P.render(T).astype(int), Pd.render(T).astype(int)
        fig = (a[..., 3] > 0) | (b[..., 3] > 0)
        dif = np.abs(a - b).max(-1)
        rows.append(((dif > 0).sum(), (dif > 0).sum() / fig.sum(), ((a[..., 3] > 0) != (b[..., 3] > 0)).sum(),
                     np.abs(a - b)[fig].mean()))
    return np.array(rows, float)


def bench(out=OUT, cands=CANDS, compare=2):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for i, (build, cid) in enumerate(cands):
        d = ppaint.out_dir(build) / cid
        for view in ("front", "back"):
            for clip in pb.CLIPS:
                t0 = time.perf_counter()
                pb.bend_preview(build, cid, view, clip, out=out / f"{build}_{cid}")
                print(f"{build} {view} {clip}: gif {time.perf_counter() - t0:.1f} s")
            spec, imgs, fig = pb.load(d, view)
            P = pb.Puppet(spec, view, imgs, fig)
            for clip, fi in PEEK:
                frames, _ = pb.preview_frames(P, clip)
                frames[fi].save(out / f"{build}_{view}_{clip}_f{fi}.png")
            if P.notes:
                print("  notes:", P.notes)
            if i < compare:
                Pd = pb.Puppet(spec, view, imgs, fig, mesh="dense")
                D = np.concatenate([strip_vs_dense(P, Pd, c) for c in pb.CLIPS])
                print(f"  strip vs dense ({view}, walk + flex, {len(D)} frames): differing px max {D[:, 0].max():.0f} "
                      f"mean {D[:, 0].mean():.0f} ({D[:, 1].max():.1%} / {D[:, 1].mean():.1%} of the figure), "
                      f"silhouette px max {D[:, 2].max():.0f}, mean channel diff max {D[:, 3].max():.2f} mean {D[:, 3].mean():.2f}")


if __name__ == "__main__":
    bench(*(sys.argv[1:2] or [OUT]))
