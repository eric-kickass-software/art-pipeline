"""Generic hands, pass 8b (A11.16): pass 8's taper + point overshot (fingertips as spikes); milder tapers, no point.
Nothing imports this module.

    python -m hdart.tools.character.hand_pass8b [--builds ...] [--steps taper summary walk]

Writes to <data>/work/review/2026-12-01-a11-hands-pass8/ (pass 8's folder):
  taper_<build>.png   the four hands: 7b | gaps closed only up to 6 px | taper 0.1 | taper 0.2 | taper 0.2 no carve |
                      pass 8 (0.3 / 0.3) | own, 4x and 1x, pass 8's numbers under each (human.male, elf.female)
  summary.png         per build own | pass 7b | pass 8 | pass 8b;  walk_<build>_<view>.gif, frames_<build>_<view>.png
                      with HAND_LOOK8B
  numbers8b.json
"""
import argparse, json

from PIL import Image

from hdart.core import config
from hdart.imaging import imageops
from hdart.tools.character import hand_proto as hp, hand_walk as hw, hand_pass5 as h5, hand_pass5b as h5b
from hdart.tools.character import hand_pass6 as h6, hand_pass8 as p8

OUT = p8.OUT
BUILDS = p8.BUILDS
LOOK7B, LOOK8, LOOK8B = hw.HAND_LOOK7B, hw.HAND_LOOK8, hw.HAND_LOOK8B
_L8 = dict(l8=True, l8_simplify=1.5, gap_px=6.0, l8_deepen=10.0, l8_deepen_w=2.0, l8_point=0.0)
TAPER = (("7b", dict()),
         ("close_gaps 6 only", dict(gap_px=6.0)),
         ("taper 0.1 point 0", dict(_L8, l8_taper=0.1)),
         ("taper 0.2 point 0", dict(_L8, l8_taper=0.2)),
         ("pass 8 (0.3/0.3)", None),
         ("taper 0.1 round 0.6", dict(_L8, l8_taper=0.1, l8_round=0.6)),
         ("taper 0.1 round 0.8", dict(_L8, l8_taper=0.1, l8_round=0.8)),
         ("taper 0.1 round 0.8 no carve", dict(_L8, l8_taper=0.1, l8_round=0.8, l8_deepen=0.0)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--builds", nargs="+", default=list(BUILDS))
    ap.add_argument("--steps", nargs="+", default=["taper", "summary", "walk"])
    ap.add_argument("--no-8b", dest="with8b", action="store_false", help="taper sheet without the pass 8b column")
    a = ap.parse_args(argv)
    out = config.data_dir() / OUT
    out.mkdir(parents=True, exist_ok=True)
    nums = {}
    for b in a.builds:
        B = hp.load(b, hw.CIDS.get(b))
        n = nums.setdefault(b, {})
        var = h5b.var_for(b, LOOK8B)
        if "taper" in a.steps and b in ("human.male", "elf.female"):
            n["taper"] = p8.drawn_sheet(B, out, TAPER + ((("pass 8b", LOOK8B),) if a.with8b else ()), name="taper",
                                        title=f"{b}: tapers without a point (the mesh as 7b), {p8.Z}x and 1x; "
                                              "tip round = circle in tip / finger width (own about 0.57)")
        if "summary" in a.steps:
            sets = [("pass 7b", h5b.generic(B, h5b.var_for(b, LOOK7B), LOOK7B)),
                    ("pass 8", h5b.generic(B, h5b.var_for(b, LOOK8), LOOK8)),
                    ("pass 8b", h5b.generic(B, var, LOOK8B))]
            imageops.save(h5.stack(h6.summary_rows(B, sets, var)), out / f"summary_{b}.png")
        if "walk" in a.steps:
            _, _, _, wn = hw.run_walk(b, hp.mpfb_meta(), out, look=dict(LOOK8B, variant=var), ramp=False)
            n["walk"] = wn
        print(f"[pass8b] {b} done", flush=True)
    if "summary" in a.steps:
        parts = [Image.open(out / f"summary_{b}.png").convert("RGB") for b in BUILDS if (out / f"summary_{b}.png").exists()]
        imageops.save(h5.stack(parts), out / "summary.png")
    p = out / "numbers8b.json"
    cur = json.loads(p.read_text()) if p.exists() else {}
    for b, v in nums.items():
        cur.setdefault(b, {}).update(v)
    p.write_text(json.dumps(cur, indent=1, default=str))


if __name__ == "__main__":
    main()
