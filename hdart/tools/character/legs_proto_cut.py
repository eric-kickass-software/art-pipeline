"""Legs test 2 (A11.19), the cut side: reads a build's kept fit proposal and Eric's saved joints and cuts the approved
figure again (no fit, nothing written into the data), or fits a new figure image in memory, and writes what
legs_proto.py needs into a scratch folder. It uses main's puppet_cut (proposal_for, cut_view, posed, saved_joints), so
it runs with PYTHONPATH at a checkout of main; legs_proto.py calls it in a subprocess.

    python -m hdart.tools.character.legs_proto_cut masks <build> <view> <out_dir>
        -> <out>/<build>_<view>_cut.json (joints in file px, placement), <build>_<view>_<part>.png (own masks, file px),
           <build>_<view>_walk_old.png (walk frames of the cut with Eric's joints)
    python -m hdart.tools.character.legs_proto_cut walk <build> <view> <image> <out_png>
        -> walk frames of a fresh in-memory fit of <image> (about 40 s, nothing kept)
"""
import json, sys
from pathlib import Path

import numpy as np
from PIL import Image

from hdart.tools.character import puppet_cut as pc, puppet_template as pt, rig

LEG_PARTS = ("legA.upper", "legA.lower", "legA.hand", "legB.upper", "legB.lower", "legB.hand")
PHASES = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875)


def to_file(mask, crop, box, size):
    """A canvas-px bool mask -> file px (the inverse of place())."""
    sub = Image.fromarray((mask[box[1]:box[3], box[0]:box[2]] * 255).astype(np.uint8))
    sub = np.asarray(sub.resize((crop[2] - crop[0], crop[3] - crop[1]), Image.BILINEAR)) > 127
    out = np.zeros(size[::-1], bool); out[crop[1]:crop[3], crop[0]:crop[2]] = sub
    return out


def pt_file(p, crop, box):
    k = (crop[2] - crop[0]) / (box[2] - box[0])
    return [round(crop[0] + (p[0] * rig.S - box[0]) * k, 2), round(crop[1] + (p[1] * rig.S - box[1]) * k, 2)]


def strip(c, spec):
    ims = [pc.posed(c, spec, ph).convert("RGB") for ph in PHASES]
    w, h = ims[0].size
    sh = Image.new("RGB", (w * len(ims), h), "white")
    for i, im in enumerate(ims):
        sh.paste(im, (i * w, 0))
    return sh


def masks(build, view, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    spec, path, h, p = pc._proposal_of(build, view)
    sv = pc.saved_joints(build, view)
    J = sv["joints"] if sv else None
    c = pc.cut_view(spec, view, Image.open(path), h, J, p)
    crop, box = p["placed"]["crop"], p["placed"]["box"]
    size = Image.open(path).size
    for n in LEG_PARTS + ("torso",):
        m = to_file(c.own[n], crop, box, size)
        Image.fromarray((m * 255).astype(np.uint8)).save(out / f"{build}_{view}_{n}.png")
    joints = pc.joints_of(c.V)
    jf = {leg: {k: pt_file(joints[leg][k], crop, box) for k in ("pivot", "mid", "end", "tip")} for leg in ("legA", "legB")}
    for k in ("pelvis", "crotch"):
        jf[k] = pt_file(joints[k], crop, box)
    doc = {"build": build, "view": view, "figure": str(path), "placed": p["placed"], "saved": bool(sv),
           "joints_file_px": jf, "joints_rig": {k: joints[k] for k in ("legA", "legB", "pelvis", "crotch")}}
    (out / f"{build}_{view}_cut.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    strip(c, spec).save(out / f"{build}_{view}_walk_old.png")
    print("ok", build, view)


def walk(build, view, image, out_png):
    spec = pt.load(); h = pc._height(build)
    c = pc.cut_view(spec, view, Image.open(image), h)   # a fresh fit, in memory only (no proposal kept)
    strip(c, spec).save(out_png)
    print("ok walk", build, view, round(pc.rebuilt_error(c), 4))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"masks": masks, "walk": walk}[a[0]](*a[1:])
