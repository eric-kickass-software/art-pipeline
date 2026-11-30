"""Turn the legs (hdart.tools.character.figure_legs), with a fake ComfyUI and a fake guide (no Blender, no fit).
Run: uv run python tests/test_figure_legs.py"""
import fixture_specs  # noqa: F401  (HD_SPECS: a copy of tests/fixtures/specs; before any hdart import)
import os, tempfile
from pathlib import Path

import numpy as np
from PIL import Image

tmp = Path(tempfile.mkdtemp())
os.environ["HD_DATA"] = str(tmp)
from hdart.tools.character import figure_legs as fl, races, rig, workshop as ws

N = 256
B = "human.male"


def figure(legs_dx=0):
    """A figure on white: a torso block with two legs below it (legs_dx: the legs slanted that far at the feet)."""
    a = np.full((N, N, 3), 255, np.uint8)
    a[40:130, 90:170] = (180, 140, 120)                         # torso
    for x0 in (95, 140):
        for y in range(130, 230):
            dx = int(legs_dx * (y - 130) / 100)
            a[y, x0 + dx:x0 + dx + 22] = (200, 160, 140)
    return a


old_rgb, new_rgb = figure(0), figure(-40)
fg = lambda a: a.astype(int).min(-1) < 236
torso = np.zeros((N, N), bool); torso[40:130, 90:170] = True
old = fg(old_rgb) & ~torso; new = fg(new_rgb) & ~torso
for v in ("front", "back"):
    p = ws.candidates_dir() / "human" / "male" / f"{v}_s1_1.png"; p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(old_rgb).save(p)
F, BK = "candidates/human/male/front_s1_1.png", "candidates/human/male/back_s1_1.png"
JORIG = {"legA": {"pivot": [50.0, 65.0], "mid": [50.0, 90.0], "end": [50.0, 112.0], "tip": [45.0, 115.0]},
         "legB": {"pivot": [75.0, 65.0], "mid": [75.0, 90.0], "end": [75.0, 112.0], "tip": [70.0, 115.0]},
         "armA": {"pivot": [46.0, 25.0], "mid": [35.0, 40.0], "end": [30.0, 52.0], "tip": [28.0, 58.0]},
         "armB": {"pivot": [84.0, 25.0], "mid": [95.0, 40.0], "end": [100.0, 52.0], "tip": [102.0, 58.0]},
         "neck": [65.0, 20.0], "pelvis": [65.0, 60.0], "crotch": [65.0, 66.0]}
with ws.edit_state() as s:
    s.setdefault("builds", {})[B] = {"race": "human", "sex": "male",
                                     "front": {"candidates": [F], "approved": F, "meta": {F: {"from": None, "seed": 1}}},
                                     "back": {"candidates": [BK], "approved": BK, "meta": {BK: {"from": F, "seed": 1}}},
                                     "cut_joints": {F: {"view": "front", "joints": JORIG, "proposal": "k0"}}}

# the cut, the placement and the guide are faked; the guide's legs are the slanted ones
CROP, BOX = (0, 0, N, N), (0, 0, N * 2, N * 2)          # file px -> canvas px x 2 -> rig px = file px x 2 / S
fl.placed = lambda path, view, h: (CROP, BOX)
fl.figure_cut = lambda build, view, file: {"masks": {}, "joints": {}, "placed": {}, "saved": True}
GJ = {"legA": {"hip": [105.0, 130.0], "knee": [95.0, 180.0], "ankle": [85.0, 228.0], "toe": [70.0, 232.0]},
      "legB": {"hip": [150.0, 130.0], "knee": [140.0, 180.0], "ankle": [130.0, 228.0], "toe": [115.0, 232.0]}}
guides = []


def fake_guide(build, view, rgb, C, stance=None):
    guides.append((view, stance))
    init = rgb.copy(); init[old] = 255; init[new] = new_rgb[new]
    m = (old | new).astype(np.float32)
    return {"init": init, "mask": m, "wide": m, "old": old, "new": new, "torso": torso, "joints": GJ,
            "stance": stance or {"angles": {"L": 7.0, "R": 7.0}, "foot": 1.3, "shorts": False, "elevation": 28.0},
            "notes": {"girth": 1.2}}


fl.make_guide = fake_guide
fl.figure_check.cached = lambda paths, d: {str(p): {"flag": False, "note": "clean", "hair": 0.0, "other": 0.0} for p in paths}
snap = set()   # seeds where FLUX snaps back to the old legs
calls = []


class FakeComfy:
    @staticmethod
    def img2img(init, prompt, *, seed, denoise, refs=(), mask=None, prefix=""):
        calls.append((seed, denoise, prompt, len(refs)))
        return Image.fromarray(old_rgb if seed in snap else new_rgb).resize((512, 512))   # ComfyUI's size, not ours


fl.comfy = FakeComfy

# every seed follows the guide: 2 front twins, then 2 back twins in the front's stance; nothing approved or replaced
r = fl.turn_legs(B, seeds=2, seed=1)
s = ws.load_state()["builds"][B]
assert [g[0] for g in guides] == ["front", "back"] and guides[0][1] is None and guides[1][1]["foot"] == 1.3
assert len(r["front"]["twins"]) == 2 and len(r["back"]["twins"]) == 2, r
assert s["front"]["approved"] == F and s["back"]["approved"] == BK
assert (ws.ai_dir() / F).exists() and (ws.ai_dir() / BK).exists()
assert s["front"]["candidates"][:2] == r["front"]["twins"][::-1] and F in s["front"]["candidates"]
assert all("_legs_s" in t for t in r["front"]["twins"] + r["back"]["twins"])
assert [c[0] for c in calls] == [1, 2, 1, 2] and all(c[1] == fl.DENOISE for c in calls)
assert "three-quarter view as the chest" in calls[0][2] and "Seen from behind" in calls[2][2]
t = r["front"]["twins"][0]; m = s["front"]["meta"][t]
assert m["from"] == F and m["seed"] == 1 and m["legs"]["of"] == F and m["legs"]["rejected"] == [] and m["legs"]["tries"] == 2
assert m["legs"]["foot"] == 1.3 and m["legs"]["elevation"] == 28.0 and m["legs"]["stance"]["angles"] == {"L": 7.0, "R": 7.0}
assert m["legs"]["joints"]["legA"]["mid"] == [round(95 * 2 / rig.S, 2), round(180 * 2 / rig.S, 2)]   # knee -> mid, rig px
assert set(m["legs"]["joints"]["legB"]) == {"pivot", "mid", "end", "tip"} and m["legs"]["check"]["flag"] is False
twin_img = np.asarray(Image.open(ws.ai_dir() / t).convert("RGB"))
assert twin_img.shape == (N, N, 3) and (fg(twin_img) & new).sum() > 0.9 * new.sum()
assert s["back"]["meta"][r["back"]["twins"][0]]["legs"]["of"] == BK
cells = {row["race"]: row for row in races.lineup()["races"]}["human"]["cells"]
assert cells["male.front"]["legs"][t] == F and cells["male.back"]["legs"][r["back"]["twins"][0]] == BK

# a snap-back is rejected and the next seed tried; all rejected: no twin and a clear message
calls.clear(); snap.update({1})
r2 = fl.turn_legs(B, seeds=2, seed=1)
assert [c[0] for c in calls] == [1, 2, 3] * 2 and r2["front"]["rejected"] == [1] and len(r2["front"]["twins"]) == 2
assert ws.load_state()["builds"][B]["front"]["meta"][r2["front"]["twins"][0]]["legs"]["rejected"] == [1]
before = list(ws.load_state()["builds"][B]["front"]["candidates"])
calls.clear(); snap.update({1, 2, 3, 4})
r3 = fl.turn_legs(B, seeds=1, seed=1)
assert [c[0] for c in calls] == [1, 2] * 2 and r3["front"]["twins"] == [] and r3["back"]["twins"] == []
assert "snapped back" in r3["message"] and "no twin" in r3["message"]
assert ws.load_state()["builds"][B]["front"]["candidates"] == before

# approving a front twin keeps the back's approval; the joints carry over: arms etc. as saved, legs from the guide
assert races.legs_twin_of(ws.load_state(), B, "front", t) == F
races.approve_race(B, "front", t)
s = ws.load_state()["builds"][B]
assert s["front"]["approved"] == t and s["back"]["approved"] == BK
saved = []
from hdart.tools.character import puppet_cut
puppet_cut.propose = lambda build: saved.append(("propose", build)) or {}
puppet_cut.save_joints = lambda build, view, J: saved.append((build, view, J)) or {"moved": ["legA.mid"]}
c = fl.carry_joints(B, "front")
assert c["carried"] and saved[0] == ("propose", B)
J = saved[1][2]
assert J["armA"] == JORIG["armA"] and J["neck"] == JORIG["neck"] and J["crotch"] == JORIG["crotch"]
assert J["legA"] == m["legs"]["joints"]["legA"] and J["legB"] != JORIG["legB"]
# a joint mapped past the rig canvas is kept on it (save_joints refuses points off it, and the job would fail)
with ws.edit_state() as s_:
    s_["builds"][B]["cut_joints"][F]["joints"] = {**JORIG, "neck": [-40.0, 700.0]}
assert fl.carried_joints(B, "front")["neck"] == [0.0, float(rig.PX)]
with ws.edit_state() as s_:
    s_["builds"][B]["cut_joints"][F]["joints"] = JORIG
# another figure approved while the fit runs: nothing is saved (save_joints would save it for that file)
puppet_cut.propose = lambda build: races.approve_race(B, "front", F) or {}
c2 = fl.carry_joints(B, "front")
assert c2["carried"] is False and c2["file"] == t and "meanwhile" in c2["note"] and len(saved) == 2
races.approve_race(B, "front", t); puppet_cut.propose = lambda build: saved.append(("propose", build)) or {}
# a back twin: its original has no saved joints, so nothing is carried (the fit proposes as usual)
races.approve_race(B, "back", r["back"]["twins"][0])
assert ws.load_state()["builds"][B]["front"]["approved"] == t
assert fl.carry_joints(B, "back")["carried"] is False and len(saved) == 2
# a front that isn't a twin still drops the back; refusals
races.approve_race(B, "front", F)
assert "approved" not in ws.load_state()["builds"][B]["back"]


def err(f, *a):
    try:
        f(*a)
    except ValueError as e:
        return str(e)
    raise SystemExit("no error")


assert "male or female" in err(fl.turn_legs, "human.unisex")
assert "approved figure back" in err(fl.turn_legs, B)
print("ok")
