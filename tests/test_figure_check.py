"""Figure check (hdart.tools.character.figure_check): hair and other extras on a figure, before the cut. Synthetic figures:
skin, grey clothes, a dark outline, with and without a ponytail. Run: uv run python tests/test_figure_check.py"""
import fixture_specs  # noqa: F401  (HD_SPECS: a copy of tests/fixtures/specs; before any hdart import)
import json, os, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

tmp = Path(tempfile.mkdtemp())
os.environ["HD_DATA"] = str(tmp)
import hdart.tools.character.figure_check as fc
import hdart.tools.character.races as races
import hdart.tools.character.workshop as ws

SKIN, SHADE, GREY, LINE, HAIR = (236, 190, 160), (205, 150, 120), (128, 128, 132), (25, 20, 20), (35, 32, 36)


def figure(pony=False, boot=False, size=1024):
    """A front figure on white: head, neck, torso, arms out, legs; grey bra and pants; 4 px outline (at 1024)."""
    im = Image.new("RGB", (1024, 1024), "white"); d = ImageDraw.Draw(im)
    def shape(kind, xy, fill):
        getattr(d, kind)(xy, fill=fill, outline=LINE, width=4)
    if pony:   # hanging from the back of the head, past the shoulder, outside the body
        shape("polygon", [(560, 150), (640, 170), (680, 300), (670, 430), (620, 440), (600, 300), (560, 230)], HAIR)
    shape("polygon", [(430, 330), (300, 520), (330, 540), (450, 400)], SKIN)    # arms
    shape("polygon", [(594, 330), (724, 520), (694, 540), (574, 400)], SKIN)
    shape("polygon", [(440, 600), (420, 950), (490, 950), (505, 620)], SKIN)    # legs
    shape("polygon", [(584, 600), (604, 950), (534, 950), (519, 620)], SKIN)
    shape("rectangle", [(487, 240), (537, 300)], SKIN)                          # neck
    shape("polygon", [(420, 300), (604, 300), (590, 470), (580, 620), (444, 620), (434, 470)], SKIN)   # torso
    shape("ellipse", [(422, 60), (602, 250)], SKIN)                             # head
    d.ellipse([(470, 140), (490, 165)], fill=LINE); d.ellipse([(534, 140), (554, 165)], fill=LINE)    # eyes
    d.arc([(490, 190), (534, 215)], 20, 160, fill=LINE, width=3)                # mouth
    d.polygon([(450, 300), (470, 470), (590, 300)], fill=SHADE)                 # some shading
    shape("polygon", [(428, 360), (596, 360), (592, 430), (432, 430)], GREY)    # bra
    shape("polygon", [(440, 540), (584, 540), (590, 640), (512, 660), (434, 640)], GREY)   # pants
    if boot:   # a dark lump on a foot: an extra, but not hair
        shape("ellipse", [(400, 900), (500, 975)], HAIR)
    if size != 1024:
        im = im.resize((size, size), Image.LANCZOS)
    return np.asarray(im)


def run(rgb):
    return fc.extras(rgb, fc.foreground(rgb))


# a clean figure has no extras; with a ponytail it's flagged as hair, at 1024 px and at the cut's rig size
clean = run(figure())
assert not clean["flag"] and clean["hair_px"] == 0 and not clean["mask"].any(), clean["blobs"]
assert 0.15 < clean["neck"] < 0.3, clean["neck"]      # the neck is found between the head and the shoulders
pony = run(figure(pony=True))
assert pony["flag"] and [b["kind"] for b in pony["blobs"]] == ["hair"], pony["blobs"]
x0, y0, x1, y1 = pony["blobs"][0]["box"]
assert x0 >= 540 and y0 < 240 and y1 > 400, pony["blobs"][0]["box"]
assert pony["mask"][300, 640] and not pony["mask"][500, 512]   # the ponytail, not the body
small = run(figure(pony=True, size=576))
assert small["flag"], small["blobs"]    # the same answer at the cut's size
assert not run(figure(size=576))["flag"]

# a dark lump at the feet is an extra of kind `other`, not hair: no flag
boot = run(figure(boot=True))
assert not boot["flag"] and [b["kind"] for b in boot["blobs"]] == ["other"], boot["blobs"]

# body_mask: the figure without its hair, the body kept; `other` comes off only when asked
rgb = figure(pony=True); fg = fc.foreground(rgb); body = fc.body_mask(rgb, fg)
assert body[500, 512] and body[150, 512] and body[900, 455] and not body[300, 640] and not body[420, 645]
assert body.sum() > 0.85 * fg.sum() and (fg & ~body).sum() > 5000
rgb = figure(boot=True); fg = fc.foreground(rgb)
assert fc.body_mask(rgb, fg)[940, 450] and not fc.body_mask(rgb, fg, kinds=("hair", "other"))[940, 450]

# the cut's use of it (puppet_cut.body): hair is left out of the silhouette the rig is fitted to (never added to), a
# clean figure is fitted whole
import hdart.tools.character.puppet_cut as pc
rgb = figure(pony=True); fg = fc.foreground(rgb); b, info = pc.body(rgb, fg)
assert info["flag"] and info["left_out"] > 5000 and b[500, 512] and not b[300, 640] and not (b & ~fg).any(), info
rgb = figure(); fg = fc.foreground(rgb); b, info = pc.body(rgb, fg)
assert (b == fg).all() and not info["flag"] and info["note"] == "clean", info

# figure_tint: the dark and light medians of the figure's colours
dk, lt = fc.figure_tint(figure(), fc.foreground(figure()))
assert sum(dk) < sum(lt) and lt[0] > lt[2]

# check(path): a JSON-able summary (no mask) with a note for the tooltip
p = tmp / "pony.png"; Image.fromarray(figure(pony=True)).save(p)
s = fc.check(p); json.dumps(s)
assert s["flag"] and "hair" in s["note"] and 0 < s["hair"] < 0.2 and "mask" not in s

# the lineup carries the check per candidate (fronts and approved backs), cached under work/cache; a front with hair
# whose back has none gets a `pair` note
ai = ws.ai_dir(); (ai / "candidates/elf/female").mkdir(parents=True)
for name, kw in (("front_a.png", dict(pony=True)), ("front_b.png", {}), ("back_a.png", {}), ("back_b.png", {})):
    Image.fromarray(figure(**kw)).save(ai / "candidates/elf/female" / name)
rel = lambda n: f"candidates/elf/female/{n}"
with ws.edit_state() as s_:
    s_["builds"]["elf.female"] = {"front": {"candidates": [rel("front_a.png"), rel("front_b.png")], "approved": rel("front_a.png")},
                                  "back": {"candidates": [rel("back_a.png"), rel("back_b.png")], "approved": rel("back_a.png")}}
t0 = time.time(); lu = races.lineup(); cold = time.time() - t0
cells = {r["race"]: r for r in lu["races"]}["elf"]["cells"]
f_, b_ = cells["female.front"], cells["female.back"]
assert f_["checks"][rel("front_a.png")]["flag"] and not f_["checks"][rel("front_b.png")]["flag"]
assert set(b_["checks"]) == {rel("back_a.png")} and not b_["checks"][rel("back_a.png")]["flag"]   # unapproved backs: unchecked
assert "hair" in f_["pair"] and "pair" not in cells["male.front"]
cache = tmp / "work" / "cache" / "figure_check.json"
assert cache.exists() and len(json.loads(cache.read_text())["items"]) == 3
assert not list((ai / "candidates").rglob("*.json"))    # nothing written next to the candidates
assert "figure" not in json.dumps(json.loads((ai / "workshop.json").read_text())) if (ai / "workshop.json").exists() else True
calls = []; orig = fc.check; fc.check = lambda p: calls.append(p) or orig(p)
races.lineup(); assert calls == []    # warm: all from the cache
Image.fromarray(figure()).save(ai / "candidates/elf/female/front_a.png")   # the image changes: checked again
races.lineup(); assert len(calls) == 1
cells = {r["race"]: r for r in races.lineup()["races"]}["elf"]["cells"]
assert not cells["female.front"]["checks"][rel("front_a.png")]["flag"] and "pair" not in cells["female.front"]
fc.check = orig
print("ok")
