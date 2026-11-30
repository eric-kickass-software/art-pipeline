"""Face tab backend (hdart.tools.character.puppet_face), on the fake ComfyUI: paint passes return their init; hair passes paint the masked
area in the green key, face passes draw a dark eye with a magenta iris. Run: uv run python tests/test_puppet_face.py"""
import fixture_specs  # noqa: F401  (HD_SPECS: a copy of tests/fixtures/specs; before any hdart import)
import json, os, shutil, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import hdart.tools.character.puppet_paint as ppt
import hdart.tools.character.puppet_face as pf

tmp = Path(tempfile.mkdtemp())
os.environ["HD_DATA"] = str(tmp)   # the data root (sprites/ai, archive, ...) is a temp folder
from hdart.core.fake_comfy import FakeComfy, info
calls = []


def respond(nodes, uploads):
    i = info(nodes, uploads); calls.append(i["prompt"])
    a = np.asarray(i["init"].convert("RGB")).copy(); m = i["mask"]   # the back-hair edit has no mask: returns its input
    if m is not None and "green-screen" in i["prompt"]:   # hair in the key colour, shaded top to bottom
        yy = np.mgrid[:a.shape[0], :a.shape[1]][0] / a.shape[0]
        g = np.stack([30 + 0 * yy, 150 + 80 * (1 - yy), 30 + 0 * yy], -1).astype(np.uint8); a[m] = g[m]
    elif m is not None and "magenta" in i["prompt"]:      # a face: a dark eye with a magenta iris in the masked area
        ys, xs = np.nonzero(m); cx, cy = int(xs.mean()), int(ys.mean())
        im2 = Image.fromarray(a); d = ImageDraw.Draw(im2)
        for dx in (-60, 60):
            d.ellipse([cx + dx - 30, cy - 40, cx + dx + 30, cy + 20], fill=(20, 16, 18))
            d.ellipse([cx + dx - 18, cy - 28, cx + dx + 18, cy + 8], fill=(200, 30, 200))
        a = np.asarray(im2)
    return [Image.fromarray(a)]


fake = FakeComfy(respond).start()
for sex in ("male", "female"):
    c = pf.paint(f"human.{sex}", n=1, seed=1); ppt.approve(f"human.{sex}", c[0])

# prompts: the race's text in the shared wording; the hair prompt asks for the key colour
cp = pf.composed("human", "male")
assert pf.spec()["races"]["human"]["hair"] in cp["hair"]["front"] and "green-screen" in cp["hair"]["front"] and "magenta" in cp["face"]

h = pf.generate("human", "hair", "male", n=1, seed=3)[0]
d = pf.out_dir("human", "hair") / h; meta = json.loads((d / "meta.json").read_text())
for v in ("front", "back"):
    lev = np.asarray(Image.open(d / f"levels_{v}.png")); assert (lev[..., 3] > 0).sum() > 500, v   # the key found hair
    assert set(np.unique(lev[..., 0][lev[..., 3] > 0])) <= set(range(5)) | {254}
assert meta["keyed"]["front"] > 500 and "Three-quarter" in calls[-3] and "from behind" in calls[-2] and "reference image" in calls[-1]
assert (d / "edit_back.png").exists() and meta["keyed"]["back"] > 500   # AB2: the edit, then the guided back pass
for f in ("prev_male_front.png", "prev_female_back.png", "head_female.png"):
    assert (d / f).exists(), f
# the hair is cut by colour: no skin in it (the head under it stays the paint's)
lay = np.asarray(Image.open(d / "layer_front.png")); hm = lay[..., 3] > 0
assert (lay[hm][:, 1].astype(int) - lay[hm][:, 0]).mean() > 60   # green-dominant (outline pixels aside)
# headroom: the hair grows above the head and stays clear of the canvas top (no flat cut, no `clipped` flag)
_, _, parts = pf.base("human.male")
for v in ("front", "back"):
    top = np.nonzero(np.asarray(Image.open(d / f"layer_{v}.png"))[..., 3].any(1))[0].min()
    head_top = np.nonzero((parts[v]["head"][..., 3] > 127).any(1))[0].min()
    assert 0 < top < head_top - 20, (v, top, head_top)
assert "clipped" not in meta

f = pf.generate("human", "face", "female", n=1, seed=5)[0]
fd = pf.out_dir("human", "face") / f
ir = np.asarray(Image.open(fd / "levels_front.png")); assert (ir[..., 3] > 0).sum() > 100   # irises keyed
assert json.loads((fd / "meta.json").read_text())["keyed"]["front"] > 100

# another hair colour for the previews; sets; archive
urls = pf.previews("human", "hair", h, "blonde", save=False)
assert set(urls) >= {"prev_male_front.png", "head_male.png"} and urls["prev_male_front.png"].startswith("data:image/png")
st = pf.set_member("human", "hair", h)
assert st["sets"]["hair"] == [h] and st["kinds"]["hair"][0]["in_set"]
try:
    pf.archive("human", "hair", h); raise SystemExit("no error")
except ValueError:
    pass
h2 = pf.generate("human", "hair", "male", n=1, seed=8)[0]
pf.archive("human", "hair", h2); assert not (pf.out_dir("human", "hair") / h2).exists()

# editing a layer (Parts editor): the doc puts the layer after the head, a save keeps the original, recomputes levels
import base64, io
ld = pf.layer_doc("human", "face", f)
assert list(ld["views"]) == ["front"] and ld["views"]["front"]["order"].index("layer") == ld["views"]["front"]["order"].index("head") + 1
assert ld["editable"] == ["layer"] and ld["views"]["front"]["parts"]["head"].endswith("ctx_head_front.png")
L0 = np.asarray(Image.open(fd / "layer_front.png")).copy(); L1 = L0.copy(); L1[L1[..., 3] > 0] = 0   # erase everything
buf = io.BytesIO(); Image.fromarray(L1).save(buf, "PNG")
pf.save_layer("human", "face", f, "front", "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
assert (fd / "layer_orig_front.png").exists() and json.loads((fd / "meta.json").read_text())["keyed"]["front"] == 0
pf.revert_layer("human", "face", f)
assert np.array_equal(np.asarray(Image.open(fd / "layer_front.png")), L0) and not (fd / "layer_orig_front.png").exists()
hl = pf.levels_from_layer("hair", np.asarray(Image.open(d / "layer_front.png")))
assert (hl[..., 3] > 0).sum() > 500 and set(np.unique(hl[..., 0][hl[..., 3] > 0])) <= set(range(5)) | {254}

# hair bands (Workshop Editor): edited by hand, kept by a repaint, redone on request
hd = pf.out_dir("human", "hair") / h
hdoc = pf.layer_doc("human", "hair", h); assert hdoc["views"]["front"]["levels"]["layer"].endswith("levels_front.png") and hdoc["bandsEdited"] == []
lv0 = np.asarray(Image.open(hd / "levels_front.png")).copy(); band = (lv0[..., 3] > 127) & (lv0[..., 0] < 254)
paint4 = np.zeros_like(lv0); paint4[..., 0] = 4; paint4[..., 3] = 255   # every band pixel to the lightest level
buf = io.BytesIO(); Image.fromarray(paint4).save(buf, "PNG"); url4 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
hdoc = pf.save_bands("human", "hair", h, "front", url4)
lv1 = np.asarray(Image.open(hd / "levels_front.png"))
assert (lv1[..., 0][band] == 4).all() and np.array_equal(lv1[..., 0][~band], lv0[..., 0][~band]) and hdoc["bandsEdited"] == ["front/layer"]
buf = io.BytesIO(); Image.open(hd / "layer_front.png").save(buf, "PNG")   # a repaint (unchanged) keeps the hand bands
pf.save_layer("human", "hair", h, "front", "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
assert (np.asarray(Image.open(hd / "levels_front.png"))[..., 0][band] == 4).all()
hdoc = pf.reset_bands("human", "hair", h, "front"); assert hdoc["bandsEdited"] == []
assert not (np.asarray(Image.open(hd / "levels_front.png"))[..., 0][band] == 4).all()
pf.revert_layer("human", "hair", h); assert "bands_edited" not in json.loads((hd / "meta.json").read_text())

# Ramps: the puppet wears the set's hair + the newest face; three level maps
rp = pf.ramp_preview("human.male")
assert rp["hair"] == h and rp["face"] == f and {"art", "levels", "hair", "eyes"} <= set(rp["facings"]["front"]) and "hair" in rp["facings"]["back"]

# saving keeps the key colours (a race's text save from the tab doesn't send them)
sv = pf.spec(); sv.pop("hair_key", None); sv.pop("eye_key", None); sv["races"]["human"]["hair"] = "long braided hair"
out_ = pf.save_spec(sv); assert out_["hair_key"] == "#22c822" and out_["eye_key"] == "#d020d0"
# shared prompts are validated
bad = pf.spec(); bad["hair"]["front"] = "no placeholder"
try:
    pf.save_spec(bad); raise SystemExit("no error")
except ValueError:
    pass

# face harvest from a cut (A11.11): a synthetic cut candidate whose blank head + face_front.png (two eyes, a mouth and a
# tusk sticking out past the head's shape) make the figure's head again
import hdart.tools.character.rig as rig
cut0 = ppt.state("human.male")["approved"]; src = ppt.out_dir("human.male") / cut0
cid = "s1_1800000000"; cd = ppt.out_dir("human.male") / cid; shutil.copytree(src, cd)
for f_ in cd.glob("prev*.png"):
    f_.unlink()
mt = json.loads((cd / "meta.json").read_text()); mt["params"] = {"cut": True, "blank": True}; (cd / "meta.json").write_text(json.dumps(mt))
assert pf.face_from_cut("human.male", cid) is None   # an older cut: no face_front.png, no face
sp_c = ppt.template_for(cd); head = np.asarray(Image.open(cd / "parts" / "front" / "head.png").convert("RGBA"))
fc = sp_c["views"]["front"]["shapes"]["head"]["face"]; S = rig.S
fig = Image.fromarray(head.copy()); dr = ImageDraw.Draw(fig)
for e in fc["eyes"]:
    x, y = e[0] * S, e[1] * S; dr.ellipse([x - 14, y - 10, x + 14, y + 10], fill=(24, 18, 20, 255)); dr.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(90, 140, 60, 255))
mx, my = fc["mouth"][0] * S, fc["mouth"][1] * S; dr.line([(mx - 20, my), (mx + 20, my)], fill=(60, 30, 30, 255), width=4)
fig = np.asarray(fig); face = np.abs(fig.astype(int) - head).max(-1) > 0
ys, xs = np.nonzero(head[..., 3] > 127); row = int(my) + 6; xl = xs[ys == row].min()   # the tusk: left of the jaw at the mouth
tusk = np.zeros(face.shape, bool); tusk[row - 4:row + 4, xl - 12:xl + 3] = True; tusk &= ~face
fig = fig.copy(); fig[tusk] = (235, 230, 210, 255); face |= tusk
ff = np.zeros_like(fig); ff[face] = fig[face]; ff[face, 3] = 255; Image.fromarray(ff).save(cd / "face_front.png")
ppt.approve("human.male", cid)
fid = pf.face_from_cut("human.male", cid); fcd = pf.out_dir("human", "face") / fid
fm = json.loads((fcd / "meta.json").read_text())
assert fid == f"c_{cid}" and fm["from_cut"] and fm["cut"] == cid and fm["on"] == "human.male" and fm["keyed"]["front"] == 0   # no keyed irises
for f_ in ("layer_front.png", "levels_front.png", "paint_front.png", "prev_male_front.png", "head_male.png"):
    assert (fcd / f_).exists(), f_
# a face from a cut shows only on the build it came from: no female previews (stale ones go), listed with `only`
assert not any((fcd / f_).exists() for f_ in ("prev_female_front.png", "prev_female_back.png", "head_female.png"))
Image.new("RGBA", (8, 8)).save(fcd / "head_female.png"); pf.previews("human", "face", fid)
assert not (fcd / "head_female.png").exists() and (fcd / "head_male.png").exists()
assert set(pf.previews("human", "face", fid, save=False)) == {"prev_male_front.png", "prev_male_back.png", "head_male.png"}
assert pf.fits(fcd, "human.male") and not pf.fits(fcd, "human.female")
assert pf.fits({"from_paint": True, "on": "human.male"}, "human.female") and pf.fits(fd, "human.male") and pf.fits(fd, "human.female")
assert (fd / "head_male.png").exists() and (fd / "head_female.png").exists()   # a generated face: both sexes
sf = {c_["id"]: c_ for c_ in pf.state("human")["kinds"]["face"]}; assert sf[fid]["only"] == "human.male" and sf[f]["only"] is None
pf.set_member("human", "face", fid)   # adding it to the race's set stays allowed; previews elsewhere skip it
assert pf.ramp_preview("human.male")["face"] == fid and pf.ramp_preview("human.female")["face"] == f
import hdart.tools.items.item_workshop as iw   # the Editor's walk: the face is worn on its own build only
walk = lambda b, fc_: iw.editor_walk("human", b, None, "front", [], face=fc_, frames=1, size=64)["strip"]
assert walk("human.female", {"id": fid}) == walk("human.female", None) and walk("human.male", {"id": fid}) != walk("human.male", None)
pf.set_member("human", "face", fid, False)
assert np.array_equal(np.asarray(Image.open(fcd / "layer_front.png")), ff)   # the removed pixels, as they were
_, sp_b, parts_b = pf.base("human.male"); assert pf._blank_head("human.male", cid)
back = np.asarray(pf.compose(sp_b, "front", parts_b["front"], [ff], blank=False))   # how the previews put it back (no re-blank)
assert np.array_equal(back[face], fig[face]) and (back[tusk, 3] == 255).all()   # the face as the figure had it, tusk too
assert any(c_["id"] == fid for c_ in pf.state("human")["kinds"]["face"])

fake.stop(); shutil.rmtree(tmp)
print("ok")
