"""Puppet Paint step + Parts editor backend (hdart.tools.character.puppet_paint), on the fake ComfyUI: every pass returns its init
image, so the flow runs without a GPU. Run: uv run python tests/test_puppet_paint.py"""
import fixture_specs  # noqa: F401  (HD_SPECS: a copy of tests/fixtures/specs; before any hdart import)
import base64, io, json, os, shutil, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import hdart.tools.character.workshop as ws
from hdart.core import config
import hdart.tools.character.puppet_paint as ppt
import hdart.tools.character.puppet as pp
import hdart.tools.character.puppet_face as pf
import hdart.tools.character.races as races
N = pp.PX * ppt.S   # the rest-pose canvas

tmp =Path(tempfile.mkdtemp())
os.environ["HD_DATA"] = str(tmp)   # the data root (sprites/ai, archive, ...) is a temp folder
from hdart.core.fake_comfy import FakeComfy, default_respond, info
calls = []


def respond(nodes, uploads):
    i = info(nodes, uploads); calls.append((i["prompt"], i["refs"])); return default_respond(nodes, uploads)


# the face removal reaches up to the head's outline: its width is measured (dark rings in from the silhouette), so a thin
# line on a small head and a thick one on a chibi head both leave no rim of features behind; edge shading isn't line
_yy, _xx = np.mgrid[:200, :200]; _r = np.hypot(_xx - 100, _yy - 100)
_px = np.zeros((200, 200, 3), float); _px[_r < 80] = (200, 160, 130); _px[(_r >= 76) & (_r < 80)] = (20, 15, 15)
assert ppt.line_width(_r < 80, _px, np.array([200, 160, 130.0])) in (3, 4, 5)
_px[(_r >= 60) & (_r < 76)] = (150, 115, 90)   # a shaded rim inside the line: still the same line
assert ppt.line_width(_r < 80, _px, np.array([200, 160, 130.0])) in (3, 4, 5)
_px[_r < 80] = (200, 160, 130); assert ppt.line_width(_r < 80, _px, np.array([200, 160, 130.0])) == 0

fake = FakeComfy(respond).start()
body, clothes = ppt.prompts("human.female")
assert "female" in body and ppt.spec()["sexes"]["female"]["extra"] in body and ppt.spec()["sexes"]["female"]["clothes"] in clothes

# the paint prompts are a spec edited in the Workshop: saving changes what gets sent, bad input is refused
sp = ppt.spec(); sp["sexes"]["female"]["clothes"] = "a red tunic"; sp["figure"]["front"] = "Hero {body} wearing {clothes}."
ppt.save_spec(sp)
c_ = ppt.composed("human.female")
assert c_["front"]["figure"].endswith("Hero " + ppt.prompts("human.female")[0] + " wearing a red tunic.")
assert c_["back"]["figure"].endswith(sp["back_reference"]) and "a red tunic" in c_["fix"]
for bad in ({"figure": {"front": "no placeholder", "back": "x {body}"}}, {"fix": "no placeholder"}):
    b_ = dict(ppt.spec(), **bad)
    try:
        ppt.save_spec(b_); raise SystemExit("no error")
    except ValueError:
        pass
sp["sexes"]["female"]["clothes"] = "plain grey sports bra and grey briefs, bald head, barefoot"; sp["figure"]["front"] = json.loads(
    (fixture_specs.FIXTURES / "paint.json").read_text())["figure"]["front"]
ppt.save_spec(sp)

c = pf.paint("human.female", n=1, seed=4)
assert len(c) == 1 and len(calls) == 4                         # figure + completion, front and back
assert calls[2][1] and not calls[0][1]                         # the back uses the painted front as reference
d = ppt.out_dir("human.female") / c[0]
for f in ("figure_front.png", "figure_back.png", "rest_front.png", "walk_back.gif", "meta.json", "template.json"):
    assert (d / f).exists(), f
spec = json.loads((d / "template.json").read_text())
for v in ("front", "back"):
    for n in spec["views"][v]["order"]:
        im = np.asarray(Image.open(d / "parts" / v / f"{n}.png"))
        assert im.shape == (N, N, 4) and (im[..., 3] > 127).sum() > 200, (v, n)
head = np.asarray(Image.open(d / "parts" / "front" / "head.png"))
assert ((head[..., :3].astype(int).sum(-1) < 160) & (head[..., 3] > 0)).sum() > 100   # face marks + outline are in

assert not (d / "progress.json").exists()   # progress is only there while it's being painted

# a race with paint_from_mannequin: the approved unisex front sets the tint and is the front figure's reference
assert ppt.mannequin("human") is None and ppt.skin_ramp("human") != ((40, 100, 40), (90, 200, 90))   # others untouched
rd = races.races_doc(); rd["races"]["human"]["paint_from_mannequin"] = True; races.save_races(rd)
assert ppt.mannequin("human") is None                          # nothing approved yet
mf = ws.candidates_dir() / "human" / "unisex" / "front_m.png"; mf.parent.mkdir(parents=True, exist_ok=True)
mi = np.full((64, 64, 3), 255, np.uint8); mi[8:32, 8:56] = (40, 100, 40); mi[32:56, 8:56] = (90, 200, 90); mi[30:34] = (10, 10, 10)
Image.fromarray(mi).save(mf)
with ws.edit_state() as s_:
    s_["builds"].setdefault("human.unisex", {"race": "human", "sex": "unisex", "front": {}, "back": {}})["front"]["approved"] = ws.rel(mf)
    s_["builds"]["human.unisex"]["back"]["approved"] = ws.rel(mf)
assert ppt.mannequin("human") == ws.ai_dir() / ws.rel(mf) and ppt.skin_ramp("human") == ((40, 100, 40), (90, 200, 90))
assert ppt.composed("human.female")["front"]["figure"].endswith(ppt.spec()["mannequin_reference"])
n0 = len(calls); pf.paint("human.female", n=1, seed=5)
assert calls[n0][1], "front figure pass has the mannequin as reference"
assert len(calls) - n0 == 5                                    # + the face removal (front)
with ws.edit_state() as s_:
    s_["builds"]["human.unisex"]["front"].pop("approved"); s_["builds"]["human.unisex"]["back"].pop("approved")

# faceless puppets by default (faint guide): faces are their own layer (Face tab), nothing harvested from the paint
assert ppt.spec()["face_guide"] == "faint" and not (pf.out_dir("human", "face") / f"p_{c[0]}").exists()

# a paint that fails keeps its progress (stage "failed" + the error); never stale, never used as the build's paint
fake.fail = "ComfyUI fell over"
try:
    pf.paint("human.female", n=1, seed=77); raise SystemExit("no error")
except RuntimeError:   # comfy.ComfyError
    pass
bad = [c for c in ppt.state("human.female")["candidates"] if c["progress"]]
assert len(bad) == 1 and bad[0]["progress"]["stage"] == "failed" and "fell over" in bad[0]["progress"]["error"] and not bad[0]["stale"]
ppt.archive("human.female", bad[0]["id"])

st = ppt.state("human.female")
assert st["candidates"][0]["id"] == c[0] and st["candidates"][0]["stale"] is False and st["approved"] is None
assert ppt.approve("human.female", c[0])["approved"] == c[0]

# Ramps tab: the approved paint, front and back, with one shared set of skin levels
rp = ppt.ramp_preview("human.female")
assert rp["id"] == c[0] and rp["approved"] and set(rp["facings"]) == {"front", "back"}
assert len(rp["facings"]["front"]["key"]) == 5 and rp["facings"]["front"]["key"] == rp["facings"]["back"]["key"]
assert rp["facings"]["front"]["levels"].startswith("data:image/png;base64,") and ppt.ramp_preview("elf.male")["id"] is None

# Parts editor: save one edited part (backup of the originals), revert
doc = ppt.parts_doc("human.female", c[0])
assert set(doc["views"]["front"]["parts"]) == set(spec["views"]["front"]["order"]) and doc["views"]["front"]["template"]
im = Image.open(d / "parts" / "front" / "torso.png").convert("RGBA"); a = np.asarray(im).copy(); a[500:510, 500:510] = (255, 0, 0, 255)
buf = io.BytesIO(); Image.fromarray(a).save(buf, "PNG")
ppt.save_parts("human.female", c[0], "front", {"torso": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()})
assert (d / "parts_orig").exists() and tuple(np.asarray(Image.open(d / "parts" / "front" / "torso.png"))[505, 505]) == (255, 0, 0, 255)
try:
    ppt.save_parts("human.female", c[0], "front", {"nope": "x"}); raise SystemExit("no error")
except ValueError:
    pass
ppt.revert_parts("human.female", c[0])
assert not (d / "parts_orig").exists() and tuple(np.asarray(Image.open(d / "parts" / "front" / "torso.png"))[505, 505]) != (255, 0, 0, 255)

# skin bands: one per part, kept in step with the paint; hand edits stay until reset
assert doc["skinKey"] and all((d / "bands" / v / f"{n}.png").exists() for v in ppt.VIEWS for n in spec["views"][v]["order"])
band = lambda: np.asarray(Image.open(d / "bands" / "front" / "torso.png"))
b0 = band(); assert (b0[..., 3] > 0).any() and set(np.unique(b0[..., 0][b0[..., 3] > 0])) <= set(range(5)) | {ppt.NOT_SKIN}
skin = (b0[..., 3] > 0) & (b0[..., 0] != ppt.NOT_SKIN)
assert skin.any()   # the fake paint has skin
ys, xs = np.nonzero(skin); y, x = ys[len(ys) // 2], xs[len(xs) // 2]; lv = (int(b0[y, x, 0]) + 2) % 5
e = np.zeros_like(b0); e[skin, 0] = b0[skin, 0]; e[skin, 3] = 255; e[y, x, 0] = lv; e[0, 0] = (3, 0, 0, 255)   # [0, 0] isn't skin: ignored
buf = io.BytesIO(); Image.fromarray(e).save(buf, "PNG")
doc = ppt.save_bands("human.female", c[0], "front", {"torso": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()})
assert band()[y, x, 0] == lv and band()[0, 0, 3] == b0[0, 0, 3] and "front/torso" in doc["bandsEdited"]
buf = io.BytesIO(); Image.open(d / "parts" / "front" / "torso.png").save(buf, "PNG")
ppt.save_parts("human.female", c[0], "front", {"torso": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()})
assert band()[y, x, 0] == lv   # saving the paint keeps hand-edited bands
# ...but they follow the paint where it changes: an outline over a skin pixel leaves the skin, new skin gets a level
pa = np.asarray(Image.open(d / "parts" / "front" / "torso.png")).copy(); y2, x2 = ys[len(ys) // 3], xs[len(xs) // 3]
pa[y2, x2] = (40, 32, 30, 255)
ns = np.argwhere((pa[..., 3] > 127) & ~skin); yn, xn = ns[len(ns) // 2]; pa[yn, xn] = (220, 150, 120, 255)
buf = io.BytesIO(); Image.fromarray(pa).save(buf, "PNG")
ppt.save_parts("human.female", c[0], "front", {"torso": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()})
b1 = band()
assert b1[y2, x2, 0] == ppt.NOT_SKIN and b1[yn, xn, 0] != ppt.NOT_SKIN and b1[y, x, 0] == lv
doc = ppt.reset_bands("human.female", c[0], "front", "torso")
assert band()[y, x, 0] == b0[y, x, 0] and "front/torso" not in doc["bandsEdited"]
ppt.revert_parts("human.female", c[0])

# AI fix: only the marked pixels of the part (inside its template shape) change
mk = np.zeros((N, N), np.uint8); t = np.asarray(Image.open(d / "template" / "front" / "armB.upper.png"))[..., 3] > 127
ys, xs = np.nonzero(t); mk[ys.min():ys.min() + 30, :] = 255
buf = io.BytesIO(); Image.fromarray(mk).save(buf, "PNG")
before = np.asarray(Image.open(d / "parts" / "front" / "armB.upper.png")).copy()
ppt.fix_region("human.female", c[0], "front", "armB.upper", buf.getvalue())
after = np.asarray(Image.open(d / "parts" / "front" / "armB.upper.png"))
changed = np.any(after != before, -1)
assert not (changed & ~(mk > 0)).any() and (d / "parts_orig").exists()

# archive: never the approved one
try:
    ppt.archive("human.female", c[0]); raise SystemExit("no error")
except ValueError:
    pass
c2 = pf.paint("human.female", n=1, seed=9)[0]
ppt.archive("human.female", c2)
assert not (ppt.out_dir("human.female") / c2).exists() and (config.archive_dir() / "workshop" / "paint" / "human.female" / c2).exists()

# face removal takes off only the feature marks: eyes, mouth, a tooth, a mark running into the outline; an ear line beside
# the face, the outline and the soft shading stay, and nothing outside the mask changes
import hdart.tools.character.puppet_template as pt
from hdart.imaging import imageops
tspec = pt.load(); hd = pt.render(tspec, "front", ppt.S)["head"][0].copy(); ha = hd[..., 3] > 127
fc = tspec["views"]["front"]["shapes"]["head"]["face"]
e0, e1, mo = (np.array(p) * ppt.S for p in (fc["eyes"][0], fc["eyes"][1], fc["mouth"]))
if e0[0] > e1[0]:
    e0, e1 = e1, e0
s_ = (np.linalg.norm(e1 - e0) + np.linalg.norm(mo - (e0 + e1) / 2)) / 2
yy, xx = np.mgrid[:N, :N]; hys, hxs = np.nonzero(ha)
shade = 0.8 + 0.2 * (xx - hxs.min()) / (hxs.max() - hxs.min())        # soft light from the right
art = np.full((N, N, 3), 255.0); art[ha] = (np.array([215, 165, 135.0]) * shade[..., None])[ha]
h_inner = imageops.erode_cross(ha, 4); art[ha & ~h_inner] = (35, 28, 26)   # a 4 px outline
r_ = 0.12 * s_
eyes = np.zeros((N, N), bool)
for e in (e0, e1):
    eyes |= ((xx - e[0]) / r_) ** 2 + ((yy - e[1]) / (1.4 * r_)) ** 2 <= 1
white = ((xx - e1[0] - 0.6 * r_) / (0.5 * r_)) ** 2 + ((yy - e1[1]) / (0.7 * r_)) ** 2 <= 1   # an eye white beside the iris
mouth = (np.abs(yy - mo[1]) <= 2) & (np.abs(xx - mo[0]) <= 0.35 * s_)
tooth = (yy > mo[1] - 0.12 * s_) & (yy < mo[1] - 2) & (np.abs(xx - mo[0] - 0.15 * s_) <= 0.05 * s_)
row = int(e0[1] + 0.25 * s_); xl = hxs[hys == row].min()             # a mark from the outline in toward the far eye
edge_mark = (np.abs(yy - row) <= 2) & (xx >= xl) & (xx <= xl + 0.3 * s_) & ha
xr = hxs[hys == int(e1[1])].max()                                     # an ear line inside the head, well past the face
ear = (np.abs(xx - (xr - 14)) <= 1) & (np.abs(yy - e1[1]) <= 0.3 * s_) & ha
# on the facing (left) side: a far ear sticking out at the eyes (skin, outlined) and a tusk sticking out past the jaw at
# the mouth (tooth-coloured, outlined); both are thin protrusions of the head's shape
ear_y = int(e0[1]); ear_x = hxs[hys == ear_y].min()
far_ear = (yy - ear_y > -0.09 * s_ + 0.45 * (ear_x - xx)) & (yy - ear_y < 0.09 * s_ - 0.15 * (ear_x - xx)) & \
    (xx < ear_x + 3) & (xx > ear_x - 0.35 * s_)
tusk_y = int(mo[1]); tusk_x = hxs[hys == tusk_y].min()
tusk = (np.abs(yy - tusk_y + 0.5 * (tusk_x - xx)) <= 0.05 * s_) & (xx < tusk_x + 3) & (xx > tusk_x - 0.22 * s_)
art_a = ha | far_ear | tusk; hd[..., 3] = np.where(art_a, 255, 0)
art[art_a & ~imageops.erode_cross(art_a, 4)] = (35, 28, 26)              # the outline runs around both
art[far_ear & imageops.erode_cross(art_a, 4)] = (205, 158, 128)
art[tusk & imageops.erode_cross(art_a, 2) & ~ha] = (238, 230, 200)
art[tusk & ~imageops.erode_cross(art_a, 2) & ~ha] = (35, 28, 26)         # a thin line on the tusk
art[eyes | mouth | edge_mark | ear] = (30, 25, 25); art[white] = (245, 245, 245); art[tooth] = (240, 232, 205)
art = art.astype(np.uint8)
new, gone, trim = ppt.blank_head({"head": (hd,)}, tspec, art, "blank", 1, "test_blank")
for name, m in (("eyes", eyes), ("eye white", white), ("mouth", mouth), ("tooth", tooth), ("edge mark", edge_mark & imageops.erode_cross(ha, 6))):
    assert gone[m].mean() > 0.98, (name, gone[m].mean())
assert not gone[ear].any(), "the ear line stays"
tip = tusk & ~imageops.grow(ha, 3)
assert trim[tip].mean() > 0.95 and not (trim & ~imageops.grow(tusk, 6)).any(), "the tusk past the jaw comes off (the jaw closes behind it)"
assert not trim[far_ear].any(), "the far ear stays"
right = xx > e1[0] + 0.4 * s_                                          # the back of the head: its outline stays as drawn
outer = art_a & ~imageops.erode_cross(art_a, 3)
assert not gone[outer & right].any() and (new[outer & right] == art[outer & right]).all(), "the outline stays"
assert (new[~gone] == art[~gone]).all()
# the face side keeps one continuous outline after the removal, across the trimmed tusk too: from the brow to the chin,
# every pixel within 2 px of the (trimmed) silhouette is line-dark and every one 7 to 12 px in is not (no mark stub or
# tooth on the line); the far ear keeps its own line
kept = art_a & ~trim; dark = new.astype(int).sum(-1) < 250; ed = ppt._edge_dist(~kept, 14)
side = kept & (xx < e0[0] - 0.2 * s_) & (yy > e0[1] - 0.3 * s_) & (yy < mo[1] + 0.3 * s_) & ~imageops.grow(far_ear, 8)
assert dark[side & (ed <= 2)].all(), "the outline is broken"
assert not dark[side & (ed >= 7) & (ed <= 12)].any(), "a stub inside the outline"
sk = np.array([215, 165, 135.0]) * shade[..., None]                  # the filled face is skin, shaded as around it
assert np.abs(new[eyes | mouth | tooth].astype(float) - sk[eyes | mouth | tooth]).sum(-1).mean() < 40
# the walk sets the shoulders outward only on the shared Template's pivots, not on a cut build (from.fitted)
import copy
sp0 = ppt.pt.load(); sp0.pop("from", None); spf = copy.deepcopy(sp0); spf["from"] = {"fitted": True}
for v in ppt.VIEWS:
    jt = sp0["views"][v]["joints"]
    Tp, _ = pp.pose(ppt.walk_rig(sp0, v), v, 0.25, "walk"); Tf, _ = pp.pose(ppt.walk_rig(spf, v), v, 0.25, "walk")
    Tr, _ = pp.pose(ppt.pt.rig_from_spec(sp0, v), v, 0.25, "walk")   # no key: the old behaviour
    for k in ("armA", "armB"):
        p0, p1p, _ = Tp[f"{k}.upper"]; _, p1f, _ = Tf[f"{k}.upper"]
        assert np.allclose(Tr[f"{k}.upper"][1], p1p)
        assert abs(abs(p1p[0] - p1f[0]) - pp.SHOULDER_OUT * jt[k]["R"]) < 1e-6 and abs(p1f[0] - p0[0]) < 1e-6, (v, k)
    assert all(np.allclose(Tp[b][1], Tf[b][1]) for b in Tp if not b.startswith("arm"))
fake.stop(); shutil.rmtree(tmp)
print("ok")
