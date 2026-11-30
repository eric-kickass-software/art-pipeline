"""Race mannequin chain in hdart.tools.character.workshop (ComfyUI stubbed). Run: uv run python tests/test_races.py"""
import fixture_specs  # noqa: F401  (HD_SPECS: a copy of tests/fixtures/specs; before any hdart import)
import os, shutil, tempfile
from pathlib import Path
from PIL import Image
import hdart.tools.character.workshop as ws
import hdart.tools.character.races as races

tmp = Path(tempfile.mkdtemp())
os.environ["HD_DATA"] = str(tmp)   # the data root (sprites/ai, archive, ...) is a temp folder
calls = []
class FakeComfy:
    @staticmethod
    def upload(p): calls.append(("upload", Path(p).name)); return Path(p).name
    @staticmethod
    def build_edit(name, prompt, **kw): calls.append(("edit", name, prompt)); return {"edit": name}
    @staticmethod
    def build_txt2img(prompt, w, h, **kw): calls.append(("txt2img", prompt)); return {"t2i": 1}
    @staticmethod
    def run(nodes, out_dir):
        Path(out_dir).mkdir(parents=True, exist_ok=True); p = Path(out_dir) / f"o{len(calls)}.png"
        Image.new("RGB", (1024, 1024), "white").save(p); return [p]
    @staticmethod
    def image(nodes): return Image.new("RGB", (1024, 1024), "white")
races.comfy = FakeComfy

def err(f, *a):
    try: f(*a)
    except ValueError as e: return str(e)
    raise SystemExit("no error")

# order is enforced
assert "front first" in err(races.gen_race, "human", "male", "back", 1)   # a figure's back needs its approved front
assert "approve the human unisex front first" in err(races.gen_race, "elf", "unisex", "front", 1)
assert "front first" in err(races.gen_race, "human", "unisex", "back", 1)

# unisex = txt2img with the A-pose and the race traits; result 512 px
c = races.gen_race("human", "unisex", "front", 2, seed=1)
assert len(c) == 2 and calls[-1][0] == "txt2img" and "A-pose" in calls[-1][1] and "rounded human ears" in calls[-1][1]
assert "unclothed" in calls[-1][1] and "Adventurer" not in calls[-1][1] and "shorts" not in calls[-1][1]   # smooth base, no gear
assert Image.open(ws.ai_dir() / c[0]).size == (races.BIG, races.BIG)
races.approve_race("human.unisex", "front", c[0])

# back = edit of the approved front
bk = races.gen_race("human", "unisex", "back", 1)
assert calls[-1][0] == "edit" and calls[-1][1] == Path(c[0]).name and "from behind" in calls[-1][2]
races.approve_race("human.unisex", "back", bk[0])

# male and female have a figure: its own text-to-image (not an edit of the unisex) at FIG px, in the gender's clothes of
# the paint spec; its back is an edit of its approved front; the lineup lists every race's figures
import json
clothes = json.loads((fixture_specs.FIXTURES / "paint.json").read_text(encoding="utf-8"))["sexes"]["male"]["clothes"]
m = races.gen_race("human", "male", "front", 2, seed=5)
assert calls[-1][0] == "txt2img" and "A-pose" in calls[-1][1] and "rounded human ears" in calls[-1][1] and clothes in calls[-1][1]
assert races.races_doc()["sexes"]["male"].rstrip(".,") in calls[-1][1] and "unclothed" not in calls[-1][1]
assert Image.open(ws.ai_dir() / m[0]).size == (races.FIG, races.FIG)
races.approve_race("human.male", "front", m[0])
mb = races.gen_race("human", "male", "back", 1)
assert calls[-1][0] == "edit" and calls[-1][1] == Path(m[0]).name and calls[-1][2] == races.FIGURE_BACK
races.approve_race("human.male", "back", mb[0]); races.approve_race("human.male", "front", m[0])   # the same front again:
assert ws.load_state()["builds"]["human.male"]["back"]["approved"] == mb[0]                          # its back stays
lu = races.lineup(); row = {r["race"]: r for r in lu["races"]}["human"]
assert lu["sexes"] == ["male", "female"] and set(row["cells"]) == {"male.front", "male.back", "female.front", "female.back"}
assert row["cells"]["male.front"]["approved"] == m[0] and set(row["cells"]["male.front"]["candidates"]) == set(m)
assert len(row["cells"]["male.front"]["boxes"][m[0]]) == 6 and row["height"] == 1.0
assert row["cells"]["female.front"]["ready"] is True and "front first" in row["cells"]["female.back"]["ready"]
with ws.edit_state() as s_:   # a build that so far only has a paint (older data) takes figures too
    s_["builds"]["elf.female"] = {"paint": {"approved": "s1_1"}}
assert len(races.gen_race("elf", "female", "front", 1)) == 1

# looks: a figure front in another art style (races.json `looks`): the look's text instead of the style groups and the
# body text's style words; a pixel look uses the LoRA at its own size; a reference look is an edit of an approved Limner
# portrait of that race and gender; the lineup says which look each front has; gen_lineup queues the missing ones
doc = races.races_doc(); assert {"semireal", "pixel", "portrait"} <= set(doc["looks"])
before = len(calls); kw = []
real_t2i = FakeComfy.build_txt2img
FakeComfy.build_txt2img = staticmethod(lambda prompt, w, h, **k: (kw.append((w, h, k)), real_t2i(prompt, w, h, **k))[1])
lk = races.gen_race("human", "male", "front", 1, seed=9, look="semireal")
p_ = calls[-1][1]
assert calls[-1][0] == "txt2img" and p_.startswith(doc["looks"]["semireal"]["text"]) and "A-pose" in p_ and clothes in p_
assert doc["look_bodies"]["male"] in p_ and doc["sexes"]["male"].rstrip(".,") not in p_ and "white background" in p_
assert "_semireal_" in lk[0] and kw[-1][0] == races.FIG and kw[-1][2]["lora_strength"] == 0.0
px = races.gen_race("human", "male", "front", 1, seed=9, look="pixel")
assert kw[-1][0] == 512 and kw[-1][2]["lora_strength"] == 1.0 and Image.open(ws.ai_dir() / px[0]).size == (races.FIG, races.FIG)
assert "Unknown look" in err(races.gen_race, "human", "male", "front", 1, 1, "nope")
assert "figure front" in err(races.gen_race, "human", "unisex", "front", 1, 1, "semireal")
assert "approve a human male portrait" in err(races.gen_race, "human", "male", "front", 1, 1, "portrait")
from hdart.tools.limner import limner
for eid in ("portrait.tank.bastion.m", "portrait.elf.tank.bastion.m", "portrait.tank.bastion.f"):
    d_ = limner.entry_dir("portraits", eid) / "s1_1"; d_.mkdir(parents=True)
    Image.new("RGB", (832, 1024), "white").save(d_ / "master.png"); limner.approve("portraits", eid, "s1_1")
assert races.look_reference("human", "male").parts[-3] == "portrait.tank.bastion.m"
assert races.look_reference("elf", "male").parts[-3] == "portrait.elf.tank.bastion.m" and races.look_reference("halforc", "male") is None
FakeComfy.image = staticmethod(lambda nodes: Image.new("RGB", (912, 1136) if "edit" in nodes else (1024, 1024), "white"))
pr = races.gen_race("human", "male", "front", 1, seed=3, look="portrait")
assert calls[-2] == ("upload", "master.png") and calls[-1][0] == "edit" and calls[-1][2].startswith(doc["looks"]["portrait"]["ref_prompt"])
assert Image.open(ws.ai_dir() / pr[0]).size == (races.FIG, races.FIG)   # the portrait's shape, fitted on a white square
meta_ = ws.load_state()["builds"]["human.male"]["front"]["meta"]
assert meta_[pr[0]] == {"from": None, "seed": 3, "ref": "portrait.tank.bastion.m/s1_1", "look": "portrait"} and "look" not in meta_[m[0]]
lu = races.lineup(); cell_ = {r["race"]: r for r in lu["races"]}["human"]["cells"]["male.front"]
assert [l["id"] for l in lu["looks"]] == list(doc["looks"]) and cell_["looks"][lk[0]] == "semireal" and cell_["looks"][m[0]] == ""
assert races.race_state("human")["builds"]["male"]["front"]["stale"][pr[0]] is False
import hdart.core.jobs as jobs_
queued = []
real_enqueue = jobs_.enqueue
jobs_.enqueue = lambda kind, a, label="": (queued.append((kind, a, label)), {"id": len(queued)})[1]
ids = races.gen_lineup(["semireal", ""], n=2, seed=4)
got = {(a["race"], a["sex"], a["look"]) for _, a, _ in queued}
assert len(ids) == len(queued) == 2 * 3 * 2 - 2 - 1 and ("human", "male", "semireal") not in got and ("human", "male", "") not in got
assert ("elf", "female", "") not in got and ("halforc", "female", "semireal") in got and all(a["facing"] == "front" and a["n"] == 2 for _, a, _ in queued)
assert "Unknown look" in err(races.gen_lineup, ["nope"])
queued.clear(); assert len(races.gen_lineup(["semireal"], missing=False)) == 6
jobs_.enqueue = real_enqueue; FakeComfy.build_txt2img = staticmethod(real_t2i)
FakeComfy.image = staticmethod(lambda nodes: Image.new("RGB", (1024, 1024), "white"))
bad = races.races_doc(); bad["looks"]["Bad Id"] = {"text": "x"}
assert "Look ids" in err(races.save_races, bad)

# a clean (bald) twin of a figure front: a FLUX edit of it as a new candidate of the same cell, the original and the
# approval untouched; a twin the figure check still flags is archived and the next seed tried, up to `tries`
ef = races.gen_race("elf", "female", "front", 1, seed=7, look="semireal")[0]
races.approve_race("elf.female", "front", ef)
real_check = races.figure_check.check; verdicts = [True, False]   # the first twin still has hair, the second is clean
races.figure_check.check = lambda p: (lambda f: {"flag": f, "note": "hair: 1 blob" if f else "clean", "hair": 0.03 * f,
                                                  "other": 0.0, "hair_px": 0, "other_px": 0, "blobs": []})(verdicts.pop(0))
n0 = len(calls)
cl = races.clean_figure("elf.female", ef, seed=4)
races.figure_check.check = real_check
edits = [c_ for c_ in calls[n0:] if c_[0] == "edit"]
assert len(edits) == 2 and edits[0][1] == Path(ef).name and edits[0][2] == races.FIGURE_CLEAN
assert cl["passed"] and [t["seed"] for t in cl["tried"]] == [4, 5] and cl["tried"][0]["flag"] and not cl["tried"][1]["flag"]
f_ = ws.load_state()["builds"]["elf.female"]["front"]
assert f_["approved"] == ef and f_["candidates"][0] == cl["file"] and ef in f_["candidates"] and (ws.ai_dir() / ef).exists()
assert cl["tried"][0]["file"] not in f_["candidates"] and not (ws.ai_dir() / cl["tried"][0]["file"]).exists()   # archived
from hdart.core import config as config_
assert (config_.archive_dir() / "workshop" / cl["tried"][0]["file"]).exists()
assert Image.open(ws.ai_dir() / cl["file"]).size == (races.FIG, races.FIG) and "_semireal_clean_s5_" in cl["file"]
assert f_["meta"][cl["file"]] == {"from": ef, "seed": 5, "look": "semireal", "clean": {
    "of": ef, "check": {"flag": False, "note": "clean", "hair": 0.0, "other": 0.0}, "tries": 2}}
assert f_["meta"][ef] == {"from": None, "seed": 7, "look": "semireal"}
assert races.race_state("elf")["builds"]["female"]["front"]["stale"][cl["file"]] is False   # made from its own figure
cell_ = {r["race"]: r for r in races.lineup()["races"]}["elf"]["cells"]["female.front"]
assert cell_["twins"] == {cl["file"]: ef} and cell_["looks"][cl["file"]] == "semireal" and cell_["approved"] == ef
verdicts = [True, True]; races.figure_check.check = lambda p: {"flag": verdicts.pop(0), "note": "hair", "hair": 0.03, "other": 0.0}
bad_ = races.clean_figure("elf.female", ef, seed=8, tries=2)   # none passes: the last twin stays, with its verdict
races.figure_check.check = real_check
assert not bad_["passed"] and len(bad_["tried"]) == 2 and bad_["file"] == bad_["tried"][-1]["file"]
assert ws.load_state()["builds"]["elf.female"]["front"]["meta"][bad_["file"]]["clean"]["check"]["flag"] is True
assert "male or female" in err(races.clean_figure, "human.unisex", c[0])
assert "isn't a" in err(races.clean_figure, "elf.female", "candidates/elf/female/nope.png")

# elf unisex = edit of the human unisex
e = races.gen_race("elf", "unisex", "front", 1)
assert calls[-1][0] == "edit" and calls[-1][1] == Path(c[0]).name and "pointed elf ears" in calls[-1][2]

# a new unisex front drops its back; the back made from the old front is stale
races.approve_race("human.unisex", "front", c[1])
st = races.race_state("human")
assert set(st["builds"]) == {"unisex", "male", "female"} and ws.load_state()["builds"]["human.unisex"]["back"].get("approved") is None
assert st["builds"]["unisex"]["back"]["stale"][bk[0]] is True and st["builds"]["unisex"]["front"]["stale"][c[0]] is False

# spec validation
doc = races.races_doc(); doc["races"]["Bad Id"] = {"name": "x", "traits": "x"}
assert "lowercase" in err(races.save_races, doc)
doc = races.races_doc(); doc["races"]["orc"] = {"name": "Orc", "traits": "orc", "from": "goblin", "from_edit": "x"}
assert "doesn't exist" in err(races.save_races, doc)
shutil.rmtree(tmp)
print("ok")
