"""Cut bench (hdart.tools.character.cut_bench): one fixture silhouette benched on the CPU into a sheet + scores.json.
Run: uv run python tests/test_cut_bench.py"""
import fixture_specs  # noqa: F401  (HD_SPECS: a copy of tests/fixtures/specs; before any hdart import)
import json, os, tempfile, time
from pathlib import Path
from hdart.tools.character import cut_bench

tmp = Path(tempfile.mkdtemp())
os.environ["HD_DATA"] = str(tmp / "data")
fig = Path(__file__).parent / "fixtures" / "figures" / "elf_female_front.png"
assert fig.exists() and fig.stat().st_size < 50_000

t = time.time()
r = cut_bench.bench(out=tmp / "out", figure=fig)
print(f"one view: {time.time() - t:.1f}s")
assert list(r["sheets"]) == ["elf_female_front"] and Path(r["sheets"]["elf_female_front"]).exists()
sc = json.loads((tmp / "out" / "scores.json").read_text(encoding="utf-8"))["elf_female_front"]["front"]
for k in ("scores", "low", "rebuilt_error", "landmarks", "seconds", "fits"):
    assert k in sc, k
assert sc["scores"] and 0 <= sc["rebuilt_error"] <= 1
assert {"neck", "crotch", "ankles"} <= set(sc["landmarks"])
# the torso rig check (A11.13): per side a shoulder's place between its top and armpit, a hip's distance off the crease
assert len(sc["rig"]["shoulders"]) == 2 and len(sc["rig"]["hips"]) == 2 and "armA.pivot" in sc["joints"]
for h in sc["rig"]["hips"]:
    assert h is None or h["off"] <= 2, sc["rig"]
for s in sc["rig"]["shoulders"]:
    assert s is None or (s["up"] >= 1 / 3 and s["inside"]), sc["rig"]
assert set(sc["rig_from"]) >= {"neck", "crotch", "armA.pivot", "legB.pivot"}, sc["rig_from"]
assert not (tmp / "data").exists() or not any((tmp / "data").iterdir()), "wrote outside out"
assert "joint_check" not in sc   # no joints saved for a loose figure
# the round joints (A11.4): a disc per shoulder and hip, centred on its pivot; the sheet has the posed tile (5 a row)
assert set(sc["discs"]) == {"armA", "armB", "legA", "legB"} and all(d["R"] > 4 for d in sc["discs"].values()), sc["discs"]
assert all(abs(sc["discs"][k]["c"][0] * 2 - sc["joints"][f"{k}.pivot"][0]) < 1 for k in sc["discs"])
from PIL import Image
assert Image.open(r["sheets"]["elf_female_front"]).width == 5 * cut_bench.TILE
# the ownership material (A11.18): the far shoulder and both hips enlarged, rest and posed; two runs side by side
assert (tmp / "out" / "joints_elf_female_front_front.png").exists() and set(sc["discs"]["legB"]) >= {"over", "under"}
assert "line" in sc["discs"]["armA"] and "line" not in sc["discs"]["legA"], sc["discs"]
ba = cut_bench.before_after(tmp / "out", tmp / "out", tmp / "ba.png")
assert Image.open(ba).height > 2 * Image.open(tmp / "out" / "joints_elf_female_front_front.png").height

# the fit against Eric's joints (the joint check): canvas px per joint, the mean and the worst
from hdart.tools.character import puppet_template as pt
V = pt.load()["views"]["front"]; e = V["joints"]["legA"]["end"]
jc = cut_bench.joint_check(V, {"legA": {"end": [e[0] + 3, e[1] + 4]}})
assert jc["px"]["legA.end"] == 10.0 and jc["worst"] == "legA.end" and jc["max"] == 10.0, jc
assert sum(v > 0 for v in jc["px"].values()) == 1 and len(jc["px"]) == 4 * 4 + 3 and jc["mean"] == round(10 / 19, 1)

# `kept`: the cut is made with Eric's joints, but joint_check compares the proposal's fitted joints with his (not the
# moved view with itself, always 0), and fits / rig_from come from the proposal (the cut has no fits)
from hdart.tools.character import puppet_cut as pc
prop = {"key": "k", "V": V, "scores": {"torso": 0.9}, "extras": {}, "body": None, "how": {"neck": "measured"},
        "fits": {"torso": {"s_len": 1.013, "s_wid": 0.987}}}
saved = {"joints": pc.merged_joints(V, {"legA": {"end": [e[0] + 3, e[1] + 4]}}), "moved": ["legA.end"], "saved": "now"}
pc.figures = lambda b: {"front": fig, "back": fig}
pc.proposal_for = lambda spec, v, path, h=1.0: prop if v == "front" else None
pc.saved_joints = lambda b, v, s=None: saved if v == "front" else None
r = cut_bench.bench(["elf.female"], out=tmp / "kept", views=("front",), kept=True)
sk = r["scores"]["elf.female"]["front"]
assert sk["joint_check"]["max"] == 10.0 and sk["joint_check"]["worst"] == "legA.end", sk["joint_check"]
assert sk["fits"] == {"torso": {"s_len": 1.01, "s_wid": 0.99}} and sk["rig_from"] == {"neck": "measured"}, (sk["fits"], sk["rig_from"])
assert sk["rebuilt_error"] == 0, sk["rebuilt_error"]
print("ok")
