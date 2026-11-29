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
assert not (tmp / "data").exists() or not any((tmp / "data").iterdir()), "wrote outside out"
print("ok")
