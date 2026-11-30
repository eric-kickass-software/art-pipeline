"""Outline at draw time prototype (hdart.tools.character.outline_proto), on a synthetic part: the baked outer line comes
off, an inner line stays, the drawn line is w px outside the silhouette. Run: python tests/test_outline_proto.py"""
import fixture_specs  # noqa: F401  (HD_SPECS: a copy of tests/fixtures/specs; before any hdart import)
import numpy as np
import hdart.tools.character.outline_proto as op
from hdart.imaging import imageops

N = op.PX; yy, xx = np.mgrid[:N, :N]
disc = (xx - 200) ** 2 + (yy - 200) ** 2 <= 60 ** 2
rgba = np.zeros((N, N, 4), np.uint8); rgba[disc] = (90, 160, 90, 255)
rgba[disc & ~imageops.erode_cross(disc, 3), :3] = (20, 20, 20)        # the baked outline, 3 px
rgba[disc & (abs(xx - 200) <= 1) & (abs(yy - 200) < 30), :3] = (20, 20, 20)   # an inner detail line
w, col = op.measure({"p": (rgba, None, "p")}, ["p"])
assert w == 3 and max(col) < 40, (w, col)
s = op.strip_outer(rgba, w)
assert (s[..., 3] == rgba[..., 3]).all()                               # the shape is kept
assert s[disc & ~imageops.erode_cross(disc, 3), :3].astype(int).sum(-1).min() > 200   # no dark left on the edge
assert (s[200, 199:202, :3].astype(int).sum(-1) < 100).all()           # the inner line stays
line = op.outer_line([("p", s)], w, col)
g = line[..., 3] > 0
assert g[disc].all() and g[200, 200 + 60 + w] and not g[200, 200 + 60 + w + 2]
lvl = op.dark_level({"p": (rgba, None, "p")}, ["p"])
e = op.inner_stroke(s, w, col)                                         # (e) on the stripped disc: the line comes back w wide
assert (e[..., 3] == s[..., 3]).all() and tuple(e[200, 200 + 60 - w + 1, :3]) == col and tuple(e[200, 200 + 60 - w - 1, :3]) != col
assert (op.inner_stroke(rgba, w, col, lvl)[..., :3] == rgba[..., :3]).all()   # (e2) with the baked line in place: nothing added
assert (op.outer_runs(op.inner_stroke(rgba, w, col), lvl, [200]) == w).all()
print("ok")
