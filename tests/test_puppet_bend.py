"""Bending limbs (hdart.tools.character.puppet_bend) on a synthetic straight limb: the weights sum to 1 at every vertex,
a hard cut (blend 0) gives each bone only its own side, and the zero pose draws back the rest image.
Run: uv run python tests/test_puppet_bend.py"""
import fixture_specs  # noqa: F401  (HD_SPECS: a copy of tests/fixtures/specs; before any hdart import)
import math
import numpy as np
from hdart.tools.character import rig
from hdart.tools.character import puppet_bend as pb

PX = rig.PX
V = {"joints": {"armA": {"pivot": [200, 100], "mid": [200, 200], "end": [200, 290], "tip": [200, 330], "R": 20}}}
img = np.zeros((PX, PX, 4), np.uint8)
yy, xx = np.mgrid[0:PX, 0:PX]
bar = (np.abs(xx - 200) < 18) & (yy > 90) & (yy < 335)
img[bar] = np.stack([xx[bar] % 256, yy[bar] % 256, np.full(bar.sum(), 90), np.full(bar.sum(), 255)], -1)

ch = pb.chain(V, "armA")
L = pb.Limb(img, ch, s=1, cell=3.0, blend=1.0, root=0.3)
assert np.allclose(L.W.sum(1), 1), "weights must sum to 1"
assert abs(L.radii[1] - 18) <= 1.5, L.radii
far = (L.V[:, 1] > 140) & (L.V[:, 1] < 170)
assert np.allclose(L.W[far, 1], 1), "mid upper arm: only the upper bone"

L.set_weights(0.0, 0.0)
assert set(np.unique(L.W)) <= {0.0, 1.0}, "blend 0 is a hard cut"

zero = {b: (lambda v: v) for b in pb.BONES}
cv = np.zeros_like(img)
L.set_weights(1.0, 0.3)
L.draw(cv, zero)
assert (cv == img).all(), f"zero pose must give back the rest image ({int((cv != img).any(-1).sum())} px differ)"

# a bent elbow leaves no hole inside the limb's outline
T = {"torso": (np.array([200., 100.]), np.array([200., 100.]), 0.0),
     "armA.upper": (np.array([200., 100.]), np.array([200., 100.]), 0.0),
     "armA.lower": (np.array([200., 200.]), np.array([200., 200.]), math.radians(60)),
     "armA.hand": (np.array([200., 290.]), np.array([200., 200.]) + 90 * np.array([-math.sin(math.radians(60)), math.cos(math.radians(60))]), math.radians(60))}
cv = np.zeros_like(img)
L.draw(cv, pb.transforms(T, "armA"))
assert (cv[150:200, 190:210, 3] > 0).all(), "upper arm intact"
print("ok")
