"""Bending limbs (hdart.tools.character.puppet_bend): on a synthetic limb the weights sum to 1, a hard cut gives each
bone only its own side, the zero pose draws back the rest image (strip and dense), a bent elbow has no holes and the
strip stays close to the dense grid; on a puppet made from the fixture template the stiff render is today's walk
preview pixel for pixel, and the op character.bend_preview returns a gif (cached outside the candidate).
Run: uv run python tests/test_puppet_bend.py"""
import fixture_specs  # noqa: F401  (HD_SPECS: a copy of tests/fixtures/specs; before any hdart import)
import atexit
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

_tmp = Path(tempfile.mkdtemp(prefix="hdart_bend_"))
os.environ["HD_DATA"] = str(_tmp)
atexit.register(shutil.rmtree, _tmp, True)

from hdart.core import ops  # noqa: E402
from hdart.tools.character import rig  # noqa: E402
from hdart.tools.character import puppet as pp  # noqa: E402
from hdart.tools.character import puppet_bend as pb  # noqa: E402
from hdart.tools.character import puppet_paint as ppaint  # noqa: E402
from hdart.tools.character import puppet_template as pt  # noqa: E402
from hdart.tools.character import character_api  # noqa: E402,F401  (registers the ops)

PX = rig.PX
# ----------------------------------------------------------------------------- a synthetic straight arm
V = {"joints": {"armA": {"pivot": [200, 100], "mid": [200, 200], "end": [200, 290], "R": 20}}}
yy, xx = np.mgrid[0:PX, 0:PX]
bar = (np.abs(xx - 200) < 18) & (yy > 90) & (yy < 295)
img = np.zeros((PX, PX, 4), np.uint8)
img[bar] = np.stack([xx[bar] % 256, yy[bar] % 256, np.full(bar.sum(), 90), np.full(bar.sum(), 255)], -1)
ch = pb.chain(V, "armA")

for mesh in ("strip", "dense"):
    L = pb.Limb(img, ch, mesh, blend=1.0, root=0.3)
    assert np.allclose(L.W.sum(1), 1), "weights must sum to 1"
    assert abs(L.radius - 18) <= 1.5, L.radius
    far = (np.abs(L.V[:, 1] - 155) < 15)
    assert far.any() and np.allclose(L.W[far, 1], 1), "mid upper arm: only the upper bone"
    L.set_weights(0.0, 0.0)
    assert set(np.unique(L.W)) <= {0.0, 1.0}, "blend 0 is a hard cut"
    L.set_weights(1.0, 0.0)
    zero = {b: (lambda v: v) for b in pb.BONES}
    cv = np.zeros_like(img); L.draw(cv, zero)
    assert (cv == img).all(), f"{mesh}: zero pose must give back the rest image ({int((cv != img).any(-1).sum())} px differ)"

S = pb.Limb(img, ch)
assert len(S.V) <= 48 and len(S.T) <= 96, (len(S.V), len(S.T))


def bent(L, deg):
    a = math.radians(deg); m = np.array([200., 200.])
    T = {"torso": (np.array([200., 100.]), np.array([200., 100.]), 0.0),
         "armA.upper": (np.array([200., 100.]), np.array([200., 100.]), 0.0),
         "armA.lower": (m, m, a)}
    cv = np.zeros_like(img); L.draw(cv, pb.transforms(T, "armA"))
    return cv


def holes(alpha):
    """Transparent pixels not reachable from the canvas border (a hole or a tear inside the limb)."""
    im = Image.fromarray(np.where(alpha, 255, 0).astype(np.uint8)).copy()
    ImageDraw.floodfill(im, (0, 0), 128)
    return int((np.asarray(im) == 0).sum())


# the mesh check runs on a symmetric blend: with the default fold (narrower inside) the strip's two vertices per section
# can't follow a width-wise change of the weights the way the grid does (~6% of the pixels move by a px, silhouette same)
Sy, Dn = pb.Limb(img, ch, inner=1.0, outer=1.0), pb.Limb(img, ch, "dense", inner=1.0, outer=1.0)
for deg in (30, 60, 90, -90):
    a, b = bent(Sy, deg), bent(Dn, deg)
    d0 = bent(S, deg)
    assert (a[150:185, 190:210, 3] > 0).all() and (d0[150:185, 190:210, 3] > 0).all(), "upper arm intact"
    assert holes(a[..., 3] > 0) == 0 and holes(d0[..., 3] > 0) == 0, f"strip: a hole in the bent limb at {deg} deg"
    fig = (a[..., 3] > 0) | (b[..., 3] > 0)
    diff = (a != b).any(-1).sum() / fig.sum(); sil = ((a[..., 3] > 0) != (b[..., 3] > 0)).sum()
    assert diff < 0.05 and sil < 40, f"strip vs dense at {deg} deg: {diff:.1%} of the pixels differ, {sil} silhouette px"

assert S.side(pb.transforms({"torso": (np.zeros(2), np.zeros(2), 0.0), "armA.upper": (np.zeros(2), np.zeros(2), 0.0),
                             "armA.lower": (np.array([200., 200.]), np.array([200., 200.]), 0.0)}, "armA")) == 0
sides = {deg: S.side(pb.transforms({"torso": (np.zeros(2), np.zeros(2), 0.0), "armA.upper": (np.zeros(2), np.zeros(2), 0.0),
                                    "armA.lower": (np.array([200., 200.]), np.array([200., 200.]), math.radians(deg))},
                                   "armA")) for deg in (90, -90)}
assert sides[90] == -sides[-90] != 0, sides
Wf, _ = S._weights(sides[90])
mid = np.abs(S.V[:, 1] - 200 - 0.3 * S.radius) < 0.5 * S.radius   # a little past the joint, on the lower's side
inside = mid & (sides[90] * (S.V[:, 0] - 200) * -1 > 0)            # perp(n) for n = +y is -x
outside = mid & ~inside
if inside.any() and outside.any():
    assert Wf[inside, 2].mean() >= Wf[outside, 2].mean() - 1e-9, "the inside of the fold turns over a narrower zone"

# joined: the cut's line bits at the elbow (the upper's painted hidden end with its outline, the lower's cap) give way to
# the figure's own pixels; the upper's own pixels stay as the stiff preview draws them
up = np.zeros_like(img); lo = np.zeros_like(img)
own_u = bar & (yy < 200); own_l = bar & (yy >= 200)
up[own_u] = img[own_u]; lo[own_l] = img[own_l]
hid_u = bar & (yy >= 200) & (yy < 216); hid_l = bar & (yy >= 184) & (yy < 200)
up[hid_u] = (150, 60, 40, 255); lo[hid_l] = (150, 60, 40, 255)
up[hid_u & ((yy >= 213) | (np.abs(xx - 200) >= 16))] = (10, 10, 10, 255)   # the hidden end's outline
lo[hid_l & ((yy < 187) | (np.abs(xx - 200) >= 16))] = (10, 10, 10, 255)
J = pb.joined({"upper": up, "lower": lo}, img)
zone = bar & (np.abs(yy - 200) < 20) & (np.abs(xx - 200) < 14)        # the joint zone, away from the limb's edge
black = J[..., :3].astype(int).sum(-1) < 120
fig_black = img[..., :3].astype(int).sum(-1) < 120
assert not (zone & black & ~fig_black).any(), f"{int((zone & black & ~fig_black).sum())} line px at the elbow"
assert (J[own_u] == img[own_u]).all() and (J[bar] == img[bar]).all(), "joined = the figure's own pixels"
up2 = up.copy(); up2[own_u, 2] += 5                                   # resampled a little off the figure
J2 = pb.joined({"upper": up2, "lower": lo}, img)
assert (J2[own_u] == up2[own_u]).all(), "the upper's own pixels stay as the stiff preview draws them"

# ----------------------------------------------------------------------------- a puppet from the fixture template
spec = pt.load(); build, cid = "human.male", "s1_1"
d = ppaint.out_dir(build) / cid
for view in ("front", "back"):
    (d / "parts" / view).mkdir(parents=True)
    for n, (rgba, _, _) in pt.render(spec, view, 2).items():
        Image.fromarray(rgba).save(d / "parts" / view / f"{n}.png")
(d / "template.json").write_text(json.dumps(spec), encoding="utf-8")

for view in ("front", "back"):
    sp, imgs, fig = pb.load(d, view)
    P = pb.Puppet(sp, view, imgs, fig)
    assert not P.notes, P.notes
    B2, pieces = pt.rig_from(ppaint.walk_rig(sp, view), rig.pivots(sp, view, imgs)); B2["rigid"] = (pieces, sp["views"][view]["order"])
    for i in range(pb.FRAMES):   # as puppet_paint.render_previews draws walk_<view>.gif
        ref = pp.render(B2, view, i / pb.FRAMES)
        assert (P.render(P.walk(i / pb.FRAMES), bend=False) == ref).all(), f"{view} frame {i}: stiff != today's walk"
    for T, _ in pb.clip_poses(P, "flex"):
        for k, L in P.limbs.items():
            cv = np.zeros((PX, PX, 4), np.uint8); L.draw(cv, pb.transforms(T, k))
            assert holes(cv[..., 3] > 0) == 0, f"{view} {k}: a hole in the flexed limb"

    # the bending panel is unchanged by the pinned mode (A11.15 pass 3): digest of main b8cc352's bending renders
    if view == "front":
        _h = hashlib.sha1()
    for clip in ("walk", "flex"):
        for T, _ in pb.clip_poses(P, clip):
            _h.update(P.render(T).tobytes())
    # pinned: the rest pose is the bending one pixel for pixel; no holes in a limb at the raise's peak; few vertices
    rest = pb.flex_pose(P.B, view, 0.0)
    assert (P.render(rest, pinned=True) == P.render(rest)).all(), f"{view}: the pin changes the rest pose"
    P.set_pin(patch=1.6)
    assert (P.render(rest, pinned=True) == P.render(rest)).all(), f"{view}: the torso patch changes the rest pose"
    # pass 4: the torso cover, a round zone and the near leg under the torso: the cover and the round zone keep the rest
    # pose; a cover goes only on a leg drawn after the torso; the chosen legs (PIN_LEG) have it switched off (bend-order)
    P.set_pin(hip=dict(cover=2.0, radial=2.5, hold=0.5))
    assert (P.render(rest, pinned=True) == P.render(rest)).all(), f"{view}: the cover / round zone changes the rest"
    names = [p for _, p in P.layers]
    over = {k for k in ("legA", "legB") if names.index(k) > names.index("torso")}
    assert set(P.covers) == over, (view, set(P.covers))
    P.set_pin()
    assert not P.covers, (view, set(P.covers))
    lm = P.layer_map(rest)
    assert ((lm > 0) == (P.render(rest)[..., 3] > 0)).all() and (lm == P._layer_id("torso")).any()
    P.set_pin(hip=dict(under=True))
    P.render(rest, pinned=True)          # the order change runs (it may show at rest: it is a preview-only comparison)
    P.set_pin()
    Tr = pb.clip_poses(P, "raise")[pb.hardest(P, "raise")][0]
    for k, L in P.plimbs.items():
        cv = np.zeros((PX, PX, 4), np.uint8); L.draw_pinned(cv, pb.bone_par(Tr, k))
        assert holes(cv[..., 3] > 0) == 0, f"{view} {k}: a hole in the pinned limb at 120 deg"
        assert len(L.V) <= 72 and len(L.T) <= 100, (k, L.counts())
assert _h.hexdigest() == "49fd2c3575327e383f7b4042b64f07594f455cea", "the bending renders changed"
assert np.allclose(pb.pin_weight(np.array([[200., 100.], [200., 125.], [200., 160.]]), ch, 18, 0.0), [1, 0, 0]), \
    "pin 1 at the pivot, 0 one pivot radius down"
_q = np.array([[200., 100.], [200., 120.], [220., 100.], [200., 130.], [200., 145.]])
assert np.allclose(pb.pin_weight(_q, ch, 18, 0.0, radial=2.0, hold=0.5, combine="radial"), [1, 1, 1, 0.5, 0]), \
    "round zone: whole pin to hold x radius, round (sideways as down), 0 at the radius"
assert np.allclose(pb.pin_weight(_q[:1], ch, 18, 0.0, radial=2.0, pin=0.6), [0.6]), "the round zone scales with pin"

blob = ops.call("character.bend_preview", {"build": build, "candidate": cid, "view": "back", "clip": "flex"})
assert isinstance(blob, ops.Blob) and blob.content_type == "image/gif" and blob.data[:6] == b"GIF89a"
gif = Image.open(pb.cache_dir(build, cid) / next(p.name for p in pb.cache_dir(build, cid).glob("back_flex_*.gif")))
assert gif.n_frames == pb.FRAMES, gif.n_frames
assert not list(d.glob("*.gif")), "nothing is written into the candidate"
again = pb.bend_preview(build, cid, "back", "flex")
assert again.read_bytes() == blob.data and len(list(pb.cache_dir(build, cid).glob("back_flex_*"))) == 1
three = pb.bend_preview(build, cid, "back", "flex", pinned=True)
g2, g3 = Image.open(again), Image.open(three)
assert g3.width > g2.width * 1.4 and again.exists(), "pinned: a third panel, and the two-panel gif stays cached"
assert pb.bend_preview(build, cid, "front", "raise").exists()
try:
    ops.call("character.bend_preview", {"build": build, "candidate": "nope"}); raise AssertionError("missing candidate")
except ops.OpError as e:
    assert e.status == 404
print("ok")
