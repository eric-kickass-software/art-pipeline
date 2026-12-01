"""Puppet cut (hdart.tools.character.puppet_cut): a figure cut into parts where it stands, the rig fitted to it. No GPU: the
figure is drawn from the template (thicker limbs, one arm swung, a long ear), and the full cut runs on the fake ComfyUI.
Run: uv run python tests/test_puppet_cut.py"""
import fixture_specs  # noqa: F401  (HD_SPECS: a copy of tests/fixtures/specs; before any hdart import)
import copy, hashlib, json, os, shutil, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from hdart.imaging import imageops
import hdart.tools.character.workshop as ws
from hdart.tools.character import puppet_cut as pc, puppet_paint as ppt, puppet_template as pt, races, rig

tmp = Path(tempfile.mkdtemp())
os.environ["HD_DATA"] = str(tmp)
spec = pt.load(); S = rig.S; N = rig.N


def figure(view, swing_deg=18, grow=6, ear=True, tail=False, belly=0, contour=False, white=False, blobs=False):
    """A stand-in figure on white, 1024 px: the template's parts in a flat skin tone with a dark outline, the limbs
    `grow` px thicker (the torso `belly` px), armB swung, an ear sticking out of the head; `tail`: a ponytail hanging
    from the head behind armB's shoulder, beside the torso; `contour`: the torso's outline drawn where it overlaps the
    arm drawn under it (the chest's contour over the far arm); `white`: a near-white band across the hips (inside the
    outline, over the torso / thigh borders); `blobs`: two pieces of the figure not joined to it (beside the head, below
    a hand: a hair strand, a prop)."""
    V = spec["views"][view]; parts = pt.render(spec, view, S); order = V["order"]
    piv = complex(*(np.array(rig.joint(V, V["limbs"]["armB.upper"]["from"]), float) * S)); rot = np.exp(1j * np.radians(swing_deg))
    yy, xx = np.mgrid[:N, :N]; c = xx + 1j * yy; sil = np.zeros((N, N), bool); ms = {}
    for n in order:
        q = (c - piv) / rot + piv if n.startswith("armB") else c
        x = np.clip(np.round(q.real).astype(int), 0, N - 1); y = np.clip(np.round(q.imag).astype(int), 0, N - 1)
        m = (parts[n][0][..., 3] > 127)[y, x]
        ms[n] = imageops.grow(m, grow if "." in n else belly if n == "torso" else 0); sil |= ms[n]
    if ear:
        ys, xs = np.nonzero(parts["head"][0][..., 3] > 127); cy = int((ys.min() + ys.max()) / 2)
        sil[cy:cy + 30, xs.max() - 80:xs.max() + 70] = True   # from well inside the head, so it is attached
    if tail:   # beside the torso's armB edge, from the neck down to below the armpit
        t = np.any([parts[n][0][..., 3] > 127 for n in order], 0); nk = rig.joint(V, "neck") * S
        x0 = np.nonzero(t[int(nk[1]) + 140])[0]; x0 = x0[x0 > nk[0]]; x0 = x0[np.argmax(np.diff(np.r_[x0, 0]) != 1)]
        sil |= ((xx - (x0 + 22)) / 34.0) ** 2 + ((yy - (nk[1] + 95)) / 130.0) ** 2 < 1   # x0: the waist's edge
    if blobs:   # big enough to stay in the figure's mask (place drops specks under 1% of it)
        b = np.zeros((N, N), bool); ys, xs = np.nonzero(ms["head"]); b[ys.min() + 10:ys.min() + 74, xs.max() + 14:xs.max() + 78] = True
        ys, xs = np.nonzero(ms["armA.hand"]); b[ys.max() + 14:ys.max() + 78, xs.min() - 30:xs.min() + 34] = True
        sil |= b & ~imageops.grow(sil, 6)
    art =np.full((N, N, 3), 255, np.uint8); art[sil] = (120, 170, 90); art[sil & ~imageops.erode_cross(sil, 4)] = (30, 30, 30)
    if contour:
        far = [k for k in ("armA", "armB") if order.index(f"{k}.upper") < order.index("torso")][0]
        t = ms["torso"]; art[t & ~imageops.erode_cross(t, 4) & imageops.grow(ms[f"{far}.upper"], 10) & sil] = (30, 30, 30)   # on to the armpit's outline
    if white:
        art[(np.abs(yy - (rig.joint(V, "crotch")[1] * S - 20)) < 14) & imageops.erode_cross(sil, 8)] = 246
    return Image.fromarray(art).resize((1024, 1024), Image.LANCZOS), V


# ---- landmarks: a figure's own proportions off its silhouette (here a tall one: small head, long legs)
lmk = np.zeros((600, 400), bool); gy, gx = np.mgrid[:600, :400]
lmk |= (gx - 200) ** 2 + (gy - 60) ** 2 < 30 ** 2                 # head
lmk[85:110, 190:210] = True; lmk[110:300, 150:250] = True         # neck, torso
lmk[300:560, 150:190] = True; lmk[300:560, 210:250] = True        # legs, the gap between them closes at y 300
lmk[515:535, 150:164] = False; lmk[515:535, 236:250] = False      # ankles
lmk[540:560, 130:190] = True; lmk[540:560, 210:270] = True        # feet
lm = pc.landmarks(lmk)
assert abs(lm["top"] - 31) <= 1 and lm["ground"] == 560 and abs(lm["crotch"][0] - 200) <= 1 and abs(lm["crotch"][1] - 300) <= 2
assert abs(lm["neck"][0] - 200) <= 2 and 88 <= lm["neck"][1] <= 110
assert all(a and 515 <= a[1] <= 535 for a in lm["ankles"]) and lm["ankles"][0][0] < 200 < lm["ankles"][1][0]
assert lm["armpits"] == [None, None] and lm["hips"][0] == (150, 299) and lm["hips"][1] == (249, 299)   # no arms
assert all(abs(x - 199.5) < 1 for x, _ in lm["spine"]) and lm["waist"][0][0] == 150

# ---- the torso's anchors: arms held out (joined to the torso by the shoulders at y 115), then hair behind one shoulder
arms = lmk.copy(); arms[115:135, 90:310] = True; arms[115:260, 90:120] = True; arms[115:260, 280:310] = True
lm = pc.landmarks(arms)
assert lm["armpits"] == [(150, 135), (249, 135)] and lm["shoulders"] == [(150, 110), (249, 110)], lm
assert len(lm["spine"]) > 30 and all(abs(x - 199.5) < 1 for x, _ in lm["spine"])
hair = arms.copy(); hair[50:80, 222:268] = True; hair[50:200, 250:268] = True   # down from the head beside the torso
lm = pc.landmarks(hair)
assert lm["armpits"][0] == (150, 135) and lm["armpits"][1] is None and lm["shoulders"][1] is None, lm   # hair, no armpit
assert lm["hips"][1] == (249, 299) and all(abs(x - 199.5) < 1 for x, _ in lm["spine"]) and lm["spine"][-1][1] >= 200
lmk[300:560, 190:210] = True                                      # feet together: no crotch, no ankles; the neck still shows
lm = pc.landmarks(lmk); assert lm["crotch"] is None and lm["ankles"] == [None, None] and lm["neck"]
assert lm["armpits"] == [None, None] and lm["spine"] is None

# ---- a ponytail behind one shoulder doesn't pull the torso off the body (the elf.female front): the torso, its
# shoulder and hip joints sit where they sit without it
fits = {}
for tail in (False, True):
    im = figure("front", tail=tail)[0]; _rgb, fg = pc.place(im, pc.figure_box(pt.render(spec, "front", S), spec["views"]["front"]["order"]))
    f = pc.fit_view(spec["views"]["front"], pt.render(spec, "front", S), fg)["torso"]; Vf = spec["views"]["front"]
    fits[tail] = {k: f.to_art(complex(*(rig.joint(Vf, k) * S))) for k in ("neck", "pelvis", "armA.pivot", "armB.pivot", "legA.pivot", "legB.pivot")}
miss = {k: round(abs(fits[True][k] - fits[False][k]), 1) for k in fits[True]}
# the tail hides armB's armpit: that shoulder is the other one mirrored about the spine (a guess its arm's fit may move)
assert all(v <= (30 if k == "armB.pivot" else 12) for k, v in miss.items()), miss


# ---- the torso's rig is measured, not stretched from the template (an anime body: wide shoulders, narrow waist, unlike
# the chibi template): each shoulder pivot in its shoulder ball, each hip pivot on the crease from the crotch to the
# outer hip point
def anime(N=1152):
    """(image, {"balls": [left, right] ball centres, "r": ball radius}) of a drawn wide-shouldered, narrow-waisted body."""
    from PIL import ImageDraw
    im = Image.new("L", (N, N), 0); d = ImageDraw.Draw(im); cx = 576; r = 42; balls = [complex(cx - 120, 385), complex(cx + 120, 385)]
    d.ellipse([cx - 60, 200, cx + 60, 320], fill=255); d.rectangle([cx - 20, 300, cx + 20, 350], fill=255)   # head, neck
    d.polygon([(cx - 95, 345), (cx + 95, 345), (cx + 110, 400), (cx + 62, 520), (cx + 95, 620), (cx + 95, 650),
               (cx - 95, 650), (cx - 95, 620), (cx - 62, 520), (cx - 110, 400)], fill=255)                      # torso
    for s, b in zip((-1, 1), balls):
        d.ellipse([b.real - r, b.imag - r, b.real + r, b.imag + r], fill=255)                                     # shoulder
        u = complex(0.64 * s, 0.77); e = b + 330 * u; n = 30 * u * 1j
        d.polygon([(z.real, z.imag) for z in (b + n, e + n, e - n, b - n)], fill=255)                            # arm
        d.ellipse([e.real - 30, e.imag - 30, e.real + 30, e.imag + 30], fill=255)
        d.rectangle([cx + min(s * 10, s * 95), 640, cx + max(s * 10, s * 95), 1060], fill=255)                   # leg
    m = np.asarray(im) > 127; art = np.full((N, N, 3), 255, np.uint8); art[m] = (230, 190, 170)
    art[m & ~imageops.erode_cross(m, 3)] = (30, 30, 30)
    return Image.fromarray(art), {"balls": balls, "r": r}


img_a, truth = anime(); ca = pc.cut_view(spec, "front", img_a)
assert pc.rebuilt_error(ca) == 0
ys, xs = np.nonzero(np.asarray(img_a.convert("L")) < 250); box = pc.figure_box(pt.render(spec, "front", S), ca.V["order"])
k = (box[3] - box[1]) / (ys.max() + 1 - ys.min()); w = round((xs.max() + 1 - xs.min()) * k)
placed = lambda z: complex(round((box[0] + box[2]) / 2 - w / 2) + (z.real - xs.min()) * k, box[3] - round((ys.max() + 1 - ys.min()) * k) + (z.imag - ys.min()) * k)
lma = pc.landmarks(ca.body); Ja = lambda n: complex(*(rig.joint(ca.V, n) * S))
arms_ = sorted(("armA", "armB"), key=lambda a: Ja(f"{a}.pivot").real); legs_ = sorted(("legA", "legB"), key=lambda a: Ja(f"{a}.pivot").real)
assert all(lma["armpits"]) and all(lma["shoulders"]) and all(lma["hips"]), lma
for s, a in enumerate(arms_):
    p, top, pit = Ja(f"{a}.pivot"), complex(*lma["shoulders"][s]), complex(*lma["armpits"][s])
    assert pit.imag - p.imag >= (pit.imag - top.imag) / 3 and ca.body[int(p.imag), int(p.real)], (a, p, top, pit)
    assert abs(p - placed(truth["balls"][s])) < 0.6 * truth["r"] * k, (a, p, placed(truth["balls"][s]))   # in the ball
    assert ca.fits["torso"].how[f"{a}.pivot"] == "measured"
for s, l in enumerate(legs_):
    q, h, p = complex(*lma["crotch"]), complex(*lma["hips"][s]), Ja(f"{l}.pivot"); u = (h - q) / abs(h - q)
    assert abs(((p - q) * np.conj(u)).imag) <= 2 and 0.2 < ((p - q) * np.conj(u)).real / abs(h - q) < 0.8, (l, p, q, h)
assert abs(Ja("neck").imag - lma["neck"][1]) <= 1 and abs(Ja("crotch") - complex(*lma["crotch"])) <= 1
torso_a = ca.shapes["torso"][0][..., 3] > 127; wy = int(lma["waist"][0][1])   # the outline follows the narrow waist
assert abs(np.ptp(np.nonzero(torso_a[wy])[0]) - (lma["waist"][1][0] - lma["waist"][0][0])) < 12, (np.ptp(np.nonzero(torso_a[wy])[0]), lma["waist"])

# ---- one view: nothing is lost, every pixel has one owner, hidden ends only under parts drawn later
img, V0 = figure("front")
cut = pc.cut_view(spec, "front", img)
order = cut.V["order"]
assert order == V0["order"] and set(cut.V["joints"]) == set(V0["joints"]) and set(cut.V["limbs"]) == set(V0["limbs"])
assert pc.rebuilt_error(cut) == 0
own = np.sum([cut.own[n] for n in order], 0)
assert (own[cut.fg] == 1).all() and (own[~cut.fg] == 0).all(), "one owner per figure pixel, none outside it"
for i, n in enumerate(order):
    assert (cut.alpha[n] & cut.own[n] == cut.own[n]).all()
    later = np.any([cut.own[m] for m in order[i + 1:]], 0) if i + 1 < len(order) else np.zeros((N, N), bool)
    assert not (cut.alpha[n] & ~cut.own[n] & ~later).any(), f"{n}: a hidden end shows"
assert all(s >= pc.FLAG for n, s in cut.scores.items() if n in ("torso", "head", "armB.upper", "legA.upper", "legB.upper")), cut.scores

# ---- round joints: each shoulder and hip has a disc about its pivot (recorded in the view, the part on top per the
# draw order). Turning an arm +-40 deg about its pivot leaves no background inside the disc and puts no arm pixel past
# the body's silhouette near the shoulder top (above the pivot, on the neck's side): the corner and the gap are gone
yy, xx = np.mgrid[:N, :N]; Zc = xx + 1j * yy
for view in ("front", "back"):
    cv = cut if view == "front" else pc.cut_view(spec, "back", figure("back")[0]); ov_ = cv.V["order"]
    assert set(cv.V["discs"]) == {"armA", "armB", "legA", "legB"} and pc.rebuilt_error(cv) == 0
    for k in ("armA", "armB"):
        dk = cv.V["discs"][k]; p = complex(*dk["c"]) * S; R = dk["R"] * S
        assert abs(p - complex(*(rig.joint(cv.V, f"{k}.pivot") * S))) < 0.5 and R > 10
        assert {dk["over"], dk["under"]} == {"torso", f"{k}.upper"} and ov_.index(dk["over"]) > ov_.index(dk["under"])
        u = complex(*(rig.joint(cv.V, f"{k}.mid") * S)) - p; u /= abs(u); w = (Zc - p) * np.conj(u)
        sp = 1 if ((complex(*(rig.joint(cv.V, "neck") * S)) - p) * np.conj(u)).imag > 0 else -1
        disc = (np.abs(Zc - p) <= R) & cv.fg
        top = (np.abs(Zc - p) < 2 * R) & (w.real < 0) & (w.imag * sp > 0) & ~imageops.grow(cv.fg, 3)
        for deg in (-40, 40):
            q = (Zc - p) / np.exp(1j * np.radians(deg)) + p
            x = np.clip(np.round(q.real).astype(int), 0, N - 1); y = np.clip(np.round(q.imag).astype(int), 0, N - 1)
            turned = {n: cv.alpha[n][y, x] if n.startswith(k) else cv.alpha[n] for n in ov_}
            assert not (disc & ~np.any(list(turned.values()), 0)).any(), (view, k, deg, "a hole in the joint")
            assert not (turned[f"{k}.upper"] & top).any(), (view, k, deg, "the arm swings out over the shoulder top")
# ---- (A11 order-safe) the fit never reads the draw order (FIT_ORDER, today's): with the back's near leg drawn under
# the torso, the fit is the same, every joint and outline; only the cut changes: the torso, now on top, owns the near
# hip disc, and nothing is lost
NEW_BACK = ["armA.hand", "armA.lower", "armA.upper", "legA.hand", "legA.lower", "legA.upper", "legB.hand", "legB.lower",
            "legB.upper", "torso", "head", "armB.hand", "armB.lower", "armB.upper"]
assert pc.fit_order(spec["views"]["back"]["order"]) == list(pc.FIT_ORDER) == spec["views"]["back"]["order"] == pc.fit_order(NEW_BACK)
assert pc.fit_order(["zz", "head", "aa", "torso"]) == ["torso", "head", "aa", "zz"]   # other names: after, sorted
spec_nb = copy.deepcopy(spec); spec_nb["views"]["back"]["order"] = NEW_BACK
cn = pc.cut_view(spec_nb, "back", figure("back")[0])   # cv: the back cut above, today's order
strip_ = lambda V: {k: v for k, v in V.items() if k not in ("order", "discs")}
assert strip_(cn.V) == strip_(cv.V) and cn.scores == cv.scores and cn.V["order"] == NEW_BACK, "the fit moved with the order"
assert cv.V["discs"]["legB"]["over"] == "legB.upper" and cn.V["discs"]["legB"]["over"] == "torso"
assert (cv.own["legB.upper"] & cn.own["torso"]).sum() > 5000 and pc.rebuilt_error(cn) == 0
dc = pc.disc_colours(cut)   # the hidden part of a disc under the part on top: the lower part's own colours, no tint
for k, dk in cut.V["discs"].items():
    n = dk["under"]; top_ = f"{k}.upper" if order.index(f"{k}.upper") > order.index("torso") else "torso"
    assert dk["over"] == top_ and {n, top_} == {"torso", f"{k}.upper"}, (k, dk)   # every root joint: the part on top
    disc = ((xx - dk["c"][0] * S) ** 2 + (yy - dk["c"][1] * S) ** 2 <= (dk["R"] * S) ** 2) & cut.fg
    if k.startswith("leg") and top_ != "torso":   # (A11.18) a thigh drawn over the torso owns its disc, cloth and all, and
        p = complex(*dk["c"]) * S; u = complex(*(rig.joint(cut.V, f"{k}.mid") * S)) - p; w = (Zc - p) * np.conj(u)
        assert cut.own[top_][disc].mean() > 0.97, (k, cut.own[top_][disc].mean())
        up = (w.real < 0) & (np.abs(Zc - p) < 2.5 * dk["R"] * S)   # its end behind the pivot is the disc's round arc: convex
        assert not (cut.own[top_] & up & ~disc).any() and (cut.own[top_] | ~(up & disc)).all(), k
    hid = cut.alpha[n] & ~cut.own[n] & disc
    assert n in dc and (dc[n][0] & hid).sum() == hid.sum() and np.abs(dc[n][1][hid].astype(int) - (120, 170, 90)).max() < 40, k

# ---- (A11.18) the chest's contour over the far arm is the border: the arm keeps what is visibly arm, its ball too,
# the line is the torso's (on top), and turning the arm +-40 deg still opens no background in its disc
img_c, Vc = figure("front", contour=True); cc = pc.cut_view(spec, "front", img_c); oc = cc.V["order"]
assert pc.rebuilt_error(cc) == 0
far = [k for k in ("armA", "armB") if oc.index(f"{k}.upper") < oc.index("torso")][0]; dk = cc.V["discs"][far]
p = complex(*dk["c"]) * S; R = dk["R"] * S; disc = (np.abs(Zc - p) <= R) & cc.fg
assert dk["over"] == "torso" and dk["line"] >= 0.3, dk   # the border's share on a drawn line (the rest: the arc on top)
line_c = (np.asarray(cc.rgb).astype(int).sum(-1) < 200) & cc.fg & imageops.erode_cross(cc.fg, 8)   # the inner contour
nb = lambda m: np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
bd = cc.own[f"{far}.upper"] & nb(cc.own["torso"]) & (np.abs(Zc - p) < 2 * R) & imageops.erode_cross(cc.fg, 8)
# (the stand-in's resized contour has a weak spot where it meets the arm's old outline: a pocket below it goes torso)
assert bd.sum() > 10 and (bd & imageops.grow(line_c, 2)).sum() >= 0.25 * bd.sum(), (bd.sum(), (bd & imageops.grow(line_c, 2)).sum())
assert not (cc.own[f"{far}.upper"] & line_c).any(), "the contour is the torso's"   # (the top part's line, not W_LINE's)
# its ball (A11.4: none of the disc): with W_LINE at 0 the arm keeps about 0.6 of it, with the drawn line about 0.86
assert cc.own[f"{far}.upper"][disc].mean() > 0.75, cc.own[f"{far}.upper"][disc].mean()
for n in oc:   # one piece per part after the round joints (cut() writes a part's main piece only)
    ids = pc._pieces(cc.own[n]); assert len(np.unique(ids[ids >= 0])) == 1, (n, np.unique(ids[ids >= 0], return_counts=True)[1])
# a near arm whose elbow is dragged up to its shoulder (4 rig px: the joint check allows 3) still owns its disc against
# the torso: the shoulder's box is at least the disc (it was 1.15 x the bone: the torso kept 40% of the disc)
pcc = {"V": {k: v for k, v in cc.V.items() if k != "discs"}, "scores": cc.scores, "extras": cc.extras, "body": cc.body}
near = [k for k in ("armA", "armB") if k != far][0]; pv = np.array(cc.V["joints"][near]["pivot"]); md = np.array(cc.V["joints"][near]["mid"])
cs = pc.cut_view(spec, "front", img_c, joints={f"{near}.mid": list(pv + 4 * (md - pv) / np.hypot(*(md - pv)))}, proposal=pcc)
dn = cs.V["discs"][near]; dsk = (np.abs(Zc - complex(*dn["c"]) * S) <= dn["R"] * S) & cs.fg
assert dn["over"] == f"{near}.upper" and not cs.own["torso"][dsk].any(), cs.own["torso"][dsk].mean()
assert (cs.own[f"{near}.upper"] | cs.own[f"{near}.lower"])[dsk].all() and pc.rebuilt_error(cs) == 0   # (the elbow is in it)

# ---- pieces of the figure not joined to it (a strand, a prop) are owned, whole, by the nearest part: nothing is lost
img_b, Vb = figure("front", blobs=True, ear=False)
cb = pc.cut_view(spec, "front", img_b, proposal={"V": Vb, "scores": {}, "extras": {}, "body": None})
fi = pc._pieces(cb.fg); assert len(np.unique(fi[fi >= 0])) == 3, "the blobs are in the figure's mask"
assert pc.rebuilt_error(cb) == 0 and not (cb.fg & (np.any(list(cb.own.values()), 0) == 0)).any()
for n in ("head", "armA.hand"):   # each blob, whole, to the part beside it
    ids = pc._pieces(cb.own[n]); assert len(np.unique(ids[ids >= 0])) == 2, n
for deg in (-40, 40):
    q = (Zc - p) / np.exp(1j * np.radians(deg)) + p
    x = np.clip(np.round(q.real).astype(int), 0, N - 1); y = np.clip(np.round(q.imag).astype(int), 0, N - 1)
    turned = [cc.alpha[n][y, x] if n.startswith(far) else cc.alpha[n] for n in oc]
    assert not (disc & ~np.any(turned, 0)).any(), (far, deg, "a hole in the joint")
dcc = pc.disc_colours(cc)   # inside the far arm's disc the torso keeps its own lines (its contour over the arm)
assert "torso" not in dcc or not (dcc["torso"][0] & disc).any()

# ---- the rig follows the figure: the swung arm's bone turned with it, the thicker limbs made the shapes wider
ang = lambda V, k: np.degrees(np.arctan2(*(np.array(V["joints"][k]["mid"]) - np.array(V["joints"][k]["pivot"]))[::-1]))
assert abs((ang(cut.V, "armB") - ang(V0, "armB")) - 18) < 8, (ang(cut.V, "armB"), ang(V0, "armB"))
assert abs(ang(cut.V, "legA") - ang(V0, "legA")) < 8
assert cut.fits["legB.upper"].s_wid > 1.05 and 0.75 < cut.fits["legB.upper"].s_len < 1.25, cut.fits["legB.upper"]
ys, xs = np.nonzero(cut.fg); ys0, xs0 = np.nonzero(np.any([p[0][..., 3] > 127 for p in pt.render(spec, "front", S).values()], 0))
assert abs((ys.max() - ys.min()) - (ys0.max() - ys0.min())) <= 6 and abs(ys.max() - ys0.max()) <= 4, "template height, on its ground line"
head_own = cut.own["head"]; hy, hx = np.nonzero(head_own); tx = np.nonzero(cut.shapes["head"][0][..., 3] > 127)[1]
assert hx.max() > tx.max() + 20, "the ear beyond the head shape belongs to the head"
ov = pc.overlay(cut); assert ov.size == (N, N)

# ---- the bones own the pixels: on a figure shaped unlike the template (thick limbs, a wide torso), the border between
# two parts that meet at a joint runs through it, on the joint's line: across the limb at elbows, knees, wrists and
# ankles (the bisector of the two bones), the crease from the crotch through the hip joint (the template's shapes
# would put it where they overlap: the thigh's reaches far past the knee)
img2, _ = figure("front", grow=14, belly=16); c2 = pc.cut_view(spec, "front", img2)
assert pc.rebuilt_error(c2) == 0
jm = pc.joint_miss(c2)
assert all(v is not None and v <= 2 for j, v in jm.items() if not j.endswith(".pivot")), jm   # pivots: a disc's rim
assert all(abs(jm[f"{k}.pivot"] - c2.V["discs"][k]["R"] * S) <= 3 for k in ("legA", "legB")), (jm, c2.V["discs"])
J2 = lambda n: complex(*(rig.joint(c2.V, n) * S)); unit = lambda z: z / abs(z)


def border(a, b):
    n = c2.own[b]; ys, xs = np.nonzero(c2.own[a] & (np.roll(n, 1, 0) | np.roll(n, -1, 0) | np.roll(n, 1, 1) | np.roll(n, -1, 1)))
    return xs + 1j * ys


for k in ("armA", "armB", "legA", "legB"):
    for j, (p, q, r), (a, b) in (("mid", ("pivot", "mid", "end"), ("upper", "lower")), ("end", ("mid", "end", "tip"), ("lower", "hand"))):
        p, q, r = (J2(f"{k}.{x}") for x in (p, q, r)); nrm = unit(unit(q - p) + unit(r - q)); z = border(f"{k}.{a}", f"{k}.{b}")
        assert len(z) > 10 and np.abs(((z - q) * np.conj(nrm)).real).max() <= 1.5, (k, j)
    if k.startswith("leg"):
        z = border("torso", f"{k}.upper"); u = unit(J2(f"{k}.pivot") - J2("crotch"))
        # outside the hip's disc the border is the crease, or below it where the torso took the crotch's side of the
        # thigh (round joints: past the disc on the body's side); the thigh never owns above the crease
        z = z[np.abs(z - J2(f"{k}.pivot")) > c2.V["discs"][k]["R"] * S + 2]
        nrm = u * 1j * (1 if ((J2(f"{k}.mid") - J2(f"{k}.pivot")) * np.conj(u * 1j)).real >= 0 else -1)
        ys_, xs_ = np.nonzero(c2.own[f"{k}.upper"]); zl = xs_ + 1j * ys_
        if c2.V["discs"][k]["over"] == f"{k}.upper":   # (A11.18) a thigh on top owns its disc, above the crease too
            zl = zl[np.abs(zl - J2(f"{k}.pivot")) > c2.V["discs"][k]["R"] * S + 1]
        assert len(z) > 10 and (((z - J2("crotch")) * np.conj(nrm)).real >= -1.5).all(), k
        assert (((zl - J2("crotch")) * np.conj(nrm)).real >= -1.5).all(), k

# ---- (A11 orphans) the torso takes the crotch's side of a thigh (past its disc, on the leg's side of the crease) only
# down to the crotch: below it the thigh's inner side, outline and all, is the thigh's. A strip of it on the torso stayed
# hanging from the crotch while the thigh swung away (human.male's walk; before: about 2300 torso px below the crotch)
for cv in (cut, c2):
    Jc = lambda n, cv=cv: complex(*(rig.joint(cv.V, n) * S)); dn = unit(Jc("pelvis") - Jc("neck")); cr = Jc("crotch")
    ys_, xs_ = np.nonzero(cv.own["torso"]); zt = xs_ + 1j * ys_
    for k in ("legA", "legB"):
        p = Jc(f"{k}.pivot"); nrm = unit(p - cr) * 1j; nrm = nrm if ((Jc(f"{k}.mid") - p) * np.conj(nrm)).real >= 0 else -nrm
        side = ((zt - cr) * np.conj(dn)).imag * ((p - cr) * np.conj(dn)).imag > 0   # (that leg's side of the crotch;
        ahead = ((zt - p) * np.conj(Jc(f"{k}.mid") - p)).real >= 0   # behind the pivot: the outer hip, A11.18's arc)
        z = zt[(((zt - p) * np.conj(nrm)).real > 1.5) & (np.abs(zt - p) > cv.V["discs"][k]["R"] * S + 1) & side & ahead]
        assert not ((((z - cr) * np.conj(dn)).real > 1).any()), (k, int(((((z - cr) * np.conj(dn)).real > 1)).sum()))
# (orphans() isn't asked to be 0 here: on these stand-ins it also counts the thigh's own inner outline along the torso's
# hip disc, and the torso's outer-hip outline beside a thigh on top's disc: thin, but each moves with its own part)

# orphans() itself, on a synthetic cut: part A a band with a strip 3 px wide hanging from it into part B (a spur), and
# a speck of A inside B (an island); a strip hugging a round joint's disc is a rim, not a spur
from types import SimpleNamespace
fgs = np.zeros((200, 200), bool); fgs[40:160, 40:160] = True
oa = np.zeros_like(fgs); oa[40:100, 40:160] = True; oa[100:150, 98:101] = True; oa[120:124, 130:134] = True
rgbs = np.full((200, 200, 3), 200, np.uint8); rgbs[fgs & ~imageops.erode_cross(fgs, 3)] = 30
fake = SimpleNamespace(fg=fgs, rgb=rgbs, own={"A": oa, "B": fgs & ~oa}, V={"order": ["A", "B"], "discs": {}})
o = pc.orphans(fake, r=2)
assert o["A"]["spur"] == 150 and o["A"]["island"] == 16 and o["B"]["spur"] == 0 and o["B"]["island"] == 0, o
assert o["A"]["mask"][100:150, 98:101].all() and o["A"]["mask"].sum() == 166 and not o["A"]["mask"][50:90, 50:150].any()
sf = 200 / rig.PX; fake.V["discs"] = {"k": {"c": [99 / sf, 125 / sf], "R": 26 / sf}}   # (rig px, as recorded)
o = pc.orphans(fake, r=2); assert o["A"]["spur"] == 0 and o["A"]["rim"] == 150, o

# ---- the joint check: a kept proposal is cut again without a fit (the same cut as the fit's), and a moved joint moves
# the border with it: the knee 14 rig px down, the knee's border on the new knee's line
fits_run = []; real_fit = pc.fit_view
pc.fit_view = lambda *a, **kw: (fits_run.append(1), real_fit(*a, **kw))[1]
prop = {"V": c2.V, "scores": c2.scores, "extras": c2.extras, "body": c2.body}
assert pc.with_joints(c2.V, {}) == c2.V and pc.moved(c2.V, pc.joints_of(c2.V)) == []
same = pc.cut_view(spec, "front", img2, proposal=prop)
assert all((same.own[n] == c2.own[n]).all() and (same.alpha[n] == c2.alpha[n]).all() for n in order), "unmoved: the fit's cut"
k0 = c2.V["joints"]["legA"]["mid"]; knee = [k0[0], k0[1] + 14]
c3 = pc.cut_view(spec, "front", img2, joints={"legA.mid": knee}, proposal=prop)
assert not fits_run, "no fit with an override"
assert pc.rebuilt_error(c3) == 0 and c3.V["joints"]["legA"]["mid"] == knee and c3.V["joints"]["legB"] == c2.V["joints"]["legB"]
assert [n for _, n in c3.V["limbs"]["legA.upper"]["points"]] == [n for _, n in c2.V["limbs"]["legA.upper"]["points"]], "widths kept"
J3 = lambda n: complex(*(rig.joint(c3.V, n) * S))
p, q, r = J3("legA.pivot"), J3("legA.mid"), J3("legA.end"); nrm = unit(unit(q - p) + unit(r - q))
n_ = c3.own["legA.lower"]; ys_, xs_ = np.nonzero(c3.own["legA.upper"] & (np.roll(n_, 1, 0) | np.roll(n_, -1, 0) | np.roll(n_, 1, 1) | np.roll(n_, -1, 1)))
z = xs_ + 1j * ys_; z0 = border("legA.upper", "legA.lower")
assert len(z) > 10 and np.abs(((z - q) * np.conj(nrm)).real).max() <= 1.5, "the border on the moved knee"
assert abs((z.imag.mean() - z0.imag.mean()) - 28) < 6, (z.imag.mean(), z0.imag.mean())   # 14 rig px = 28 canvas px down
assert pc.joint_miss(c3)["legA.mid"] <= 2
s0 = c2.V["joints"]["armB"]["pivot"]; sh_ = [s0[0] - 4, s0[1] + 3]   # a nudged shoulder takes its disc along
c4 = pc.cut_view(spec, "front", img2, joints={"armB.pivot": sh_}, proposal=prop)
assert c4.V["discs"]["armB"]["c"] == sh_ and pc.rebuilt_error(c4) == 0, c4.V["discs"]["armB"]
flat = pc.cut_view(spec, "front", img2, joints={"legA.mid": knee}, proposal=prop, flat=True)   # the preview's quick shapes
assert all((flat.own[n] == c3.own[n]).all() and (flat.alpha[n] == c3.alpha[n]).all() for n in order)
for bad in ({"legA.knee": knee}, {"tail": knee}, {"legA.mid": [k0[0], 9999]}, {"legA.mid": c2.V["joints"]["legA"]["pivot"]}):
    try:
        pc.merged_joints(c2.V, bad); raise SystemExit(f"accepted {bad}")
    except ValueError:
        pass
try:
    pc.cut_view(spec, "front", img2, joints={"legA.mid": knee}); raise SystemExit("an override without a proposal")
except ValueError:
    pass
pc.fit_view = real_fit

# ---- a race's height scales the placed figure
_, small = pc.place(img, pc.figure_box(pt.render(spec, "front", S), order), 0.8)
ys2 = np.nonzero(small)[0]
assert abs((ys2.max() - ys2.min()) / (ys.max() - ys.min()) - 0.8) < 0.02 and abs(ys2.max() - ys.max()) <= 4

# ---- the whole cut on the fake ComfyUI: a paint candidate with its own template
from hdart.core.fake_comfy import FakeComfy, default_respond, info
calls = []


def respond(nodes, uploads):
    calls.append(info(nodes, uploads)["prompt"]); return default_respond(nodes, uploads)


fake = FakeComfy(respond).start()
try:
    pc.figures("human.male"); raise SystemExit("no error")
except ValueError as e:
    assert "approved front" in str(e)
d = ws.candidates_dir() / "human" / "male"; d.mkdir(parents=True)
with ws.edit_state() as s:
    b = s["builds"].setdefault("human.male", {"race": "human", "sex": "male"})
    for v in ("front", "back"):
        figure(v, white=True)[0].save(d / f"{v}_s1_1.png"); b[v] = {"candidates": [ws.rel(d / f"{v}_s1_1.png")], "approved": ws.rel(d / f"{v}_s1_1.png")}
cuts = {}; real_vc = pc.view_cut   # the cuts cut() makes, to check the written parts against their own pixels
pc.view_cut = lambda *a, **kw: (lambda r: (cuts.__setitem__(a[1], r[0]), r)[1])(real_vc(*a, **kw))
cid = pc.cut("human.male", seed=3)
cd = ppt.out_dir("human.male") / cid
assert len(calls) == 3, calls   # the blank face (front) + one hidden-ends pass per view
for f in ("figure_front.png", "figure_back.png", "cut_front.png", "cut_back.png", "sheet_back.png", "rest_front.png",
          "walk_back.gif", "meta.json", "template.json", "blank_front.png", "face_front.png"):
    assert (cd / f).exists(), f
assert not (cd / "progress.json").exists()
tpl = json.loads((cd / "template.json").read_text(encoding="utf-8")); meta = json.loads((cd / "meta.json").read_text(encoding="utf-8"))
assert tpl["from"]["fitted"] and tpl["from"]["build"] == "human.male" and meta["params"]["cut"] and set(meta["fit"]) == {"front", "back"}
assert tpl["views"]["front"]["joints"] != spec["views"]["front"]["joints"], "the candidate's joints are the figure's"
for v in ("front", "back"):
    fig = np.asarray(Image.open(cd / f"figure_{v}.png")); fg = np.abs(fig.astype(int) - 255).sum(-1) > 45
    got = np.zeros((N, N), bool)
    for n in tpl["views"][v]["order"]:
        im = np.asarray(Image.open(cd / "parts" / v / f"{n}.png")); assert im.shape == (N, N, 4)
        assert (cd / "template" / v / f"{n}.png").exists() and (cd / "bands" / v / f"{n}.png").exists()
        got |= im[..., 3] > 127
    # the parts put together give the figure back, every pixel: its white band too, where a part's edge at a border
    # touches transparency (clear_white cleans only the painted hidden area); on the front the face's trim is its own
    face = np.asarray(Image.open(cd / "face_front.png"))[..., 3] > 127 if v == "front" else np.zeros((N, N), bool)
    own = np.any(list(cuts[v].own.values()), 0); white = own & (cuts[v].rgb.min(-1) > 222)
    assert white.sum() > 1000 and not (own & ~got).any() and not (fg & ~got & ~face).any(), (v, int((own & ~got).sum()), int((fg & ~got & ~face).sum()))
assert meta["rebuilt_error"] == {"front": 0, "back": 0}, meta["rebuilt_error"]   # cut()'s own check, on the parts as written
st = ppt.state("human.male")
assert [c["id"] for c in st["candidates"]] == [cid] and not st["candidates"][0]["stale"]
assert ppt.template_for(cd)["views"]["back"]["joints"] == tpl["views"]["back"]["joints"]

# the export keeps the fitted joints (it takes the live Template's only for paints made on the Template)
from hdart.export import unity_export as ue
assert ue.live_joints(ppt.template_for(cd)) == {} and set(ue.live_joints(spec)) == {"front", "back"}

# the race's height is what the cut places the figure at (cut_view above shows the scaling)
assert meta["params"]["height"] == 1.0 and meta["params"]["blank"] is True

# ---- the joint check around the cut: the fit was kept per figure file; Eric's joints saved for the approved back are
# used by the next cut (no fit), and ignored once another back figure is approved
assert meta["joints"] == {"front": "fitted", "back": "fitted"} and "joints_note" not in meta
src = pc.figures("human.male")
assert all(pc.proposal_for(spec, v, src[v]) for v in ("front", "back")), "the fit is kept"
assert all("discs" not in pc.proposal_for(spec, v, src[v])["V"] and set(tpl["views"][v]["discs"]) == {"armA", "armB", "legA", "legB"}
           for v in ("front", "back")), "the discs are in the candidate's template, made again by every cut"
fits_run.clear(); pc.fit_view = lambda *a, **kw: (fits_run.append(1), real_fit(*a, **kw))[1]
kb = tpl["views"]["back"]["joints"]["legB"]["mid"]; knee_b = [kb[0], kb[1] + 10]
e = pc.save_joints("human.male", "back", {"legB": {"mid": knee_b}})
assert e["moved"] == ["legB.mid"] and e["figure"] == ws.rel(src["back"]) and pc.saved_joints("human.male", "back")["joints"]["legB"]["mid"] == knee_b
assert pc.saved_joints("human.male", "front") is None
cid2 = pc.cut("human.male", seed=4); cd2 = ppt.out_dir("human.male") / cid2
m2 = json.loads((cd2 / "meta.json").read_text(encoding="utf-8")); t2 = json.loads((cd2 / "template.json").read_text(encoding="utf-8"))
assert not fits_run, "a re-cut doesn't fit again"
assert m2["joints"] == {"front": "fitted", "back": "nudged"} and t2["views"]["back"]["joints"]["legB"]["mid"] == knee_b
assert t2["views"]["front"] == tpl["views"]["front"], "the kept fit cuts as the fit did"
other = d / "back_s2_1.png"; shutil.copy(src["back"], other)   # another back approved (same pixels: same kept fit)
with ws.edit_state() as s:
    s["builds"]["human.male"]["back"]["approved"] = ws.rel(other)
assert pc.saved_joints("human.male", "back") is None and pc.other_joints("human.male", "back") == [ws.rel(src["back"])]
cid3 = pc.cut("human.male", seed=5); m3 = json.loads((ppt.out_dir("human.male") / cid3 / "meta.json").read_text(encoding="utf-8"))
t3 = json.loads((ppt.out_dir("human.male") / cid3 / "template.json").read_text(encoding="utf-8"))
assert m3["joints"]["back"] == "fitted" and "not the approved figure" in m3["joints_note"]["back"], m3.get("joints_note")
assert t3["views"]["back"]["joints"]["legB"]["mid"] == kb and not fits_run
assert pc.clear_joints("human.male") == [] and pc.other_joints("human.male", "back")   # the other file's joints stay
# a failure after template.json and meta.json are written (previews, bands): progress.json says "failed", so the Race
# tab doesn't list it as finished; template.json is written before meta.json (a meta without it: the live joints)
real_rp = ppt.render_previews; ppt.render_previews = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("previews broke"))
try:
    pc.cut("human.male", seed=6); raise SystemExit("no error")
except RuntimeError:
    pass
ppt.render_previews = real_rp
cf = ppt.state("human.male")["candidates"][-1]
assert cf["progress"]["stage"] == "failed" and "previews broke" in cf["progress"]["error"] and {"meta.json", "template.json"} <= set(cf["files"])

# ---- (A11 order-safe) a proposal is keyed on the view in the fit's order: today's template keys as it always did (the
# view as it is), so kept fits and saved joints stay current; a reordered back keeps the key, so a re-cut takes the kept
# fit (no fit runs) and cuts it in the new order. A cut keeps the order it was cut in; a painted candidate takes the
# Template's current order
def key_before(sp, v, path, h=1.0):   # proposal_key as it was before the fit's order
    k = hashlib.sha1(Path(path).read_bytes()); k.update(json.dumps(sp["views"][v], sort_keys=True).encode())
    k.update(f"|{v}|{float(h)}|{pc.fit_code()}".encode()); return k.hexdigest()[:16]


src = pc.figures("human.male")
for v in ("front", "back"):
    assert pc.proposal_key(spec, v, src[v]) == key_before(spec, v, src[v]) == pc.proposal_key(spec_nb, v, src[v])
assert pc.proposal_for(spec, "back", src["back"])["V"]["order"] == list(pc.FIT_ORDER)
assert ppt.template_for(cd) == tpl, "today (stored order == the Template's) a cut comes back as written"
real_load = pt.load; pt.load = lambda: copy.deepcopy(spec_nb)   # Eric moves the back's near leg under the torso
try:
    cid4 = pc.cut("human.male", seed=7); cd4 = ppt.out_dir("human.male") / cid4
    t4 = json.loads((cd4 / "template.json").read_text(encoding="utf-8")); m4 = json.loads((cd4 / "meta.json").read_text(encoding="utf-8"))
    assert not fits_run, "a reorder doesn't fit again"
    assert t4["views"]["back"]["order"] == NEW_BACK and t4["views"]["front"]["order"] == spec["views"]["front"]["order"]
    assert t4["views"]["back"]["discs"]["legB"]["over"] == "torso" and m4["rebuilt_error"] == {"front": 0, "back": 0}
    assert {k: v for k, v in t4["views"]["back"].items() if k not in ("order", "discs")} == \
        {k: v for k, v in t3["views"]["back"].items() if k not in ("order", "discs")}, "same kept fit, same joints"
    assert ppt.template_for(cd)["views"]["back"]["order"] == spec["views"]["back"]["order"], "an old cut keeps its order"
    assert ppt.template_for(cd4)["views"]["back"]["order"] == NEW_BACK
    pd = tmp / "painted"; pd.mkdir(); tp = copy.deepcopy(tpl); tp["from"] = {"build": "human.male"}   # a painted candidate
    (pd / "template.json").write_text(json.dumps(tp), encoding="utf-8")
    assert ppt.template_for(pd)["views"]["back"]["order"] == NEW_BACK, "a paint takes the Template's order"
finally:
    pt.load = real_load
pc.fit_view = real_fit
fake.stop()
shutil.rmtree(tmp, ignore_errors=True)
print("ok")
