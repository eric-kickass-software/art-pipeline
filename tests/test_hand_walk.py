"""Generic hands pass 4 (A11.16): skin levels, the hand's level map, the wrist join."""
import numpy as np

from hdart.tools.character import hand_proto as hp, hand_walk as hw


def test_pick_levels():
    assert hw.pick_levels({2: 3344, 3: 5326, 0: 5}) == (2, 3, 3)          # no lighter level used: no highlight
    assert hw.pick_levels({1: 3372, 2: 1705, 3: 1797}) == (1, 1, 2)       # level 0 is never a fallback shadow
    assert hw.pick_levels({0: 1436, 1: 1162, 2: 1722, 3: 3948}) == (2, 3, 3)
    assert hw.pick_levels({3: 559, 4: 3562}) == (3, 4, 4)


def test_pick_levels_min_contrast():
    """Pass 5: the half-orc's levels 2 and 3 differ ~7 %, so with min_contrast .12 the shadow drops to level 1."""
    key = [(74, 89, 64), (86, 103, 74), (110, 136, 91), (118, 147, 97), (179, 204, 145)]
    cnt = {0: 1, 1: 700, 2: 3100, 3: 6300}
    assert hw.pick_levels(cnt, 5, key) == (2, 3, 3)
    assert hw.pick_levels(cnt, 5, key, 0.12) == (1, 3, 3)
    assert hw.pick_levels({2: 3100, 3: 6300}, 5, key, 0.12) == (2, 3, 3)    # no deeper used level: as before


def test_pick_levels_deep():
    """Pass 5b: the half-orc's level 1 under LEVEL_SHARE still serves as the deep shadow; a mostly shadowed arm on
    level 1 moves lit up a level instead of shading in one tone. Without deep: as pass 5a."""
    key = [(74, 89, 64), (86, 103, 74), (110, 136, 91), (118, 147, 97), (179, 204, 145)]
    cnt = {0: 1, 1: 300, 2: 3100, 3: 6300}                                   # level 1 at 3 %: not "used"
    assert hw.pick_levels(cnt, 5, key, 0.12) == (2, 3, 3)
    assert hw.pick_levels(cnt, 5, key, 0.12, deep=True) == (1, 3, 3)
    assert hw.pick_levels({1: 3372, 2: 1705, 3: 1797}, 5, key, 0.12) == (1, 1, 2)
    assert hw.pick_levels({1: 3372, 2: 1705, 3: 1797}, 5, key, 0.12, deep=True) == (1, 2, 3)


def test_new_poses_in_the_json_for_every_variant():
    """Pass 5b: relaxed_open and loose_fist are plain rotations in hands_mpfb.json (shared by all 8 variants: the
    renders take meta["poses"][pose] for any variant), for every finger bone, and their definitions are recorded."""
    meta = hp.mpfb_meta()
    assert len(meta["variants"]) == 8
    bones = [b for f in meta["bones"].values() for b in f]
    for p in ("relaxed_open", "loose_fist"):
        assert set(bones) <= set(meta["poses"][p]), p
        assert all(abs(np.linalg.norm(q) - 1) < 1e-4 for q in meta["poses"][p].values())
        assert p in meta["pose_def"]
    flex = lambda p, f: sum(fl for fl, _ in meta["pose_def"][p][f])
    for f in ("index", "middle", "ring", "pinky"):
        assert flex("relaxed_open", f) < flex("relaxed", f) < flex("loose_fist", f) < flex("fist", f)


def test_relaxed_jobs_pose_renders_relaxed_too():
    js = hw.relaxed_jobs({"front_L": 30}, "loose_fist")
    names = {j["name"] for j in js}
    assert "front_relaxed_L" in names and "front_loose_fist_L" in names and len(js) == 8
    assert all(j["roll"] == 30 for j in js if j["name"].startswith("front_") and j["side"] == "L")
    assert len(hw.relaxed_jobs()) == 4


def test_looks_keep_passes_4_and_5a():
    """HAND_LOOK4 / HAND_LOOK5 still give generic_hands the pass 4 / 5a options (the 5b keys off)."""
    for look in (hw.HAND_LOOK4, hw.HAND_LOOK5):
        assert look["pose"] == "relaxed" and look["fit_pose"] == "relaxed" and look["across"] == 1.0
        assert look["look5b"] is None and look["deep"] is False
    assert hw.HAND_LOOK5["valley"] == 0.015 and hw.HAND_LOOK5["roll"]["back_R"] == -60.0
    assert hw.HAND_LOOK5B_OPEN["pose"] == "relaxed_open" and hw.HAND_LOOK5B_FIST["pose"] == "loose_fist"
    assert hw.per_build({"halforc.male": "male.broad"}, "halforc.male") == "male.broad"
    assert hw.per_build({"front_L": 30.0}, "halforc.male") == {"front_L": 30.0}       # a roll set, not per build


def test_widen_grows_across_from_the_wrist():
    F = dict(W=np.zeros(2), a=np.array([0.0, 1.0]), c=np.array([1.0, 0.0]), end=np.zeros(2), t=np.array([0.0, 1.0]),
             n=np.array([-1.0, 0.0]), sa=1.0, sc=1.0)
    p = np.array([[10.0, 0.0], [10.0, 50.0], [10.0, 100.0]])
    q0 = hp.to_canvas(F, p)
    hp.widen(F, 1.2, 50.0)
    q1 = hp.to_canvas(F, p)
    assert np.allclose(q1[0], q0[0]) and np.isclose(abs(q1[2][0]), 12.0) and np.isclose(abs(q1[1][0]), 12.0)
    assert np.allclose(hp.from_canvas(F, q1), p)


def test_notch_lines_run_up_the_finger_gaps():
    """Three fingers hanging from a palm, with gaps at the tips: one line per gap, running toward the wrist (-t)."""
    S = hp.SS
    h, w = 60 * S, 40 * S
    H = np.zeros((h, w), bool)
    H[: 30 * S, 4 * S: 34 * S] = True                                        # the palm
    for x0 in (4, 15, 26):
        H[30 * S: 55 * S, x0 * S: (x0 + 8) * S] = True                       # fingers, 3 px gaps
    gy = (np.arange(h)[:, None] + 0.5) / S * np.ones((1, w))
    m = dict(own_l=55.0)
    segs = hp.notch_lines(H, gy, np.array([0.0, 1.0]), m, dict(hp.LOOK5B))
    assert len(segs) == 2
    for p0, p1, p2, d in segs:
        assert d[1] < -0.9 and p1[1] < p0[1] and p2[1] < p1[1]
        assert abs(p1[1] / S - hp.LOOK5B["knuckle"] * 55) < 2


def test_mixed_look_gives_each_arm_its_pose():
    """HAND_LOOK5C: the near hand (NEAR_SIDE) open, the far hand a loose fist, each with its 5b roll; the renders hold
    only the pose each side needs (+ relaxed for the fit)."""
    L = hw.HAND_LOOK5C
    for v in hp.CAMS:
        for arm in ("armA", "armB"):
            s = hp.side_of(v, arm)
            near = s == hp.NEAR_SIDE[v]
            assert hw.by_hand(L["pose"], v, s) == ("relaxed_open" if near else "loose_fist")
            assert hw.by_hand(L["fit_pose"], v, s) == ("relaxed_open" if near else "relaxed")
            src = hw.HAND_LOOK5B_OPEN if near else hw.HAND_LOOK5B_FIST
            assert L["roll"][f"{v}_{s}"] == src["roll"][f"{v}_{s}"]
    names = {j["name"] for j in hw.relaxed_jobs(L["roll"], L["pose"])}
    assert "front_relaxed_open_L" in names and "front_loose_fist_R" in names and "front_loose_fist_L" not in names
    assert hw.pose_tag(L["pose"]) == "_near-relaxed_open_far-loose_fist" and hw.pose_tag("loose_fist") == "_loose_fist"
    assert hw.by_hand("relaxed", "front", "L") == "relaxed"
    assert hp.line_scale(dict(wrist=36.0), dict(hp.LOOK5B, **hp.LOOK5C)) < 0.7
    assert hp.line_scale(dict(wrist=36.0), hp.LOOK5B) == 1.0


def test_relaxed_jobs_roll_per_view_and_side():
    js = {j["name"]: j["roll"] for j in hw.relaxed_jobs({"front_L": 45, "back_R": -60})}
    assert js["front_relaxed_L"] == 45 and js["back_relaxed_R"] == -60 and js["front_relaxed_R"] == 0
    assert all(r == 0 for r in (j["roll"] for j in hw.relaxed_jobs()))


def test_valleys_find_the_groove_between_two_fingers():
    """Two cylinders side by side (normals tilting outward from each axis): the groove where they meet is a valley,
    the cylinders' middles are not."""
    w = 40
    x = np.arange(2 * w)
    u = ((x % w) - (w - 1) / 2) / (w / 2)                       # -1..1 across each cylinder
    nx = np.clip(u, -0.95, 0.95); nz = np.sqrt(1 - nx ** 2)
    N = np.zeros((20, 2 * w, 3), np.float32); N[..., 0] = nx; N[..., 2] = nz
    mask = np.ones((20, 2 * w), bool)
    v = hp.valleys(mask, N, 2, 0.015)
    assert v[10, w - 1] or v[10, w]                              # the groove
    assert not v[10, w // 2] and not v[10, w + w // 2]           # the middles


def test_band_of_maps_tones_to_levels_and_line_to_not_skin():
    key = [(10, 10, 10), (100, 60, 60), (150, 100, 90), (200, 150, 140), (240, 200, 190)]
    im = np.zeros((4, 4, 4), np.uint8); im[..., 3] = 255
    im[0, :, :3] = key[2]; im[1, :, :3] = key[3]; im[2, :, :3] = (30, 20, 20); im[3, :, 3] = 0
    im[0, 0, :3] = (152, 101, 92)                                         # off by a little: still level 2
    b = hw.band_of(im, key, (2, 3), (30, 20, 20))
    assert (b[0, :, 0] == 2).all() and (b[1, :, 0] == 3).all() and (b[2, :, 0] == hw.NOT_SKIN).all()
    assert (b[3, :, 3] == 0).all() and (b[:3, :, 3] == 255).all()


def test_trim_and_keep_follow_the_cut_line():
    lower = np.zeros((40, 40, 4), np.uint8); lower[:21, 10:30, 3] = 255
    lower[21:30, 10, 3] = 255                                            # an outline spur past the cut (y = 20)
    line = (np.array([20.0, 20.0]), np.array([0.0, 1.0]))                # normal toward the hand (down)
    t = hw.trim_lower(lower, line)
    assert t[25, 10, 3] == 0 and t[10, 15, 3] == 255 and t[22, 10, 3] == 255   # within TRIM of the cut stays
    k = hw.keep_mask(t, line)
    assert k[30, 5] and k[10, 15] and not k[10, 2]                       # hand side; under the forearm; beside it: no


def test_weapon_layers_show_the_nearer_surface():
    rng = np.random.default_rng(3)
    H = rng.random((30, 30)) > 0.4; C = rng.random((30, 30)) > 0.4
    ZH = rng.random((30, 30)); ZC = rng.random((30, 30))
    under, weapon, fingers = hp.split_layers(H, ZH, C, ZC)
    assert (under == H).all() and (weapon == C).all() and not (fingers & ~H).any()
    # every weapon pixel: shown by exactly one layer of the order under < weapon < fingers (the last drawn wins)
    top = np.where(fingers, 2, np.where(weapon, 1, np.where(under, 0, -1)))
    both = H & C
    assert ((top[both] == 2) == (ZH[both] <= ZC[both])).all()          # the hand in front: the fingers show
    assert (top[C & ~H] == 1).all() and (top[H & ~C] == 2).all()


def test_extra_layers_follow_their_slot():
    order = ["armA.hand", "armA.lower", "torso", "armB.hand", "armB.lower"]
    extra = [("armB.weapon", None, "armB.hand", "armB.hand"), ("armB.fingers", None, "armB.hand", "armB.weapon")]
    assert hw.with_extra(order, extra) == ["armA.hand", "armA.lower", "torso", "armB.hand", "armB.weapon",
                                           "armB.fingers", "armB.lower"]


def test_grip_radius_key_is_nearest_solved():
    meta = {"grips": {"grip_saber": {"variants": {"v": {"0.050": {}, "0.065": {}, "0.080": {}}}}}}
    assert hw.grip_radius_key(meta, "grip_saber", "v", 0.07) == ("0.065", 0.005)


def test_swapped_wrist_sits_on_template_wrist():
    W = np.array([380.0, 120.0]); A = np.array([380.0, 520.0])
    a = hp._unit(A - W)
    m = dict(end=[443.4 * 2, 330.4 * 2], t=list(hp._unit(np.array([18.6, 37.2]))))
    F = dict(W=W, a=a, c=hp._perp(a), end=np.array(m["end"]), t=np.array(m["t"]), n=hp._perp(np.array(m["t"])),
             sa=0.3, sc=0.35)
    assert np.allclose(hp.to_canvas(F, W), m["end"])


def test_relaxed_curl_pose_and_look6():
    """Pass 6: relaxed_curl sits between relaxed_open and loose_fist (each finger's summed flex), the curl grows from
    the index to the little finger, and HAND_LOOK6 draws it on both hands with the finger-id lines."""
    meta = hp.mpfb_meta()
    pd = meta["pose_def"]
    assert "relaxed_curl" in meta["poses"]
    flex = lambda p, f: sum(j[0] for j in pd[p][f])
    for f in ("index", "middle", "ring", "pinky"):
        assert flex("relaxed_open", f) < flex("relaxed_curl", f) < flex("loose_fist", f)
    curl = [flex("relaxed_curl", f) for f in ("index", "middle", "ring", "pinky")]
    assert curl == sorted(curl) and curl[0] < curl[-1]
    L6 = hw.HAND_LOOK6
    assert hw.by_hand(L6["pose"], "front", "L") == hw.by_hand(L6["pose"], "front", "R") == "relaxed_curl"
    assert L6["look5b"]["fid"] and not hp.LOOK5C.get("fid") and not hw.HAND_LOOK5C["look5b"].get("fid")
    assert {"front_L", "front_R", "back_L", "back_R"} <= set(L6["roll"])


def test_relaxed_hang_pose_and_look6b():
    """Pass 6b: relaxed_hang sits between relaxed_open and relaxed_curl, the bend mostly in the middle joint (the
    fingers stay long), the thumb less flexed than relaxed_curl's; HAND_LOOK6B draws it on both hands with a roll and
    pitch per view and side, the finger lines kept whole and no shadow islands."""
    meta = hp.mpfb_meta()
    pd = meta["pose_def"]
    assert "relaxed_hang" in meta["poses"]
    flex = lambda p, f: sum(j[0] for j in pd[p][f])
    for f in ("index", "middle", "ring", "pinky"):
        assert flex("relaxed_open", f) < flex("relaxed_hang", f) < flex("relaxed_curl", f)
        assert pd["relaxed_hang"][f][1][0] > pd["relaxed_hang"][f][0][0]       # middle joint > knuckle
    assert flex("relaxed_hang", "thumb") < flex("relaxed_curl", "thumb")
    L = hw.HAND_LOOK6B
    assert hw.by_hand(L["pose"], "front", "L") == hw.by_hand(L["pose"], "back", "L") == "relaxed_hang"
    assert L["look5b"]["fid_ff"] and L["look5b"]["speck"] and not hw.HAND_LOOK6["look5b"].get("fid_ff")
    for b in hw.CIDS:
        assert {"front_L", "front_R", "back_L", "back_R"} <= set(hw.per_build(L["roll"], b))
        assert {"front_L", "front_R", "back_L", "back_R"} <= set(hw.per_build(L["pitch"], b))


def test_relaxed_jobs_pitch_per_view_and_side():
    js = {j["name"]: j["pitch"] for j in hw.relaxed_jobs({"front_L": 45}, pitch={"front_L": 20, "back_R": -20})}
    assert js["front_relaxed_L"] == 20 and js["back_relaxed_R"] == -20 and js["front_relaxed_R"] == 0


def test_look7b_keeps_look7_and_moves_the_elf_front_near_view():
    L7, L = hw.HAND_LOOK7, hw.HAND_LOOK7B
    assert hw.per_build(L["roll"], "elf.female")["front_L"] == 30.0 and hw.per_build(L["pitch"], "elf.female")["front_L"] == -20.0
    assert hw.per_build(L7["roll"], "elf.female")["front_L"] == 45.0 and L7["tones"] == 7 and not L7["look5b"].get("l7_blotch")
    assert L["look5b"]["l7_blotch"] and L["tones"] == dict(min_step=18.0)
    for k in ("halforc.male", "human.male"):
        assert hw.per_build(L["roll"], k) == hw.per_build(L7["roll"], k)


def test_look8_keeps_look7b_views_and_tones():
    L, L8 = hw.HAND_LOOK7B, hw.HAND_LOOK8
    assert L8["look5b"]["l8"] and not L["look5b"].get("l8")
    assert all(L8[k] == L[k] for k in L if k != "look5b")


if __name__ == "__main__":   # tests/run_all.py runs each test file as a script
    _tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for _n, _f in _tests:
        _f()
    print(f"ok ({len(_tests)} tests)")
