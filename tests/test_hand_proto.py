"""The hand prototype's sizing maths (A11.16): the 2D fit render px -> paint px and the run width."""
import numpy as np

from hdart.tools.character import hand_proto as hp


def _fit(W, A, end, t, sa, sc):
    a = hp._unit(np.subtract(A, W))
    t = hp._unit(t)
    return dict(W=np.array(W, float), a=a, c=hp._perp(a), end=np.array(end, float), t=t, n=hp._perp(t), sa=sa, sc=sc)


def test_wrist_lands_on_end_and_axis_follows_tip():
    F = _fit((100, 50), (100, 450), (300, 600), (1, 1), 0.2, 0.3)
    assert np.allclose(hp.to_canvas(F, (100, 50)), (300, 600))
    q = hp.to_canvas(F, (100, 450))                       # 400 render px along the axis -> 80 px along end -> tip
    assert np.allclose(q - (300, 600), np.array([1, 1]) / np.sqrt(2) * 80)


def test_across_scale_is_separate_and_inverse_round_trips():
    F = _fit((0, 0), (0, 10), (0, 0), (0, 1), 0.5, 2.0)
    assert np.allclose(hp.to_canvas(F, (10, 0)), (20, 0))   # across the axis: x 2
    assert np.allclose(hp.to_canvas(F, (0, 10)), (0, 5))    # along it: x 0.5
    pts = np.array([[3.0, 7.0], [-5.0, 2.0]])
    assert np.allclose(hp.from_canvas(F, hp.to_canvas(F, pts)), pts)


def test_run_width():
    m = np.zeros((50, 50), bool); m[10:40, 20:31] = True     # 11 px wide bar
    assert abs(hp._run_width(m, np.array([25.0, 25.0]), np.array([1.0, 0.0]), reach=40, step=0.5) - 11.0) <= 1.0


def test_choose_variant_by_wrist_width():
    meta = {"variants": {"male.slender": {"wrist_w": 0.21}, "male.average": {"wrist_w": 0.25},
                         "male.broad": {"wrist_w": 0.37}, "male.chunky": {"wrist_w": 0.39},
                         "female.average": {"wrist_w": 0.25}}}
    assert hp.choose_variant(meta, "halforc.male", 1.66)[0] == "male.chunky"
    assert hp.choose_variant(meta, "human.male", 0.85)[0] == "male.slender"
    name, left = hp.choose_variant(meta, "dwarf.male", 1.0)
    assert name == "male.average" and abs(left - 1.0) < 1e-9
    assert hp.sex_of("elf.female") == "female" and hp.sex_of("halforc.male") == "male"


def test_crease_crossings_need_weight_on_both_sides():
    ph = np.tile(np.linspace(0.0, 1.0, 21), (5, 1))         # phase rising left to right
    valid = np.ones_like(ph, bool)
    c = hp._crossings(ph, (0.5,), 1, valid)
    assert c.any() and set(np.nonzero(c.any(0))[0]) <= {10, 11}
    valid[:, 9:] = False                                     # no weight where the level is crossed: no line
    assert not hp._crossings(ph, (0.5,), 1, valid).any()


def test_wrist_blend_takes_forearm_colour_and_keeps_lines():
    n = 40
    gy, gx = np.mgrid[0:n, 0:n].astype(float)
    F = dict(t=np.array([0.0, 1.0]))                         # the hand runs down the image from y = 10
    along = gy - 10.0
    img = np.zeros((n, n, 4), np.float32); img[..., :3] = 200; img[..., 3] = 255
    img[:, 0, :3] = (10, 10, 10)                             # an outline column
    fore = np.zeros((n, n, 4), np.uint8); fore[..., :3] = (50, 90, 40); fore[..., 3] = 255
    H = np.ones((n, n), bool)
    hp._wrist_blend(img, H, fore, gx, gy, along, F, dict(wrist=20.0), dict(line=(10, 10, 10)))
    assert np.allclose(img[5, 5, :3], (50, 90, 40))          # the stub: the forearm's colour
    assert np.allclose(img[30, 5, :3], 200)                  # well up the hand: untouched
    assert np.allclose(img[5, 0, :3], 10)                    # the outline is kept


def test_grip_build_jobs_name_like_route_a_and_roll_per_hand():
    jobs = {j["name"]: j for j in hp.grip_build_jobs("grip_hammer")}
    for v in hp.CAMS:
        for s in "LR":
            assert f"{v}_relaxed_{s}" in jobs and jobs[f"{v}_grip_{s}"]["pose"] == "grip_hammer"
    near = hp.NEAR_SIDE["front"]; far = "R" if near == "L" else "L"
    assert jobs[f"front_grip_{near}"]["roll"] == hp.NEAR_ROLL["front"]
    assert jobs[f"front_grip_{far}"]["roll"] == hp.FAR_ROLL["front"]


def _two_fingers(touch_rows):
    """Two vertical fingers (ids 2 and 3) side by side on an SS-grid canvas, both facing the camera; in `touch_rows`
    the right one's normal turns away (a real gap between them), elsewhere they share a smooth surface (the web)."""
    h, w = 64, 48
    H = np.zeros((h, w), bool); H[4:60, 8:40] = True
    fid = np.zeros((h, w), np.int16); fid[:, 8:24] = 2; fid[:, 24:40] = 3
    N = np.zeros((h, w, 3), np.float32); N[..., 2] = 1.0
    Z = np.full((h, w), 1.0, np.float32)
    r0, r1 = touch_rows
    N[r0:r1, 24:40] = (0.8, 0.0, 0.6)                    # turned 53 deg: cos 0.6 < 0.8
    return H, N, Z, fid


def test_finger_lines_follow_the_id_boundary_and_stop_with_the_gap():
    """Pass 6: lines only where the finger id changes and the surface breaks; none on the smooth web, none across a
    finger (every line pixel sits next to the boundary column)."""
    H, N, Z, fid = _two_fingers((30, 60))
    L = hp.finger_lines(H, N, Z, fid, min_px=0)
    ys, xs = np.nonzero(L)
    assert len(ys) > 0
    assert set(np.unique(xs).tolist()) <= set(range(24 - hp.SS, 24 + hp.SS))   # on the boundary, never in a finger
    assert ys.min() >= 30 - hp.SS // 2 and ys.max() < 60                       # stops where the gap stops


def test_finger_lines_skip_palm_against_fingers_but_keep_the_thumb():
    H, N, Z, fid = _two_fingers((4, 60))
    Zs = Z.copy(); Zs[:, 24:40] = 1.2                                     # a depth step too
    palm = fid.copy(); palm[:, 8:24] = 0
    assert not hp.finger_lines(H, N, Zs, palm, min_px=0).any()           # palm | finger: no line (no loop round it)
    assert hp.finger_lines(H, N, Zs, palm, min_px=0, palm=True).any()
    thumb = palm.copy(); thumb[:, 24:40] = 1
    assert hp.finger_lines(H, N, Zs, thumb, min_px=0).any()              # palm | thumb: kept


def test_finger_lines_drop_short_pieces():
    H, N, Z, fid = _two_fingers((30, 32))
    assert hp.finger_lines(H, N, Z, fid, min_px=0).any()
    assert not hp.finger_lines(H, N, Z, fid, min_px=3.0).any()          # a half paint px break: dropped


def test_finger_lines_ff_line_the_whole_boundary_between_two_fingers():
    """Pass 6b (LOOK6B fid_ff): two of the four fingers meeting is a line along the whole boundary, even on the smooth
    part; the palm against a finger still gets none, and the boundary column is still the only place lines go."""
    H, N, Z, fid = _two_fingers((30, 60))
    L = hp.finger_lines(H, N, Z, fid, min_px=0, ff=True)
    ys, xs = np.nonzero(L)
    assert ys.min() < 8 and ys.max() >= 56                                     # the whole length, not just the gap
    assert set(np.unique(xs).tolist()) <= set(range(24 - hp.SS, 24 + hp.SS))
    palm = fid.copy(); palm[:, 8:24] = 0
    smooth = np.zeros_like(N); smooth[..., 2] = 1.0
    assert not hp.finger_lines(H, smooth, Z, palm, min_px=0, ff=True).any()   # palm | finger, smooth: no line


def test_shadow_specks_drop_islands_keep_the_band():
    sh = np.array([100.0, 80.0, 70.0]); lit = np.array([200.0, 170.0, 150.0])
    h = w = 96
    img = np.zeros((h, w, 4), np.float32); img[..., :3] = lit
    body = np.zeros((h, w), bool); body[8:88, 8:88] = True
    anchor = body & ~hp._ero(body, 4)                     # the outline
    img[40:52, 40:52, :3] = sh                            # an island in the middle
    img[12:80, 12:20, :3] = sh                            # a band along the edge
    spk = hp.shadow_specks(img, body, sh, anchor)
    assert spk[44, 44] and spk[40:52, 40:52].all()
    assert not spk[12:80, 12:20].any()


def test_palm_lines_only_where_the_surface_steps():
    """Pass 7 (palm_lines): a finger over the palm gets a line on the palm side of a depth step, none on a smooth join."""
    H, N, Z, fid = _two_fingers((30, 60))
    fid = fid.copy(); fid[:, :24] = 0                     # the left finger becomes palm
    smooth = np.zeros_like(N); smooth[..., 2] = 1.0
    flat = np.zeros_like(Z)
    assert not hp.palm_lines(H, smooth, flat, fid, 0.55, 0.03).any()
    step = np.where(fid == 0, 0.2, 0.0)                   # the palm farther than the finger
    L = hp.palm_lines(H, smooth, step, fid, 0.55, 0.03)
    assert L.any() and (fid[L] == 0).all()                # drawn on the farther surface: the palm


def test_median_idx_removes_slivers_keeps_bands():
    """Pass 7: the tone index's median drops a 1 px sliver and keeps a band several px wide."""
    s = hp.SS
    idx = np.full((40 * s, 40 * s), 3, np.int16)
    body = np.ones_like(idx, bool)
    idx[:, 10 * s:11 * s] = 1                             # a 1 paint px sliver
    idx[:, 25 * s:32 * s] = 1                             # a 7 paint px band
    out = hp._median_idx(idx, body, 5)
    assert (out[:, 10 * s:11 * s] == 3).all()
    assert (out[5 * s:35 * s, 27 * s:30 * s] == 1).all()

# ----------------------------------------------------------------------------- pass 8: the drawn silhouette
def test_trace_outline_and_douglas_peucker_give_a_square_its_four_corners():
    m = np.zeros((40, 40), bool); m[10:30, 5:25] = True
    pts = hp.trace_outline(m)
    assert len(pts) == 2 * (20 + 20) - 4
    keep = pts[hp.douglas_peucker(pts, 0.8)]
    assert len(keep) == 4 and {tuple(p) for p in keep.astype(int).tolist()} == {(5, 10), (24, 10), (24, 29), (5, 29)}


def test_simplify_mask_straightens_a_wobbly_edge_and_keeps_the_area():
    m = np.zeros((60, 60), bool); m[10:50, 10:50] = True
    m[10:50:4, 50] = True                                   # one-pixel bumps along the right side
    s = hp.simplify_mask(m, 1.5 * hp.SS)
    assert s[12:48, 49].all() and not s[:, 52:].any()
    pts = hp.trace_outline(m)
    assert len(hp.douglas_peucker(pts, 1.5 * hp.SS)) <= 8
    assert abs(int(s.sum()) - int(m.sum())) < 60


def test_outside_is_the_background_reaching_the_border():
    m = np.zeros((20, 20), bool); m[4:16, 4:16] = True; m[8:12, 8:12] = False   # a ring
    o = hp._outside(m)
    assert o[0, 0] and not o[10, 10] and not o[5, 5]


def test_taper_fingers_narrows_the_tip_not_the_knuckle_and_spares_the_palm_side():
    h, w = 200, 200
    H = np.zeros((h, w), bool); fid = np.zeros((h, w), np.int16)
    H[20:80, 20:180] = True                                 # palm
    H[80:190, 90:130] = True; fid[80:190, 90:130] = 3      # a finger hanging from it
    rm = hp.taper_fingers(H, fid, 0.3, 0.3)
    assert rm.any() and not (rm & (fid == 0)).any()
    assert rm[180:190].sum() > rm[85:95].sum()
    H2 = hp.drawn_pre(H, fid, np.zeros((h, w)), dict(own_l=100.0), dict(l8_taper=0.3))
    assert H2[50, 100] and H2[185, 110] and H2.sum() < H.sum()


def _tip_round(L5, build="human.male"):
    """A synthetic round-tipped finger hanging from a palm, tapered as L5 (per-build values resolved as toon does);
    the finger's width a quarter of its own width short of the tip over its width at mid-length (round tip: ~0.9)."""
    h, w = 240, 200
    H = np.zeros((h, w), bool); fid = np.zeros((h, w), np.int16)
    H[20:80, 20:180] = True
    yy, xx = np.mgrid[0:h, 0:w]
    f = ((yy >= 80) & (yy < 190) & (xx >= 90) & (xx < 130)) | (np.hypot(yy - 190, xx - 110) < 20)
    H |= f; fid[f] = 3
    L = {k: (v.get(build, v["*"]) if isinstance(v, dict) and "*" in v else v) for k, v in L5.items()}
    L["l8_deepen"] = 0.0                                    # one finger: no gaps to carve
    H2 = hp.drawn_pre(H, fid, yy.astype(float), dict(own_l=100.0), L)
    tip = np.nonzero(H2[:, 110])[0].max()
    width = lambda y: H2[y].sum()
    return width(tip - 10) / width(135)


def test_look8b_tips_are_round_not_pointed():
    for b in ("human.male", "elf.female", "halforc.male"):
        assert _tip_round(hp.LOOK8B, b) > 0.75, b
    assert _tip_round(hp.LOOK8) < _tip_round(hp.LOOK8B)          # pass 8's tips were the pointed ones
    assert hp.LOOK8B["l8_point"] == 0 and all(hp.LOOK8B[k] == v for k, v in hp.LOOK8.items()
                                               if k not in ("l8_taper", "l8_point", "l8_deepen", "l8_round"))


def test_round_tips_blunts_a_pointed_finger_and_keeps_it():
    h, w = 240, 200
    H = np.zeros((h, w), bool); fid = np.zeros((h, w), np.int16)
    H[20:80, 20:180] = True
    yy, xx = np.mgrid[0:h, 0:w]
    f = (yy >= 80) & (yy < 200) & (np.abs(xx - 110) < 20 * np.clip((200 - yy) / 40, 0, 1))   # a spike for a tip
    H |= f; fid[f] = 3
    rm = hp.round_tips(H, fid, yy.astype(float), dict(own_l=100.0), 0.8)
    H2 = H & ~rm
    assert rm[170:200].sum() > 0 and not rm[:80].any()
    assert H2[150:170, 110].all() and H2[120].sum() == H[120].sum()     # the finger stays, its body untouched


def test_look8_is_look7b_plus_the_drawn_keys():
    L7, L8 = hp.LOOK7B, hp.LOOK8
    assert L8["l8"] and L8["l8_taper"] > 0 and L8["gap_px"] < L7["gap_px"]
    assert all(L8[k] == v for k, v in L7.items() if k != "gap_px")
    assert not L7.get("l8")


if __name__ == "__main__":   # tests/run_all.py runs each test file as a script
    _tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for _n, _f in _tests:
        _f()
    print(f"ok ({len(_tests)} tests)")
