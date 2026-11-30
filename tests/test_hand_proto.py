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
