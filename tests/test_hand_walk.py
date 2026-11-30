"""Generic hands pass 4 (A11.16): skin levels, the hand's level map, the wrist join."""
import numpy as np

from hdart.tools.character import hand_proto as hp, hand_walk as hw


def test_pick_levels():
    assert hw.pick_levels({2: 3344, 3: 5326, 0: 5}) == (2, 3, 3)          # no lighter level used: no highlight
    assert hw.pick_levels({1: 3372, 2: 1705, 3: 1797}) == (1, 1, 2)       # level 0 is never a fallback shadow
    assert hw.pick_levels({0: 1436, 1: 1162, 2: 1722, 3: 3948}) == (2, 3, 3)
    assert hw.pick_levels({3: 559, 4: 3562}) == (3, 4, 4)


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


def test_swapped_wrist_sits_on_template_wrist():
    W = np.array([380.0, 120.0]); A = np.array([380.0, 520.0])
    a = hp._unit(A - W)
    m = dict(end=[443.4 * 2, 330.4 * 2], t=list(hp._unit(np.array([18.6, 37.2]))))
    F = dict(W=W, a=a, c=hp._perp(a), end=np.array(m["end"]), t=np.array(m["t"]), n=hp._perp(np.array(m["t"])),
             sa=0.3, sc=0.35)
    assert np.allclose(hp.to_canvas(F, W), m["end"])
