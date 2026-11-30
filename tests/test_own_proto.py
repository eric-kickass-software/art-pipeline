"""own_proto (A11.18 prototype): the competition stops at a drawn line."""
import numpy as np

from hdart.tools.character import own_proto as op


def test_closed_line_is_the_border():
    h, w = 40, 60; ok = np.ones((h, w), bool); dark = np.zeros((h, w), bool); dark[:, 30:32] = True
    a = np.zeros((h, w), bool); a[20, 5] = True; t = np.zeros((h, w), bool); t[20, 58] = True
    own, _ = op.compete(1.0 + op.W_LINE * dark, ok, [a, t])
    assert (own[:, :30] == 0).all() and (own[:, 32:] == 1).all()


def test_seed_far_from_the_line_still_stops_there():
    h, w = 40, 60; ok = np.ones((h, w), bool); dark = np.zeros((h, w), bool); dark[:, 45:47] = True
    a = np.zeros((h, w), bool); a[20, 2] = True; t = np.zeros((h, w), bool); t[20, 58] = True
    own, _ = op.compete(1.0 + op.W_LINE * dark, ok, [a, t])
    assert (own[:, 30:45] == 0).all()   # without the line the border would be the bisector (x = 30)
