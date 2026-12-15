import numpy as np

from scratchpad.movement import corners, go_over_again, lift_at_corners, reshape, retime, varied
from scratchpad.pens import PenLetter


def leg(start, end, points=30):
    """A straight line that starts and stops gently, as a pen does between two corners."""
    ease = (1 - np.cos(np.linspace(0, np.pi, points))) / 2
    return np.array(start) + ease[:, None] * (np.array(end) - np.array(start))


def letter_v():
    return np.concatenate([leg([0, 0], [3, 10]), leg([3, 10], [6, 0])[1:]])


def test_the_corner_of_a_v_is_found():
    found = corners(letter_v())
    assert len(found) == 1
    assert abs(found[0] - 29) <= 2


def test_a_smooth_curve_has_no_corners():
    angle = np.linspace(0, 1.8 * np.pi, 60)
    assert len(corners(np.c_[np.cos(angle), np.sin(angle)] * 5)) == 0


def test_lifting_at_corners_splits_the_stroke_without_losing_any_of_it():
    v = letter_v()
    parts = lift_at_corners([v], np.random.default_rng(0), chance=1.0)
    assert len(parts) == 2
    np.testing.assert_array_equal(parts[0][-1], parts[1][0])  # both meet in the corner
    np.testing.assert_array_equal(np.concatenate([parts[0], parts[1][1:]]), v)
    assert len(lift_at_corners([v], np.random.default_rng(0), chance=0.0)) == 1


def test_retiming_keeps_the_shape():
    v = letter_v()
    slower = retime(v, np.random.default_rng(1), strength=0.3)
    np.testing.assert_allclose(slower[[0, -1]], v[[0, -1]], atol=1e-9)
    nearest = np.hypot(*(slower[:, None] - v[None]).transpose(2, 0, 1)).min(1)
    assert nearest.max() < 0.6  # every point still lies on the line, in mm


def test_going_over_again_adds_writing():
    v = letter_v()
    for seed in range(6):
        again = go_over_again([v], np.random.default_rng(seed), chance=1.0)
        assert sum(map(len, again)) >= 2 * len(v) - 1
    assert len(go_over_again([v], np.random.default_rng(0), chance=0.0)) == 1


def test_variation_keeps_the_label_and_changes_the_movement():
    original = PenLetter("V", "w", "train", (letter_v(),))
    new = varied(original, np.random.default_rng(0))
    assert (new.text, new.writer, new.split) == ("V", "w", "train")
    assert not np.array_equal(new.strokes[0], original.strokes[0])
    assert len(reshape([letter_v()], np.random.default_rng(0))[0]) == len(letter_v())


def test_contrast_slows_the_corner_but_not_the_whole_stroke():
    v = letter_v()
    rng = np.random.default_rng(0)
    calm, lively = (retime(v, rng, strength=0, contrast=c) for c in (1.0, 2.0))
    assert len(calm) == len(lively) == len(v)
    slow, fast = (np.percentile(np.hypot(*np.diff(x, axis=0).T), [20, 95]) for x in (calm, lively))
    assert fast[1] > 1.2 * slow[1]  # the straight parts
    assert fast[0] < 0.8 * slow[0]  # the start, the corner and the end


def test_a_rest_stops_the_pen_in_the_corner():
    v = letter_v()
    rested = retime(v, np.random.default_rng(0), strength=0, rests=1.0)
    assert len(rested) > len(v) + 2
    still = np.flatnonzero(np.hypot(*np.diff(rested, axis=0).T) < 0.02)
    near_corner = np.hypot(*(rested[still] - [3, 10]).T) < 0.5
    assert near_corner.sum() >= 2


def test_a_circle_is_repeated_by_going_around_again():
    angle = np.linspace(0, 2 * np.pi, 60)
    circle = np.c_[np.cos(angle), np.sin(angle)] * 5
    once = [go_over_again([circle], np.random.default_rng(s), 1.0) for s in range(6)]
    for stroke, *more in once:
        if not more:  # the pen stayed down, and kept turning the same way
            np.testing.assert_array_equal(stroke[60:], circle)
