import re
import string

import numpy as np
import pytest

from scratchpad.letterforms import CURSIVE, PIECES, PRINT
from scratchpad.pens import UJI_RATE
from scratchpad.school import SCHOOLS, outline, pupil, pupils, travel


def speed(points):
    return np.hypot(*np.gradient(points, axis=0).T) * UJI_RATE


@pytest.mark.parametrize("school", SCHOOLS)
def test_every_letter_can_be_written(school):
    assert set(SCHOOLS[school]) == set(string.ascii_letters)
    for letter, forms in SCHOOLS[school].items():
        for form in forms:
            strokes = re.sub(r"[\[\]]", "", form).split("|")
            points = np.concatenate([outline(stroke) for stroke in strokes])
            assert points[:, 1].min() >= -2.2 and points[:, 1].max() <= 1.15
            if letter.isupper():  # capitals are twice as tall as a small x
                assert points[:, 1].min() == pytest.approx(-2, abs=0.2)


@pytest.mark.parametrize(
    ("forms", "letter", "strokes"),
    [
        (PRINT, "A", 3),
        (PRINT, "E", 4),
        (PRINT, "V", 1),
        (PIECES, "V", 2),
        (PIECES, "W", 4),
        (PIECES, "n", 2),
        (CURSIVE, "n", 1),
        (CURSIVE, "t", 2),
        (CURSIVE, "L", 1),
    ],
)
def test_letters_have_the_strokes_of_a_worksheet(forms, letter, strokes):
    assert forms[letter][0].count("|") + 1 == strokes


def test_small_cursive_letters_start_on_the_line_and_can_drop_their_lead():
    for letter in string.ascii_lowercase:
        (form,) = CURSIVE[letter]
        start = outline(re.sub(r"[\[\]]", "", form).split("|")[0])[0]
        assert start == pytest.approx([0, 0], abs=0.01)
        if "[" in form:
            shorter = outline(re.sub(r"\[.*?\]", "", form).split("|")[0])
            assert shorter[0, 1] < -0.3


def test_a_smooth_curve_passes_through_its_points():
    points = [(0, 0), (0.4, -0.7), (0.62, -1.6), (0.5, -2)]
    curve = outline("S " + " ".join(f"{x} {y}" for x, y in points))
    for point in points:
        assert np.hypot(*(curve - point).T).min() < 0.02


def test_the_pen_slows_down_in_corners_and_curves():
    line = travel(outline("L 0 0 10 0"), pace=40)
    assert speed(line)[len(line) // 2] == pytest.approx(40, rel=0.02)
    assert speed(line)[0] < 25  # it starts from rest

    corner = speed(travel(outline("L 0 0 8 0 8 8"), pace=40))
    middle = corner[len(corner) // 2 - 4 : len(corner) // 2 + 5].min()
    assert middle < 0.5 * corner.max()

    small, large = (travel(outline(f"A 0 0 {r} {r} 0 360"), pace=40) for r in (1, 4))
    assert np.median(speed(small)) < 0.8 * np.median(speed(large))


def test_pupils_write_all_letters_at_a_human_speed():
    letters = pupil("someone", "print", np.random.default_rng(0))
    assert len(letters) == 2 * 52
    seconds = [sum(map(len, letter.strokes)) / UJI_RATE for letter in letters]
    assert 0.3 < np.median(seconds) < 0.8
    assert max(speed(s).max() for letter in letters for s in letter.strokes) < 120  # mm/s


def test_there_are_as_many_pupils_from_every_school():
    names = {letter.writer for letter in pupils(each=2)}
    assert names == {f"{school}-0{i}" for school in SCHOOLS for i in range(2)}
