"""Imagined pupils who write the letters they were taught in primary school.

UJI has the everyday writing of adults, who take shortcuts: many write M in one stroke, starting at
the bottom. Worksheets number every stroke and start at the top. This module takes the letters from
letterforms.py and moves a pen along them at a natural speed.
"""

import re
import string
from itertools import pairwise

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from scratchpad.letterforms import CURSIVE, PIECES, PRINT
from scratchpad.movement import retime
from scratchpad.pens import UJI_RATE, PenLetter

UNIT = 2.75  # mm. Capitals are then as tall as the median capital in UJI
PACE = 35.0  # mm/s on a straight line. Letters then take about as long as in UJI
HASTE = 2000.0  # mm/s², how quickly the pen speeds up and slows down
STOP_AND_GO = 2.2  # contrast between fast and slow parts, matched to capitals tracked on video

SCHOOLS = {"print": PRINT, "pieces": PIECES, "cursive": CURSIVE}


def smooth(points: np.ndarray) -> np.ndarray:
    """A curve through the points, without overshooting where they are unevenly spaced."""
    time = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T) ** 0.5)]
    return CubicSpline(time, points, bc_type="natural")(np.linspace(0, time[-1], 40 * len(points)))


def outline(stroke: str) -> np.ndarray:
    """The points of one stroke, close together, in units. See letterforms.py for the notation."""
    points, words = [], stroke.split()
    starts = [i for i, w in enumerate(words) if w in "LAS"] + [len(words)]
    for start, end in pairwise(starts):
        numbers = np.array(words[start + 1 : end], float)
        if words[start] == "L":
            points.append(numbers.reshape(-1, 2))
        elif words[start] == "S":
            through = numbers.reshape(-1, 2)
            if points and np.abs(through[0] - points[-1][-1]).max() > 0.01:
                through = np.concatenate([points[-1][-1:], through])
            points.append(smooth(through))
        else:
            x, y, rx, ry, first, last = numbers
            angle = np.radians(np.linspace(first, last, 60))
            points.append(np.c_[x + rx * np.cos(angle), y + ry * np.sin(angle)])
    corners = np.concatenate(points)
    way = np.r_[0, np.cumsum(np.hypot(*np.diff(corners, axis=0).T))]
    even = np.linspace(0, way[-1], max(4, round(way[-1] / 0.02)))
    return np.c_[np.interp(even, way, corners[:, 0]), np.interp(even, way, corners[:, 1])]


def travel(path: np.ndarray, pace: float) -> np.ndarray:
    """Move along a path in mm as a hand would. Returns points at a steady UJI_RATE per second.

    The pen slows down in curves, as people do (speed ~ curvature ^ -0.29 in UJI, see
    experiments/uji_timing.py), almost stops in corners, and starts and ends at rest.
    """
    step = np.hypot(*np.diff(path, axis=0).T)
    gap = max(step.mean(), 1e-6)
    heading = np.unwrap(np.arctan2(*np.gradient(path, axis=0).T[::-1]))
    bend = gaussian_filter1d(np.abs(np.gradient(heading)), 0.15 / gap, mode="nearest") / gap
    speed = pace * np.clip(bend / 0.2, 1, 400) ** -0.29  # straighter than a 5 mm circle: full pace
    speed[[0, -1]] = 1.0
    for order in (range(1, len(speed)), range(len(speed) - 2, -1, -1)):
        for i in order:  # no faster than the hand can speed up, then no faster than it can stop
            before = speed[i - 1 if order.step > 0 else i + 1]
            speed[i] = min(speed[i], np.sqrt(before**2 + 2 * HASTE * gap))
    clock = np.r_[0, np.cumsum(2 * step / (speed[1:] + speed[:-1]))]
    ticks = np.linspace(0, clock[-1], max(2, round(clock[-1] * UJI_RATE) + 1))
    return np.c_[np.interp(ticks, clock, path[:, 0]), np.interp(ticks, clock, path[:, 1])]


def joined_up(strokes: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    """Add the small strokes that lead into and out of a letter in joined-up writing."""
    first, *rest = strokes
    bend = np.linspace(0, 1, 30)[:, None]
    if rng.random() < 0.5:  # from the baseline up to the start of the letter
        start, below = first[0], np.array([first[0, 0] - 0.4, 0.0])
        middle = np.array([first[0, 0] - 0.1, 0.0])
        lead = (1 - bend) ** 2 * below + 2 * bend * (1 - bend) * middle + bend**2 * start
        first = np.concatenate([lead[:-1], first])
    if abs(first[-1, 1]) < 0.4:  # from the baseline up to the next letter
        end, above = first[-1], first[-1] + [0.45, -0.5]
        middle = first[-1] + [0.2, 0.05]
        leave = (1 - bend) ** 2 * end + 2 * bend * (1 - bend) * middle + bend**2 * above
        first = np.concatenate([first, leave[1:]])
    return [first, *rest]


def pupil(name: str, school: str, rng: np.random.Generator, versions: int = 2) -> list[PenLetter]:
    """All letters by one imagined pupil, who always uses the same forms."""
    joins, leads, loops = rng.random(3) < (0.4, 0.7, 0.7)
    lean = rng.normal(0.35, 0.12) if school == "cursive" else 0.0
    pace = PACE * np.exp(rng.normal(0, 0.15))
    letters = []
    for text in string.ascii_letters:
        # Some people use cursive for small letters only.
        forms = SCHOOLS["print" if text.isupper() and not loops else school][text]
        form = rng.choice(forms)
        form = re.sub(r"[\[\]]" if leads else r"\[.*?\]", "", form)
        for _ in range(versions):
            strokes = [outline(stroke) for stroke in form.split("|")]
            if joins and text.islower() and school != "cursive":
                strokes = joined_up(strokes, rng)
            # Bend the letter a little, smoothly, so that no two are the same.
            waves = rng.normal(0, 0.05, (2, 2, 3)), rng.uniform(0, 6.3, (2, 2, 3))
            bent = []
            for stroke in strokes:
                inner = stroke[:, None, :, None] * np.array([1.0, 1.8, 2.6]) + waves[1]
                bent.append(stroke + (waves[0] * np.sin(inner)).sum((2, 3)))
                bent[-1][:, 0] -= lean * bent[-1][:, 1]
            moved = [travel(UNIT * stroke, pace) for stroke in bent]
            moved = tuple(retime(stroke, rng, 0.0, STOP_AND_GO) for stroke in moved)
            letters.append(PenLetter(text, name, "train", moved))
    return letters


def pupils(each: int = 12, seed: int = 0) -> list[PenLetter]:
    """Letters by imagined pupils, with the same number from each kind of school."""
    rng = np.random.default_rng(seed)
    return [
        letter
        for school in SCHOOLS
        for i in range(each)
        for letter in pupil(f"{school}-{i:02}", school, rng)
    ]
