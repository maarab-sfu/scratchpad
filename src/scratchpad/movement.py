"""Pen movements over time: how fast the pen moves, and when it lands and lifts.

A movement is an array with one row per frame (5 ms) and these columns:

    SPEED   pen speed in mm/s, zero while the pen is in the air
    TOUCH   1 while the pen is on the paper
    COS     direction of movement, x part
    SIN     direction of movement, y part (positive is down the page)
    LAND    1 in the frame where the pen lands
    LIFT    1 in the frame where the pen lifts
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from scratchpad.pens import UJI_RATE, PenLetter

FRAME_RATE = 200  # frames per second
SPEED, TOUCH, COS, SIN, LAND, LIFT = range(6)
COLUMNS = 6


def stroke_movement(stroke: np.ndarray, tempo: float) -> np.ndarray:
    """Movement during one stroke. `tempo` above 1 writes faster than the original."""
    frames = max(2, round(len(stroke) / UJI_RATE / tempo * FRAME_RATE))
    out = np.zeros((frames, COLUMNS), np.float32)
    out[:, TOUCH] = 1
    out[0, LAND] = out[-1, LIFT] = 1
    if len(stroke) >= 3:  # shorter strokes are dots: the pen lands and lifts without moving
        path = gaussian_filter1d(stroke, 1.0, axis=0, mode="nearest")
        velocity = np.gradient(path, axis=0) * UJI_RATE * tempo
        source = np.linspace(0, len(stroke) - 1, frames)
        x, y = (np.interp(source, np.arange(len(stroke)), velocity[:, i]) for i in range(2))
        speed = np.hypot(x, y)
        out[:, SPEED] = speed
        out[:, COS] = x / np.maximum(speed, 1e-3)
        out[:, SIN] = y / np.maximum(speed, 1e-3)
    return out


def reshape(strokes: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    """Write the letter a little differently: wider or narrower, slanted, or rotated.

    The points keep their timing, so this changes how fast the pen moves in each direction.
    """
    wide, tall = np.exp(rng.normal(0, 0.2, 2))
    slant, angle = rng.normal(0, 0.25), rng.normal(0, 0.12)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    change = turn @ np.array([[1, slant], [0, 1]]) @ np.diag([wide, tall])
    return [stroke @ change.T for stroke in strokes]


def retime(stroke: np.ndarray, rng: np.random.Generator, strength: float = 0.2) -> np.ndarray:
    """Hurry through some parts of a stroke and linger in others."""
    if len(stroke) < 6:
        return stroke
    knots = rng.normal(0, strength, 5)
    pace = np.exp(np.interp(np.linspace(0, 4, len(stroke)), np.arange(5), knots))
    clock = np.r_[0, np.cumsum((pace[1:] + pace[:-1]) / 2)]
    steps = np.linspace(0, clock[-1], max(3, round(clock[-1]) + 1))
    return np.c_[np.interp(steps, clock, stroke[:, 0]), np.interp(steps, clock, stroke[:, 1])]


def corners(stroke: np.ndarray) -> np.ndarray:
    """Points inside a stroke where the pen almost stops, as it does in a sharp corner."""
    if len(stroke) < 15:
        return np.array([], int)
    speed = np.hypot(*np.gradient(gaussian_filter1d(stroke, 1.0, axis=0), axis=0).T)
    inside = np.arange(5, len(stroke) - 5)
    lowest = (speed[inside] <= speed[inside - 1]) & (speed[inside] < speed[inside + 1])
    return inside[lowest & (speed[inside] < 0.45 * np.median(speed))]


def lift_at_corners(strokes, rng: np.random.Generator, chance: float) -> list[np.ndarray]:
    """Sometimes lift the pen in a corner. School worksheets teach M as four separate strokes,
    but most adults write it in one go."""
    out = []
    for stroke in strokes:
        start = 0
        for corner in corners(stroke):
            if corner - start >= 5 and rng.random() < chance:
                out.append(stroke[start : corner + 1])
                start = corner
        out.append(stroke[start:])
    return out


def go_over_again(strokes, rng: np.random.Generator) -> list[np.ndarray]:
    """Trace one stroke twice, either straight back along the line or after lifting the pen."""
    i = rng.integers(len(strokes))
    again = strokes[i]
    if rng.random() < 0.5:
        return [*strokes[:i], np.concatenate([again, again[-2::-1]]), *strokes[i + 1 :]]
    return [*strokes[: i + 1], again, *strokes[i + 1 :]]


def varied(letter: PenLetter, rng: np.random.Generator) -> PenLetter:
    """A new version of a letter, as another person might have written it."""
    strokes = reshape(list(letter.strokes), rng)
    if rng.random() < 0.5:
        strokes = lift_at_corners(strokes, rng, chance=0.7)
    if rng.random() < 0.15:
        strokes = go_over_again(strokes, rng)
    strokes = tuple(retime(stroke, rng) for stroke in strokes)
    return PenLetter(letter.text, letter.writer, letter.split, strokes)


def air_time(distance: float, rng: np.random.Generator) -> float:
    """Seconds the pen spends in the air between strokes.

    UJI has no record of this, so it is an assumption: a fixed cost to lift and land, plus travel
    at about 200 mm/s, with plenty of variation.
    """
    return (0.10 + distance / 200) * rng.lognormal(0, 0.35)


def letter_movement(letter: PenLetter, rng: np.random.Generator, tempo: float = 1.0) -> np.ndarray:
    """Movement for a whole letter, with invented pauses where the pen was in the air."""
    parts = []
    for i, stroke in enumerate(letter.strokes):
        if i:
            gap = float(np.hypot(*(stroke[0] - letter.strokes[i - 1][-1])))
            frames = max(2, round(air_time(gap, rng) / tempo * FRAME_RATE))
            parts.append(np.zeros((frames, COLUMNS), np.float32))
        parts.append(stroke_movement(stroke, tempo))
    return np.concatenate(parts)


def steady(movement: np.ndarray) -> np.ndarray:
    """The same strokes and pauses, but with constant speed and no direction within each stroke.

    For experiments: what is left is only the rhythm, meaning when the pen lands and lifts.
    """
    out = movement.copy()
    starts, ends = np.flatnonzero(movement[:, LAND]), np.flatnonzero(movement[:, LIFT])
    for start, end in zip(starts, ends, strict=True):
        out[start : end + 1, SPEED] = movement[start : end + 1, SPEED].mean()
        out[start : end + 1, [COS, SIN]] = 0
    return out


def place(movement: np.ndarray, frames: int, rng: np.random.Generator) -> np.ndarray:
    """Put a movement at a random position in a silent window of `frames`, cutting any excess."""
    out = np.zeros((frames, COLUMNS), np.float32)
    movement = movement[:frames]
    start = rng.integers(0, frames - len(movement) + 1)
    out[start : start + len(movement)] = movement
    return out
