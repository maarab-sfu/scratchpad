"""Pen movements over time: how fast the pen moves, and when it lands and lifts.

A movement is an array with one row per frame (5 ms) and these columns:

    SPEED   pen speed in mm/s, zero while the pen is in the air
    TOUCH   1 while the pen is on the paper
    COS     direction of movement, x part
    SIN     direction of movement, y part (positive is down the page)
    LAND    1 in the frame where the pen lands
    LIFT    1 in the frame where the pen lifts
    PRESS   how much louder the pen sounds from being pressed harder, in dB
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from scratchpad.pens import UJI_RATE, PenLetter

FRAME_RATE = 200  # frames per second
SPEED, TOUCH, COS, SIN, LAND, LIFT, PRESS = range(7)
COLUMNS = 7


def stroke_movement(stroke: np.ndarray, tempo: float, before: int = 0, after: int = 0):
    """Movement during one stroke. `tempo` above 1 writes faster than the original.

    The pen can stay still for some frames `before` it starts moving and `after` it stops.
    """
    frames = max(2, round(len(stroke) / UJI_RATE / tempo * FRAME_RATE))
    whole = np.zeros((before + frames + after, COLUMNS), np.float32)
    whole[:, TOUCH] = 1
    whole[0, LAND] = whole[-1, LIFT] = 1
    out = whole[before : before + frames]
    if len(stroke) >= 3:  # shorter strokes are dots: the pen lands and lifts without moving
        path = gaussian_filter1d(stroke, 1.0, axis=0, mode="nearest")
        velocity = np.gradient(path, axis=0) * UJI_RATE * tempo
        source = np.linspace(0, len(stroke) - 1, frames)
        x, y = (np.interp(source, np.arange(len(stroke)), velocity[:, i]) for i in range(2))
        speed = np.hypot(x, y)
        out[:, SPEED] = speed
        out[:, COS] = x / np.maximum(speed, 1e-3)
        out[:, SIN] = y / np.maximum(speed, 1e-3)
    return whole


def reshape(strokes: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    """Write the letter a little differently: wider or narrower, slanted, or rotated.

    The points keep their timing, so this changes how fast the pen moves in each direction.
    """
    wide, tall = np.exp(rng.normal(0, 0.2, 2))
    slant, angle = rng.normal(0, 0.25), rng.normal(0, 0.12)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    change = turn @ np.array([[1, slant], [0, 1]]) @ np.diag([wide, tall])
    return [stroke @ change.T for stroke in strokes]


def retime(stroke, rng, strength: float = 0.2, contrast: float = 1.0, rests: float = 0.0):
    """Hurry through some parts of a stroke and linger in others.

    `strength` is how much the pace drifts at random. With `contrast` above 1, slow parts get even
    slower and fast parts faster, as in careful writing. `rests` is the chance that the pen stops
    for a moment where it was already slow. Only these stops make the stroke take longer.
    """
    if len(stroke) < 6:
        return stroke
    knots = rng.normal(0, strength, 5)
    wait = np.exp(np.interp(np.linspace(0, 4, len(stroke) - 1), np.arange(5), knots))
    if contrast != 1:
        speed = np.hypot(*np.diff(gaussian_filter1d(stroke, 1.5, axis=0), axis=0).T)
        relative = np.clip(speed / max(np.median(speed), 1e-3), 0.1, 4)
        slower = relative ** (1 - contrast)
        wait *= slower * len(slower) / slower.sum()
    for spot in corners(stroke) if rests else ():
        if rng.random() < rests:
            wait[spot] += UJI_RATE * 0.07 * rng.lognormal(0, 0.6)
    clock = np.r_[0, np.cumsum(wait)]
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


def go_over_again(strokes, rng: np.random.Generator, chance: float) -> list[np.ndarray]:
    """Trace strokes twice: on around a circle, back along a line, or after lifting the pen."""
    out = []
    for stroke in strokes:
        out.append(stroke)
        if rng.random() < chance:
            if rng.random() < 0.5:
                size, opening = np.ptp(stroke, axis=0).max(), np.hypot(*(stroke[-1] - stroke[0]))
                again = stroke if opening < 0.25 * size else stroke[-2::-1]
                out[-1] = np.concatenate([stroke, again])
            else:
                out.append(stroke)
    return out


def varied(letter: PenLetter, rng: np.random.Generator) -> PenLetter:
    """A new version of a letter, as another person might have written it."""
    strokes = reshape(list(letter.strokes), rng)
    if rng.random() < 0.5:
        strokes = lift_at_corners(strokes, rng, chance=0.7)
    if rng.random() < 0.15:
        strokes = go_over_again(strokes, rng, chance=0.5)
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
