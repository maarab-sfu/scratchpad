"""Imagined people writing letters and words.

UJI holds single letters from 60 writers. Here each writer is turned into many imagined people, who
differ in slant, proportions, speed and habits. They write letters one after the other, with the pen
lifted or joined in between, or far apart like the benchmark's stitched words.

The words are random strings of letters. The model therefore learns how letters sound and nothing
about English, which is added later by a word list (see wordlist.py).
"""

import string
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
import torch

from scratchpad.model import INDEX
from scratchpad.movement import (
    COLUMNS,
    FRAME_RATE,
    LAND,
    PRESS,
    air_time,
    go_over_again,
    lift_at_corners,
    retime,
    steady,
    stroke_movement,
)
from scratchpad.pens import PenLetter

DELAYED = "ijtx"  # in joined writing, dots and crosses wait until the pen is lifted


@dataclass(frozen=True)
class Person:
    """How someone writes. Every letter in a word shares these habits."""

    shape: np.ndarray  # 2 x 2 matrix that stretches, slants and rotates the letters
    tempo: float = 1.0  # above 1 writes faster than the original writer
    pauses: float = 1.0  # above 1 keeps the pen in the air for longer
    thinks: float = 0.0  # extra seconds in the air before a new letter
    unsteadiness: float = 0.0  # how much the pace drifts within a stroke
    contrast: float = 1.0  # above 1 goes faster on straights and slower in turns
    rests: float = 0.0  # chance of stopping for a moment in a turn, with the pen on the paper
    settle: float = 0.0  # seconds the pen rests on the paper before it starts to move
    press: float = 0.0  # how much the loudness changes with the force on the pen, in dB
    lifts: float = 0.0  # chance of lifting the pen in a sharp corner
    slides: float = 0.0  # chance of sliding to the next stroke instead of lifting the pen
    repeats: float = 0.0  # chance of going over a stroke again
    joins: float = 0.0  # chance of joining a small letter to the next one


def imagine(rng, cursive: bool = False, slowest: float = 0.3, fastest: float = 1.4) -> Person:
    """Someone new. People who write in cursive keep the pen down and join their letters."""
    wide, tall = np.exp(rng.normal(0, 0.2, 2))
    slant, angle = rng.normal(0, 0.25), rng.normal(0, 0.12)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return Person(
        shape=turn @ np.array([[1, slant], [0, 1]]) @ np.diag([wide, tall]),
        tempo=np.exp(rng.uniform(np.log(slowest), np.log(fastest))),
        pauses=np.exp(rng.choice([rng.normal(0, 0.25), rng.uniform(0, np.log(6))])),
        thinks=rng.uniform(0, 0.25),
        unsteadiness=0.2,
        contrast=rng.uniform(0.7, 1.2),
        rests=rng.choice([0.0, 0.5]),
        settle=rng.choice([0.0, 1.0]) * rng.uniform(0.02, 0.2),
        press=rng.uniform(0, 5),
        lifts=0.0 if cursive else rng.choice([0.0, 0.5, 1.0], p=[0.6, 0.2, 0.2]),
        slides=0.0 if cursive else rng.choice([0.0, 0.5, 1.0], p=[0.6, 0.2, 0.2]),
        repeats=rng.choice([0.0, 0.3, 1.0], p=[0.75, 0.1, 0.15]),
        joins=rng.choice([0.0, 0.5, 1.0], p=[0.1, 0.2, 0.7] if cursive else [0.6, 0.2, 0.2]),
    )


def plain(rng, cursive: bool = False, slowest: float = 0.3, fastest: float = 1.4) -> Person:
    """The original writer, only faster or slower. For measuring what `imagine` adds."""
    return Person(np.eye(2), tempo=np.exp(rng.uniform(np.log(slowest), np.log(fastest))))


def rewrite(letter: PenLetter, person: Person, rng: np.random.Generator) -> list[np.ndarray]:
    """The strokes of a letter, as this person would write them."""
    strokes = [stroke @ person.shape.T for stroke in letter.strokes]
    if person.lifts:
        strokes = lift_at_corners(strokes, rng, person.lifts)
    if person.repeats:
        strokes = go_over_again(strokes, rng, person.repeats)
    if person.slides:
        strokes = slide(strokes, rng, person.slides)
    habits = person.unsteadiness, person.contrast, person.rests
    return [retime(stroke, rng, *habits) for stroke in strokes]


def bridge(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Points that carry the pen from the end of one stroke to the start of another."""
    steps = [np.hypot(*np.diff(s, axis=0).T) for s in (before, after) if len(s) > 1]
    pace = max(np.median(np.concatenate(steps)) if steps else 0.0, 0.1)
    count = max(1, round(np.hypot(*(after[0] - before[-1])) / pace))
    return np.linspace(before[-1], after[0], count + 1, endpoint=False)[1:]


def slide(strokes, rng: np.random.Generator, chance: float = 1.0) -> list[np.ndarray]:
    """Join strokes by moving the pen across the paper, often back over a line already written.

    For a T, that means the bar, back to its middle, then down. Dots still need a lift.
    """
    out = strokes[:1]
    for stroke in strokes[1:]:
        if np.ptp(stroke, axis=0).max() < 1.0 or rng.random() >= chance:  # under 1 mm is a dot
            out.append(stroke)
        else:
            out[-1] = np.concatenate([out[-1], bridge(out[-1], stroke), stroke])
    return out


def join(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Run from one letter into the next without lifting the pen.

    If the next letter starts by rising from the line, the pen joins it at its own height.
    """
    height, start = before[-1, 1], 0
    while start + 1 < len(after) and height < after[start, 1] > after[start + 1, 1]:
        start += 1
    return np.concatenate([before, bridge(before, after[start:]), after[start:]])


def pressure(frames: int, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Loudness in dB from pressing harder or softer, drifting to a new level every 0.3 s."""
    levels = rng.normal(0, strength, max(2, frames // 60 + 1))
    return np.interp(np.linspace(0, len(levels) - 1, frames), np.arange(len(levels)), levels)


def lay_out(letters: list[PenLetter], person: Person, rng: np.random.Generator):
    """Place letters side by side on a line.

    Returns all strokes in writing order, the strokes that begin a new letter with the pen lifted,
    and where each letter ends, as (stroke, point). Late dots and crosses don't count as the end.
    """
    strokes, starts, ends, waiting = [], [], [], []
    edge, joined = 0.0, False
    for i, letter in enumerate(letters):
        new = rewrite(letter, person, rng)
        points = np.concatenate(new)
        shift = [edge + rng.uniform(0.5, 2.0) - points[:, 0].min(), rng.normal(0, 0.3)]
        new = [stroke + shift for stroke in new]
        edge = shift[0] + points[:, 0].max()
        if joined:
            strokes[-1] = join(strokes[-1], new.pop(0))
        else:
            strokes += waiting
            waiting = []
            starts.append(len(strokes))
            strokes.append(new.pop(0))
        more = i + 1 < len(letters)
        joined = more and letter.text.islower() and rng.random() < person.joins
        if joined and letter.text in DELAYED:
            waiting += new
        else:
            strokes += new
        ends.append((len(strokes) - 1, len(strokes[-1]) - 1))
    return strokes + waiting, starts, ends


@dataclass
class Word:
    """One word of imagined writing. Times are in frames."""

    text: str
    movement: np.ndarray  # one row per frame, see movement.py
    starts: list[int]  # where a letter begins after the pen was lifted
    ends: list[int]  # where each letter is finished


def write(letters: list[PenLetter], person: Person, rng, apart: float = 0.0) -> Word:
    """Write letters one after the other.

    Words stitched from single letters have long pauses in them. For those, `apart` is the length
    of the longest pause in seconds.
    """
    if apart:
        person = replace(person, joins=0.0)
    strokes, first, last = lay_out(letters, person, rng)
    parts, begins, moves, time = [], [], [], 0
    for i, stroke in enumerate(strokes):
        if i:
            distance = float(np.hypot(*(stroke[0] - strokes[i - 1][-1])))
            gap = air_time(distance, rng) * person.pauses / person.tempo
            if i in first:
                gap += person.thinks * rng.uniform(0.5, 1.5)
                if apart:
                    gap = rng.uniform(min(0.4, apart), apart)
            parts.append(np.zeros((max(2, round(gap * FRAME_RATE)), COLUMNS), np.float32))
            time += len(parts[-1])
        begins.append(time)
        before, after = (person.settle * rng.lognormal(0, 0.5, 2) * (200, 60)).astype(int)
        parts.append(stroke_movement(stroke, person.tempo, before, after))
        parts[-1][:, PRESS] = pressure(len(parts[-1]), person.press, rng)
        moves.append((time + before, len(parts[-1]) - before - after - 1))
        time += len(parts[-1])
    ends = []
    for stroke, point in last:
        start, frames = moves[stroke]
        ends.append(start + round(point / max(1, len(strokes[stroke]) - 1) * frames))
    text = "".join(letter.text for letter in letters)
    return Word(text, np.concatenate(parts), [begins[i] for i in first], ends)


class Pages(torch.utils.data.IterableDataset):
    """Endless batches of imagined writing. Every word in a batch has the same number of letters.

    Yields four tensors:
        movement  (words, frames, COLUMNS), see movement.py
        volume    (words, frames) in dB. It changes between the letters of a stitched word
        labels    (words, letters) as numbers from model.INDEX
        ends      (words, letters), the frame where each letter is finished
    """

    def __init__(self, samples, letters=240, longest=7, frames=3000, vary=True, speed=True, seed=0):
        self.by_writer = defaultdict(lambda: defaultdict(list))
        for s in samples:
            self.by_writer[s.writer][s.text].append(s)
        self.by_writer = {w: dict(texts) for w, texts in self.by_writer.items()}
        self.letters, self.longest, self.frames = letters, longest, frames
        self.person = imagine if vary else plain
        self.vary, self.speed, self.seed = vary, speed, seed

    def spell(self, text: str, rng: np.random.Generator, apart: bool) -> Word:
        """A word by a random imagined person, who hurries if the window is too short."""
        able = [w for w, has in self.by_writer.items() if {*text} <= {*has}]
        name = str(rng.choice(able))
        writer, person = self.by_writer[name], self.person(rng, name.startswith("cursive"))
        letters = [writer[x][rng.integers(len(writer[x]))] for x in text]
        pause = 2.5 if apart else 0.0
        while len((word := write(letters, person, rng, pause)).movement) > self.frames:
            person = replace(person, tempo=person.tempo * 1.2, settle=person.settle / 1.2)
            pause /= 1.2
        if not self.speed:  # for measuring what the changes in pen speed add
            word.movement = steady(word.movement)
        return word

    def collect(self, words: list[Word], rng: np.random.Generator, apart: list[bool]):
        """Put words into one batch, each at a random place in the window."""
        longest = max(len(word.movement) for word in words)
        frames = longest + int(rng.integers(40, 400))
        frames = min(self.frames, -(-frames // 200) * 200)  # few sizes, so the GPU reuses memory
        movement = np.zeros((len(words), frames, COLUMNS), np.float32)
        volume = np.zeros((len(words), frames), np.float32)
        ends = np.zeros((len(words), len(words[0].text)), np.int64)
        for i, word in enumerate(words):
            start = rng.integers(0, frames - len(word.movement) + 1)
            movement[i, start : start + len(word.movement)] = word.movement
            if len(word.text) == ends.shape[1]:
                ends[i] = start + np.array(word.ends)
            if apart[i]:
                for letter in word.starts[1:]:
                    volume[i, start + letter - 20 :] = rng.normal(0, 2)
            if self.vary:
                movement[i, :, LAND] *= 10 ** rng.normal(0, 0.4, frames)  # no two taps are equal
                # Faint clicks and bumps that have nothing to do with writing.
                for at in rng.integers(0, frames, rng.poisson(1.0)):
                    movement[i, at, LAND] += 10 ** rng.uniform(-3, 0)
        return torch.from_numpy(movement), torch.from_numpy(volume), torch.from_numpy(ends)

    def batch(self, rng: np.random.Generator):
        count = int(rng.integers(1, self.longest + 1))
        size = self.letters // count
        apart = list(rng.random(size) < 0.4)
        words = []
        for far in apart:
            alphabet = string.ascii_lowercase if rng.random() < 0.5 else string.ascii_uppercase
            words.append(self.spell("".join(rng.choice(list(alphabet), count)), rng, far))
        movement, volume, ends = self.collect(words, rng, apart)
        labels = torch.tensor([[INDEX[x] for x in word.text] for word in words])
        return movement, volume, labels, ends

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, worker.id if worker else 0])
        while True:
            yield self.batch(rng)
