"""Check the simulator against real people whose pen was followed on video.

Five questions, all answered with capitals, which are for tuning (see docs/PLAN.md):

1. Where do synthetic and real writing still differ? Real movement is played through the synthetic
   sound. If the model reads that no better than the real recordings, the movement is to blame.
2. How much louder does a real pen get when it moves faster?
3. How much does its sound waver at a steady speed, and how long does each change last?
4. What does it sound like when the pen lands?
5. Do imagined people speed up, slow down and rest like real ones?

Run `python experiments/track_pen.py` first, then
`python experiments/real_movement.py --name <model> <model> ...`.
Writes results/real_movement.json.
"""

import argparse
import json
import string
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from track_pen import RATE as VIDEO_RATE
from track_pen import TRACKS

from scratchpad.benchmark import STYLES, recordings
from scratchpad.evaluate_words import bits_per_letter, hear, letter_audio, load_model
from scratchpad.features import spectrogram
from scratchpad.movement import COLUMNS, COS, FRAME_RATE, LAND, LIFT, SIN, SPEED, TOUCH
from scratchpad.pens import UJI_RATE, load_uji
from scratchpad.school import pupils
from scratchpad.sound import BINS, FFT, HOP, RATE, octaves, random_settings, render
from scratchpad.texture import load_library, measure, measured_settings
from scratchpad.wordlist import WordTree
from scratchpad.writing import imagine, rewrite

HEIGHT = 7.0  # mm. The videos have no scale, so this assumes a common size for capitals
ONE_STROKE = "BCDEGIJLMNOPRSUVWZ"  # cursive capitals written without lifting the pen
SPEEDS = (0, 4, 8, 16, 32, 64)  # mm/s


@dataclass
class Letter:
    style: str
    text: str
    audio: np.ndarray
    path: np.ndarray  # mm on the page
    clock: np.ndarray  # when the pen was there, in seconds from the start of the sound
    rate: int  # positions per second
    movement: np.ndarray  # as in scratchpad.movement


def loudness(audio: np.ndarray, frames: int, rate: int) -> np.ndarray:
    """Level in dB of the higher frequencies, where pens scratch."""
    size = RATE // rate
    sharp = np.pad(np.diff(audio, prepend=0), (0, frames * size))[: frames * size]
    power = (sharp.reshape(frames, size) ** 2).mean(1)
    return 10 * np.log10(gaussian_filter1d(power, 0.015 * rate) + 1e-12)


def pen_down(level: np.ndarray) -> np.ndarray:
    """Whether the pen can be heard, ignoring gaps under 60 ms and clicks under 30 ms."""
    low, high = np.percentile(level, [5, 95])
    down = level > low + 0.35 * (high - low)
    for state, shortest in ((False, 0.06), (True, 0.03)):
        edges = np.flatnonzero(np.diff(np.r_[-1, down.astype(int), -1]))
        for start, end in pairwise(edges):
            if down[start] == state and end - start < shortest * FRAME_RATE:
                down[start:end] = not state
    return down


def delay(path: np.ndarray, rate: int, level: np.ndarray) -> float:
    """Seconds by which the sound is late. Some videos were saved with the two out of step."""
    speed = np.hypot(*np.diff(path, axis=0).T) * rate
    clock = (np.arange(len(speed)) + 0.5) / rate
    times = np.arange(len(level)) / FRAME_RATE
    loud = np.clip(level, *np.percentile(level, [5, 95]))

    def agreement(late: float) -> float:
        moving = np.log2(np.interp(times - late, clock, speed, left=0, right=0) + 2)
        return np.corrcoef(moving, loud)[0, 1]

    return max(np.arange(-0.04, 0.26, 0.02), key=agreement)


def load_letters() -> list[Letter]:
    files = {f"{r.style} {r.text}": r for r in recordings() if r.kind == "capital"}
    out = []
    for key, seen in np.load(TRACKS).items():
        r, rate = files[key], VIDEO_RATE
        steps = np.hypot(*np.diff(seen, axis=0).T)
        if min(steps[::2].sum(), steps[1::2].sum()) < 0.25 * steps.sum():  # every frame shown twice
            seen, rate = seen[::2], rate // 2
        path = np.c_[-seen[:, 1], seen[:, 0]]  # the camera looks at the page from its left side
        moving = np.r_[False, np.hypot(*np.diff(path, axis=0).T) * rate > 15]
        path = path * HEIGHT / np.ptp(path[moving], axis=0).max()

        audio = letter_audio(r.path)
        level = loudness(audio, len(audio) * FRAME_RATE // RATE, FRAME_RATE)
        clock = np.arange(len(path)) / rate + delay(path, rate, level)
        times = np.arange(len(level)) / FRAME_RATE
        velocity = CubicSpline(clock, gaussian_filter1d(path, 0.013 * rate, axis=0))(times, 1)
        velocity[(times < clock[0]) | (times > clock[-1])] = 0
        down = pen_down(level)
        speed = np.hypot(*velocity.T)
        movement = np.zeros((len(times), COLUMNS), np.float32)
        movement[:, SPEED], movement[:, TOUCH] = speed * down, down
        movement[:, [COS, SIN]] = velocity / np.maximum(speed, 1e-3)[:, None]
        edges = np.diff(np.r_[0, down.astype(int), 0])
        movement[np.flatnonzero(edges == 1), LAND] = 1
        movement[np.flatnonzero(edges == -1) - 1, LIFT] = 1
        out.append(Letter(r.style, r.text, audio, path, clock, rate, movement))
    return out


def where_is_the_gap(letters: list[Letter], names: list[str], device="cuda", rounds=20) -> dict:
    """Bits heard per letter, for real movement with its own sound and with synthetic sound."""
    capitals = string.ascii_uppercase
    models = [load_model(name, device) for name in names]
    tree, library = WordTree(list(capitals), device), load_library(device)
    rng = torch.Generator(device).manual_seed(0)
    truth = torch.tensor([capitals.index(x.text) for x in letters], device=device)

    def play(letter: Letter) -> np.ndarray:
        movement = np.pad(letter.movement, ((0, 60), (0, 0)))
        settings = measured_settings(1, rng, library)
        return render(torch.from_numpy(movement).to(device)[None], settings, rng)[0].cpu().numpy()

    real = hear(models, (x.audio for x in letters), tree, capitals)
    synthetic = [hear(models, map(play, letters), tree, capitals) for _ in range(rounds)]
    out = {}
    for style in ("all", *STYLES):
        pick = torch.tensor([style in ("all", x.style) for x in letters], device=device)
        sources = {
            "real sound": (real[pick], truth[pick]),
            "synthetic sound": (
                torch.cat([scores[pick] for scores in synthetic]),
                truth[pick].repeat(rounds),
            ),
        }
        out[style] = {"letters": int(pick.sum())} | {
            name: round(bits_per_letter(*source).mean().item(), 2)
            for name, source in sources.items()
        }
    return out


def level_by_speed(letters: list[Letter], sounds: list[np.ndarray]) -> list[float]:
    """Typical level from 2 to 8 kHz at each speed, in dB against the faster half of the letter."""
    speeds, levels = [], []
    size = RATE // 100
    hertz = np.fft.rfftfreq(size, 1 / RATE)
    scratch = (hertz >= 2000) & (hertz < 8000)
    for x, audio in zip(letters, sounds, strict=True):
        steps = np.hypot(*np.diff(x.path, axis=0).T) * x.rate
        clock = x.clock[:-1] + 0.5 / x.rate
        moving = np.flatnonzero((steps > 3) & (clock > 0.05))
        times = np.arange(clock[moving[0]], clock[moving[-1]], 0.01)
        starts = (times * RATE).astype(int) + size // 2
        windows = np.pad(audio, size)[starts[:, None] + np.arange(size)] * np.hanning(size)
        power = (np.abs(np.fft.rfft(windows)) ** 2)[:, scratch].mean(1)
        level, speed = 10 * np.log10(power + 1e-12), np.interp(times, clock, steps)
        speeds.append(speed)
        levels.append(level - np.median(level[speed > np.median(speed)]))
    speed, level = np.concatenate(speeds), np.concatenate(levels)
    inside = [(speed >= low) & (speed < high) for low, high in pairwise(SPEEDS)]
    return [round(float(np.median(level[chosen])), 1) for chosen in inside]


def imitate(letters: list[Letter], **fixed) -> list[np.ndarray]:
    """Synthetic sound for the same movement, with the pen and the room of the same recording."""
    rng, sounds = torch.Generator().manual_seed(1), []
    for x in letters:
        writing, pauses = (
            torch.from_numpy(10 * np.log10(np.maximum(spectrum, 1e-12))).float()
            for spectrum in measure(x.audio)
        )
        s = random_settings(1, rng)
        s.friction, s.background = (writing - writing.max())[None], pauses[None]
        s.clarity[:] = (writing - pauses)[octaves() > -1].max()
        for name, value in {"cutoff": 9.0, "brightening": 0.0, **fixed}.items():
            getattr(s, name)[:] = value
        sounds.append(render(torch.from_numpy(x.movement)[None], s, rng)[0].numpy())
    return sounds


def loudness_and_speed(letters: list[Letter]) -> dict:
    chosen = [x for x in letters if x.style == "cursive" and x.text in ONE_STROKE]
    out = {
        "mm/s": [f"{low} to {high}" for low, high in pairwise(SPEEDS)],
        "real": level_by_speed(chosen, [x.audio for x in chosen]),
    }
    for power in (0.2, 0.5, 1.0):
        sounds = imitate(chosen, loudness_power=power)
        out[f"simulated, loudness ~ speed^{power}"] = level_by_speed(chosen, sounds)
    return out


def wavering(letters: list[Letter], sounds: list[np.ndarray]) -> dict:
    """Changes within strokes that the speed doesn't explain, as a spread in dB.

    Comparing moments some time apart leaves out noise, and shows how long the changes last. A
    minus means that after this time, the level tends to be on the other side of the average.
    """
    rest = {"loudness": [], "tone colour": []}
    for x, audio in zip(letters, sounds, strict=True):
        level = spectrogram(torch.from_numpy(audio)[None])[0, 10:38].numpy()  # 1 to 12 kHz
        frames = min(level.shape[1], len(x.movement))
        speed, touch = x.movement[:frames, SPEED], x.movement[:frames, TOUCH]
        inside = (np.convolve(touch, np.ones(17) / 17, "same") > 0.99) & (speed > 6)
        doublings = np.c_[np.ones(frames), np.log2(np.maximum(speed, 1))]
        line = np.linalg.lstsq(doublings[inside], level[:, :frames][:, inside].T, rcond=None)[0]
        left = np.where(inside, level[:, :frames] - (doublings @ line).T, np.nan)
        rest["loudness"].append(left.mean(0, keepdims=True))
        rest["tone colour"].append(left - left.mean(0))
    out = {}
    for name, parts in rest.items():
        out[name] = {}
        for apart in (4, 8, 12, 16, 24):
            alike = np.nanmean(
                np.concatenate([(p[:, apart:] * p[:, :-apart]).ravel() for p in parts])
            )
            spread = np.sign(alike) * np.sqrt(abs(alike))
            out[name][f"{1000 * apart // FRAME_RATE} ms apart"] = round(float(spread), 1)
    return out


def compare_wavering(letters: list[Letter]) -> dict:
    out = {}
    for style in STYLES:
        chosen = [x for x in letters if x.style == style]
        out[f"real {style}"] = wavering(chosen, [x.audio for x in chosen])
    clean = {"tap": -90.0, "echo_level": -60.0, "grain": 0.0, "loudness_power": 0.5}
    typical = {"flutter": 2.5, "shimmer": 3.0, "lasting": 0.08}
    out["simulated"] = wavering(letters, imitate(letters, **clean, **typical))
    out["simulated, only noise"] = wavering(
        letters, imitate(letters, **clean, flutter=0.0, shimmer=0.0)
    )
    return out


def landings(letters: list[Letter]) -> dict:
    """How much louder landing is than the writing that follows, in dB, for every octave."""
    edges = [250 * 2**i for i in range(6)]
    hertz, window = np.arange(BINS) * RATE / FFT, torch.hann_window(FFT)
    out = {"Hz": [f"{low} to {high}" for low, high in pairwise(edges)]}
    for style in STYLES:
        louder = []
        for x in letters:
            if x.style != style:
                continue
            audio = torch.from_numpy(x.audio)
            power = torch.stft(audio, FFT, HOP, window=window, return_complex=True).abs() ** 2
            parts = [(hertz >= low) & (hertz < high) for low, high in pairwise(edges)]
            level = 10 * np.log10(np.array([power.numpy()[p].mean(0) for p in parts]) + 1e-12)
            frames = min(level.shape[1], len(x.movement))
            writing = np.median(level[:, :frames][:, x.movement[:frames, TOUCH] > 0], axis=1)
            for at in np.flatnonzero(x.movement[:frames, LAND]):
                around = level[:, max(0, at - 16) : at + 8]
                thud = around[:2].sum(0).argmax()  # loudest below 1 kHz
                louder.append(around[:, thud] - writing)
        out[style] = np.median(louder, axis=0).round().astype(int).tolist()
    return out


def rhythm(strokes: list[np.ndarray], rate: float) -> dict:
    """How much the speed changes within strokes, seen at 30 frames per second."""
    spread, still = [], []
    for stroke in strokes:
        at = np.linspace(0, len(stroke) - 1, max(4, round(len(stroke) / rate * 30)))
        seen = [np.interp(at, np.arange(len(stroke)), stroke[:, i]) for i in (0, 1)]
        steps = np.hypot(*np.diff(seen))
        typical = max(np.median(steps), 1e-3)
        spread.append(np.log2(steps / typical + 0.01))
        still.append(np.mean(steps < 0.12 * typical))
    percentiles = np.percentile(np.concatenate(spread), [5, 25, 75, 95]).round(1)
    return {
        "doublings from the median speed, at 5, 25, 75 and 95%": percentiles.tolist(),
        "time nearly still, %": round(100 * float(np.mean(still))),
    }


def compare_rhythm(letters: list[Letter]) -> dict:
    real = []
    for x in letters:
        if x.style == "cursive" and x.text in ONE_STROKE:
            heard = np.flatnonzero(x.movement[:, TOUCH]) / FRAME_RATE
            real.append(x.path[(x.clock >= heard[0]) & (x.clock <= heard[-1])])
    out, rng = {"real cursive writer": rhythm(real, 30)}, np.random.default_rng(0)
    kinds = {"imagined, from UJI": load_uji(), "imagined, cursive pupils": pupils()}
    for name, samples in kinds.items():
        cursive = "cursive" in name
        strokes = []
        for s in samples:
            if s.text.isupper() and s.writer.startswith("cursive" if cursive else "trn"):
                person = replace(imagine(rng, cursive), lifts=0, slides=0, repeats=0)
                strokes.append(max(rewrite(s, person, rng), key=len))
        out[name] = rhythm([s for s in strokes if len(s) > 25], 0.6 * UJI_RATE)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", nargs="+", default=["words"], help="models to average")
    names = parser.parse_args().name
    letters = load_letters()
    results = {
        "models": names,
        "bits heard per letter, with real movement": where_is_the_gap(letters, names),
        "loudness at each speed, in dB": loudness_and_speed(letters),
        "wavering at a steady speed, in dB": compare_wavering(letters),
        "landing compared with writing, in dB": landings(letters),
        "rhythm within a stroke": compare_rhythm(letters),
    }
    text = json.dumps(results, indent=2)
    Path("results/real_movement.json").write_text(text + "\n", "utf-8")
    print(text)


if __name__ == "__main__":
    main()
