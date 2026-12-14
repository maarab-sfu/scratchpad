"""Measure what real pens sound like, from the FSDKaggle2018 "Writing" clips.

For each clip this separates the spectrum of the writing from the spectrum of the pauses. The
simulator can then borrow the sound of hundreds of real pens, desks and microphones. What was
being written is unknown and isn't needed.

Run with `python -m scratchpad.texture` after downloading the data.
"""

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from scratchpad.sound import (
    BINS,
    FFT,
    HOP,
    POINTS,
    RATE,
    Settings,
    points_to_bins,
    random_settings,
    uniform,
    wobble,
)

FOLDER = Path("data/pen_texture")
LIBRARY = FOLDER / "spectra.npz"


def bins_to_points() -> np.ndarray:
    """(POINTS, BINS) averaging weights, the reverse of sound.points_to_bins."""
    weights = points_to_bins().T.numpy()
    empty = weights.sum(1) == 0  # the lowest points fall between two bins
    nearest = points_to_bins().argmax(0).numpy()
    weights[empty, nearest[empty]] = 1
    return weights / weights.sum(1, keepdims=True)


def measure(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Power spectra of writing and of pauses at POINTS frequencies.

    Returns None for clips where the two can't be told apart.
    """
    audio = torch.from_numpy(np.ascontiguousarray(audio, np.float32))
    window = torch.hann_window(FFT)
    power = torch.stft(audio, FFT, HOP, window=window, return_complex=True).abs().numpy() ** 2
    assert power.shape[0] == BINS
    power = power[:, power.sum(0) > 1e-7]  # ignore digital silence
    if power.shape[1] < 100:
        return None
    level = 10 * np.log10(power[BINS // 8 :].sum(0) + 1e-12)  # above 2 kHz, where pens scratch
    loud, calm = level >= np.quantile(level, 0.8), level <= np.quantile(level, 0.1)
    if np.median(level[loud]) - np.median(level[calm]) < 10:
        return None
    writing, pauses = power[:, loud].mean(1), power[:, calm].mean(1)
    to_points = bins_to_points()
    return to_points @ np.maximum(writing - pauses, pauses * 0.01), to_points @ pauses


def build() -> None:
    writing, pauses = [], []
    files = sorted(FOLDER.glob("*.wav"))
    for path in files:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        audio = resample_poly(audio.mean(1), RATE // 100, rate // 100)
        if np.abs(audio).max() > 0 and (measured := measure(audio / np.abs(audio).max())):
            writing.append(measured[0])
            pauses.append(measured[1])
    np.savez(LIBRARY, writing=np.array(writing), pauses=np.array(pauses))
    print(f"measured {len(writing)} of {len(files)} clips")


def load_library(device) -> tuple[torch.Tensor, torch.Tensor]:
    """Spectra in dB for writing and pauses, (clips, POINTS) each."""
    saved = np.load(LIBRARY)
    return tuple(
        10
        * torch.log10(torch.tensor(saved[k], dtype=torch.float32, device=device).clamp(min=1e-12))
        for k in ("writing", "pauses")
    )


def measured_settings(batch: int, rng: torch.Generator, library) -> Settings:
    """Recording conditions borrowed from real clips, then varied a little."""
    writing, pauses = library
    s = random_settings(batch, rng)
    pick = torch.randint(len(writing), (batch,), generator=rng, device=rng.device)
    tilt = torch.linspace(-1, 1, POINTS, device=rng.device)
    friction = writing[pick] + wobble(batch, 3, rng) + uniform(-10, 10, (batch, 1), rng) * tilt
    s.friction = friction - friction.amax(1, keepdim=True)
    other = torch.randint(len(writing), (batch,), generator=rng, device=rng.device)
    same_clip = torch.rand(batch, generator=rng, device=rng.device) < 0.5
    s.background = pauses[torch.where(same_clip, pick, other)] + wobble(batch, 3, rng)
    return s


if __name__ == "__main__":
    build()


__all__ = ["bins_to_points", "build", "load_library", "measure", "measured_settings"]
