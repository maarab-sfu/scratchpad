"""What the model sees: a spectrogram with level and tone colour evened out.

Every frequency band is rescaled by its own quiet and loud levels. That removes most of what differs
between pens, desks and microphones, and keeps the rhythm of the writing.

Real recordings can also be gated: whatever is heard between strokes is set to quiet. The hand, the
paper and the room make sounds there that the simulator doesn't, and they mislead the model
(experiments/sound_gap.py).
"""

from itertools import pairwise

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from torch import nn

from scratchpad.movement import FRAME_RATE
from scratchpad.sound import BINS, FFT, HOP, RATE

BANDS = 40
LOWEST, HIGHEST = 150.0, 14_000.0  # Hz


def _mel(hertz):
    return 2595 * torch.log10(1 + torch.as_tensor(hertz) / 700)


def band_filters(device=None) -> torch.Tensor:
    """(BANDS, BINS) triangular filters, evenly spaced on the mel scale."""
    edges = torch.linspace(_mel(LOWEST), _mel(HIGHEST), BANDS + 2)
    edges = 700 * (10 ** (edges / 2595) - 1)
    hertz = torch.arange(BINS) * RATE / FFT
    up = (hertz[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - hertz[None]) / (edges[2:] - edges[1:-1])[:, None]
    filters = torch.minimum(up, down).clamp(min=0)
    # The lowest bands are narrower than one bin, so make sure each still hears something.
    nearest = (edges[1:-1] * FFT / RATE).round().long()
    filters[torch.arange(BANDS), nearest] = filters[torch.arange(BANDS), nearest].clamp(min=0.5)
    return (filters / filters.sum(1, keepdim=True)).to(device)


def spectrogram(audio: torch.Tensor) -> torch.Tensor:
    """(batch, samples) to (batch, BANDS, frames), in dB."""
    window = torch.hann_window(FFT, device=audio.device)
    spectrum = torch.stft(audio, FFT, HOP, window=window, return_complex=True).abs() ** 2
    return 10 * torch.log10(band_filters(audio.device) @ spectrum[..., :-1] + 1e-10)


def features(audio: torch.Tensor, least_range: float = 12.0) -> torch.Tensor:
    """(batch, samples) to (batch, BANDS, frames), about 0 when quiet and about 1 when loud."""
    level = spectrogram(audio)
    quiet = torch.quantile(level, 0.10, dim=-1, keepdim=True)
    loud = torch.quantile(level, 0.98, dim=-1, keepdim=True)
    return ((level - quiet) / (loud - quiet).clamp(min=least_range)).clamp(-0.5, 1.5)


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


def gate(x: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
    """Set what is heard between strokes to quiet, in a batch of features (batch, BANDS, frames).

    Works out the same loudness as `loudness`, but on the device, and leaves only the short
    level of each frame for the processor to find the strokes in.
    """
    frames, size = x.shape[-1], RATE // FRAME_RATE
    sharp = torch.diff(audio, dim=-1, prepend=audio[..., :1] * 0)
    sharp = nn.functional.pad(sharp, (0, frames * size))[..., : frames * size]
    power = (sharp.view(len(audio), frames, size) ** 2).mean(-1)
    sigma = 0.015 * FRAME_RATE
    reach = int(4 * sigma + 0.5)
    taps = torch.arange(-reach, reach + 1, device=audio.device, dtype=power.dtype)
    kernel = torch.exp(-0.5 * (taps / sigma) ** 2)
    edges = (power[:, :reach].flip(-1), power, power[:, -reach:].flip(-1))  # as scipy's "reflect"
    smooth = nn.functional.conv1d(
        torch.cat(edges, -1)[:, None], (kernel / kernel.sum())[None, None]
    )
    level = (10 * torch.log10(smooth[:, 0] + 1e-12)).double().cpu().numpy()
    writing = torch.from_numpy(np.stack([pen_down(row) for row in level])).to(x.device)
    return torch.where(writing[:, None], x, x.clamp(max=0))


def recording_features(
    audio: torch.Tensor,
    frames: int | None = None,
    rng: torch.Generator | None = None,
    gate: bool = False,
) -> torch.Tensor:
    """Features of one real recording, (samples,) to (BANDS, frames).

    Real clips can open with digital silence, which is far quieter than any room. Those parts are
    dropped. If `frames` is given, short clips are then lengthened on both sides with their own
    quiet moments, and long ones are cut.
    """
    chunks = audio[: len(audio) // HOP * HOP].view(-1, HOP)
    audible = chunks.abs().amax(1) > 1e-4
    kept = chunks[audible].flatten()
    x = features(kept[None])[0]
    if gate:
        level = loudness(kept.double().cpu().numpy(), x.shape[1], FRAME_RATE)
        writing = torch.from_numpy(pen_down(level)).to(x.device)
        x[:, ~writing] = x[:, ~writing].clamp(max=0)
    missing = 0 if frames is None else frames - x.shape[1]
    if missing <= 0:
        return x[:, :frames]
    calm = x.mean(0).argsort()[: max(10, x.shape[1] // 5)]
    filler = x[:, calm[torch.randint(len(calm), (missing,), generator=rng, device=x.device)]]
    before = missing // 2
    return torch.cat([filler[:, :before], x, filler[:, before:]], dim=1)
