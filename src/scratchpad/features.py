"""What the model sees: a spectrogram with level and tone colour evened out.

Every frequency band is rescaled by its own quiet and loud levels. That removes most of what differs
between pens, desks and microphones, and keeps the rhythm of the writing.
"""

import torch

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


def recording_features(
    audio: torch.Tensor, frames: int | None = None, rng: torch.Generator | None = None
) -> torch.Tensor:
    """Features of one real recording, (samples,) to (BANDS, frames).

    Real clips can open with digital silence, which is far quieter than any room. Those parts are
    dropped. If `frames` is given, short clips are then lengthened on both sides with their own
    quiet moments, and long ones are cut.
    """
    chunks = audio[: len(audio) // HOP * HOP].view(-1, HOP)
    audible = chunks.abs().amax(1) > 1e-4
    x = features(chunks[audible].flatten()[None])[0]
    missing = 0 if frames is None else frames - x.shape[1]
    if missing <= 0:
        return x[:, :frames]
    calm = x.mean(0).argsort()[: max(10, x.shape[1] // 5)]
    filler = x[:, calm[torch.randint(len(calm), (missing,), generator=rng, device=x.device)]]
    before = missing // 2
    return torch.cat([filler[:, :before], x, filler[:, before:]], dim=1)
