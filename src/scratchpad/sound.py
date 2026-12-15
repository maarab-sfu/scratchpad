"""Turn pen movements into the sound of a pen on paper.

Friction is modelled as noise whose loudness and brightness follow the speed of the pen, as in the
listening experiments of Thoret et al. (2014). On top of that, it wavers the way real pens do.
Landing and lifting can add short, dull taps. Between strokes, the hand can brush the paper as it
carries the pen to the next one. A faint echo and background noise complete the recording.

Everything the simulator can't know, such as the pen, paper, desk and microphone, is drawn at
random for every sample. The model then has to rely on what stays the same: the movement.
"""

import math
from dataclasses import dataclass

import torch

from scratchpad.movement import COS, FRAME_RATE, LAND, LIFT, PRESS, SIN, SPEED, TOUCH

RATE = 32_000  # samples per second
HOP = RATE // FRAME_RATE  # one frame of movement per step of the spectrogram
FFT = 512
BINS = FFT // 2 + 1
REFERENCE_SPEED = 50.0  # mm/s, a typical writing speed

# The physics is worked out at a few frequencies, evenly spaced in octaves from 1 kHz, and then
# interpolated to every spectrogram bin. Nothing in it changes faster than that with frequency.
POINTS = 48
LOWEST_OCTAVE, HIGHEST_OCTAVE = -5.0, 4.0  # 31 Hz to 16 kHz


@dataclass
class Settings:
    """Random recording conditions for a batch. Loudness values are in dB."""

    friction: torch.Tensor  # (batch, POINTS) spectrum of friction at the reference speed
    tap: torch.Tensor  # (batch, POINTS) spectrum of the pen landing
    background: torch.Tensor  # (batch, POINTS) spectrum of the room and the microphone
    clarity: torch.Tensor  # (batch,) how far writing stands out, in its clearest frequency
    cutoff: torch.Tensor  # (batch,) octave above which compression has removed the background
    loudness_power: torch.Tensor  # (batch,) friction amplitude grows as speed ** this
    brightening: torch.Tensor  # (batch,) octaves the spectrum shifts up per doubling of speed
    grain: torch.Tensor  # (batch,) how much friction depends on direction, 0 to 1
    grain_angle: torch.Tensor  # (batch,) direction in which friction is strongest
    flutter: torch.Tensor  # (batch,) changes in loudness that the movement doesn't explain
    shimmer: torch.Tensor  # (batch,) the same for tone colour, in narrow bands of frequency
    lasting: torch.Tensor  # (batch,) seconds that each of these changes lasts
    tap_decay: torch.Tensor  # (batch,) seconds for a tap to fade by 60 dB
    lift_level: torch.Tensor  # (batch,) loudness of lifting compared with landing
    echo_level: torch.Tensor  # (batch,)
    echo_decay: torch.Tensor  # (batch,) seconds for the echo to fade by 60 dB
    hand: (
        torch.Tensor
    )  # (batch,) loudness of the hand between strokes, against the pen; -200 is none
    hand_tilt: torch.Tensor  # (batch,) dB per octave above 1 kHz: a hand sounds duller than a pen


def octaves(device=None) -> torch.Tensor:
    """The frequencies used for the physics, in octaves above 1 kHz."""
    return torch.linspace(LOWEST_OCTAVE, HIGHEST_OCTAVE, POINTS, device=device)


def points_to_bins(device=None) -> torch.Tensor:
    """(BINS, POINTS) matrix that interpolates from the physics frequencies to the spectrogram."""
    hertz = torch.arange(BINS, device=device) * RATE / FFT
    position = torch.log2(hertz.clamp(min=1) / 1000) - LOWEST_OCTAVE
    position = position / (HIGHEST_OCTAVE - LOWEST_OCTAVE) * (POINTS - 1)
    position = position.clamp(0, POINTS - 1)
    return (1 - (position[:, None] - torch.arange(POINTS, device=device)).abs()).clamp(min=0)


def uniform(low: float, high: float, shape, rng: torch.Generator) -> torch.Tensor:
    return low + (high - low) * torch.rand(shape, generator=rng, device=rng.device)


def wobble(batch: int, strength: float, rng: torch.Generator, bumps: int = 6) -> torch.Tensor:
    """Smooth random bumps and dips across frequency, like those of a desk or a microphone."""
    at = octaves(rng.device)[None, None]
    centre = uniform(-4.5, 4.0, (batch, bumps, 1), rng)
    width = uniform(0.3, 1.5, (batch, bumps, 1), rng)
    height = strength * torch.randn((batch, bumps, 1), generator=rng, device=rng.device)
    return (height * torch.exp(-0.5 * ((at - centre) / width) ** 2)).sum(1)


def random_settings(batch: int, rng: torch.Generator) -> Settings:
    """Recording conditions drawn from broad ranges.

    The tilts and the clarity cover most of what texture.py measures in 287 real pen clips. Taps,
    flutter, shimmer and how loudness follows speed are centred on what
    experiments/real_movement.py finds in real capitals with known movement.
    """
    f = octaves(rng.device)[None]
    one = (batch, 1)
    friction = uniform(-9, 4, one, rng) * f.clamp(min=-1) + wobble(batch, 5, rng)
    friction = friction - friction.amax(1, keepdim=True)
    # A dull thud: at 3 kHz rarely louder than the writing, below 1 kHz often much louder. Half of
    # all people put the pen down without a sound.
    thud = uniform(4, 16, one, rng) * (1.5 - torch.maximum(f, uniform(-2.5, 0, one, rng)))
    tap = uniform(-25, 5, one, rng) + thud + wobble(batch, 4, rng)
    tap = tap - 200 * (torch.rand(one, generator=rng, device=rng.device) < 0.5)
    background = -uniform(1, 10, one, rng) * f + wobble(batch, 4, rng)
    compressed = torch.rand(batch, generator=rng, device=rng.device) < 0.15
    return Settings(
        friction=friction,
        tap=tap,
        background=background,
        clarity=uniform(8, 45, (batch,), rng),
        cutoff=torch.where(compressed, uniform(3.0, 4.0, (batch,), rng), HIGHEST_OCTAVE + 1),
        loudness_power=uniform(0.1, 1.1, (batch,), rng),
        brightening=uniform(0.0, 0.6, (batch,), rng),
        grain=uniform(0.0, 0.5, (batch,), rng),
        grain_angle=uniform(0, 2 * torch.pi, (batch,), rng),
        flutter=uniform(0, 5, (batch,), rng),
        shimmer=uniform(0, 6, (batch,), rng),
        lasting=uniform(0.04, 0.12, (batch,), rng),
        tap_decay=uniform(0.03, 0.2, (batch,), rng),
        lift_level=uniform(-40, -10, (batch,), rng),
        echo_level=uniform(-35, -12, (batch,), rng),
        echo_decay=uniform(0.1, 0.5, (batch,), rng),
        hand=torch.full((batch,), -200.0, device=rng.device),  # off unless asked for: see with_hand
        hand_tilt=torch.zeros(batch, device=rng.device),
    )


def with_hand(s: Settings, rng: torch.Generator) -> Settings:
    """Let the hand be heard between strokes, as it is in most real capitals.

    In the benchmark's capitals, the gaps between strokes are 12 to 20 dB quieter than the strokes,
    and louder when the pen moves faster through the air (experiments/sound_gap.py). Some people
    lift their hand clear of the paper, so a quarter of samples have none.
    """
    batch = len(s.hand)
    heard = torch.rand(batch, generator=rng, device=rng.device) < 0.75
    s.hand = torch.where(heard, uniform(-35, -8, (batch,), rng), -200.0)
    s.hand_tilt = uniform(-6, 0, (batch,), rng)
    return s


def in_the_air(movement: torch.Tensor) -> torch.Tensor:
    """How fast the hand moves between strokes, (batch, frames), 1 at its fastest.

    The pen's speed in the air isn't known, so it follows the usual bell shape of a quick reaching
    movement (minimum jerk): still at the lift, fastest halfway, still again at the landing.
    """
    frames = movement.shape[1]
    index = torch.arange(frames, device=movement.device).expand(movement.shape[0], -1)
    never = torch.full_like(index, -1)
    lifted = torch.where(movement[..., LIFT] > 0, index, never).cummax(1).values
    lands = torch.where(movement[..., LAND] > 0, index, never + frames + 1).flip(1)
    landing = (-(-lands).cummax(1).values).flip(1)
    between = (lifted >= 0) & (landing < frames) & (movement[..., TOUCH] == 0)
    share = ((index - lifted) / (landing - lifted).clamp(min=1)).clamp(0, 1)
    return 16 * share**2 * (1 - share) ** 2 * between


def fading(events: torch.Tensor, seconds: torch.Tensor) -> torch.Tensor:
    """Spread each event forward in time, fading by 60 dB over `seconds`. Works per sample."""
    frames = events.shape[-1]
    time = torch.arange(frames, device=events.device) / FRAME_RATE
    kernel = 10 ** (-6 * time[None] / seconds[:, None])
    size = 2 * frames
    spread = torch.fft.rfft(events, size) * torch.fft.rfft(kernel, size)[:, None]
    return torch.fft.irfft(spread, size)[..., :frames].clamp(min=0)


def waver(points: int, frames: int, lasting: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Random ups and downs with a spread of 1, (batch, points, frames).

    `lasting` is the time from one level to the next, for each sample in the batch.
    """
    position = torch.arange(frames, device=lasting.device) / (lasting * FRAME_RATE)[:, None]
    count = int(position.max()) + 2
    levels = torch.randn((len(lasting), points, count), generator=rng, device=lasting.device)
    below = position.long()[:, None].expand(-1, points, -1)
    share = position[:, None] - below
    between = levels.gather(2, below) * (1 - share) + levels.gather(2, below + 1) * share
    return 1.5**0.5 * between  # halfway between two random levels, there is less variation


def power(movement: torch.Tensor, s: Settings, uneven: torch.Tensor | float = 0.0) -> torch.Tensor:
    """Expected sound power at each (batch, point, frame), before the randomness of noise.

    `uneven` is added to the level of the friction, in dB.
    """
    speed = movement[..., SPEED] * movement[..., TOUCH]
    doublings = torch.log2(speed.clamp(min=0.5) / REFERENCE_SPEED)

    # Moving faster shifts the spectrum up: read its level from a little further down.
    per_octave = (POINTS - 1) / (HIGHEST_OCTAVE - LOWEST_OCTAVE)
    shift = s.brightening[:, None] * doublings * per_octave
    position = torch.arange(POINTS, device=movement.device)[None, :, None] - shift[:, None]
    position = position.clamp(0, POINTS - 1.001)
    below = position.long()
    share = position - below
    friction = s.friction.gather(1, below.flatten(1)).view_as(share) * (1 - share)
    friction = friction + s.friction.gather(1, (below + 1).flatten(1)).view_as(share) * share

    direction = movement[..., COS] * torch.cos(s.grain_angle)[:, None]
    direction = direction + movement[..., SIN] * torch.sin(s.grain_angle)[:, None]
    loudness = 20 * torch.log10(1 + s.grain[:, None] * direction) + movement[..., PRESS]
    loudness = loudness + 20 * math.log10(2) * s.loudness_power[:, None] * doublings
    moving = speed > 0.5
    out = 10 ** ((friction + loudness[:, None] + uneven) / 10) * moving[:, None]

    # Set the background so that the average writing stands out by `clarity` in its clearest
    # frequency. Below 500 Hz doesn't count, because rumble usually hides the pen there.
    f = octaves(movement.device)
    average = out.sum(-1) / moving.sum(-1, keepdim=True).clamp(min=1)
    contrast = 10 * torch.log10(average.clamp(min=1e-12)) - s.background
    background = s.background + (contrast[:, f > -1].amax(1) - s.clarity)[:, None]
    background = background - 60 * (f > s.cutoff[:, None])

    if (s.hand > -150).any():
        hand = s.friction + s.hand_tilt[:, None] * f.clamp(min=0)[None] + s.hand[:, None]
        air = in_the_air(movement)
        swing = 20 * torch.log10(air.clamp(min=1e-6)) * s.loudness_power.clamp(min=0.5)[:, None]
        out = out + 10 ** ((hand[..., None] + swing[:, None]) / 10) * (air > 0)[:, None]

    hits = movement[..., LAND] + movement[..., LIFT] * 10 ** (s.lift_level[:, None] / 10)
    out = out + 10 ** (s.tap[..., None] / 10) * fading(hits[:, None], s.tap_decay)
    echo = fading(out, s.echo_decay) * (6 * math.log(10) / FRAME_RATE / s.echo_decay)[:, None, None]
    return (
        out + 10 ** (s.echo_level[:, None, None] / 10) * echo + 10 ** (background / 10)[..., None]
    )


def render(movement: torch.Tensor, s: Settings, rng: torch.Generator) -> torch.Tensor:
    """Make audio, (batch, samples), from movement, (batch, frames, columns)."""
    batch, frames, _ = movement.shape
    window = torch.hann_window(FFT, device=movement.device)
    noise = torch.randn((batch, frames * HOP), generator=rng, device=movement.device)
    spectrum = torch.stft(noise, FFT, HOP, window=window, return_complex=True)
    uneven = s.flutter[:, None, None] * waver(1, frames, s.lasting, rng)
    uneven = uneven + s.shimmer[:, None, None] * waver(POINTS, frames, s.lasting, rng)
    gain = (points_to_bins(movement.device) @ power(movement, s, uneven)).sqrt()
    gain = torch.cat([gain, gain[..., -1:]], dim=-1)  # stft returns one frame more than we have
    audio = torch.istft(spectrum * gain, FFT, HOP, window=window, length=frames * HOP)
    return audio / audio.abs().amax(1, keepdim=True).clamp(min=1e-8)
