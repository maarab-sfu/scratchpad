import numpy as np
import pytest
import torch

from scratchpad.features import BANDS, band_filters, features, recording_features, spectrogram
from scratchpad.movement import COLUMNS, LAND, LIFT, SPEED, TOUCH, letter_movement, place, steady
from scratchpad.pens import PenLetter
from scratchpad.sound import (
    BINS,
    HOP,
    octaves,
    points_to_bins,
    power,
    random_settings,
    render,
    waver,
)


def line(start, end, points=40):
    return np.linspace(start, end, points)


def movement(speeds, frames=400):
    """One stroke per sample, at constant speed, in the middle of the window."""
    m = torch.zeros(len(speeds), frames, COLUMNS)
    m[:, 100:300, TOUCH] = 1
    m[:, 100:300, SPEED] = torch.tensor(speeds)[:, None]
    return m


def test_a_letter_has_one_landing_and_one_lift_per_stroke():
    t = PenLetter("t", "w", "train", (line([0, 0], [0, 10]), line([-3, 3], [3, 3])))
    m = letter_movement(t, np.random.default_rng(0))
    assert m[:, LAND].sum() == m[:, LIFT].sum() == 2
    assert (m[m[:, TOUCH] == 0, SPEED] == 0).all()  # no friction in the air


def test_pen_speed_is_physical():
    # 40 points at 100 per second is 0.4 s, so 10 mm is written at about 25 mm/s.
    letter = PenLetter("l", "w", "train", (line([0, 0], [0, 10]),))
    speed = letter_movement(letter, np.random.default_rng(0))[:, SPEED]
    assert np.median(speed) == pytest.approx(25, rel=0.05)
    faster = letter_movement(letter, np.random.default_rng(0), tempo=2)
    assert np.median(faster[:, SPEED]) == pytest.approx(50, rel=0.05)
    assert len(faster) == pytest.approx(len(speed) / 2, abs=1)


def test_steady_keeps_the_rhythm_but_not_the_speed_changes():
    speeding_up = np.c_[np.zeros(40), np.linspace(0, 1, 40) ** 2 * 10]
    letter = PenLetter("x", "w", "train", (speeding_up, line([5, 0], [0, 10])))
    m = letter_movement(letter, np.random.default_rng(0))
    flat = steady(m)
    np.testing.assert_array_equal(flat[:, [TOUCH, LAND, LIFT]], m[:, [TOUCH, LAND, LIFT]])
    first = slice(0, np.flatnonzero(m[:, LIFT])[0] + 1)
    assert m[first, SPEED].std() > 5
    assert flat[first, SPEED].std() < 1e-3


def test_placing_keeps_the_whole_movement():
    m = np.ones((50, COLUMNS), np.float32)
    assert place(m, 200, np.random.default_rng(0)).sum() == m.sum()
    assert place(np.ones((300, COLUMNS)), 200, np.random.default_rng(0)).shape == (200, COLUMNS)


def clean_settings(batch, rng):
    """Random conditions, but without anything that could confuse a measurement of loudness."""
    settings = random_settings(batch, rng)
    settings.tap[:] = settings.echo_level[:] = -90
    settings.clarity[:] = 90
    settings.grain[:] = settings.brightening[:] = settings.flutter[:] = settings.shimmer[:] = 0
    return settings


def test_writing_is_much_louder_than_pauses():
    rng = torch.Generator().manual_seed(0)
    audio = render(movement([30.0, 60.0]), clean_settings(2, rng), rng)
    assert audio.shape == (2, 400 * HOP)
    assert torch.isfinite(audio).all()
    for sample in audio:
        assert sample[150 * HOP : 250 * HOP].std() > 100 * sample[: 80 * HOP].std()


def test_loudness_follows_speed():
    rng = torch.Generator().manual_seed(0)
    settings = clean_settings(8, rng)
    m = movement([20.0] * 8)
    m[:, 200:300, SPEED] = 80.0  # the second half of the stroke is four times as fast
    audio = render(m, settings, rng)
    slow, fast = audio[:, 110 * HOP : 190 * HOP].std(1), audio[:, 210 * HOP : 290 * HOP].std(1)
    torch.testing.assert_close(fast / slow, 4**settings.loudness_power, rtol=0.15, atol=0)


def test_landing_is_silent_or_a_dull_thud():
    tap = random_settings(2000, torch.Generator().manual_seed(0)).tap
    heard = tap.amax(1) > -60
    assert 0.45 < heard.float().mean() < 0.55
    f = octaves()
    low, high = tap[heard][:, (f > -1) & (f < 0)].mean(1), tap[heard][:, f > 2].mean(1)
    assert (low > high).float().mean() > 0.95


def test_wavering_has_a_spread_of_one_and_lasts_as_long_as_asked():
    w = waver(50, 4000, torch.tensor([0.04, 0.12]), torch.Generator().manual_seed(0))
    assert w.shape == (2, 50, 4000)
    torch.testing.assert_close(w.flatten(1).std(1), torch.ones(2), atol=0.05, rtol=0)
    short, long = (w[..., 12:] * w[..., :-12]).mean((1, 2))  # compared with 60 ms later
    assert abs(short) < 0.1
    assert long > 0.5


def test_wavering_changes_the_loudness_of_friction():
    settings = clean_settings(1, torch.Generator().manual_seed(0))
    settings.clarity[:] = 200  # no background at all
    m = movement([40.0])
    steady_pen, louder = power(m, settings), power(m, settings, torch.full((1, 1, 400), 3.0))
    change = 10 * torch.log10(louder / steady_pen)[..., 200]
    torch.testing.assert_close(change, torch.full_like(change, 3.0), atol=0.01, rtol=0)


def test_every_band_hears_something():
    filters = band_filters()
    assert filters.shape[0] == BANDS
    torch.testing.assert_close(filters.sum(1), torch.ones(BANDS))


def test_features_ignore_volume_and_tone_colour():
    rng = torch.Generator().manual_seed(1)
    settings = random_settings(1, rng)
    settings.cutoff[:] = 9  # compression leaves digital silence, which has no level to speak of
    audio = render(movement([40.0]), settings, rng)
    plain = features(audio)
    assert torch.allclose(features(audio * 0.01), plain, atol=0.02)
    assert spectrogram(audio).shape == plain.shape == (1, BANDS, 400)


def test_writing_stands_out_in_every_sample():
    rng = torch.Generator().manual_seed(0)
    settings = random_settings(64, rng)
    settings.tap[:] = settings.echo_level[:] = -90
    level = 10 * torch.log10(power(movement([40.0] * 64), settings))
    stands_out = (level[..., 200] - level[..., 10]).amax(1)  # during the stroke and before it
    assert (stands_out > settings.clarity - 0.1).all()


def test_interpolating_to_bins_keeps_a_flat_spectrum_flat():
    torch.testing.assert_close(points_to_bins().sum(1), torch.ones(BINS))


def test_digital_silence_is_ignored_in_real_recordings():
    rng = torch.Generator().manual_seed(2)
    settings = random_settings(1, rng)
    settings.clarity[:] = 25
    audio = render(movement([40.0]), settings, rng)[0]
    padded = torch.cat([torch.zeros(60 * HOP), audio])
    a = recording_features(audio, 800, torch.Generator().manual_seed(0))
    b = recording_features(padded, 800, torch.Generator().manual_seed(0))
    assert a.shape == b.shape == (BANDS, 800)
    torch.testing.assert_close(a, b, atol=0.15, rtol=0)
