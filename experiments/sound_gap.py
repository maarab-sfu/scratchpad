"""Which part of real pen sound does the model fail to understand?

The model hears much less in real capitals than in synthetic sound made from the same tracked
movement (experiments/real_movement.py). This rebuilds each real recording step by step, keeping
less of it each time, and asks how much the model hears in each version:

- real: the recording itself
- vocoded: only its loudness in each frequency band and frame, at the simulator's frequency detail,
  filled with fresh noise the way the simulator makes sound
- vocoded, blurred: the same, also blurred over 40 ms
- synthetic: only the movement, through the simulator

If vocoded sounds as good to the model as synthetic, the trouble is in fine detail that the
simulator doesn't make: clicks, squeaks, room noise. If it is as bad as real, the trouble is in the
loudness itself. Three more versions then ask which part of it: quiet gaps turns down the sound
between strokes, flat strokes holds the loudness within each stroke at its median, and both does
both.

Uses only capitals, which are for tuning. Run from the project root:
`python experiments/sound_gap.py --name <model> <model> ...`. Writes results/sound_gap.json.
"""

import argparse
import json
import string
from pathlib import Path

import numpy as np
import torch
from real_movement import load_letters, where_is_the_gap
from scipy.ndimage import gaussian_filter1d

from scratchpad.benchmark import STYLES
from scratchpad.evaluate_words import bits_per_letter, hear, load_model
from scratchpad.movement import TOUCH
from scratchpad.sound import FFT, FRAME_RATE, HOP, points_to_bins
from scratchpad.wordlist import WordTree

ROUNDS = 5  # fresh noise each round


def vocode(
    audio: np.ndarray,
    rng: torch.Generator,
    blur: float = 0.0,
    down: np.ndarray | None = None,
    quiet_gaps: bool = False,
    flat_strokes: bool = False,
) -> np.ndarray:
    """Keep the loudness in each band and frame, replace everything else with noise.

    `down` says in which frames the pen touches the paper. With it, the gaps between strokes can be
    made quiet, and the loudness within strokes held at its median.
    """
    x = torch.from_numpy(audio).float()
    window = torch.hann_window(FFT)
    power = torch.stft(x, FFT, HOP, window=window, return_complex=True).abs() ** 2
    spread = points_to_bins()  # (BINS, POINTS): how the simulator fills in its frequency detail
    average = (spread / spread.sum(0, keepdim=True).clamp(min=1e-8)).T  # (POINTS, BINS)
    gain = spread @ (average @ power)
    if down is not None:
        touch = torch.from_numpy(np.r_[down, down[-1:]].astype(bool))[: gain.shape[1]]
        touch = torch.cat([touch, touch[-1:].expand(gain.shape[1] - len(touch))])
        if flat_strokes and touch.any():
            gain[:, touch] = gain[:, touch].median(1, keepdim=True).values
        if quiet_gaps:
            gain[:, ~touch] *= 1e-3
    if blur:
        gain = torch.from_numpy(gaussian_filter1d(gain.numpy(), blur * FRAME_RATE, axis=1))
    noise = torch.randn(len(x), generator=rng)
    spectrum = torch.stft(noise, FFT, HOP, window=window, return_complex=True)
    out = torch.istft(spectrum * gain.sqrt(), FFT, HOP, window=window, length=len(x))
    return (out / out.abs().max().clamp(min=1e-8)).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", nargs="+", required=True)
    args = parser.parse_args()
    letters = load_letters()
    capitals = string.ascii_uppercase
    models = [load_model(name) for name in args.name]
    tree = WordTree(list(capitals), "cuda")
    truth = torch.tensor([capitals.index(x.text) for x in letters], device="cuda")
    rng = torch.Generator().manual_seed(0)

    heard = {
        "real": [hear(models, (x.audio for x in letters), tree, capitals, gate=False)],
        "real, gated": [hear(models, (x.audio for x in letters), tree, capitals)],
    }
    versions = {
        "vocoded": {},
        "vocoded, blurred": {"blur": 0.04},
        "vocoded, quiet gaps": {"quiet_gaps": True},
        "vocoded, flat strokes": {"flat_strokes": True},
        "vocoded, both": {"quiet_gaps": True, "flat_strokes": True},
    }
    for name, how in versions.items():
        heard[name] = [
            hear(
                models,
                (vocode(x.audio, rng, down=x.movement[:, TOUCH] > 0, **how) for x in letters),
                tree,
                capitals,
                gate=False,
            )
            for _ in range(ROUNDS)
        ]
    out = {"models": args.name}
    for style in ("all", *STYLES):
        pick = torch.tensor([style in ("all", x.style) for x in letters], device="cuda")
        out[style] = {"letters": int(pick.sum())} | {
            name: round(
                bits_per_letter(
                    torch.cat([s[pick] for s in scores]), truth[pick].repeat(len(scores))
                )
                .mean()
                .item(),
                2,
            )
            for name, scores in heard.items()
        }
    synthetic = where_is_the_gap(letters, args.name)
    for style, row in synthetic.items():
        out[style]["synthetic"] = row["synthetic sound"]
    print(json.dumps(out, indent=1))
    Path("results/sound_gap.json").write_text(json.dumps(out, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
