"""Draw real and synthetic recordings of the same capitals, as the model sees them.

Writes docs/img/real_vs_synthetic_light.png and _dark.png, one for each GitHub theme.
"""

from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from scratchpad.benchmark import ROOT, load_audio, recordings
from scratchpad.features import HIGHEST, LOWEST, features, recording_features
from scratchpad.movement import letter_movement, place, varied
from scratchpad.pens import load_uji
from scratchpad.sound import RATE, render
from scratchpad.texture import load_library, measured_settings

LETTERS = "OTXKHE"
SECONDS = 3.0
FRAMES = int(SECONDS * 200)
THEMES = {  # surface, main text, secondary text, quiet-to-loud ramp
    "light": (
        "#ffffff",
        "#191919",
        "#666666",
        ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"],
    ),
    "dark": (
        "#191919",
        "#efefef",
        "#9c9c9c",
        ["#191919", "#0e3d7e", "#2370cd", "#6aabf1", "#cce3fd"],
    ),
}


def real(letter: str) -> np.ndarray:
    path = next(
        r.path for r in recordings() if (r.kind, r.style, r.text) == ("capital", "standard", letter)
    )
    audio = torch.from_numpy(load_audio(ROOT / path, RATE))
    return recording_features(audio, FRAMES, torch.Generator().manual_seed(0)).numpy()


def synthetic(letter: str, seed: int) -> np.ndarray:
    pick = np.random.default_rng(seed)
    samples = [s for s in load_uji() if s.text == letter and s.split == "train"]
    movement = letter_movement(varied(samples[pick.integers(len(samples))], pick), pick, tempo=0.6)
    rng = torch.Generator().manual_seed(seed)
    window = torch.from_numpy(place(movement, FRAMES, pick))[None]
    audio = render(window, measured_settings(1, rng, load_library("cpu")), rng)
    return features(audio)[0].numpy()


def main() -> None:
    rows = {
        "Real pen": [real(x) for x in LETTERS],
        "Synthetic pen": [synthetic(x, seed) for seed, x in enumerate(LETTERS)],
    }
    Path("docs/img").mkdir(parents=True, exist_ok=True)
    for theme, (surface, ink, faint, ramp) in THEMES.items():
        colours = LinearSegmentedColormap.from_list("loudness", ramp)
        figure, axes = plt.subplots(2, len(LETTERS), figsize=(11, 4.1), facecolor=surface)
        for row, (name, pictures) in enumerate(rows.items()):
            line = axes[row]
            for letter, picture, axis in zip(LETTERS, pictures, line, strict=True):
                axis.imshow(
                    picture,
                    origin="lower",
                    aspect="auto",
                    cmap=colours,
                    vmin=0.25,
                    vmax=1.05,
                    extent=(0, SECONDS, 0, 1),
                    interpolation="nearest",
                )
                axis.set_facecolor(surface)
                axis.set_yticks([])
                axis.set_xticks([0, 1, 2] if row == 1 else [])
                axis.tick_params(colors=faint, length=0, labelsize=9)
                for side, spine in axis.spines.items():
                    spine.set_visible(side == "bottom")
                    spine.set_color(faint)
                    spine.set_linewidth(0.6)
                if row == 0:
                    axis.set_title(letter, color=ink, fontsize=15, fontweight="bold", pad=8)
            line[0].set_ylabel(name, color=ink, fontsize=11, labelpad=10)
        pitch = f"pitch runs from {LOWEST:.0f} Hz (bottom) to {HIGHEST / 1000:.0f} kHz (top)"
        loud = "darker" if theme == "light" else "brighter"
        note = f"seconds  ·  {pitch}  ·  {loud} is louder"
        figure.text(0.5, 0.015, note, ha="center", color=faint, fontsize=9)
        figure.subplots_adjust(
            left=0.05, right=0.99, top=0.89, bottom=0.14, wspace=0.07, hspace=0.12
        )
        figure.savefig(f"docs/img/real_vs_synthetic_{theme}.png", dpi=130, facecolor=surface)
        plt.close(figure)


if __name__ == "__main__":
    main()
