"""Draw real and synthetic sound of the same pen movement, as the model sees them.

The movement comes from the benchmark's videos of capitals (see track_pen.py). The synthetic sound
borrows the spectrum of the pen and room from the real recording, so only the simulator differs.

Run `python experiments/track_pen.py` first. Writes docs/img/real_vs_synthetic_light.png and
_dark.png, one for each GitHub theme.
"""

from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from real_movement import imitate, load_letters

from scratchpad.features import HIGHEST, LOWEST, features
from scratchpad.movement import FRAME_RATE, TOUCH
from scratchpad.sound import HOP

LETTERS = [("standard", "K"), ("standard", "M"), ("cursive", "O"), ("cursive", "B")]
LETTERS += [("retrace", "M"), ("retrace", "K")]
SECONDS = 2.6
TYPICAL = {"loudness_power": 0.6, "flutter": 2.5, "shimmer": 3.0, "lasting": 0.08}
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


def window(picture: np.ndarray, touch: np.ndarray) -> np.ndarray:
    """SECONDS of the picture, centred on the writing."""
    frames = round(SECONDS * FRAME_RATE)
    down = np.flatnonzero(touch)
    start = max(0, (down[0] + down[-1]) // 2 - frames // 2)
    part = picture[:, start : start + frames]
    return np.pad(part, ((0, 0), (0, frames - part.shape[1])), constant_values=np.nan)


def main() -> None:
    found = {(x.style, x.text): x for x in load_letters()}
    letters = [found[key] for key in LETTERS]
    rows = {"Real pen": [], "Simulated": []}
    for x, sound in zip(letters, imitate(letters, **TYPICAL), strict=True):
        for name, audio in (("Real pen", x.audio), ("Simulated", sound)):
            audio = np.ascontiguousarray(audio[: len(x.movement) * HOP], np.float32)
            picture = features(torch.from_numpy(audio)[None])[0].numpy()
            rows[name].append(window(picture, x.movement[: picture.shape[1], TOUCH]))

    Path("docs/img").mkdir(parents=True, exist_ok=True)
    for theme, (surface, ink, faint, ramp) in THEMES.items():
        colours = LinearSegmentedColormap.from_list("loudness", ramp)
        colours.set_bad(surface)
        figure, axes = plt.subplots(2, len(letters), figsize=(11, 4.3), facecolor=surface)
        for row, (name, pictures) in enumerate(rows.items()):
            line = axes[row]
            for x, picture, axis in zip(letters, pictures, line, strict=True):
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
                    axis.set_title(x.text, color=ink, fontsize=15, fontweight="bold", pad=18)
                    axis.text(
                        0.5, 1.04, x.style, transform=axis.transAxes, ha="center",
                        color=faint, fontsize=9,
                    )  # fmt: skip
            line[0].set_ylabel(name, color=ink, fontsize=11, labelpad=10)
        pitch = f"pitch runs from {LOWEST:.0f} Hz (bottom) to {HIGHEST / 1000:.0f} kHz (top)"
        loud = "darker" if theme == "light" else "brighter"
        note = f"seconds  ·  {pitch}  ·  {loud} is louder"
        figure.text(0.5, 0.015, note, ha="center", color=faint, fontsize=9)
        figure.subplots_adjust(
            left=0.05, right=0.99, top=0.85, bottom=0.13, wspace=0.07, hspace=0.12
        )
        figure.savefig(f"docs/img/real_vs_synthetic_{theme}.png", dpi=130, facecolor=surface)
        plt.close(figure)


if __name__ == "__main__":
    main()
