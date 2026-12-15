"""Follow the pen tip in the benchmark's videos of capital letters.

The benchmark's letter files are videos, so for capitals both the movement of a real pen and its
sound are known. That makes it possible to check the simulator against real people, see
real_movement.py. Only capitals are opened. They are for tuning; the test uses lowercase letters.

Run with `python experiments/track_pen.py`. Takes about 8 minutes and writes data/pen_tracks.npz.
"""

import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scratchpad.benchmark import ROOT, Recording, recordings

TRACKS = Path("data/pen_tracks.npz")
WIDTH, HEIGHT = 270, 480  # the videos are four times as large
RATE = 60  # frames per second. Most videos have 30, so there every second step is zero
HALF = 14  # half the size of the picture of the pen tip that is followed, in pixels
REACH = 16  # furthest the tip can move in one frame, in pixels

# The pen tip in the first frame of some videos, marked by hand. The pen is the same in all of
# them, so these pictures of it are enough to find it in the rest.
MARKED = {
    ("standard", "A"): (91, 270),
    ("standard", "K"): (117, 367),
    ("standard", "L"): (131, 367),
    ("cursive", "B"): (82, 300),
    ("cursive", "E"): (84, 305),
    ("retrace", "A"): (62, 335),
    ("retrace", "B"): (60, 325),
    ("retrace", "E"): (75, 326),
    ("retrace", "F"): (65, 330),
}
# Checked by eye: here the pen was lost, or the picture is broken.
LOST = {("cursive", "A"), ("cursive", "F"), ("cursive", "Y"), ("standard", "A"), ("standard", "P")}


def video(path: Path) -> torch.Tensor | None:
    """Brightness of every frame, (frames, HEIGHT, WIDTH), or None if there is only sound."""
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-an", "-vf", f"fps={RATE},format=gray"]
    raw = subprocess.run([*command, "-f", "rawvideo", "-"], capture_output=True).stdout
    if not raw:
        return None
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 1920, 1080)
    bright = frames[::10].max(0) > 60  # some videos are small pictures on a black background
    rows, columns = np.flatnonzero(bright.any(1)), np.flatnonzero(bright.any(0))
    frames = frames[:, rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1].copy()
    parts = torch.from_numpy(frames)[:, None].split(16)
    small = [F.interpolate(part.float(), (HEIGHT, WIDTH), mode="area") for part in parts]
    return torch.cat(small)[:, 0] / 255


def cut_out(picture: torch.Tensor, x: float, y: float, half: int = HALF) -> torch.Tensor:
    """The square around a point, also between pixels or over the edge."""
    size = 2 * half + 1
    shape = [
        [size / WIDTH, 0, 2 * x / (WIDTH - 1) - 1],
        [0, size / HEIGHT, 2 * y / (HEIGHT - 1) - 1],
    ]
    grid = F.affine_grid(torch.tensor([shape]), (1, 1, size, size), align_corners=False)
    options = {"padding_mode": "border", "align_corners": False}
    return F.grid_sample(picture[None, None], grid, **options)[0, 0]


def likeness(picture: torch.Tensor, pattern: torch.Tensor) -> torch.Tensor:
    """How much each place in a picture looks like the pattern, from -1 to 1."""
    pattern = pattern - pattern.mean()
    ones, count = torch.ones_like(pattern)[None, None], pattern.numel()
    picture = picture[None, None]
    mean = F.conv2d(picture, ones) / count
    spread = (F.conv2d(picture**2, ones) - count * mean**2).clamp(min=0.05).sqrt()
    return (F.conv2d(picture, pattern[None, None]) / spread / pattern.norm())[0, 0]


def find_tip(frame: torch.Tensor, examples: list[torch.Tensor]) -> tuple[float, float]:
    padded = F.pad(frame[None, None], [HALF] * 4, mode="replicate")[0, 0]
    best = max((likeness(padded, example) for example in examples), key=torch.max)
    y, x = divmod(int(best.argmax()), best.shape[1])
    return float(x), float(y)


def peak(scores: torch.Tensor) -> tuple[float, float]:
    """The highest point, (x, y), refined to a fraction of a pixel."""
    y, x = divmod(int(scores.argmax()), scores.shape[1])

    def refine(line, at):
        if not 0 < at < len(line) - 1:
            return float(at)
        before, top, after = line[at - 1], line[at], line[at + 1]
        return at + float((before - after) / (2 * (before - 2 * top + after)))

    return refine(scores[y], x), refine(scores[:, x], y)


def follow(frames: torch.Tensor, tip: tuple[float, float]) -> np.ndarray:
    """Position of the pen tip in every frame, (frames, 2)."""
    x, y = tip
    first = recent = cut_out(frames[0], x, y)
    path = []
    for frame in frames:
        left, top = round(x), round(y)
        area = cut_out(frame, left, top, HALF + REACH)
        dx, dy = peak(likeness(area, first) + likeness(area, recent))
        x = min(max(left + dx - REACH, 0), WIDTH - 1)
        y = min(max(top + dy - REACH, 0), HEIGHT - 1)
        recent = 0.9 * recent + 0.1 * cut_out(frame, x, y)  # the pen slowly turns in the hand
        path.append((x, y))
    return np.array(path)


def capitals() -> list[Recording]:
    return [r for r in recordings() if r.kind == "capital" and (r.style, r.text) not in LOST]


def main() -> None:
    every = {(r.style, r.text): r for r in recordings() if r.kind == "capital"}
    examples = [cut_out(video(ROOT / every[key].path)[0], x, y) for key, (x, y) in MARKED.items()]
    tracks = {}
    for r in capitals():
        frames = video(ROOT / r.path)
        if frames is not None:
            tip = MARKED.get((r.style, r.text)) or find_tip(frames[0], examples)
            tracks[f"{r.style} {r.text}"] = follow(frames, tip)
            print(r.style, r.text, len(frames), "frames", flush=True)
    np.savez(TRACKS, **tracks)
    print(f"followed the pen in {len(tracks)} of {len(every)} capitals")


if __name__ == "__main__":
    main()
