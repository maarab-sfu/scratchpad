"""Pen movements: 60 writers from UJI Pen Characters v2, and one writer with pen force from UCI.

UJI's notes say no timing was recorded. But its points were captured at a steady rate, so the gap
between neighbouring points shows how fast the pen was moving. experiments/uji_timing.py has the
evidence. Only the time between strokes, when the pen is in the air, is really missing.
"""

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

DATA = Path("data")
UJI_RATE = 100.0  # points per second. The exact rate is unknown; see experiments/uji_timing.py
UCI_RATE = 200.0  # points per second, stated in the dataset's notes
UJI_LINE = 12.8  # mm from the top of UJI's boxes to the line people wrote on, where letters end


@dataclass(frozen=True)
class PenLetter:
    text: str
    writer: str
    split: str  # "train" or "test"; no writer is in both
    # x, y in millimetres, one row per 1/UJI_RATE seconds. The writing line is at y = 0.
    strokes: tuple[np.ndarray, ...]


def parse_uji(text: str) -> list[PenLetter]:
    """Read the ujipenchars2.txt format. Units change part-way through the file."""
    units_per_mm, samples, header, strokes = None, [], None, []

    def finish():
        if header is not None:
            label, session = header
            who = session.rsplit("-", 1)[0]
            split = "train" if who.startswith("trn") else "test"
            samples.append(PenLetter(label, who, split, tuple(strokes)))

    for line in text.splitlines():
        if unit := re.search(r"(\d+) units per millimetre", line):
            units_per_mm = float(unit[1])
        elif line.startswith("WORD"):
            finish()
            _, label, session = line.split()
            header, strokes = (label, session), []
        elif line.lstrip().startswith("POINTS"):
            points = np.array(line.split("#")[1].split(), float).reshape(-1, 2)
            strokes.append(points / units_per_mm - [0, UJI_LINE])
    finish()
    return samples


def load_uji(path: Path = DATA / "uji.zip", only_letters: bool = True) -> list[PenLetter]:
    with zipfile.ZipFile(path) as archive:
        samples = parse_uji(archive.read("ujipenchars2.txt").decode("utf-8"))
    return [s for s in samples if re.fullmatch("[A-Za-z]", s.text)] if only_letters else samples


def load_uci(path: Path = DATA / "uci.zip") -> list[tuple[str, np.ndarray]]:
    """(letter, array of x-speed, y-speed and force change) for each sample, at UCI_RATE."""
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".mat"))
        mat = loadmat(io.BytesIO(archive.read(name)), squeeze_me=True, struct_as_record=False)
    keys = [str(k) for k in np.atleast_1d(mat["consts"].key)]
    labels = np.atleast_1d(mat["consts"].charlabels).astype(int)
    samples = []
    for label, raw in zip(labels, mat["mixout"], strict=True):
        track = np.asarray(raw).T
        moving = np.flatnonzero(np.hypot(track[:, 0], track[:, 1]) > 1e-3)
        samples.append((keys[label - 1], track[moving[0] : moving[-1] + 1]))
    return samples
