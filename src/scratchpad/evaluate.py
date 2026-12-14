"""Test a trained letter model on real recordings from the Unwritten Benchmark.

Run with `python -m scratchpad.evaluate --name rough`. By default this uses only capital letters,
which are for tuning. The words that make up the test are all lowercase, so they stay untouched.
"""

import argparse
import json
import string
from math import comb
from pathlib import Path

import torch

from scratchpad.benchmark import ROOT, STYLES, load_audio, recordings
from scratchpad.features import recording_features
from scratchpad.model import INDEX, LETTERS, LetterNet, only
from scratchpad.sound import RATE


def load_model(name: str, device: str = "cuda") -> LetterNet:
    saved = torch.load(Path("runs") / name / "model.pt", map_location=device, weights_only=True)
    model = LetterNet().to(device)
    model.load_state_dict(saved["model"])
    return model.eval()


def chance_of_at_least(right: int, total: int, options: int = 26) -> float:
    """Probability of getting this many right, or more, by guessing."""
    p = 1 / options
    return sum(comb(total, k) * p**k * (1 - p) ** (total - k) for k in range(right, total + 1))


@torch.no_grad()
def score_letters(model: LetterNet, letters: list, alphabet: str, frames: int = 800) -> dict:
    device = next(model.parameters()).device
    rng = torch.Generator().manual_seed(0)
    x = torch.stack(
        [
            recording_features(torch.from_numpy(load_audio(ROOT / r.path, RATE)), frames, rng)
            for r in letters
        ]
    ).to(device)
    ranked = only(model(x).float(), alphabet).argsort(1, descending=True).cpu()
    truth = torch.tensor([INDEX[r.text] for r in letters])
    place = (ranked == truth[:, None]).float().argmax(1) + 1  # 1 means the first guess was right
    right = int((place == 1).sum())
    return {
        "recordings": len(letters),
        "right": right,
        "expected by guessing": round(len(letters) / len(alphabet), 1),
        "chance of doing this well by guessing": float(
            f"{chance_of_at_least(right, len(letters)):.2g}"
        ),
        "top 1 (%)": round(100 * right / len(letters), 1),
        "top 5 (%)": round(100 * (place <= 5).float().mean().item(), 1),
        "right by style": {
            s: f"{sum(int(p == 1) for p, r in zip(place, letters, strict=True) if r.style == s)}"
            f" of {sum(r.style == s for r in letters)}"
            for s in STYLES
        },
        "first guesses": {
            s: " ".join(
                f"{r.text}>{LETTERS[ranked[i, 0]]}" for i, r in enumerate(letters) if r.style == s
            )
            for s in STYLES
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="rough")
    name = parser.parse_args().name
    capitals = [r for r in recordings() if r.kind == "capital"]
    results = score_letters(load_model(name), capitals, string.ascii_uppercase)
    (Path("runs") / name / "real_capitals.json").write_text(
        json.dumps(results, indent=2) + "\n", "utf-8"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
