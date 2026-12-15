"""What does each part of the simulator add?

Trains the word model without one part at a time, and tests every version on the benchmark's real
capitals. Each version is trained several times with different random seeds, because luck matters
with only 67 letters. Finished runs are kept, so the script can be stopped and started again.

Takes about 11 minutes per run on a desktop GPU. Writes results/ablations.json.
"""

import json
import string
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from scratchpad.benchmark import recordings
from scratchpad.evaluate_words import (
    bits_per_letter,
    capital_words,
    hear,
    letter_audio,
    load_model,
    read_words,
)
from scratchpad.train_words import INGREDIENTS
from scratchpad.wordlist import WordTree

SEEDS = (0, 1, 2)
STEPS = 4000
TRUST = 0.3
VERSIONS = {
    "everything": [],
    **{f"without {part}": ["--without", part] for part in INGREDIENTS},
    "10 writers": ["--writers", "10"],
    "20 writers": ["--writers", "20"],
}


def run_name(version: str, seed: int) -> str:
    return f"ablations/{version.replace(' ', '-')}-{seed}"


def measure(name: str) -> dict:
    """Bits heard in each real capital, and the score on words joined from them."""
    cache = Path("runs") / name / "capitals.json"
    if not cache.exists():
        model, alphabet = load_model(name), string.ascii_uppercase
        letters = [r for r in recordings() if r.kind == "capital"]
        tree = WordTree(list(alphabet), "cuda")
        # Ungated, as when results/ablations.json was made.
        scores = hear([model], (letter_audio(r.path) for r in letters), tree, alphabet, gate=False)
        truth = torch.tensor([alphabet.index(r.text) for r in letters], device=scores.device)
        words = read_words([model], capital_words(), alphabet, {"length known": [(TRUST, 0)]})
        out = {
            "bits": bits_per_letter(scores, truth).tolist(),
            "right": int((scores.argmax(1) == truth).sum()),
            "words": words["length known"][0]["OLA"],
        }
        cache.write_text(json.dumps(out), "utf-8")
    return json.loads(cache.read_text("utf-8"))


def interval(values: np.ndarray) -> list[float]:
    """95% interval for the mean over letters, from resampling the recordings."""
    picks = np.random.default_rng(0).integers(len(values), size=(10_000, len(values)))
    return [round(float(x), 2) for x in np.quantile(values[picks].mean(1), (0.025, 0.975))]


def main() -> None:
    table, reference = {}, None
    for version, flags in VERSIONS.items():
        runs = []
        for seed in SEEDS:
            name = run_name(version, seed)
            if not (Path("runs") / name / "results.json").exists():
                command = [sys.executable, "-m", "scratchpad.train_words", "--name", name]
                command += ["--seed", str(seed), "--steps", str(STEPS), *flags]
                subprocess.run(command, check=True)
            runs.append(measure(name))
        bits = np.mean([r["bits"] for r in runs], axis=0)  # per letter, averaged over the seeds
        reference = bits if reference is None else reference
        table[version] = {
            "bits heard per letter": round(float(bits.mean()), 2),
            "each seed": [round(float(np.mean(r["bits"])), 2) for r in runs],
            "change from everything": round(float((bits - reference).mean()), 2),
            "95% interval of the change": interval(bits - reference),
            "letters right of 67": [r["right"] for r in runs],
            "words joined from capitals (OLA %)": [r["words"] for r in runs],
        }
        print(version, json.dumps(table[version]), flush=True)
        Path("results/ablations.json").write_text(
            json.dumps(
                {
                    "note": f"Word models, {STEPS} steps, tested on the benchmark's real capitals. "
                    "Guessing hears 0 bits and gets 2.6 letters right. 4.7 bits is perfect.",
                    "parts": INGREDIENTS,
                    "versions": table,
                },
                indent=2,
            )
            + "\n",
            "utf-8",
        )


if __name__ == "__main__":
    main()
