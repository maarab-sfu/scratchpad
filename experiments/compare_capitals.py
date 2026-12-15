"""Compare versions of the simulator and of the reading on the benchmark's real capitals.

Each version is three models trained with seeds 0, 1 and 2, read with or without the gate (see
scratchpad.features). Bits heard per letter are averaged over the seeds, and each change gets a 95%
interval from resampling the 67 letters. Capitals are for tuning, so this is allowed to guide
choices.

Run from the project root after training the runs below with scratchpad.train_words:
`python experiments/compare_capitals.py`. Writes results/gate_and_hand.json.
"""

import json
import string
from pathlib import Path

import numpy as np
import torch

from scratchpad.benchmark import recordings
from scratchpad.evaluate_words import bits_per_letter, hear, letter_audio, load_model
from scratchpad.wordlist import WordTree

SEEDS = (0, 1, 2)
VERSIONS = {  # name: (runs, gate when reading)
    "final models (step 4)": ("final4k", False),
    "final models, gate when reading": ("final4k", True),
    "hand sound": ("hand4k", False),
    "hand sound, gate when reading": ("hand4k", True),
    "hand sound, gate in training and reading": ("gated4k", True),
}
CHANGES = [
    ("gate when reading", "final models (step 4)", "final models, gate when reading"),
    ("hand sound", "final models (step 4)", "hand sound"),
    ("hand sound, both gated", "final models, gate when reading", "hand sound, gate when reading"),
    (
        "gate in training too",
        "hand sound, gate when reading",
        "hand sound, gate in training and reading",
    ),
]


def interval(change: np.ndarray, rounds: int = 10_000) -> list[float]:
    rng = np.random.default_rng(0)
    means = [change[rng.integers(0, len(change), len(change))].mean() for _ in range(rounds)]
    return [round(float(x), 2) for x in np.percentile(means, [2.5, 97.5])]


def main() -> None:
    letters = [r for r in recordings() if r.kind == "capital"]
    capitals = string.ascii_uppercase
    tree = WordTree(list(capitals), "cuda")
    truth = torch.tensor([capitals.index(r.text) for r in letters], device="cuda")
    audio = [letter_audio(r.path) for r in letters]
    bits, out = {}, {"note": "Bits heard per letter on the 67 real capitals. 4.7 is perfect."}
    for name, (runs, gated) in VERSIONS.items():
        each = [
            bits_per_letter(hear([load_model(f"{runs}-{s}")], audio, tree, capitals, gated), truth)
            .cpu()
            .numpy()
            for s in SEEDS
        ]
        bits[name] = np.mean(each, axis=0)
        out[name] = {
            "runs": runs,
            "gate": gated,
            "each seed": [round(float(x.mean()), 2) for x in each],
            "mean": round(float(bits[name].mean()), 2),
        }
        print(name, out[name], flush=True)
    out["changes"] = {
        label: {
            "change": round(float((bits[after] - bits[before]).mean()), 2),
            "95% interval": interval(bits[after] - bits[before]),
        }
        for label, before, after in CHANGES
    }
    print(json.dumps(out["changes"], indent=1))
    Path("results/gate_and_hand.json").write_text(json.dumps(out, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
