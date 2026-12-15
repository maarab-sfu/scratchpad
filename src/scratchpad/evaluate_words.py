"""Test a trained word model on real recordings from the Unwritten Benchmark.

Run with `python -m scratchpad.evaluate_words --name words`. By default this uses only capitals, for
tuning: single letters, and words joined from them like the benchmark's stitched words. The real
test words are lowercase. They are read only with --final, which is meant for milestones and uses
the settings that worked best on the capitals.
"""

import argparse
import functools
import itertools
import json
import math
import string
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scratchpad.benchmark import ROOT, STYLES, Recording, load_audio, recordings
from scratchpad.features import recording_features
from scratchpad.metrics import clustered_ci, ordered_letter_accuracy
from scratchpad.model import BLANK, WordNet
from scratchpad.sound import RATE
from scratchpad.wordlist import WordTree, common_words

# How to combine ears and word list, see WordTree.chances. (0, 0) is guessing without listening.
TRUSTS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
BONUSES = (0, 2, 4, 6, 8, 10)
SETTINGS = {
    "length known": [(0, 0), *((trust, 0) for trust in TRUSTS)],
    "length unknown": [(0, 0), *itertools.product(TRUSTS, BONUSES)],
}


def load_model(name: str, device: str = "cuda") -> WordNet:
    saved = torch.load(Path("runs") / name / "model.pt", map_location=device, weights_only=True)
    model = WordNet(saved["hidden"]).to(device)
    model.load_state_dict(saved["model"])
    return model.eval()


@functools.cache
def letter_audio(path: str) -> np.ndarray:
    return load_audio(ROOT / path, RATE)


@torch.no_grad()
def hear(
    models: list[WordNet], clips, tree: WordTree, alphabet: str, gate: bool = True
) -> torch.Tensor:
    """Log-likelihood of every word in the tree for every clip, averaged over the models.

    `gate` quiets what is heard between strokes (see scratchpad.features). The final test of step 4
    (results/final_test.json) was run before the gate existed, without it.
    """
    device = next(models[0].parameters()).device
    heard = [[] for _ in models]
    for audio in clips:
        x = recording_features(torch.from_numpy(audio).to(device), gate=gate)[None]
        for model, steps in zip(models, heard, strict=True):
            steps.append(model(x, alphabet)[0])
    return torch.stack([score_all(steps, tree) for steps in heard]).mean(0)


def score_all(heard: list[torch.Tensor], tree: WordTree, batch: int = 64) -> torch.Tensor:
    """Score clips of different lengths together."""
    scores = []
    for start in range(0, len(heard), batch):
        part = heard[start : start + batch]
        padded = nn.utils.rnn.pad_sequence(part, batch_first=True, padding_value=float("-inf"))
        for row, steps in zip(padded, part, strict=True):
            row[len(steps) :, BLANK] = 0  # once a clip has ended, no more letters can follow
        scores.append(tree.score(padded))
    return torch.cat(scores)


def bits_per_letter(scores: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """How much listening narrows down each letter: 0 is guessing, 4.7 is sure and right.

    It is negative when the model is misled. Uses the best fixed `trust`, so only the ranking and
    the relative certainty matter.
    """
    best = torch.zeros(len(truth), device=scores.device)
    for trust in np.linspace(0.02, 1.5, 75):
        chance = (trust * scores).log_softmax(1).gather(1, truth[:, None])[:, 0]
        bits = math.log2(scores.shape[1]) + chance / math.log(2)
        best = max(best, bits, key=lambda x: x.mean().item())
    return best


def read_letters(models, letters: list[Recording], alphabet: str) -> dict:
    tree = WordTree(list(alphabet), next(models[0].parameters()).device)
    scores = hear(models, (letter_audio(r.path) for r in letters), tree, alphabet)
    truth = torch.tensor([alphabet.index(r.text) for r in letters], device=scores.device)
    place = (scores > scores.gather(1, truth[:, None])).sum(1).cpu().numpy() + 1
    return {
        "recordings": len(letters),
        "right": int((place == 1).sum()),
        "top 5": int((place <= 5).sum()),
        "bits heard per letter": round(bits_per_letter(scores, truth).mean().item(), 2),
        "right by style": {
            s: f"{sum(place[i] == 1 for i, r in enumerate(letters) if r.style == s)}"
            f" of {sum(r.style == s for r in letters)}"
            for s in STYLES
        },
    }


def capital_words(per_length: int = 60) -> list[tuple[str, str, list[str]]]:
    """(style, word, letter recordings) for common words spelled with the real capitals."""
    rng, out = np.random.default_rng(0), []
    words = [w.upper() for w in common_words()]
    for style in STYLES:
        paths = {r.text: r.path for r in recordings() if r.kind == "capital" and r.style == style}
        for length in range(2, 7):
            able = [w for w in words if len(w) == length and {*w} <= {*paths}]
            for word in rng.permutation(able)[:per_length]:
                out.append((style, str(word), [paths[x] for x in word]))
    return out


def read_words(models, items, alphabet: str, settings: dict[str, list]) -> dict:
    """Read words, with and without knowing their length.

    Each item is (style, word, recordings). Several recordings are joined into one before
    listening. `settings` lists the pairs of trust and bonus to try.
    """
    tree = WordTree(
        [w.upper() if alphabet.isupper() else w for w in common_words()],
        next(models[0].parameters()).device,
    )
    clips = (np.concatenate([letter_audio(p) for p in paths]) for _, _, paths in items)
    scores = hear(models, clips, tree, alphabet)
    lengths = {"length known": [len(word) for _, word, _ in items], "length unknown": None}
    out = {"words": len(items)}
    for setting, pairs in settings.items():
        out[setting] = []
        for trust, bonus in pairs:
            guesses = tree.best_guesses(tree.chances(scores, trust, lengths[setting], bonus))
            out[setting].append({"trust": trust, "bonus": bonus, **summary(items, guesses)})
    return out


def best(table: list[dict]) -> dict:
    return max(table, key=lambda row: row["OLA"])


def summary(items, guesses) -> dict:
    """Mean OLA in %, with an interval that treats each letter recording as one observation."""
    right, source, weight = [], [], []
    for (_, word, paths), guess in zip(items, guesses, strict=True):
        size = max(len(word), len(guess))
        for i in range(size):  # letters beyond the end of the word count as wrong
            right.append(word[i : i + 1] == guess[i : i + 1])
            source.append(paths[min(i, len(paths) - 1)])
            weight.append(1 / size)
    score = [ordered_letter_accuracy(w, g) for (_, w, _), g in zip(items, guesses, strict=True)]
    low, high = clustered_ci(right, source, weight)
    out = {
        "OLA": round(100 * float(np.mean(score)), 1),
        "95% interval": [round(100 * low, 1), round(100 * high, 1)],
    }
    for style in STYLES:
        if own := [x for x, item in zip(score, items, strict=True) if item[0] == style]:
            out[style] = round(100 * float(np.mean(own)), 1)
    return out


def test_words() -> dict[str, list]:
    """The benchmark's own test: all its stitched and one-take words.

    Stitched words are joined here from the letter recordings they were made of.
    """
    items = recordings()
    small = {(r.style, r.text): r.path for r in items if r.kind == "lowercase"}
    return {
        "stitched words": [
            (r.style, r.text, [small[r.style, x] for x in r.text])
            for r in items
            if r.kind == "stitched"
        ],
        "one-take words": [(r.style, r.text, [r.path]) for r in items if r.kind == "one_take"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", nargs="+", default=["words"], help="several models are averaged")
    parser.add_argument("--final", action="store_true", help="read the real test words")
    args = parser.parse_args()
    models = [load_model(name) for name in args.name]
    folder = Path("runs") / args.name[0]
    tuning = folder / f"real_capitals_{len(models)}.json"

    kind = "lowercase" if args.final else "capital"
    alphabet = string.ascii_lowercase if args.final else string.ascii_uppercase
    letters = [r for r in recordings() if r.kind == kind]
    results = {"models": args.name, f"real {kind} letters": read_letters(models, letters, alphabet)}
    if args.final:
        # The settings were chosen on capitals, so nothing is tuned on these words.
        tuned = json.loads(tuning.read_text("utf-8"))
        assert tuned["models"] == args.name
        chosen = {}
        for setting in SETTINGS:
            row = best(tuned["words joined from capitals"][setting])
            chosen[setting] = [(0, 0), (row["trust"], row["bonus"])]
        for name, items in test_words().items():
            results[name] = read_words(models, items, alphabet, chosen)
        out = folder / f"real_words_{len(models)}.json"
    else:
        results["words joined from capitals"] = read_words(
            models, capital_words(), alphabet, SETTINGS
        )
        out = tuning
    out.write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    report(results)


def report(results: dict) -> None:
    """Print the scores, with only the best setting of each table."""
    for name, value in results.items():
        if isinstance(value, dict) and "words" in value:
            print(f"{name} ({value['words']}):")
            for setting in SETTINGS:
                guess, *listening = value[setting]
                print(f"  {setting}: without listening {guess}")
                print(f"  {setting}: best when listening {best(listening)}")
        else:
            print(f"{name}: {value}")


if __name__ == "__main__":
    main()
