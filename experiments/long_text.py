"""Are sentences easier to read than single words?

The benchmark's words are read one at a time, and the only knowledge of English is a list of common
words. This estimates what a model of English spelling adds, and how that grows with the length of
the text. Passages from a book are "written" with the benchmark's real capitals: each letter gets
what the word model heard on a real capital of that letter. A reader then combines that with the
spelling model (see scratchpad.language). It knows where words begin and end.

There are only 1 to 3 real capitals of each letter, so a letter sounds the same every time it comes
back. That is fine for this reader, which judges each letter on its own. It would not be fine for a
reader that learns from the passage itself, which could solve it like a substitution cipher. So this
measures what knowing English adds, not what getting used to a writer adds.

The spelling model learns from 14 public-domain books. The trust in the ears is chosen on a 15th
(The Great Gatsby), and the results are measured on a 16th (The Time Machine). Both are by authors
the model never read. A last part asks how well the reader would do if the ears were better, with
made-up hearing of a chosen quality.

Run from the project root: `python experiments/long_text.py --name pens school`. It runs on the
processor and takes about half an hour. Writes results/long_text.json.
"""

import argparse
import json
import string
import time
from pathlib import Path

import numpy as np
import torch

from scratchpad.benchmark import STYLES, recordings
from scratchpad.download import BOOKS, DATA
from scratchpad.evaluate_words import bits_per_letter, hear, letter_audio, load_model
from scratchpad.language import Spelling, book, plain, read, symbols
from scratchpad.wordlist import WordTree

TRAIN = (11, 76, 84, 98, 120, 174, 205, 219, 345, 1260, 1342, 1400, 1661, 2701)
TUNE, TEST = 64317, 35
STRETCHES, WORDS = 4, 256  # read this many stretches of this many words from the test book
LENGTHS = (1, 2, 4, 8, 16, 64, 256)  # words per passage
TRUSTS = (0.2, 0.3, 0.5, 0.7, 1.0, 1.5)
DRAWS = 3  # different choices of recording for each letter
HEARING = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)  # bits per letter, for made-up hearing
HEARING_LENGTHS = (1, 16, 256)
BEAM = 256


def text(number: int) -> str:
    return plain(book((DATA / "gutenberg" / f"{number}.txt").read_text(encoding="utf-8")))


def stretches(number: int, count: int) -> list[list[str]]:
    """`count` stretches of WORDS words, spread evenly through a book."""
    words = text(number).split()
    starts = ((i + 0.5) / count * (len(words) - WORDS) for i in range(count))
    return [words[int(s) : int(s) + WORDS] for s in starts]


def capitals(names: list[str]) -> tuple[np.ndarray, list]:
    """What the models heard on each real capital, (67, 26), and the recordings."""
    letters = [r for r in recordings() if r.kind == "capital"]
    tree = WordTree(list(string.ascii_uppercase), "cpu")
    models = [load_model(name, "cpu") for name in names]
    clips = (letter_audio(r.path) for r in letters)
    # Ungated, as when results/long_text.json was made.
    return hear(models, clips, tree, string.ascii_uppercase, gate=False).numpy(), letters


def pools(scores: np.ndarray, letters: list, style: str | None = None) -> dict:
    """The recordings to choose from for each letter: from one writer if possible."""
    out = {}
    for i, x in enumerate(string.ascii_uppercase):
        mine = [
            scores[j] for j, r in enumerate(letters) if r.text == x and style in (None, r.style)
        ]
        out[i] = np.stack(mine or [scores[j] for j, r in enumerate(letters) if r.text == x])
    return out


def spell(words: list[str], pool: dict, rng: np.random.Generator) -> np.ndarray:
    """What was heard for each letter: a random recording of that letter, every time."""
    return np.stack([pool[x][rng.integers(len(pool[x]))] for x in symbols("".join(words)) - 1])


def made_up(words: list[str], strength: float, rng: np.random.Generator) -> np.ndarray:
    """Hearing that favours the right letter by `strength` against noise with a spread of 1.

    The log-likelihood of each letter is then exactly `strength` times its noisy value.
    """
    truth = symbols("".join(words)) - 1
    noisy = rng.standard_normal((len(truth), 26))
    noisy[np.arange(len(truth)), truth] += strength
    return strength * noisy


def bits_of(strength: float, samples: int = 200_000) -> float:
    rng = np.random.default_rng(0)
    noisy = rng.standard_normal((samples, 26))
    noisy[:, 0] += strength
    chance = torch.from_numpy(strength * noisy).log_softmax(1)[:, 0].mean().item()
    return np.log2(26) + chance / np.log(2)


def strength_for(bits: float) -> float:
    low, high = 0.0, 10.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if bits_of(middle) < bits else (low, middle)
    return (low + high) / 2


def score(reader, stretches_, heard, size) -> tuple[float, float]:
    """Read every stretch in passages of `size` words. Returns % of letters and words right.

    `reader(heard, lengths)` reads one passage, given what was heard and the words' lengths.
    """
    letters, words = [], []
    for part, said in zip(stretches_, heard, strict=True):
        row = 0
        for start in range(0, len(part), size):
            passage = part[start : start + size]
            count = sum(map(len, passage))
            guess = reader(said[row : row + count], [len(w) for w in passage]).split()
            row += count
            pairs = list(zip(passage, guess, strict=True))
            letters += [a == b for w, g in pairs for a, b in zip(w, g, strict=True)]
            words += [w == g for w, g in pairs]
    return 100 * float(np.mean(letters)), 100 * float(np.mean(words))


def reading(spelling, order, stretches_, heard, size, trust) -> tuple[float, float]:
    """`score` for the letter-by-letter reader with the spelling model."""
    return score(lambda h, n: read(spelling, h, n, trust, order, BEAM), stretches_, heard, size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--name", nargs="+", default=["pens"], help="models; join with + to average"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    began = time.time()

    spelling = Spelling(" ".join(text(n) for n in TRAIN), order=8)
    tune_text, test_text = text(TUNE), text(TEST)
    bits = {n: (spelling.bits(tune_text, n), spelling.bits(test_text, n)) for n in range(1, 9)}
    order = min(bits, key=lambda n: bits[n][0])
    tune, test = stretches(TUNE, 2), stretches(TEST, STRETCHES)
    results = {
        "books": {
            "spelling model": [BOOKS[n] for n in TRAIN],
            "choosing the trust": BOOKS[TUNE],
            "test": BOOKS[TEST],
        },
        "spelling model": {
            "letters of context": order - 1,
            "bits per symbol on the test book, by letters of context": {
                n - 1: round(b[1], 3) for n, b in bits.items()
            },
        },
        "test": {
            "passages from": f"{STRETCHES} stretches of {WORDS} words",
            "letters": sum(len(w) for part in test for w in part),
            "random draws of recordings": DRAWS,
        },
    }
    print(f"spelling model: {order - 1} letters of context, test book {bits[order][1]:.2f} bits")

    def tuned(heard_tune, size) -> float:
        return max(TRUSTS, key=lambda t: reading(spelling, order, tune, heard_tune, size, t)[0])

    answer = symbols("".join(w for part in test for w in part)) - 1

    def by_ear(heard) -> float:
        """% of letters right when each is read on its own, from the sound alone."""
        return 100 * float(np.mean(np.concatenate(heard).argmax(1) == answer))

    silent = [np.zeros((sum(map(len, part)), 26)) for part in test]
    results["language only"] = {}
    for size in LENGTHS:
        letters_right, words_right = reading(spelling, order, test, silent, size, 0.0)
        results["language only"][str(size)] = {
            "letters right %": round(letters_right, 1),
            "words right %": round(words_right, 1),
        }
    print("language only:", results["language only"])

    results["models"] = {}
    for name in args.name:
        scores, letters = capitals(name.split("+"))
        truth = torch.tensor([string.ascii_uppercase.index(r.text) for r in letters])
        heard_bits = bits_per_letter(torch.from_numpy(scores), truth).mean().item()
        pool = pools(scores, letters)
        rng = np.random.default_rng(1)
        heard_tune = [spell(part, pool, rng) for part in tune]
        draws = [[spell(part, pool, rng) for part in test] for _ in range(DRAWS)]
        out = {
            "bits heard per letter (67 capitals)": round(heard_bits, 2),
            "sound only, letters right %": round(float(np.mean([by_ear(d) for d in draws])), 1),
            "by passage length": {},
        }
        for size in LENGTHS:
            trust = tuned(heard_tune, size)
            each = [reading(spelling, order, test, d, size, trust) for d in draws]
            out["by passage length"][str(size)] = {
                "trust": trust,
                "letters right %": round(float(np.mean([e[0] for e in each])), 1),
                "words right %": round(float(np.mean([e[1] for e in each])), 1),
                "letters right % in each draw": [round(e[0], 1) for e in each],
            }
            print(name, size, out["by passage length"][str(size)], f"{time.time() - began:.0f} s")
        size, trust = 64, out["by passage length"]["64"]["trust"]
        out[f"by writer, {size}-word passages"] = {}
        for style in STYLES:
            mine = pools(scores, letters, style)
            borrowed = [
                x
                for x in string.ascii_uppercase
                if not any(r.text == x and r.style == style for r in letters)
            ]
            rng = np.random.default_rng(2)
            each = [
                reading(spelling, order, test, [spell(p, mine, rng) for p in test], size, trust)
                for _ in range(DRAWS)
            ]
            out[f"by writer, {size}-word passages"][style] = {
                "letters right %": round(float(np.mean([e[0] for e in each])), 1),
                "letters borrowed from the other writers": "".join(borrowed),
            }
        print(name, out[f"by writer, {size}-word passages"])
        results["models"][name] = out

    results["made-up hearing"] = []
    for target in HEARING:
        strength, rng = strength_for(target), np.random.default_rng(3)
        heard = [made_up(part, strength, rng) for part in test]
        row = {
            "bits heard per letter": target,
            "sound only, letters right %": round(by_ear(heard), 1),
        }
        for size in HEARING_LENGTHS:
            row[f"{size}-word passages, letters right %"] = round(
                reading(spelling, order, test, heard, size, 1.0)[0], 1
            )
        print(row, f"{time.time() - began:.0f} s")
        results["made-up hearing"].append(row)

    Path("results").mkdir(exist_ok=True)
    Path("results/long_text.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"done in {(time.time() - began) / 60:.0f} min")


if __name__ == "__main__":
    main()
