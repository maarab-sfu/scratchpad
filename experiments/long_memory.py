"""Does a language model with a long memory make longer texts easier to read?

experiments/long_text.py found that a spelling model that sees the last 6 letters adds almost
nothing for longer passages. This repeats the test with GPT-2 small, which sees every earlier word
of the passage. The reader goes word by word: it shortlists the 100 words of the right length that
best fit the sound and how often the books use them, GPT-2 judges them in context, and the 8 best
readings of the passage so far are kept (see scratchpad.language.read_with_gpt2). The first word
of a passage is judged by how often the books use it, because GPT-2 would judge it as the start of
a document.

Words come from the vocabulary of the 14 books the spelling model learned from, so a word they
never use can't be read; how often that happens is reported. As a control without context, each
word is also read on its own, from the sound and how often the books use it. The trust in the ears
is chosen on The Great Gatsby, and everything is measured on the same passages of The Time Machine
with the same draws of recordings as long_text.py, so the results compare directly.

Run from the project root: `python experiments/long_memory.py --name pens school`. Takes about an
hour on a desktop GPU. Writes results/long_memory.json.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from long_text import (
    DRAWS,
    STRETCHES,
    TEST,
    TRAIN,
    TUNE,
    WORDS,
    capitals,
    made_up,
    pools,
    score,
    spell,
    strength_for,
    stretches,
    text,
)

from scratchpad.download import BOOKS
from scratchpad.gpt2 import GPT2, Tokenizer
from scratchpad.language import Vocabulary, read_with_gpt2, read_words

LENGTHS = (2, 16, 256)  # words per passage
TRUSTS = (0.3, 0.5, 0.7, 1.0)  # for the GPT-2 reader, chosen with 16-word passages
WORD_TRUSTS = (0.2, 0.3, 0.5, 0.7, 1.0, 1.5)  # for reading each word on its own
HEARING = (0.5, 1.0, 2.0)  # bits per letter, for made-up hearing
BEAM, SHORTLIST = 8, 100


def rounded(pair: tuple[float, float]) -> dict:
    return {"letters right %": round(pair[0], 1), "words right %": round(pair[1], 1)}


def mean_of(pairs: list[tuple[float, float]]) -> dict:
    out = rounded(tuple(np.mean(pairs, axis=0)))
    out["letters right % in each draw"] = [round(p[0], 1) for p in pairs]
    return out


def coverage(vocabulary: Vocabulary, test, heard, trust: float) -> dict:
    """How often the right word is in the vocabulary at all, and in the shortlist."""
    known_words = {w for words in vocabulary.words.values() for w in words}
    known = listed = total = 0
    for part, said in zip(test, heard, strict=True):
        row = 0
        for word in part:
            words = vocabulary.shortlist(said[row : row + len(word)], trust, SHORTLIST)[0]
            row += len(word)
            known += word in known_words
            listed += word in words
            total += 1
    return {
        "right word in the vocabulary %": round(100 * known / total, 1),
        f"right word among the {SHORTLIST} shortlisted %": round(100 * listed / total, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--name", nargs="+", default=["pens"], help="models; join with + to average"
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    began = time.time()

    def note(*parts) -> None:
        print(*parts, f"({(time.time() - began) / 60:.1f} min)", flush=True)

    vocabulary = Vocabulary(" ".join(text(n) for n in TRAIN))
    gpt2, tokenizer = GPT2(device=args.device), Tokenizer()
    tune, test = stretches(TUNE, 2), stretches(TEST, STRETCHES)

    def by_gpt2(trust: float):
        return lambda h, n: read_with_gpt2(
            gpt2, tokenizer, vocabulary, h, n, trust, BEAM, SHORTLIST
        )

    def by_word(trust: float):
        return lambda h, n: read_words(vocabulary, h, n, trust)

    results = {
        "books": {
            "words and how often they are used": [BOOKS[n] for n in TRAIN],
            "choosing the trust": BOOKS[TUNE],
            "test": BOOKS[TEST],
        },
        "reader": {
            "vocabulary": sum(map(len, vocabulary.words.values())),
            "shortlist": SHORTLIST,
            "readings kept": BEAM,
        },
        "test": {
            "passages from": f"{STRETCHES} stretches of {WORDS} words",
            "letters": sum(len(w) for part in test for w in part),
            "random draws of recordings": DRAWS,
        },
    }
    silent = [np.zeros((sum(map(len, part)), 26)) for part in test]
    results["language only"] = {"each word on its own": rounded(score(by_word(0), test, silent, 1))}
    for size in LENGTHS:
        results["language only"][f"GPT-2, {size}-word passages"] = rounded(
            score(by_gpt2(0), test, silent, size)
        )
    note("language only:", results["language only"])

    results["models"] = {}
    for name in args.name:
        scores, letters = capitals(name.split("+"))
        pool = pools(scores, letters)
        rng = np.random.default_rng(1)  # the same draws as long_text.py
        heard_tune = [spell(part, pool, rng) for part in tune]
        draws = [[spell(part, pool, rng) for part in test] for _ in range(DRAWS)]
        alone = max(WORD_TRUSTS, key=lambda t: score(by_word(t), tune, heard_tune, 1)[0])
        out = {
            "each word on its own": {
                "trust": alone,
                **mean_of([score(by_word(alone), test, d, 1) for d in draws]),
            },
            "coverage": coverage(vocabulary, test, draws[0], alone),
        }
        note(name, out)
        trust = max(TRUSTS, key=lambda t: score(by_gpt2(t), tune, heard_tune, 16)[0])
        out["GPT-2, trust"] = trust
        for size in LENGTHS:
            out[f"GPT-2, {size}-word passages"] = mean_of(
                [score(by_gpt2(trust), test, d, size) for d in draws]
            )
            note(name, size, out[f"GPT-2, {size}-word passages"])
        results["models"][name] = out

    results["made-up hearing"] = []
    for target in HEARING:
        strength, rng = strength_for(target), np.random.default_rng(3)  # as in long_text.py
        heard = [made_up(part, strength, rng) for part in test]
        row = {
            "bits heard per letter": target,
            "each word on its own, letters right %": round(score(by_word(1), test, heard, 1)[0], 1),
        }
        for size in (16, 256):
            row[f"GPT-2, {size}-word passages, letters right %"] = round(
                score(by_gpt2(1), test, heard, size)[0], 1
            )
        note(row)
        results["made-up hearing"].append(row)

    Path("results").mkdir(exist_ok=True)
    Path("results/long_memory.json").write_text(json.dumps(results, indent=2) + "\n")
    note("done")


if __name__ == "__main__":
    main()
