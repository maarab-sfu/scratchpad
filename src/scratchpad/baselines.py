"""How well can you score on the benchmark without listening?

Run with `python -m scratchpad.baselines`. The guesser knows which letters are common in English
and, like the AI models in the benchmark paper, how long each word is. It never hears the audio.
"""

import json
import re
from collections import Counter
from pathlib import Path

from wordfreq import top_n_list

from scratchpad.benchmark import STYLES, recordings
from scratchpad.metrics import clustered_ci, mean_ola, ordered_letter_accuracy

# Audio-only scores from the benchmark paper, tables 1 to 3 (Ordered Letter Accuracy, %).
PUBLISHED = {
    "stitched": {
        "Gemini 2.5 Pro": {"all": 10.04, "standard": 10.04, "cursive": 9.56, "retrace": 11.69},
        "People": {"all": 19.47, "standard": 24.60, "cursive": 21.02, "retrace": 13.09},
    },
    "one_take": {"Gemini 2.5 Pro": {"all": 13.15}},
}
WORDS_PER_LENGTH = 500  # the benchmark also uses at most 500 words of each length


class LetterGuesser:
    """Guesses the most common letter in each position, given only the length of the word."""

    def __init__(self, words_per_length: int = WORDS_PER_LENGTH, lengths=range(2, 7)):
        common = dict.fromkeys(w.lower() for w in top_n_list("en", 200_000))
        common = [w for w in common if re.fullmatch("[a-z]+", w)]
        self.words = {n: [w for w in common if len(w) == n][:words_per_length] for n in lengths}
        self.counts = {
            n: [Counter(column) for column in zip(*words, strict=True)]
            for n, words in self.words.items()
        }

    def guess(self, length: int, unseen: str | None = None) -> str:
        """The guess for a word of this length, learned without ever seeing the word `unseen`."""
        counts = [c.copy() for c in self.counts[length]]
        if unseen in self.words[length]:
            for column, letter in zip(counts, unseen, strict=True):
                column[letter] -= 1
        return "".join(max(sorted(c), key=c.__getitem__) for c in counts)


def score(words: list[str], guesser: LetterGuesser) -> float:
    return round(100 * mean_ola(words, [guesser.guess(len(w), unseen=w) for w in words]), 2)


def main() -> None:
    items, guesser = recordings(), LetterGuesser()
    results = {"metric": "Ordered Letter Accuracy (%), audio only, word length known"}
    for kind in ("stitched", "one_take"):
        group = [r for r in items if r.kind == kind]
        by_style = {s: score([r.text for r in group if r.style == s], guesser) for s in STYLES}
        results[kind] = {
            "words": len(group),
            "Guessing without listening": {
                "all": score([r.text for r in group], guesser),
                **by_style,
            },
            **PUBLISHED[kind],
        }

    words = [r.text for r in items if r.kind == "one_take"]
    scores = [ordered_letter_accuracy(w, guesser.guess(len(w), unseen=w)) for w in words]
    low, high = clustered_ci(scores, range(len(words)))
    results["one_take"]["Guessing without listening"]["95% interval"] = [
        round(100 * low, 1),
        round(100 * high, 1),
    ]
    results["if the guesser learned from a different number of words per length"] = {
        str(n): {
            kind: score([r.text for r in items if r.kind == kind], LetterGuesser(n))
            for kind in ("stitched", "one_take")
        }
        for n in (150, 250, 500, 1000, 2000)
    }
    out = Path("results/baselines.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
