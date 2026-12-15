"""Read whole words that we recorded ourselves, written in one go.

The benchmark has only 103 such words, and they are its test, so they can't guide changes. These
recordings can. See docs/RECORDING.md for how they were made. They are private and live in
data/own/<writer>/, one file per word named like `07_far.m4a`, plus `room` (silence, not used here).

Each writer is read with the settings that worked best on the other writers, so no writer's own
words choose how they are read. With a single writer there is nothing to tune on, so every setting
is shown instead.

Run from the project root: `python experiments/own_words.py --name <model> <model> ...`.
Writes results/own_words.json, which holds scores only.
"""

import argparse
import json
import string
from pathlib import Path

import numpy as np

from scratchpad.evaluate_words import SETTINGS, hear, letter_audio, load_model, summary
from scratchpad.wordlist import WordTree, common_words

OWN = Path("data/own")


def own_words(folder: Path = OWN) -> list[tuple[str, str, list[str]]]:
    """(writer, word, [path]) for every recorded word, in the shape read_words expects."""
    items = []
    for writer in sorted(p for p in folder.iterdir() if p.is_dir()):
        for path in sorted(writer.iterdir()):
            number, _, word = path.stem.partition("_")
            if number.isdigit() and word.isalpha():
                items.append((writer.name, word.lower(), [str(path.resolve())]))
    return items


def tuned_elsewhere(tables: dict[str, list[dict]], writer: str) -> int:
    """The setting that scored best on every writer except this one, weighted by their words."""
    others = [table for name, table in tables.items() if name != writer]
    if not others:
        return -1
    total = np.sum([[row["OLA"] * row["words"] for row in table] for table in others], axis=0)
    return int(np.argmax(total))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", nargs="+", required=True, help="several models are averaged")
    args = parser.parse_args()
    models = [load_model(name) for name in args.name]
    items = own_words()
    writers = sorted({w for w, _, _ in items})
    print(f"{len(items)} words from {len(writers)} writers")

    tree = WordTree(common_words(), next(models[0].parameters()).device)
    alphabet = string.ascii_lowercase
    scores = hear(models, (letter_audio(p[0]) for _, _, p in items), tree, alphabet)
    known = [len(word) for _, word, _ in items]
    unknown = [word for _, word, _ in items if len(word) not in range(2, 7)]
    if unknown:
        print(f"warning: {len(unknown)} words are outside the word list's lengths")

    results = {"models": args.name, "words": len(items), "writers": writers}
    for setting, pairs in SETTINGS.items():
        lengths = known if setting == "length known" else None
        guesses = [
            tree.best_guesses(tree.chances(scores, trust, lengths, bonus)) for trust, bonus in pairs
        ]
        tables = {}
        for writer in writers:
            mine = [i for i, item in enumerate(items) if item[0] == writer]
            tables[writer] = [
                {"words": len(mine), **summary([items[i] for i in mine], [g[i] for i in mine])}
                for g in guesses
            ]
        chosen = {w: tuned_elsewhere(tables, w) for w in writers}
        out = {"without listening": summary(items, guesses[0])}
        if len(writers) > 1:
            final = [guesses[chosen[w]][i] for i, (w, _, _) in enumerate(items)]
            out["listening, tuned on the other writers"] = summary(items, final)
            out["each writer"] = {
                w: {"trust and bonus": pairs[chosen[w]], "OLA": tables[w][chosen[w]]["OLA"]}
                for w in writers
            }
        else:
            out["every setting (one writer, nothing to tune on)"] = [
                {"trust": t, "bonus": b, "OLA": row["OLA"]}
                for (t, b), row in zip(pairs, tables[writers[0]], strict=True)
            ]
        results[setting] = out
        print(setting, json.dumps(out)[:400])
    Path("results/own_words.json").write_text(json.dumps(results, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
