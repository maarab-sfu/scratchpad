"""Prepare a trained word model for the browser demo.

Run with `python -m scratchpad.export --name words`. Writes the weights, the word list and some
example words to docs/demo/.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from torch import nn

from scratchpad.evaluate_words import load_model
from scratchpad.model import WordNet
from scratchpad.movement import air_time
from scratchpad.pens import load_uji
from scratchpad.train_words import Config, split_writers
from scratchpad.wordlist import common_words
from scratchpad.writing import Person, lay_out

DEMO = Path("docs/demo")


def pack(model: WordNet) -> tuple[dict[str, list[int]], bytes]:
    """The names and shapes of all weights, and the weights as 16-bit numbers in the same order."""
    tensors = {}
    layers = list(model.look)
    convolutions = [i for i, layer in enumerate(layers) if isinstance(layer, nn.Conv2d)]
    for n, i in enumerate(convolutions):
        # The normalization after a filter only scales and shifts it, so the two become one.
        merged = nn.utils.fusion.fuse_conv_bn_eval(layers[i], layers[i + 1])
        tensors[f"look.{n}.weight"], tensors[f"look.{n}.bias"] = merged.weight, merged.bias
    for part in ("squeeze", "read", "read_again"):
        for name, weight in getattr(model, part).named_parameters():
            tensors[f"{part}.{name}"] = weight
    tensors["name.weight"], tensors["name.bias"] = model.name[1].weight, model.name[1].bias
    data = [t.detach().cpu().numpy().astype("<f2").ravel() for t in tensors.values()]
    return {name: list(t.shape) for name, t in tensors.items()}, np.concatenate(data).tobytes()


EXAMPLES = ("music", "paper", "listen", "north", "smile", "quick", "dance", "voice")


def examples(seed: int = 4) -> list[dict]:
    """Words in the handwriting of writers the model never trained on."""
    rng, out = np.random.default_rng(seed), []
    samples = split_writers(load_uji(), Config())["validation"]
    writers = sorted({s.writer for s in samples})
    for i, text in enumerate(EXAMPLES):
        own = [s for s in samples if s.writer == writers[i % len(writers)]]
        letters = [next(s for s in own if s.text == x) for x in text]
        strokes, *_ = lay_out(letters, Person(np.eye(2)), rng)
        jumps = [np.hypot(*(b[0] - a[-1])) for a, b in itertools.pairwise(strokes)]
        pauses = [0.6, *(round(air_time(float(jump), rng), 2) for jump in jumps)]
        out.append({"strokes": [np.round(s, 2).tolist() for s in strokes], "pauses": pauses})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="words")
    index, weights = pack(load_model(parser.parse_args().name, "cpu"))
    DEMO.mkdir(parents=True, exist_ok=True)
    (DEMO / "model.json").write_text(json.dumps(index, indent=1) + "\n", "utf-8")
    (DEMO / "model.bin").write_bytes(weights)
    (DEMO / "words.json").write_text(json.dumps(common_words()) + "\n", "utf-8")
    (DEMO / "examples.json").write_text(json.dumps(examples()) + "\n", "utf-8")
    print(f"{len(weights) / 1e6:.1f} MB of weights in {DEMO}")


if __name__ == "__main__":
    main()
