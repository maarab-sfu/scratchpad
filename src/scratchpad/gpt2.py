"""GPT-2 small: the chances of each next word, given all the words before it.

A minimal version of the model in "Language Models are Unsupervised Multitask Learners" (Radford
et al., 2019), with the weights OpenAI released under the MIT licence. It reads the safetensors
file and the byte-pair vocabulary itself, so the project needs no extra libraries. It encodes only
lowercase words, which is all the reader in scratchpad.language needs.

Get the files with `python -m scratchpad.download`.
"""

import itertools
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

FOLDER = Path("data/gpt2")
END = 50256  # the token between documents, used here to start each passage
LAYERS, HEADS, WIDTH = 12, 12, 768


def load_weights(path: Path, device="cpu") -> dict[str, torch.Tensor]:
    """Read a safetensors file: the size of a JSON header, the header, then the numbers."""
    raw = path.read_bytes()
    (size,) = struct.unpack("<Q", raw[:8])
    weights = {}
    for name, info in json.loads(raw[8 : 8 + size]).items():
        if name == "__metadata__" or name.split(".")[-2:] == ["attn", "bias"]:
            continue  # notes about the file, and a mask of which tokens come later
        if info["dtype"] != "F32":
            raise ValueError(f"{name} holds {info['dtype']}, not 32-bit floats")
        start, end = (8 + size + offset for offset in info["data_offsets"])
        numbers = np.frombuffer(raw, dtype="<f4", count=(end - start) // 4, offset=start)
        tensor = torch.from_numpy(numbers.reshape(info["shape"]).copy())
        weights[name.removeprefix("transformer.")] = tensor.to(device)
    return weights


def byte_letters() -> dict[int, str]:
    """The printable character GPT-2 uses for each byte. A space becomes "Ġ"."""
    shown = [*range(ord("!"), ord("~") + 1), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    letters = {b: chr(b) for b in shown}
    for extra, b in enumerate(b for b in range(256) if b not in letters):
        letters[b] = chr(256 + extra)
    return letters


class Tokenizer:
    """GPT-2's byte-pair encoding, for lowercase words in the middle of a text."""

    def __init__(self, folder: Path = FOLDER):
        self.ids = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
        merges = (folder / "merges.txt").read_text(encoding="utf-8").splitlines()[1:]
        self.ranks = {tuple(line.split()): rank for rank, line in enumerate(merges) if line}
        self.space = byte_letters()[ord(" ")]
        self.known: dict[str, tuple[int, ...]] = {}

    def word(self, word: str) -> tuple[int, ...]:
        """The tokens of a space and then the word, such as (262,) for " the"."""
        if word not in self.known:
            parts = [self.space, *word]
            while len(parts) > 1:
                pairs = itertools.pairwise(parts)
                rank, at = min((self.ranks.get(p, math.inf), i) for i, p in enumerate(pairs))
                if rank == math.inf:
                    break
                parts[at : at + 2] = [parts[at] + parts[at + 1]]
            self.known[word] = tuple(self.ids[p] for p in parts)
        return self.known[word]


Memory = list[tuple[torch.Tensor, torch.Tensor]]  # keys and values of earlier tokens, per layer


class GPT2:
    def __init__(self, folder: Path = FOLDER, device="cpu"):
        self.w, self.device = load_weights(folder / "model.safetensors", device), device
        self.beginning = None
        vocabulary = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
        space = byte_letters()[ord(" ")]
        starts = [i for piece, i in vocabulary.items() if piece.startswith(space)]
        self.new_word = torch.tensor(sorted(starts), device=device)  # tokens that begin a word

    @torch.no_grad()
    def __call__(self, tokens: torch.Tensor, memory: Memory | None = None):
        """Log-chances of the token after each of `tokens` (rows, new, 50257).

        `memory` holds earlier tokens, for one row or for each row. Also returns the new tokens'
        keys and values, so that the memory can grow.
        """
        w, (rows, new) = self.w, tokens.shape
        before = 0 if memory is None else memory[0][0].shape[2]
        x = w["wte.weight"][tokens] + w["wpe.weight"][before : before + new]
        later = torch.ones(new, new, dtype=torch.bool, device=x.device).triu(1)
        fresh = []
        for layer in range(LAYERS):
            p = f"h.{layer}."
            h = F.layer_norm(x, (WIDTH,), w[p + "ln_1.weight"], w[p + "ln_1.bias"], 1e-5)
            qkv = h @ w[p + "attn.c_attn.weight"] + w[p + "attn.c_attn.bias"]
            q, k, v = (t.view(rows, new, HEADS, -1).transpose(1, 2) for t in qkv.split(WIDTH, 2))
            fresh.append((k, v))
            scores = (q @ k.transpose(2, 3)).masked_fill(later, -math.inf)
            if memory is not None:
                scores = torch.cat([q @ memory[layer][0].transpose(2, 3), scores], 3)
            weights = (scores / math.sqrt(WIDTH // HEADS)).softmax(3)
            mixed = weights[..., before:] @ v
            if memory is not None:
                mixed = mixed + weights[..., :before] @ memory[layer][1]
            mixed = mixed.transpose(1, 2).reshape(rows, new, WIDTH)
            x = x + mixed @ w[p + "attn.c_proj.weight"] + w[p + "attn.c_proj.bias"]
            h = F.layer_norm(x, (WIDTH,), w[p + "ln_2.weight"], w[p + "ln_2.bias"], 1e-5)
            h = F.gelu(h @ w[p + "mlp.c_fc.weight"] + w[p + "mlp.c_fc.bias"], approximate="tanh")
            x = x + h @ w[p + "mlp.c_proj.weight"] + w[p + "mlp.c_proj.bias"]
        x = F.layer_norm(x, (WIDTH,), w["ln_f.weight"], w["ln_f.bias"], 1e-5)
        return (x @ w["wte.weight"].T).log_softmax(2), fresh

    def start(self) -> tuple[Memory, torch.Tensor]:
        """The memory and next-token log-chances at the start of a passage."""
        if self.beginning is None:  # the same every time, and never changed in place
            self.beginning = self.add(None, (END,))
        return self.beginning

    def add(self, memory: Memory | None, tokens: tuple[int, ...]) -> tuple[Memory, torch.Tensor]:
        """Read more tokens. Returns the longer memory and the log-chances of the next token."""
        chances, fresh = self(torch.tensor([tokens], device=self.device), memory)
        if memory is not None:
            fresh = [
                (torch.cat([k0, k], 2), torch.cat([v0, v], 2))
                for (k0, v0), (k, v) in zip(memory, fresh, strict=True)
            ]
        return fresh, chances[0, -1]

    def word_chances(self, memory: Memory, after: torch.Tensor, words) -> torch.Tensor:
        """Log-chance of each word, given as tokens, coming next and then ending.

        `after` is the log-chances of the next token, from `start` or `add`. A word has ended when
        the token after it begins a new word, as it must in text without punctuation. Without that,
        a word whose pieces often go on into longer words would look likelier than it is.
        """
        tokens = torch.zeros(len(words), max(map(len, words)), dtype=torch.long)
        for row, word in enumerate(words):
            tokens[row, : len(word)] = torch.tensor(word)
        chances, _ = self(tokens.to(self.device), memory)
        out = after[[w[0] for w in words]].clone()
        later = [(row, step, t) for row, w in enumerate(words) for step, t in enumerate(w[1:])]
        if later:
            rows, steps, targets = (list(x) for x in zip(*later, strict=True))
            out.index_add_(0, torch.tensor(rows, device=out.device), chances[rows, steps, targets])
        last = chances[torch.arange(len(words)), torch.tensor([len(w) - 1 for w in words])]
        return out + last[:, self.new_word].logsumexp(1)
