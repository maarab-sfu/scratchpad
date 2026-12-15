"""Train the word model on synthetic pen sounds only.

Run with `python -m scratchpad.train_words --name words`. Results go to runs/<name>/.
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scratchpad.features import features, gate
from scratchpad.metrics import ordered_letter_accuracy
from scratchpad.model import BLANK, FRAMES_PER_STEP, LETTERS, WordNet
from scratchpad.pens import PenLetter, load_uji
from scratchpad.school import pupils
from scratchpad.sound import HOP, random_settings, render, with_hand
from scratchpad.texture import load_library, measured_settings
from scratchpad.wordlist import WordTree, common_words
from scratchpad.writing import Pages

INGREDIENTS = {
    "school": "letters drawn stroke by stroke, as on primary school worksheets",
    "variety": "every writer turned into many imagined people",
    "speed": "changes in pen speed and direction within a stroke",
    "taps": "the sound of the pen landing and lifting",
    "wavering": "changes in loudness and tone colour that the movement doesn't explain",
    "pens": "pen sounds borrowed from real clips, instead of made-up ones",
    "hand": "the hand brushing the paper while it carries the pen between strokes",
}


@dataclass
class Config:
    name: str = "words"
    steps: int = 8000
    letters: int = 240  # letters per batch
    learning_rate: float = 2e-3
    hidden: int = 256
    seed: int = 0
    without: str = ""  # leave something out, to see what it adds: one of INGREDIENTS
    writers: int = 0  # train on this many writers; 0 means all except those held out
    everyone: bool = False  # for the final model: also learn from the test writers
    gate: bool = False  # quiet the gaps between strokes, as real recordings are when read
    workers: int = 6


def split_writers(samples: list[PenLetter], config: Config) -> dict[str, list[PenLetter]]:
    """Training, validation and test letters. No writer appears in more than one."""
    names = sorted({s.writer for s in samples if s.split == "train"})
    names = list(np.random.default_rng(0).permutation(names))
    held_out, rest = set(names[:6]), names[6:]
    chosen = set(rest[: config.writers] if config.writers else rest)
    if config.everyone:
        chosen |= {s.writer for s in samples if s.split == "test"}
    split = {
        "train": [s for s in samples if s.writer in chosen],
        "validation": [s for s in samples if s.writer in held_out],
    }
    if not config.everyone:
        split["test"] = [s for s in samples if s.split == "test"]
    return split


def listen_to(movement, volume, conditions, rng, gated: bool = False) -> torch.Tensor:
    """Features of synthetic writing, gated like real recordings if asked."""
    audio = render(movement, conditions(len(movement)), rng)
    audio = audio * (10 ** (volume / 20)).repeat_interleave(HOP, 1)
    x = features(audio)
    return gate(x, audio) if gated else x


def guidance(heard: torch.Tensor, labels: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    """How far the model is from naming each letter just as it ends, and nothing in between.

    The CTC loss doesn't need this timing, but without it training gets stuck on answering nothing.
    Synthetic writing is the rare case where the timing is known.
    """
    steps = (ends // FRAMES_PER_STEP).clamp(max=heard.shape[1] - 1)
    named = heard.gather(1, steps[..., None].expand(-1, -1, heard.shape[2]))
    named = named.gather(2, labels[..., None])
    between = heard[..., BLANK].scatter(1, steps, 0.0)
    return -named.mean() - between.mean()


@torch.no_grad()
def check(
    model: WordNet, samples: list[PenLetter], device: str, words: int = 320, gated: bool = False
) -> dict:
    """Read synthetic English words by unfamiliar writers, with and without the word length."""
    model.eval()
    rng, noise = np.random.default_rng(1), torch.Generator(device).manual_seed(1)
    tree = WordTree(common_words(), device)
    pages = Pages(samples)
    right = {}
    for start in range(0, words, 32):
        texts = [str(x) for x in rng.choice(tree.words, 32)]
        apart = start % 64 == 0
        pages_of = [pages.spell(x, rng, apart) for x in texts]
        movement, volume, _ = pages.collect(pages_of, rng, [apart] * 32)
        x = listen_to(
            movement.to(device),
            volume.to(device),
            lambda n: random_settings(n, noise),
            noise,
            gated,
        )
        scores = tree.score(model(x, "abcdefghijklmnopqrstuvwxyz"))
        kind = "stitched" if apart else "one take"
        for known, length in (("known", [len(text) for text in texts]), ("unknown", None)):
            guesses = tree.best_guesses(tree.chances(scores, 0.5, length))
            right.setdefault(f"{kind}, length {known}", []).extend(
                map(ordered_letter_accuracy, texts, guesses)
            )
    return {kind: round(100 * float(np.mean(scores)), 1) for kind, scores in right.items()}


def train(config: Config, device: str = "cuda") -> dict:
    torch.manual_seed(config.seed)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.8)  # beyond this, Windows gets very slow
    rng = torch.Generator(device).manual_seed(config.seed)
    split = split_writers(load_uji(), config)
    assert config.without in ("", *INGREDIENTS)
    library = None if config.without == "pens" else load_library(device)

    def conditions(batch: int):
        s = measured_settings(batch, rng, library) if library else random_settings(batch, rng)
        if config.without == "taps":
            s.tap[:] = -200
        if config.without == "wavering":
            s.flutter[:] = s.shimmer[:] = 0
        return s if config.without == "hand" else with_hand(s, rng)

    pages = Pages(
        split["train"] + ([] if config.without == "school" else pupils()),
        config.letters,
        vary=config.without != "variety",
        speed=config.without != "speed",
        seed=config.seed,
    )
    batches = torch.utils.data.DataLoader(
        pages, batch_size=None, num_workers=config.workers, pin_memory=True
    )

    model = WordNet(config.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), config.learning_rate, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, config.learning_rate, config.steps, pct_start=0.1
    )
    log, recent, started = [], [], time.time()
    for step, batch in zip(range(1, config.steps + 1), batches, strict=False):
        movement, volume, labels, ends = (x.to(device, non_blocking=True) for x in batch)
        model.train()
        with torch.no_grad():
            x = listen_to(movement, volume, conditions, rng, config.gate)
        with torch.autocast(device, torch.bfloat16):
            heard = model(x)
        count, length = labels.shape
        loss = nn.functional.ctc_loss(
            heard.transpose(0, 1),
            labels,
            torch.full((count,), heard.shape[1], device=device),
            torch.full((count,), length, device=device),
            blank=BLANK,
            zero_infinity=True,
        )  # averaged per letter
        recent.append(loss.detach())
        if (help_needed := 1 - 2 * step / config.steps) > 0:  # fades out halfway
            loss = loss + help_needed * guidance(heard, labels, ends)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step % 1000 == 0 or step == config.steps:
            log.append(
                {"step": step, "loss per letter": round(torch.stack(recent).mean().item(), 3)}
            )
            recent = []
            log[-1]["synthetic words (OLA %)"] = check(
                model, split["validation"], device, gated=config.gate
            )
            print(log[-1], f"{step / (time.time() - started):.1f} steps/s", flush=True)

    folder = Path("runs") / config.name
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "hidden": config.hidden, "letters": LETTERS},
        folder / "model.pt",
    )
    results = {
        "config": asdict(config),
        "parameters": sum(p.numel() for p in model.parameters()),
        "log": log,
    }
    if "test" in split:
        results["synthetic words by test writers (OLA %)"] = check(
            model, split["test"], device, gated=config.gate
        )
    (folder / "results.json").write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in asdict(Config()).items():
        flag = f"--{name.replace('_', '-')}"
        if isinstance(default, bool):
            parser.add_argument(flag, action="store_true")
        else:
            parser.add_argument(flag, type=type(default), default=default)
    train(Config(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
