"""Train the letter model on synthetic pen sounds only.

Run with `python -m scratchpad.train --name rough`. The weights and scores go to runs/<name>/.
"""

import argparse
import json
import string
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scratchpad.features import features
from scratchpad.model import INDEX, LETTERS, LetterNet, only
from scratchpad.movement import COLUMNS, letter_movement, place, steady, varied
from scratchpad.pens import PenLetter, load_uji
from scratchpad.sound import random_settings, render
from scratchpad.texture import load_library, measured_settings


@dataclass
class Config:
    name: str = "rough"
    steps: int = 6000
    batch: int = 256
    learning_rate: float = 2e-3
    variants: int = 24  # versions of each letter, with different tempo, pauses and position
    frames: int = 800  # 4 seconds
    slowest: float = 0.4  # tempo compared with the original writing
    fastest: float = 1.5
    validation_writers: int = 6
    seed: int = 0
    cues: str = "all"  # "rhythm" keeps only when the pen lands and lifts
    shuffle_labels: bool = False  # a control: with wrong answers, nothing should be learned
    vary: bool = False  # change the shape, timing and pen lifts of every version of a letter
    sound: str = "random"  # "measured" borrows the sound of real pens (see texture.py)


def split_writers(samples: list[PenLetter], config: Config) -> dict[str, list[PenLetter]]:
    """Training, validation and test letters. No writer appears in more than one."""
    writers = sorted({s.writer for s in samples if s.split == "train"})
    held_out = set(np.random.default_rng(0).permutation(writers)[: config.validation_writers])
    return {
        "train": [s for s in samples if s.split == "train" and s.writer not in held_out],
        "validation": [s for s in samples if s.writer in held_out],
        "test": [s for s in samples if s.split == "test"],
    }


def movements(samples, variants: int, config: Config, seed: int, device, vary: bool = False):
    """Many versions of every letter, with different tempo, pauses and position, on the GPU."""
    rng = np.random.default_rng(seed)
    pool = np.zeros((len(samples) * variants, config.frames, COLUMNS), np.float16)
    labels = np.zeros(len(pool), np.int64)
    for i in range(len(pool)):
        sample = samples[i % len(samples)]
        tempo = np.exp(rng.uniform(np.log(config.slowest), np.log(config.fastest)))
        movement = letter_movement(varied(sample, rng) if vary else sample, rng, tempo)
        if config.cues == "rhythm":
            movement = steady(movement)
        pool[i] = place(movement, config.frames, rng)
        labels[i] = INDEX[sample.text]
    return torch.from_numpy(pool).to(device), torch.from_numpy(labels).to(device)


@torch.no_grad()
def accuracy(model: nn.Module, pool, labels, rng: torch.Generator, batch: int = 256) -> dict:
    """Share of letters named correctly, when it is known whether they are capitals."""
    model.eval()
    scores = []
    for start in range(0, len(pool), batch):
        part = pool[start : start + batch].float()
        scores.append(model(features(render(part, random_settings(len(part), rng), rng))).float())
    scores = torch.cat(scores)
    out = {}
    for case, letters in (
        ("lowercase", string.ascii_lowercase),
        ("capitals", string.ascii_uppercase),
    ):
        chosen = torch.isin(labels, torch.tensor([INDEX[x] for x in letters], device=labels.device))
        ranked = only(scores[chosen], letters).argsort(1, descending=True)
        right = ranked == labels[chosen][:, None]
        out[case] = {
            f"top {k}": round(100 * right[:, :k].any(1).float().mean().item(), 1) for k in (1, 5)
        }
    return out


def train(config: Config, device: str = "cuda") -> dict:
    torch.manual_seed(config.seed)
    rng = torch.Generator(device).manual_seed(config.seed)
    split = split_writers(load_uji(), config)
    started = time.time()
    pool, labels = movements(
        split["train"], config.variants, config, config.seed, device, config.vary
    )
    if config.sound == "measured":
        library = load_library(device)
        conditions = lambda batch: measured_settings(batch, rng, library)  # noqa: E731
    else:
        conditions = lambda batch: random_settings(batch, rng)  # noqa: E731
    if config.shuffle_labels:  # mix up the letters, the same way for every version of one
        wrong = torch.randperm(len(split["train"]), generator=rng, device=device)
        labels = labels[: len(wrong)][wrong].repeat(config.variants)
    check = movements(split["validation"], 4, config, 1, device)
    print(f"{len(pool):,} movements ready in {time.time() - started:.0f} s", flush=True)

    model = LetterNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), config.learning_rate, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, config.learning_rate, config.steps, pct_start=0.1
    )
    loss_of = nn.CrossEntropyLoss(label_smoothing=0.05)
    log, started = [], time.time()
    for step in range(1, config.steps + 1):
        model.train()
        pick = torch.randint(len(pool), (config.batch,), generator=rng, device=device)
        with torch.no_grad():
            audio = render(pool[pick].float(), conditions(config.batch), rng)
            x = features(audio)
        with torch.autocast(device, torch.bfloat16):
            loss = loss_of(model(x), labels[pick])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % 500 == 0 or step == config.steps:
            scores = accuracy(model, *check, torch.Generator(device).manual_seed(2))
            log.append({"step": step, "loss": round(loss.item(), 3), **scores})
            speed = step / (time.time() - started)
            print(
                f"step {step:>6}  loss {loss.item():.3f}  {scores}  {speed:.1f} steps/s", flush=True
            )

    test = movements(split["test"], 4, config, 3, device)
    results = {
        "config": asdict(config),
        "parameters": sum(p.numel() for p in model.parameters()),
        "synthetic sound, validation writers": log[-1],
        "synthetic sound, test writers": accuracy(
            model, *test, torch.Generator(device).manual_seed(4)
        ),
        "log": log,
    }
    folder = Path("runs") / config.name
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "letters": LETTERS}, folder / "model.pt")
    (folder / "results.json").write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "log"}, indent=2))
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
