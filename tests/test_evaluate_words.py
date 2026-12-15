import pytest
import torch

from scratchpad.evaluate_words import bits_per_letter, score_all, summary
from scratchpad.metrics import mean_ola
from scratchpad.model import LETTERS
from scratchpad.wordlist import WordTree


def test_summary_matches_the_metric_even_for_long_guesses():
    items = [("standard", "cat", ["c", "a", "t"]), ("cursive", "at", ["a2", "t2"])]
    guesses = ["cot", "attic"]
    result = summary(items, guesses)
    assert result["OLA"] == pytest.approx(100 * mean_ola(["cat", "at"], guesses), abs=0.05)
    assert result["standard"] == pytest.approx(66.7)
    low, high = result["95% interval"]
    assert low <= result["OLA"] <= high


def test_bits_run_from_guessing_to_certain():
    truth = torch.arange(26)
    assert bits_per_letter(torch.zeros(26, 26), truth).mean() == pytest.approx(0, abs=1e-5)
    assert bits_per_letter(100 * torch.eye(26), truth).mean() == pytest.approx(4.70, abs=0.01)
    # Confident but wrong answers are worth no more than guessing.
    assert bits_per_letter(100 * torch.eye(26).roll(1, 0), truth).mean() < 0.01


def test_scoring_together_matches_scoring_alone():
    rng = torch.Generator().manual_seed(0)
    size = len(LETTERS) + 1
    clips = [torch.randn(n, size, generator=rng).log_softmax(-1) for n in (9, 14, 6)]
    tree = WordTree(["a", "bee", "cab"])
    alone = torch.cat([tree.score(clip[None]) for clip in clips])
    torch.testing.assert_close(score_all(clips, tree), alone)
