"""Scoring. The main metric is Ordered Letter Accuracy (OLA), as used by the Unwritten Benchmark."""

import numpy as np


def ordered_letter_accuracy(truth: str, guess: str) -> float:
    """Share of letter positions where `guess` matches `truth`.

    The benchmark defines OLA only for guesses of the right length. Other guesses are scored over
    the longer of the two words, so neither stopping early nor padding a guess can help.
    """
    if not truth:
        raise ValueError("truth must contain at least one letter")
    matches = sum(t == g for t, g in zip(truth, guess, strict=False))
    return matches / max(len(truth), len(guess))


def mean_ola(truths: list[str], guesses: list[str]) -> float:
    """Average OLA over words, every word counting the same."""
    if len(truths) != len(guesses):
        raise ValueError("truths and guesses must have the same length")
    if not truths:
        raise ValueError("need at least one word")
    return sum(map(ordered_letter_accuracy, truths, guesses)) / len(truths)


def clustered_ci(values, clusters, weights=None, level=0.95, draws=10_000, seed=0):
    """Confidence interval for a weighted mean when values in the same cluster go together.

    Whole clusters are resampled, not single values. For stitched words, a cluster is one letter
    recording: hearing the same recording in 500 words is still one piece of evidence.
    """
    values = np.asarray(values, float)
    weights = np.ones_like(values) if weights is None else np.asarray(weights, float)
    _, index = np.unique(np.asarray(clusters), return_inverse=True)
    totals, sizes = np.bincount(index, values * weights), np.bincount(index, weights)
    picks = np.random.default_rng(seed).integers(len(totals), size=(draws, len(totals)))
    means = totals[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)
