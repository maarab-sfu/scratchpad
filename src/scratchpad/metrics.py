"""Scoring. The main metric is Ordered Letter Accuracy (OLA), as used by the Unwritten Benchmark."""


def ordered_letter_accuracy(truth: str, guess: str) -> float:
    """Share of letter positions in `truth` where `guess` has the same letter.

    The benchmark only defines OLA for guesses of the right length. Here a guess that is too
    short counts as wrong in the missing positions, and extra letters are ignored.
    """
    if not truth:
        raise ValueError("truth must contain at least one letter")
    return sum(t == g for t, g in zip(truth, guess, strict=False)) / len(truth)


def mean_ola(truths: list[str], guesses: list[str]) -> float:
    """Average OLA over words, every word counting the same."""
    if len(truths) != len(guesses):
        raise ValueError("truths and guesses must have the same length")
    if not truths:
        raise ValueError("need at least one word")
    return sum(map(ordered_letter_accuracy, truths, guesses)) / len(truths)
