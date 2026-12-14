import pytest

from scratchpad.baselines import LetterGuesser


@pytest.fixture(scope="module")
def guesser():
    return LetterGuesser(words_per_length=200)


def test_guess_has_the_right_length(guesser):
    assert [len(guesser.guess(n)) for n in range(2, 7)] == [2, 3, 4, 5, 6]


def test_guesser_never_learns_from_the_word_it_is_scored_on(guesser):
    guesser.words[2], guesser.counts[2] = ["ab", "cd", "ce"], None
    from collections import Counter

    guesser.counts[2] = [Counter("acc"), Counter("bde")]
    assert guesser.guess(2) == "cb"
    assert guesser.guess(2, unseen="ab") == "cd"  # without "ab", b is no longer known
