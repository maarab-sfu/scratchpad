import numpy as np
import pytest

from scratchpad.metrics import clustered_ci, mean_ola, ordered_letter_accuracy


def test_example_from_the_benchmark_paper():
    # "if the correct word is 'cat' and the model guesses 'bot', only the 't' matches"
    assert ordered_letter_accuracy("cat", "bot") == pytest.approx(1 / 3)


def test_right_letters_in_the_wrong_place_score_nothing():
    assert ordered_letter_accuracy("no", "on") == 0


def test_short_guess_loses_the_missing_positions():
    assert ordered_letter_accuracy("word", "wo") == 0.5


def test_padding_a_guess_does_not_help():
    assert ordered_letter_accuracy("is", "isle") == 0.5


def test_words_count_equally_whatever_their_length():
    assert mean_ola(["at", "house"], ["at", "xxxxx"]) == 0.5


def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        ordered_letter_accuracy("", "a")
    with pytest.raises(ValueError):
        mean_ola(["a"], [])


def test_repeated_recordings_do_not_shrink_the_error_margin():
    rng = np.random.default_rng(0)
    correct = rng.integers(0, 2, size=40).astype(float)  # 40 recordings, right or wrong
    once = clustered_ci(correct, range(40))
    hundred_times = clustered_ci(np.repeat(correct, 100), np.repeat(range(40), 100))
    assert hundred_times == pytest.approx(once)
