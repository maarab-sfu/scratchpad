import itertools
from dataclasses import replace

import numpy as np
import pytest
import torch

from scratchpad.baselines import LetterGuesser
from scratchpad.model import BLANK, INDEX, LETTERS, WordNet
from scratchpad.movement import LAND, LIFT, PRESS, SPEED, TOUCH
from scratchpad.pens import PenLetter
from scratchpad.train_words import guidance
from scratchpad.wordlist import WordTree, common_words
from scratchpad.writing import Pages, bridge, imagine, join, plain, slide, write

CPU = "cpu"


def stroke(*corners, points=30):
    """A pen stroke through the corners, with evenly spaced points."""
    at = np.linspace(0, len(corners) - 1, points)
    corners = np.array(corners, float)
    return np.c_[[np.interp(at, range(len(corners)), corners[:, i]) for i in (0, 1)]].T


def pen(text):
    strokes = [stroke((0, 0), (1, 8), (4, 2))]
    if text in "ijtx":
        strokes.append(stroke((-1, 3), (3, 3), points=12))
    return PenLetter(text, "someone", "train", tuple(strokes))


SAMPLES = [pen(x) for x in LETTERS for _ in range(2)]


# Apart, "cite" takes six strokes: c, i, its dot, t, its cross, e. Joined, it takes one long stroke,
# then the dot and the cross.
@pytest.mark.parametrize(("joins", "strokes", "begins"), [(0.0, 6, 4), (1.0, 3, 1)])
def test_joined_letters_keep_the_pen_down(joins, strokes, begins):
    rng = np.random.default_rng(0)
    word = write([pen(x) for x in "cite"], replace(plain(rng), joins=joins), rng)
    assert word.text == "cite"
    assert word.movement[:, LAND].sum() == word.movement[:, LIFT].sum() == strokes
    assert len(word.starts) == begins
    assert (word.movement[word.starts, LAND] == 1).all()
    assert (word.movement[word.ends, TOUCH] == 1).all()
    assert word.ends == sorted({*word.ends})
    if not joins:
        assert (word.movement[word.ends, LIFT] == 1).all()


def test_sliding_writes_a_letter_in_one_stroke():
    bar, stem = stroke((0, 0), (6, 0)), stroke((3, 0), (3, 8))
    rng = np.random.default_rng(0)
    (whole,) = slide([bar, stem], rng)
    steps = np.hypot(*np.diff(whole, axis=0).T)
    assert steps.sum() == pytest.approx(6 + 3 + 8, rel=0.02)  # the bar, back to its middle, down
    assert steps.max() < 0.5
    dot = np.array([[3.0, -2.0], [3.2, -2.0]])
    assert len(slide([stem, dot], rng)) == 2


def test_joined_cursive_flows_into_the_next_letter():
    """The pen is already halfway up, so it doesn't go back to the line first."""
    first, rising = stroke((0, -5), (2, 0), (4, -2.5)), stroke((6, 0), (8, -5), (9, 0))
    path = join(first, rising)
    after = path[len(first) :]
    assert after[0, 1] < -2 and after[:, 1].min() == pytest.approx(-5, abs=0.2)
    from_the_top = stroke((6, -5), (6, 0))
    assert len(join(first, from_the_top)) >= len(first) + len(from_the_top)


def test_a_settled_pen_lands_before_it_moves():
    rng = np.random.default_rng(0)
    slow = replace(plain(rng), settle=0.2, press=3.0)
    word = write([pen("l"), pen("t")], slow, rng)
    for start in word.starts:
        assert word.movement[start, LAND] == 1
        assert (word.movement[start : start + 10, SPEED] == 0).all()
        assert (word.movement[start : start + 10, TOUCH] == 1).all()
    assert (word.movement[word.ends, TOUCH] == 1).all()
    assert word.movement[:, PRESS].std() > 0


def test_stitched_letters_are_far_apart():
    rng = np.random.default_rng(0)
    together = write([pen(x) for x in "abc"], plain(rng), rng)
    apart = write([pen(x) for x in "abc"], plain(rng), rng, apart=2.5)
    assert len(apart.starts) == 3
    for start in apart.starts[1:]:
        assert not apart.movement[start - 70 : start, TOUCH].any()  # at least 0.35 s of silence
    assert len(apart.movement) > len(together.movement) + 100


def test_a_bridge_connects_without_repeating_points():
    a, b = stroke((0, 0), (0, 5)), stroke((4, 5), (4, 0))
    path = np.concatenate([a, bridge(a, b), b])
    assert np.hypot(*np.diff(path, axis=0).T).max() < 0.5


def test_a_batch_holds_every_word_in_full():
    batch = Pages(SAMPLES, letters=24, longest=4).batch(np.random.default_rng(1))
    movement, volume, labels, ends = batch
    assert movement.shape[:2] == volume.shape
    assert labels.shape == ends.shape
    assert (movement[..., TOUCH].gather(1, ends) == 1).all()
    assert movement.shape[1] % 200 == 0
    assert labels.shape[0] == movement.shape[0] == 24 // labels.shape[1]
    assert (movement[..., TOUCH].sum(1) > 0).all()
    for row in labels.tolist():
        word = "".join(LETTERS[i] for i in row)
        assert word.islower() or word.isupper()


def test_long_words_fit_without_absurd_speeds():
    pages = Pages(SAMPLES, frames=1600)
    rng = np.random.default_rng(0)
    for _ in range(60):
        word = pages.spell("qwertyu", rng, apart=True)
        assert len(word.movement) <= 1600
        assert word.movement[:, SPEED].max() < 1000  # mm/s


def test_imagined_people_differ():
    rng = np.random.default_rng(0)
    people = [imagine(rng) for _ in range(40)]
    assert len({p.tempo for p in people}) == 40
    assert {p.joins for p in people} == {0.0, 0.5, 1.0}


def heard(clips=3, steps=12, seed=0):
    rng = torch.Generator().manual_seed(seed)
    return torch.randn(clips, steps, len(LETTERS) + 1, generator=rng).double().log_softmax(-1)


def test_tree_scores_match_the_ctc_loss():
    words = ["a", "ab", "all", "aa", "bab", "abba", "ball"]
    scores = WordTree(words).score(heard())
    for (clip, log_probs), (w, word) in itertools.product(enumerate(heard()), enumerate(words)):
        loss = torch.nn.functional.ctc_loss(
            log_probs[:, None],
            torch.tensor([[INDEX[x] for x in word]]),
            [len(log_probs)],
            [len(word)],
            blank=BLANK,
            reduction="sum",
        )
        assert scores[clip, w].item() == pytest.approx(-loss.item(), abs=1e-6)


def test_hearing_nothing_gives_the_baseline_guess():
    tree = WordTree(common_words())
    silence = torch.zeros(1, len(tree.words))
    for length in range(2, 7):
        (guess,) = tree.best_guesses(tree.chances(silence, 1.0, length))
        # Ties can go either way, so compare how many words agree instead of the letters.
        words, baseline = LetterGuesser().words[length], LetterGuesser().guess(length)
        votes = [
            sum(a == b for w in words for a, b in zip(w, g, strict=True)) for g in (guess, baseline)
        ]
        assert len(guess) == length
        assert votes[0] == votes[1]


def test_a_clear_recording_is_read_correctly():
    tree = WordTree(common_words())
    log_probs = torch.full((1, 12, len(LETTERS) + 1), -8.0)
    for step, letter in enumerate("w_o_r__d_s__"):
        log_probs[0, step, BLANK if letter == "_" else INDEX[letter]] = 0
    scores = tree.score(log_probs.log_softmax(-1))
    for length in (None, 5):
        assert tree.best_guesses(tree.chances(scores, 1.0, length)) == ["words"]


def test_guessing_together_matches_guessing_alone():
    tree = WordTree(common_words())
    scores = tree.score(heard(clips=6, steps=20))
    lengths = [2, 3, 4, 5, 6, 4]
    together = tree.best_guesses(tree.chances(scores, 0.7, lengths))
    assert [len(guess) for guess in together] == lengths
    for i, length in enumerate(lengths):
        assert tree.best_guesses(tree.chances(scores[i, None], 0.7, length)) == [together[i]]


def test_the_bonus_favours_long_words_only_when_listening():
    tree = WordTree(common_words())
    scores = tree.score(heard())

    def letters(trust, bonus, length=None):
        return (tree.chances(scores, trust, length, bonus) * tree.lengths).sum(1)

    assert (letters(0.5, 5) > letters(0.5, 0)).all()
    torch.testing.assert_close(letters(0, 5), letters(0, 0))
    torch.testing.assert_close(tree.chances(scores, 0.5, 4, bonus=5), tree.chances(scores, 0.5, 4))


def test_guidance_is_lowest_when_letters_are_named_as_they_end():
    labels, ends = torch.tensor([[3, 5]]), torch.tensor([[40, 100]])

    def loss(at):
        scores = torch.zeros(1, 20, len(LETTERS) + 1)
        scores[..., BLANK] = 9
        for step, letter in zip(at, (3, 5), strict=True):
            scores[0, step, BLANK], scores[0, step, letter] = 0, 9
        return guidance(scores.log_softmax(-1), labels, ends).item()

    assert loss((5, 12)) < 0.05
    assert loss((9, 16)) > 5


def test_word_net_only_hears_the_allowed_letters():
    model = WordNet(hidden=16).eval()
    out = model(torch.randn(2, 40, 80), alphabet="abc")
    assert out.shape == (2, 10, len(LETTERS) + 1)
    chances = out.exp()
    torch.testing.assert_close(chances.sum(-1), torch.ones(2, 10))
    assert chances[..., INDEX["d"]].max() == 0
