import numpy as np
import pytest
import torch

from scratchpad.language import (
    SIZE,
    Spelling,
    Vocabulary,
    book,
    grams,
    plain,
    read,
    read_with_gpt2,
    read_words,
    symbols,
)

TEXT = plain("The cat sat on the mat. The dog sat on the log. " * 20 + "That hat is the best hat.")


def test_plain_keeps_capitals_and_single_spaces():
    assert plain("Don't—stop,  Brontë\u2019s 2nd go!\n") == "DONT STOP BRONTES ND GO"


def test_book_drops_the_licence():
    raw = "Header\n*** START OF THE PROJECT GUTENBERG EBOOK 35 ***\nText.\n*** END OF THE PROJECT"
    assert book(raw + " GUTENBERG EBOOK 35 ***\nLicence").strip() == "Text."


@pytest.mark.parametrize("order", [1, 2, 4, 6])
def test_chances_add_up_to_one(order):
    spelling = Spelling(TEXT, order=6)
    rng = np.random.default_rng(0)
    seen = grams(symbols(TEXT), 5)[:50]
    unseen = rng.integers(0, SIZE**5, 50)
    chances = spelling.chances(np.concatenate([seen, unseen]), order)
    assert np.allclose(chances.sum(1), 1) and (chances > 0).all()


def test_spelling_learns_what_follows():
    spelling = Spelling(TEXT, order=3)
    after_th = grams(symbols("TH"), 2)
    assert spelling.chances(after_th)[0].argmax() == symbols("E")[0]
    assert spelling.bits(TEXT) < 1 < spelling.bits(TEXT, order=1) < np.log2(SIZE)


def test_reading_follows_the_ears_when_they_are_sure():
    spelling = Spelling(TEXT, order=4)
    words = ["ZQX", "MAT", "JUMBLE"]
    letters = symbols("".join(words)) - 1
    heard = np.full((len(letters), 26), -20.0)
    heard[np.arange(len(letters)), letters] = 0
    assert read(spelling, heard, [len(w) for w in words]) == "ZQX MAT JUMBLE"


def test_reading_without_ears_guesses_likely_english():
    spelling = Spelling(TEXT, order=5)
    assert read(spelling, np.zeros((6, 26)), [3, 3], trust=0) in {
        "THE CAT",
        "THE MAT",
        "THE DOG",
        "THE LOG",
    }


def test_a_passage_starts_the_way_words_start_in_the_books():
    # "TO" is common but always follows the same letter; "IS" is rarer but follows many letters.
    text = plain("TO " * 50 + " ".join(f"A{x} IS" for x in "BCDEFGHJKL"))
    assert read(Spelling(text, order=3), np.zeros((2, 26)), [2], trust=0) == "TO"


WORDS = plain("the cat sat on the mat " * 5 + "the cat ran " * 3)


def sure(words: str) -> np.ndarray:
    """What perfect ears would hear for these words."""
    letters = symbols(words.replace(" ", "")) - 1
    heard = np.full((len(letters), 26), -20.0)
    heard[np.arange(len(letters)), letters] = 0
    return heard


def test_words_alone_follow_sure_ears_and_otherwise_common_words():
    vocabulary = Vocabulary(WORDS)
    assert read_words(vocabulary, sure("ON THE MAT"), [2, 3, 3]) == "ON THE MAT"
    assert read_words(vocabulary, np.zeros((6, 26)), [3, 3], trust=0) == "THE THE"


class Remembering:
    """A stand-in for GPT-2 that only knows that MAT follows THE."""

    def start(self):
        return [], None

    def add(self, memory, tokens):
        return [*memory, tokens], None

    def word_chances(self, memory, after, words):
        follows_the = bool(memory) and memory[-1] == ("the",)
        return torch.tensor([5.0 if follows_the and w == ("mat",) else 0.0 for w in words])


class Spelled:
    def word(self, word):
        return (word,)


def test_the_gpt2_reader_uses_the_words_before():
    vocabulary = Vocabulary(WORDS)
    heard = sure("THE CAT")
    heard[3:, symbols("M")[0] - 1] = 0  # the second word could be CAT or MAT
    read = read_with_gpt2(Remembering(), Spelled(), vocabulary, heard, [3, 3], beam=4)
    assert read == "THE MAT"
