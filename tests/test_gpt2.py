"""Checks of the home-made GPT-2. They need the weights, from `python -m scratchpad.download`."""

import pytest
import torch

from scratchpad.gpt2 import END, FOLDER, GPT2, Tokenizer

pytestmark = pytest.mark.skipif(
    not (FOLDER / "model.safetensors").exists(), reason="GPT-2 is not downloaded"
)


@pytest.fixture(scope="module")
def gpt2():
    return GPT2(), Tokenizer()


def test_words_become_gpt2_tokens(gpt2):
    _, tokenizer = gpt2
    assert tokenizer.word("the") == (262,)
    assert tokenizer.word("world") == (995,)
    assert len(tokenizer.word("zxq")) > 1


def test_gpt2_can_count(gpt2):
    model, tokenizer = gpt2
    tokens = [END] + [tokenizer.ids[p] for p in "1 , Ġ2 , Ġ3 , Ġ4 , Ġ5 , Ġ6 ,".split()]
    chances, _ = model(torch.tensor([tokens]))
    assert chances[0, -1].exp()[tokenizer.ids["Ġ7"]] > 0.9


def test_reading_word_by_word_matches_reading_at_once(gpt2):
    model, tokenizer = gpt2
    words = [tokenizer.word(w) for w in "the time traveller zxq smiled".split()]
    tokens = [END] + [t for word in words for t in word]
    at_once, _ = model(torch.tensor([tokens]))
    memory, after = model.start()
    place = 1  # where the next word's first token is
    for word in words:
        pieces = sum(at_once[0, place + i - 1, t] for i, t in enumerate(word))
        ends = at_once[0, place + len(word) - 1, model.new_word].logsumexp(0)
        assert abs(model.word_chances(memory, after, [word])[0] - (pieces + ends)) < 1e-3
        memory, after = model.add(memory, word)
        place += len(word)
