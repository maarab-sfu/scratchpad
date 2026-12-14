import torch

from scratchpad.features import BANDS
from scratchpad.model import INDEX, LETTERS, LetterNet, only
from scratchpad.pens import PenLetter
from scratchpad.train import Config, split_writers


def test_one_score_per_letter_for_any_length():
    model = LetterNet().eval()
    for frames in (200, 800):
        assert model(torch.zeros(3, BANDS, frames)).shape == (3, len(LETTERS))


def test_only_rules_out_other_letters():
    scores = only(torch.randn(10, len(LETTERS)), "abc")
    assert set(scores.argmax(1).tolist()) <= {INDEX[x] for x in "abc"}


def test_no_writer_is_in_two_splits():
    samples = [PenLetter("a", f"trn_{i:02}", "train", ()) for i in range(40)]
    samples += [PenLetter("a", f"tst_{i:02}", "test", ()) for i in range(20)]
    split = split_writers(samples, Config())
    writers = [{s.writer for s in part} for part in split.values()]
    assert [len(w) for w in writers] == [34, 6, 20]
    assert not (writers[0] & writers[1] or writers[0] & writers[2] or writers[1] & writers[2])
