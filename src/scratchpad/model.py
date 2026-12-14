"""Small networks that name the letters in a recording."""

import string

import torch
from torch import nn

from scratchpad.features import BANDS

LETTERS = string.ascii_lowercase + string.ascii_uppercase
INDEX = {letter: i for i, letter in enumerate(LETTERS)}
BLANK = len(LETTERS)  # the word model's answer while no new letter is finished
FRAMES_PER_STEP = 8  # the word model answers once every 8 frames (40 ms)


class Listener(nn.Module):
    """Looks for local patterns in the spectrogram, then reads them in both directions.

    Input: (batch, BANDS, frames) from `features`. Output: (batch, steps, 2 * hidden), where each
    of the `halvings` makes the 5 ms frames twice as long.
    """

    def __init__(self, hidden: int, dropout: float, halvings: int):
        super().__init__()
        channels = (32, 64, 96, 128)
        layers, inputs = [], 1
        for i, outputs in enumerate(channels):
            stride = (2, 2) if i < halvings else (2, 1)
            layers += [
                nn.Conv2d(inputs, outputs, 5 if i == 0 else 3, stride, 2 if i == 0 else 1),
                nn.BatchNorm2d(outputs),
                nn.GELU(),
            ]
            inputs = outputs
        self.look = nn.Sequential(*layers, nn.Dropout2d(dropout))
        height = BANDS
        for _ in channels:
            height = (height + 1) // 2
        self.squeeze = nn.Linear(channels[-1] * height, hidden)
        # Two GRUs with dropout between them. The GRU's own dropout option does the same, but with
        # PyTorch 2.15 on Windows it makes Python crash on exit.
        self.read = nn.GRU(hidden, hidden, bidirectional=True, batch_first=True)
        self.pause = nn.Dropout(dropout)
        self.read_again = nn.GRU(2 * hidden, hidden, bidirectional=True, batch_first=True)

    def listen(self, x: torch.Tensor) -> torch.Tensor:
        patterns = self.look(x[:, None]).flatten(1, 2).transpose(1, 2)
        steps, _ = self.read(nn.functional.gelu(self.squeeze(patterns)))
        steps, _ = self.read_again(self.pause(steps))
        return steps


class LetterNet(Listener):
    """Names the one letter in a recording. Output: a score for each of LETTERS."""

    def __init__(self, hidden: int = 128, dropout: float = 0.2):
        super().__init__(hidden, dropout, halvings=2)
        self.attend = nn.Linear(2 * hidden, 1)
        self.name = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, len(LETTERS)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        steps = self.listen(x)
        focus = self.attend(steps).softmax(dim=1)
        return self.name((focus * steps).sum(1))


class WordNet(Listener):
    """Names letters as they go by.

    Output: (batch, steps, letters + blank) log-probabilities, one step every 40 ms. They are for
    the CTC loss in training and for WordTree afterwards.
    """

    def __init__(self, hidden: int = 256, dropout: float = 0.2):
        super().__init__(hidden, dropout, halvings=3)
        self.name = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, len(LETTERS) + 1))

    def forward(self, x: torch.Tensor, alphabet: str = LETTERS) -> torch.Tensor:
        scores = self.name(self.listen(x)).float()
        blank = scores[..., BLANK:]
        return torch.cat([only(scores[..., :BLANK], alphabet), blank], -1).log_softmax(-1)


def only(scores: torch.Tensor, letters: str) -> torch.Tensor:
    """Rule out every letter that isn't in `letters`."""
    allowed = torch.full((len(LETTERS),), float("-inf"), device=scores.device)
    allowed[[INDEX[x] for x in letters]] = 0
    return scores + allowed
