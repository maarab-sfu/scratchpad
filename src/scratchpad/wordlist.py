"""Combine what the model heard with a list of English words.

The word list is the one behind the "guessing without listening" baseline: the 500 most common
words of each length, all equally likely. If the model heard nothing, the two make the same guess.
Any gain over the baseline therefore comes from listening.
"""

import torch

from scratchpad.baselines import LetterGuesser
from scratchpad.model import BLANK, INDEX

NEVER = float("-inf")


def common_words(per_length: int = 500, lengths=range(2, 7)) -> list[str]:
    return [w for words in LetterGuesser(per_length, lengths).words.values() for w in words]


class WordTree:
    """Scores every word in a list against a recording, in one pass.

    Words that begin the same way share the work, as branches of a tree. The result is exact: the
    same number as running the CTC loss on each word.
    """

    def __init__(self, words: list[str], device="cpu"):
        self.words, self.device = words, device
        nodes, parent, letter = {"": 0}, [0], [0]
        for word in words:
            for end in range(1, len(word) + 1):
                if word[:end] not in nodes:
                    nodes[word[:end]] = len(nodes)
                    parent.append(nodes[word[: end - 1]])
                    letter.append(INDEX[word[end - 1]])
        self.parent = torch.tensor(parent, device=device)
        self.letter = torch.tensor(letter, device=device)
        self.twice = self.letter == self.letter[self.parent]  # such as the second l in "all"
        self.twice[self.parent == 0] = False
        self.ends = torch.tensor([nodes[w] for w in words], device=device)

        longest = max(map(len, words))
        self.lengths = torch.tensor([len(w) for w in words], device=device)
        self.spelling = torch.tensor(
            [[INDEX[x] for x in w] + [0] * (longest - len(w)) for w in words], device=device
        )

    def score(self, heard: torch.Tensor) -> torch.Tensor:
        """Log-likelihood of every word, (clips, words), from (clips, steps, letters + blank)."""
        heard = heard.to(self.device)
        letter_last = heard.new_full((len(heard), len(self.parent)), NEVER)
        blank_last = letter_last.clone()
        blank_last[:, 0] = 0
        for now in heard.unbind(1):
            arrive = blank_last[:, self.parent].logaddexp(
                letter_last[:, self.parent].masked_fill(self.twice, NEVER)
            )
            arrive[:, 0] = NEVER
            stay = blank_last.logaddexp(letter_last)
            letter_last = now[:, self.letter] + letter_last.logaddexp(arrive)
            blank_last = now[:, BLANK, None] + stay
        return letter_last.logaddexp(blank_last)[:, self.ends]

    def chances(self, scores: torch.Tensor, trust: float, length=None, bonus: float = 0.0):
        """Probability of every word, (clips, words).

        `trust` is how much to believe the ears over the word list. `length` gives the length of
        the word in each clip, if it is known. If not, `bonus` is added to the score of a word for
        each of its letters, because the ears miss letters more often than they make them up.
        """
        scores = trust * (scores + bonus * self.lengths)
        if length is not None:
            length = torch.as_tensor(length, device=self.device).reshape(-1, 1)
            scores = scores.masked_fill(self.lengths != length, NEVER)
        else:  # every length is equally likely, however many words have it
            scores = scores - torch.bincount(self.lengths)[self.lengths].log()
        return scores.softmax(1)

    def best_guesses(self, chances: torch.Tensor) -> list[str]:
        """The string with the best expected Ordered Letter Accuracy, for every clip.

        It votes on each position separately, so the result doesn't have to be a word.
        """
        clips, longest = len(chances), self.spelling.shape[1]
        totals, spellings = [], []
        for length in range(1, longest + 1):
            share = chances / self.lengths.clamp(min=length)
            votes = share.new_zeros(length, clips, len(INDEX))
            for i in range(length):
                use = self.lengths > i
                votes[i].index_add_(1, self.spelling[use, i], share[:, use])
            top = votes.max(2)
            totals.append(top.values.sum(0))
            spellings.append(top.indices.T.tolist())
        best = torch.stack(totals).argmax(0).tolist()
        return ["".join(LETTER[i] for i in spellings[b][clip]) for clip, b in enumerate(best)]


LETTER = {i: letter for letter, i in INDEX.items()}
