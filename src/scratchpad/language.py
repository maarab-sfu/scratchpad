"""Models of English, and readers that combine them with what the word model heard.

Text is reduced to 27 symbols: a space and the capitals A to Z. The spelling model gives the
chances of the next symbol from the few symbols before it. It counts how often each run of symbols
appears in public-domain books, and smooths the counts with interpolated Kneser-Ney (Chen and
Goodman, "An Empirical Study of Smoothing Techniques for Language Modeling", 1999). The word
readers pick whole words from the books' vocabulary instead, either on their own or with GPT-2,
which judges each word from all the words before it.

The readers assume that the letters are written one at a time and that the gaps between words can
be seen, so they know how many letters each word has.
"""

import collections
import re
import string
import unicodedata

import numpy as np

SYMBOLS = " " + string.ascii_uppercase
SIZE = len(SYMBOLS)
SPACE = 0


def book(raw: str) -> str:
    """The text of a Project Gutenberg book, without the licence before and after it."""
    start = re.search(r"\*\*\* *START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*", raw, re.I)
    end = re.search(r"\*\*\* *END OF (THE|THIS) PROJECT GUTENBERG EBOOK", raw, re.I)
    return raw[start.end() if start else 0 : end.start() if end else len(raw)]


def plain(text: str) -> str:
    """Capitals and single spaces only: "Don't—stop, Brontë!" becomes "DONT STOP BRONTE"."""
    text = re.sub("['\u2019]", "", text)  # apostrophes join, other marks separate
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return " ".join(re.sub("[^A-Z]+", " ", text.upper()).split())


def symbols(text: str) -> np.ndarray:
    """A plain text as numbers: 0 for a space, 1 to 26 for A to Z."""
    raw = np.frombuffer(text.encode("ascii"), dtype=np.uint8).astype(np.int64)
    return np.where(raw == ord(" "), SPACE, raw - ord("A") + 1)


def grams(codes: np.ndarray, n: int) -> np.ndarray:
    """Every run of n symbols as one number, with the last symbol as the lowest digit."""
    count = len(codes) - n + 1
    out = np.zeros(max(count, 0), dtype=np.int64)
    for i in range(n):
        out = out * SIZE + codes[i : i + count]
    return out


def discount(counts: np.ndarray) -> float:
    once, twice = (counts == 1).sum(), (counts == 2).sum()
    return once / (once + 2 * twice) if once + 2 * twice else 0.5


class Spelling:
    """Chances of the next symbol after up to `order - 1` symbols, learned from a plain text."""

    def __init__(self, text: str, order: int = 7):
        self.order = order
        codes = symbols(text)
        self.counted, self.preceded = {}, {}
        for n in range(order, 0, -1):
            keys, counts = np.unique(grams(codes, n), return_counts=True)
            self.counted[n] = keys, counts, discount(counts)
            if n < order:  # in how many different places each run appears, for Kneser-Ney
                keys, counts = np.unique(self.counted[n + 1][0] % SIZE**n, return_counts=True)
                self.preceded[n] = keys, counts, discount(counts)

    def chances(self, before: np.ndarray, order: int | None = None) -> np.ndarray:
        """Chances of each symbol, (len(before), 27), after each history in `before`.

        A history is the last symbols as one number, as `grams` makes them. A smaller `order` uses
        fewer of them. Use it when fewer are known, as at the start of a text: a history padded
        with spaces never appears in the books, so the model would fall back on its counts of
        what follows in new places, which are meant for other cases and say little about how
        words begin.
        """
        order = order or self.order
        chances = np.full((len(before), SIZE), 1 / SIZE)
        for n in range(1, order + 1):
            keys, counts, d = self.counted[n] if n == order else self.preceded[n]
            wanted = (before % SIZE ** (n - 1))[:, None] * SIZE + np.arange(SIZE)
            at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
            found = np.where(keys[at] == wanted, counts[at], 0)
            total = found.sum(1, keepdims=True)
            kinds = (found > 0).sum(1, keepdims=True)
            mixed = (np.maximum(found - d, 0) + d * kinds * chances) / np.maximum(total, 1)
            chances = np.where(total > 0, mixed, chances)  # a history never seen: use fewer
        return chances

    def bits(self, text: str, order: int | None = None, batch: int = 100_000) -> float:
        """Bits per symbol needed to write down a plain text that follows a space."""
        order = order or self.order
        codes = symbols(text)
        padded = np.concatenate([np.zeros(order - 1, dtype=np.int64), codes])
        before = grams(padded[:-1], order - 1) if order > 1 else np.zeros(len(codes), np.int64)
        known = np.minimum(order, np.arange(len(codes)) + 2)  # the space, and the text so far
        total = 0.0
        for n in np.unique(known):
            where = np.flatnonzero(known == n)
            for start in range(0, len(where), batch):
                part = where[start : start + batch]
                chances = self.chances(before[part], n)
                total -= np.log2(chances[np.arange(len(part)), codes[part]]).sum()
        return total / len(codes)


def read(
    spelling: Spelling,
    heard: np.ndarray,
    lengths: list[int],
    trust: float = 1.0,
    order: int | None = None,
    beam: int = 256,
) -> str:
    """The likeliest text, given what was heard and the length of each word.

    `heard` is (letters, 26): how well each letter from A to Z fits each written letter, as a
    log-likelihood, such as WordTree.score gives. `trust` scales it against the spelling model.
    A space is taken to come before the first word and after each word.
    """
    order = order or spelling.order
    keep = SIZE ** (order - 1)
    history, score, steps, row = np.zeros(1, dtype=np.int64), np.zeros(1), [], 0
    known = 1  # symbols known so far: the space before the first word
    letters = np.arange(1, SIZE)
    for length in lengths:
        for _ in range(length):
            chances = spelling.chances(history, min(order, known + 1))
            fit = np.log(chances[:, 1:]) + trust * heard[row]
            row, known = row + 1, known + 1
            parent = np.repeat(np.arange(len(history)), SIZE - 1)
            letter = np.tile(letters, len(history))
            following = (history[parent] * SIZE + letter) % keep
            history, score, kept = best_each(following, (score[:, None] + fit).ravel(), beam)
            steps.append((parent[kept], letter[kept]))
        chances = spelling.chances(history, min(order, known + 1))
        score, known = score + np.log(chances[:, SPACE]), known + 1
        history, score, kept = best_each(history * SIZE % keep, score, beam)
        steps.append((kept, np.full(len(kept), SPACE)))
    out, at = [], int(score.argmax())
    for parent, symbol in reversed(steps):
        out.append(SYMBOLS[symbol[at]])
        at = parent[at]
    return "".join(reversed(out)).strip()


def best_each(history: np.ndarray, score: np.ndarray, beam: int):
    """Of the guesses that end the same way, keep the best, then the `beam` best of those.

    Returns the histories and scores kept, and where they were in the input.
    """
    order = np.lexsort((-score, history))
    first = np.ones(len(order), dtype=bool)
    first[1:] = history[order[1:]] != history[order[:-1]]
    kept = order[first]
    if len(kept) > beam:
        kept = kept[np.argpartition(-score[kept], beam - 1)[:beam]]
    return history[kept], score[kept], kept


class Vocabulary:
    """The words of a plain text, grouped by length, with how often each is used."""

    def __init__(self, text: str):
        counts = collections.Counter(text.split())
        total = sum(counts.values())
        self.words: dict[int, list[str]] = {}
        for word in sorted(counts):
            self.words.setdefault(len(word), []).append(word)
        self.spelling, self.prior = {}, {}
        for n, words in self.words.items():
            self.spelling[n] = (symbols("".join(words)) - 1).reshape(len(words), n)
            self.prior[n] = np.log([counts[w] / total for w in words])

    def fit(self, heard: np.ndarray) -> np.ndarray:
        """How well each word with as many letters as `heard` (letters, 26) fits it."""
        n = len(heard)
        return heard[np.arange(n), self.spelling[n]].sum(1)

    def shortlist(self, heard: np.ndarray, trust: float, size: int):
        """The words that best fit what was heard and how common words are, best first.

        Returns the words, how well each fits the sound times `trust`, and the log of how often
        the books use it. With no known word of that length, the best letter for each sound is
        the only choice.
        """
        n = len(heard)
        if n not in self.words:
            letters = "".join(SYMBOLS[1 + i] for i in heard.argmax(1))
            return [letters], np.array([trust * heard.max(1).sum()]), np.zeros(1)
        fit = trust * self.fit(heard)
        best = np.argsort(-(fit + self.prior[n]), kind="stable")[:size]
        return [self.words[n][i] for i in best], fit[best], self.prior[n][best]


def read_words(vocabulary: Vocabulary, heard: np.ndarray, lengths: list[int], trust=1.0) -> str:
    """Each word on its own: the one that best fits the sound and how common words are."""
    out, row = [], 0
    for n in lengths:
        out.append(vocabulary.shortlist(heard[row : row + n], trust, 1)[0][0])
        row += n
    return " ".join(out)


def read_with_gpt2(
    gpt2,
    tokenizer,
    vocabulary: Vocabulary,
    heard: np.ndarray,
    lengths: list[int],
    trust: float = 1.0,
    beam: int = 8,
    shortlist: int = 100,
) -> str:
    """The likeliest words, as GPT-2 judges them from all the words before them.

    For each word, GPT-2 chooses among the `shortlist` words that best fit the sound and how
    common words are, and the `beam` best readings of the passage so far are kept. The first word
    is judged by how common it is instead: GPT-2 would judge it as the start of a document, and
    starts of documents don't look like lowercase text.
    """
    guesses = [(0.0, [], *gpt2.start())]
    row = 0
    for place, n in enumerate(lengths):
        words, fit, common = vocabulary.shortlist(heard[row : row + n], trust, shortlist)
        row += n
        tokens = [tokenizer.word(w.lower()) for w in words]
        totals = np.stack(
            [
                score
                + fit
                + (common if place == 0 else gpt2.word_chances(m, a, tokens).cpu().numpy())
                for score, _, m, a in guesses
            ]
        )
        following = []
        for flat in np.argsort(-totals.ravel(), kind="stable")[:beam]:
            g, k = divmod(int(flat), len(words))
            _, said, memory, after = guesses[g]
            if place < len(lengths) - 1:  # GPT-2 reads the word only if another one follows
                memory, after = gpt2.add(memory, tokens[k])
            following.append((totals[g, k], [*said, words[k]], memory, after))
        guesses = following
    return " ".join(guesses[0][1])
