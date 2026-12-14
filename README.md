# ScratchPad

**Can a computer read handwriting just by listening to the pen?**

A pen scratching on paper gives away when each stroke starts, stops, speeds up and slows down. ScratchPad tries to turn that sound back into letters and words.

The twist is the training data. There is no large public collection of pen recordings with transcripts, so the model learns only from **synthetic pen sounds**, generated from public datasets of real pen movements. It is then tested on **real recordings** of people it has never heard.

> **Status: just started.** See the [plan](docs/PLAN.md) for what's done and what's next.

## How it's tested

The test is the [Unwritten Benchmark](https://riri-y.github.io/unwritten-benchmark/) (CVPR 2026 Findings): work out which word is being written from the sound alone. Scores are Ordered Letter Accuracy, the share of letters guessed correctly in the right position.

| Listener | Score |
|---|---|
| Best AI model in the paper (Gemini 2.5 Pro) | 10.04% |
| People | 19.47% |

The benchmark is never used for training. Its 3,497 words are stitched together from only 69 letter recordings, so a model trained on some of the words would already have heard the rest.

## Setup

Needs Python 3.11 or newer. Install PyTorch first, choosing the build for your hardware from [pytorch.org](https://pytorch.org/get-started/locally/). Then:

```
pip install -e ".[dev]"
pytest
```

## More detail

- [Plan](docs/PLAN.md): the research question, ground rules and steps
- [Data](docs/DATA.md): datasets, licences and credits
- [Research brief](docs/research-brief.md): earlier work and the thinking behind the project

## Privacy

If a phone on a desk can read what's being written next to it, that's a privacy risk as well as a handy input method. This project only uses public datasets recorded with consent, and any future recordings will follow the same rule.

## Licence

Code is [MIT](LICENSE). Datasets keep their own licences, listed in [docs/DATA.md](docs/DATA.md).

Built with help from [Claude Code](https://claude.com/claude-code).
