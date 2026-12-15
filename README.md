# ScratchPad

**Can a computer read handwriting just by listening to the pen?**

A pen scratching on paper gives away when each stroke starts, stops, speeds up and slows down. ScratchPad tries to turn that sound back into letters and words.

The twist is the training data. There is no large public collection of pen recordings with transcripts, so the model learns only from **synthetic pen sounds**, generated from public datasets of real pen movements. It is then tested on **real recordings** of people it has never heard.

> **Status: work in progress.** Trained on synthetic sound alone, the model reads real stitched words far better than guessing, but words written in one go remain hard. See the [plan](docs/PLAN.md) for what's next.

## First result

The first letter model named **11 of 67 real capital letters** correctly. Guessing gets 2 or 3, and would do this well about once in 20,000 tries. It had never heard a real pen.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/real_vs_synthetic_dark.png">
  <img alt="Spectrograms of the capitals O, T, X, K, H and E. The top row shows real pen recordings, the bottom row synthetic ones. Strokes show up as vertical bands in both." src="docs/img/real_vs_synthetic_light.png">
</picture>

*The same six capitals written with a real pen (top) and by the simulator (bottom). Each vertical band is a stroke, and the gaps are the pen moving through the air. The model only ever trains on sounds like the bottom row.*

It is still far from reliable. On synthetic capitals from new writers it gets 63% right, so most of what it learns doesn't carry over to real recordings yet.

## How it's tested

The test is the [Unwritten Benchmark](https://riri-y.github.io/unwritten-benchmark/) (CVPR 2026 Findings): work out which word is being written from the sound alone. Scores are Ordered Letter Accuracy, the share of letters guessed correctly in the right position.

| Listener | Stitched words | One-take words |
|---|---|---|
| Guessing without listening | 12.9% | 8.1% |
| Best AI model in the paper (Gemini 2.5 Pro) | 10.0% | 13.2% |
| People | 19.5% | not reported |
| **ScratchPad**, word length known | **36.9%** (28.1 to 45.6) | 14.8% (10.9 to 19.1) |
| **ScratchPad**, word length unknown | **32.0%** (23.4 to 40.6) | 8.3% (5.4 to 11.4) |

ScratchPad's scores come from one final test, with every setting chosen on the capitals beforehand ([results](results/final_test.json)). The brackets are 95% intervals over the 69 recordings. Its own guesser, which uses the same word list but never listens, scores 14.7% and 10.2% on stitched words, so listening roughly adds 20 points.

Stitched words are built by joining recordings of single letters. One-take words were written and recorded normally, but there are only 103 of them.

The first row is a program that never hears anything. It only knows how long the word is, as the AI models did, and which letters are common in English. It still beats every AI model on the stitched words, so the score to beat here is the human one.

**What this does and doesn't show.** A model that never heard a real pen reads real lowercase letters from three unfamiliar writers well enough to beat guessing on stitched words, with intervals that don't overlap. On one-take words the gain is small and uncertain with the length known, and gone without it: joined-up writing has fewer pen lifts to mark where letters begin, and the cursive writer gains nothing. All of this rests on 3 writers and 69 letter recordings.

The benchmark is never used for training. Its 3,497 words are stitched together from only 69 letter recordings, so a model trained on some of the words would already have heard the rest.

## Setup

Needs Python 3.11 or newer, and [ffmpeg](https://ffmpeg.org/download.html) to read the benchmark's recordings. Install PyTorch first, choosing the build for your hardware from [pytorch.org](https://pytorch.org/get-started/locally/). Then:

```
pip install -e ".[dev]"
pytest
python -m scratchpad.download    # open datasets, about 100 MB
python -m scratchpad.baselines   # the "guessing without listening" row
python -m scratchpad.texture     # measure how real pens sound
python -m scratchpad.train_words --name final-0 --seed 0 --steps 4000 --without pens --everyone
# ...and the same for seeds 1 and 2, about 13 minutes each on a desktop GPU
python -m scratchpad.evaluate_words --name final-0 final-1 final-2          # tune on capitals
python -m scratchpad.evaluate_words --name final-0 final-1 final-2 --final  # the test words
```

The download also fetches 16 public-domain books and GPT-2 small (about 550 MB), used for the experiments on longer texts.

## What else was learned

- **Every part of the simulator helps but one** ([ablations](results/ablations.json), 3 seeds each). Dropping school-style letter strokes, imagined writers, pen landing and lifting sounds, speed changes or loudness changes each costs about 0.3 of the 0.74 bits heard per letter. Pen sounds borrowed from real clips add nothing, so the final model leaves them out.
- **More writers stop helping by 20.** 10 writers hear 0.53 bits per letter, 20 and all 34 hear 0.74. So adding a much larger handwriting collection was put aside.
- **Training longer doesn't help on real sound.** 8,000 steps instead of 4,000 heard 0.64 bits per letter instead of 0.76 on the capitals, while scoring better on synthetic words.
- **The sound between strokes misleads the model** ([details](docs/PLAN.md#after-step-4-what-misleads-the-model)). Quieting it when reading real recordings, and adding the hand's brush on the paper to the simulator, raised what the model hears in real capitals from 0.68 to 0.98 bits per letter. Its effect on whole words is still to be measured.
- **Context barely helps until hearing improves** ([long texts](results/long_text.json), [GPT-2](results/long_memory.json)). Reading 256-word passages with a model of English spelling, or with GPT-2, adds at most 2 points over reading each word alone. If hearing reached 2 bits per letter (the final model hears under 1), GPT-2 on long passages adds 8 points (83.6% to 91.9% of letters). Each letter of a public-domain book is "heard" as the model heard a real capital of that letter.

## More detail

- [Report](docs/report.md) ([PDF](docs/report.pdf)): the method, every result and its limits, written up like a short paper
- [Decision log](docs/decisions.md): every choice that could change a number, dated, with its evidence
- [Plan](docs/PLAN.md): the research question, ground rules and steps
- [Data](docs/DATA.md): datasets, licences and credits
- [Research brief](docs/research-brief.md): earlier work and the thinking behind the project

## Privacy

If a phone on a desk can read what's being written next to it, that's a privacy risk as well as a handy input method. This project only uses public datasets recorded with consent, and any future recordings will follow the same rule.

## Licence

Code is [MIT](LICENSE). Datasets keep their own licences, listed in [docs/DATA.md](docs/DATA.md).

Built with help from [Claude Code](https://claude.com/claude-code).
