# Plan

## Question

Can a model that has only ever heard **synthetic** pen sounds read **real** handwriting, written by people it has never heard?

People can match pen-friction sounds to drawn shapes when the sound follows the speed of the pen, though they confuse similar shapes ([Thoret et al., 2014](https://www.pubmed.gov/24446717/)). So some of a letter's shape does survive in its sound. This project tests whether a simulator can teach a model to hear it.

## Data

| Use | Dataset | What it has |
|---|---|---|
| Letter shapes and pen speed | UJI Pen Characters v2 | 60 writers, every letter twice |
| Pen force | UCI Character Trajectories | 2,858 letters from one writer, with pen force at 200 Hz |
| Real pen texture | FSDKaggle2018, "Writing" class | 299 clips, no transcripts |
| Testing only | Unwritten Benchmark | 136 real letter recordings and 103 real words, 3 writers |

Licences and download steps are in [DATA.md](DATA.md).

## Ground rules

1. **Never train on the benchmark.** It has one recording per letter per writing style, and its 3,497 stitched words are built from just 69 of those recordings. A model trained on some of the words would already have heard every letter in the rest.
2. **Tune on capitals, test on words.** All the words are lowercase, so the 67 capital letters can guide decisions without touching the test.
3. **Count recordings, not words.** Thousands of stitched words still carry only 69 recordings' worth of evidence. Error margins are computed over recordings.
4. **Report with and without word length.** The benchmark told the AI models how many letters each word had. A real listener wouldn't know.

## Scores to beat (audio only, Ordered Letter Accuracy)

| | Stitched words | One-take words |
|---|---|---|
| Best AI model in the paper (Gemini 2.5 Pro) | 10.04% | 13.15% |
| Guessing without listening | measured in step 2 | measured in step 2 |
| People | 19.47% | not reported |

Source: [the benchmark paper](https://riri-y.github.io/unwritten-benchmark/ub_fff.pdf), tables 1 and 3.

The target is the human score. Earlier systems report 75% ([WordRecorder](https://ubiot.ustc.edu.cn/2023/0313/c32701a594840/page.htm)) and 93% ([WritingRecorder](https://doi.org/10.1145/3397334)) for new users, but on their own recordings. No public copy of that data turned up, so this project makes no state-of-the-art claim.

## Steps

- [x] **1. Setup.** Repository, environment, and tests on every push.
- [ ] **2. Data check and baselines.** Confirm what each dataset contains, and score a guesser that never listens.
- [ ] **3. Rough version, end to end.** Basic synthetic sound, a small letter model, and a first test on real letters.
- [ ] **4. Better sound, then words.** Match the synthetic sound to real clips, then read whole words with a word list.
- [ ] **5. Experiments.** An ablation table showing what each piece adds, with error margins.
- [ ] **6. Write-up and demo.** A results page, and a browser demo that plays clips and shows the model's guesses.
- [ ] **7. Own recordings (later).** A few people on a few devices, as a new test set and for a live microphone demo.

## Checkpoint after step 3

The letter model should get **at least 7 of the 67 real capitals** right. Guessing gets about 2.6, and reaches 7 by luck 1.4% of the time.

If it can't, the fallback is to fine-tune on two of the benchmark's three writers and test on the third. No test recording is heard in training that way, because each writing style comes from a different person.
