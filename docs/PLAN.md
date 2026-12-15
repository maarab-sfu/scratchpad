# Plan

## Question

Can a model that has only ever heard **synthetic** pen sounds read **real** handwriting, written by people it has never heard?

People can match pen-friction sounds to drawn shapes when the sound follows the speed of the pen, though they confuse similar shapes ([Thoret et al., 2014](https://www.pubmed.gov/24446717/)). So some of a letter's shape does survive in its sound. This project tests whether a simulator can teach a model to hear it.

## Data

| Use | Dataset | What it has |
|---|---|---|
| Letter shapes and pen speed | UJI Pen Characters v2 | 60 writers, every letter twice. Pen speed is recovered from hidden timing (see below) |
| Pen force | UCI Character Trajectories | 2,858 letters from one writer, with pen force at 200 Hz |
| Real pen texture | FSDKaggle2018, "Writing" class | 299 clips, no transcripts |
| Testing only | Unwritten Benchmark | 136 real letter recordings and 103 real words, 3 writers |

Licences and download steps are in [DATA.md](DATA.md).

**Hidden timing in UJI.** Its notes say no timing was recorded, but the points were captured at a steady rate, so the gap between points gives the pen's speed. The evidence is that people slow down in tight curves in a regular way (speed ~ curvature^-β). UJI shows β = 0.29, close to the 0.31 measured in UCI, where timing is known. Erasing the timing drops it to 0.09 ([experiment](../experiments/uji_timing.py)). Only the time between strokes is missing.

## Ground rules

1. **Never train on the benchmark.** It has one recording per letter per writing style, and its 3,497 stitched words are built from just 69 of those recordings. A model trained on some of the words would already have heard every letter in the rest.
2. **Tune on capitals, test on words.** All the words are lowercase, so the 67 capital letters can guide decisions without touching the test.
3. **Count recordings, not words.** Thousands of stitched words still carry only 69 recordings' worth of evidence. Error margins are computed over recordings.
4. **Report with and without word length.** The benchmark told the AI models how many letters each word had. A real listener wouldn't know.

## Scores to beat (audio only, Ordered Letter Accuracy)

| | Stitched words | One-take words |
|---|---|---|
| Guessing without listening | 12.93% | 8.11% (95% interval 5.7 to 10.7) |
| Best AI model in the paper (Gemini 2.5 Pro) | 10.04% | 13.15% |
| People | 19.47% | not reported |

The guesser knows only the word's length and which letters are common in English (`python -m scratchpad.baselines`). Depending on how many English words it learns from, it scores 12.5 to 13.0% on stitched words and 8.1 to 13.3% on one-take words. The other scores are from [the benchmark paper](https://riri-y.github.io/unwritten-benchmark/ub_fff.pdf), tables 1 and 3.

The target is the human score. Earlier systems report 75% ([WordRecorder](https://ubiot.ustc.edu.cn/2023/0313/c32701a594840/page.htm)) and 93% ([WritingRecorder](https://doi.org/10.1145/3397334)) for new users, but on their own recordings. No public copy of that data turned up, so this project makes no state-of-the-art claim.

## Steps

- [x] **1. Setup.** Repository, environment, and tests on every push.
- [x] **2. Data check and baselines.** Confirm what each dataset contains, and score a guesser that never listens.
- [x] **3. Rough version, end to end.** Basic synthetic sound, a small letter model, and a first test on real letters. *Passed the checkpoint below.*
- [x] **4. Better sound, then words.** Match the synthetic sound to real clips, then read whole words with a word list. *Final test below.*
- [ ] **5. Experiments.** An ablation table showing what each piece adds, with error margins. *Ablations done ([results](../results/ablations.json)); write-up to come.*
- [ ] **6. Write-up and demo.** A results page, and a browser demo that plays clips and shows the model's guesses.
- [ ] **7. Own recordings (later).** A few people on a few devices, as a new test set and for a live microphone demo.

## Checkpoint after step 3

The letter model should get **at least 7 of the 67 real capitals** right. Guessing gets about 2.6, and reaches 7 by luck 1.4% of the time.

**Passed.** The first version got 11 right, which guessing does with probability 0.00005. Two later versions with a more realistic simulator got 10 and 9, a difference too small to mean anything with 67 letters ([scores](../results/first_letter_models.json)).

Three controls show the model listens to the right things. On synthetic sound from new writers, it names 64% of capitals. With only the rhythm left in the sound (when the pen lands and lifts), that drops to 24%. Trained on wrong labels, it drops to 5%, close to guessing.

If it had failed, the fallback was to fine-tune on two of the benchmark's three writers and test on the third. No test recording is heard in training that way, because each writing style comes from a different person.

## Final test after step 4

Run once, with every setting chosen on the capitals ([results](../results/final_test.json)). Three models trained with different seeds are averaged. OLA %, with 95% intervals over recordings:

| | Not listening | Listening, length known | Listening, length unknown |
|---|---|---|---|
| Stitched words | 14.7 | **36.9** (28.1 to 45.6) | **32.0** (23.4 to 40.6) |
| One-take words | 10.8 | 14.8 (10.9 to 19.1) | 8.3 (5.4 to 11.4) |

On single lowercase letters it names 16 of 69 (37 in its top five) and hears 0.87 bits per letter, about as much as on the capitals (0.73). The stitched words pass clearly. The one-take words don't: written in one go, letters run together, and the cursive writer gains nothing.

**Where the gap is.** Real pen movement, tracked on the benchmark's videos and played through the synthetic sound, is heard at 1.28 bits per letter, against 0.77 for the real recordings of the same letters ([results](../results/real_movement.json)). So most of what is lost lies in the sound, not in how imagined people move. Real pens also get louder with speed more steeply than the simulator assumes.

**Decisions made on the way.** Borrowed real pen clips added nothing, so they were dropped. Twice the training steps scored worse on real capitals. Hearing stopped improving beyond 20 writers, so a large Chinese handwriting collection (CASIA-OLHWDB) was downloaded but not used for training.

## After step 4: what misleads the model

Rebuilding each real capital from its loudness alone, with fresh noise, leaves the model hearing as little as before (0.67 bits per letter against 0.77). Turning down the sound between strokes raises it to 1.01 ([results](../results/sound_gap.json)). So the trouble is not the texture of real pen sound but what is heard while the pen is in the air: the hand, the paper and the room.

Two fixes were tried on all 67 capitals, three seeds each ([results](../results/gate_and_hand.json)):

| Change | Bits per letter | Change, 95% interval |
|---|---|---|
| Step-4 models | 0.68 | |
| A **gate** when reading real recordings: the gaps between strokes are set to quiet | 0.90 | +0.22 (0.07 to 0.37) |
| A **hand sound** in the simulator, plus the gate | **0.98** | +0.08 (−0.01 to 0.17) over the gate alone |
| Also gating the synthetic sound in training | 0.76 | −0.22 (−0.38 to −0.06) |

The gate and the hand sound are kept. Gating in training is not. These choices were made on capitals only. Whether they help with words written in one go will be checked on new recordings ([guide](RECORDING.md)), not on the benchmark's one-take words, which have already been used for the final test.
