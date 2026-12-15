# Reading Handwriting from the Sound of the Pen, Trained Only on Synthetic Sound

Mohammad Amin Arab · December 2026

**Abstract.** A pen on paper is loud enough for a phone to hear, and its sound follows the movement of the pen. Earlier systems read that sound with models trained on their own recordings, which have not been released. This report asks whether a model that has only ever heard **synthetic** pen sound can read **real** handwriting by people it has never heard. A simulator turns public datasets of pen movement into sound, and a small network (2.3 million parameters) learns from it to name letters as they go by. A list of common English words then turns what it heard into a word. On the Unwritten Benchmark (CVPR 2026 Findings), tested once with every setting chosen beforehand on capital letters, it places 36.9% of letters correctly in words joined from real lowercase recordings (95% interval 28.1 to 45.6), against 14.7% for the same reader without listening, and 19.5% reported for people. On 103 words written in one go it gains little: 14.8% against 10.8% with the word length known, and nothing without it. A later diagnosis on capitals found that the model is misled by what it hears while the pen is in the air. Quieting those moments and simulating the hand's brush on the paper raised what the model hears in real capitals from 0.68 to 0.98 bits per letter. Its effect on whole words is being tested on new recordings. Everything runs on one consumer GPU, and a model trains in about 12 minutes.

## 1. Introduction

Writing with a pen makes a faint scratch that rises and falls with the pen's speed, stops when the pen lifts and taps when it lands. People can match such sounds to the shapes drawn, though they confuse similar ones [1]. A microphone next to the page therefore carries some of what is written, which makes it both an input method and a privacy risk.

Systems that read this sound reach 75 to 93% on new users of their own recordings [2, 3]. Their data is not public. The only public test, the Unwritten Benchmark [4], has 3 writers and no training set, and the best AI model in its paper scores below a program that guesses without listening.

The question here is: **can a model trained only on synthetic pen sound read real handwriting from unheard people?**

Contributions:

- a simulator that turns public pen-movement data into pen sound, with real pen timing recovered from a dataset that was thought to have none;
- a word reader trained only on that sound, tested once on the benchmark's real lowercase words with every choice made on capitals;
- an ablation of each part of the simulator, and tests of how much a model of English adds, up to GPT-2 on 256-word passages;
- a diagnosis of why real sound is harder than synthetic sound, and a fix found on capitals.

The ground rules were written before the first model was trained, and every decision since is dated in [the decision log](decisions.md).

## 2. Related work

**Pen sound.** Li and Hammond recognised 26 capitals from one writer by dynamic time warping [5]. WritingHacker eavesdropped on handwriting through a phone [6]. WordRecorder finds each letter, classifies it with a CNN and suggests words: 75% for new users [2]. WritingRecorder adds real-time segmentation and a language model: 93.2% for new users of free-style lowercase [3]. Pentelligence combines pen motion with sound for digits [7]. All of them train on their own recordings.

**The Unwritten Benchmark** [4] asks for the word being written from audio, video or both. Audio-only, people reach 19.5% of letters in place on words joined from single letters, and Gemini 2.5 Pro 10.0%, though it was told each word's length.

**Synthetic data** is the usual answer when real labels are scarce. Here the movement is real (from handwriting datasets) and only the sound is simulated, following the finding that the loudness and brightness of friction track pen speed [1].

## 3. Method

### 3.1 Pen movement

- **Letters:** UJI Pen Characters v2 [8], 60 writers who wrote every letter twice. Its notes say no timing was recorded. But the points were captured at a steady rate, so their spacing gives the pen's speed. Evidence: people slow down in tight curves in a regular way (speed ~ curvature^−β). UJI shows β = 0.29, close to 0.31 in a dataset with known timing [9], and erasing the timing drops it to 0.09. Only the time in the air between strokes is missing. It is assumed: a fixed cost to lift and land, plus travel at about 200 mm/s, varied at random.
- **Variety:** each writer becomes many imagined people who differ in slant, proportions, speed, pauses and habits. Imagined pupils also write the letters as taught on school worksheets, stroke by stroke.
- **Words:** random strings of letters, so the model learns how letters sound and nothing about English. 40% are spread out like the benchmark's words joined from single letters.

### 3.2 Pen sound

The simulator makes friction noise whose loudness and spectrum follow the pen's speed and direction, then adds what it can't know, drawn at random for every sample: the pen, paper, desk and microphone (from 287 real recordings of writing [10]), wavering of loudness and tone, taps when the pen lands and lifts, an echo and background noise. Real capitals, whose pen was tracked on the benchmark's videos, were used to set the ranges. Capitals are allowed for tuning (section 4.1).

![Spectrograms of six capitals, real (top) and synthetic (bottom)](img/real_vs_synthetic_light.png)

*Figure 1. The same six capitals written with a real pen (top) and by the simulator (bottom). Each vertical band is a stroke.*

### 3.3 Reading

The model sees a 40-band spectrogram in which every band is rescaled by its own quiet and loud levels, which removes most differences between pens and microphones. Four convolution layers and two bidirectional GRUs name a letter, or nothing, every 40 ms, trained with the CTC loss. A word list of the 500 most common English words of each length from 2 to 6 letters, all equally likely, turns this into a word: every word is scored exactly against the network's output, then weighed by a *trust* in the ears. When the length is unknown, a *bonus* per letter makes up for letters the ears miss. With trust 0 the reader is the program that guesses without listening, so any gain comes from listening.

Training: 4,000 steps of 240 letters, three seeds averaged, about 12 minutes each on an RTX 5060 Ti.

## 4. Experiments

### 4.1 Test and ground rules

- **Data:** the Unwritten Benchmark [4]. One recording per letter per style, each style by a different person: standard, cursive and retrace. 3,497 words of 2 to 5 letters are joined from the 69 lowercase recordings (*stitched words*), and 103 more words were written in one go (*one-take words*).
- **Never train on the benchmark.** A model trained on some stitched words would already have heard every letter in the rest.
- **Tune on capitals, test on lowercase.** The 67 capitals guide every choice. The lowercase letters and the words were read once, with the settings that worked best on capitals.
- **Count recordings, not words.** 95% intervals treat each letter recording as one observation, so thousands of stitched words don't shrink them.
- **Report with and without the word length,** which the benchmark gave its AI models.
- **Measures:** Ordered Letter Accuracy (OLA), the share of letters right in the right place; and, for single letters, *bits heard per letter*: how much the model's guess reduces the uncertainty about the letter, from 0 (guessing) to 4.7 (sure and right).

### 4.2 Other experiments

- **Ablations:** the word model trained without each part of the simulator, three seeds each, scored on capitals.
- **Longer texts:** passages of a public-domain book [11] "heard" letter by letter as the model heard a real capital of that letter, and read with a 7-letter spelling model with Kneser-Ney smoothing [12] or with GPT-2 small [13].
- **Where the gap is:** real capitals rebuilt step by step, keeping less of the real sound each time.

## 5. Results

### 5.1 The final test

![Final test scores](figures/final_test.png)

*Figure 2. Letters in place on the benchmark's real lowercase words. Filled blue: ScratchPad. Hollow: the same reader with trust 0, which never listens. Orange: the paper's results, without intervals.*

| | Not listening | Listening, length known | Listening, length unknown |
|---|---|---|---|
| Stitched words (3,497) | 14.7 (7.5 to 21.9) | **36.9** (28.1 to 45.6) | **32.0** (23.4 to 40.6) |
| One-take words (103) | 10.8 (7.8 to 14.0) | 14.8 (10.9 to 19.1) | 8.3 (5.4 to 11.4) |

OLA %, 95% intervals. Not listening is shown with the length known; without it, 10.2% and 8.5%.

- **Stitched words pass clearly.** Listening adds about 22 points, and the intervals don't overlap. The score is also above the 19.5% reported for people, but they were not tested under the same conditions.
- **Single lowercase letters:** 16 of 69 right, 37 in the top five, 0.87 bits per letter. That is about as much as on the capitals (0.73), so tuning on capitals carried over.
- **One-take words barely gain.** With the length known the intervals overlap; without it there is no gain. By writer, standard writing gains (24.0% against 7.4%) and cursive loses (9.7% against 12.7%): in joined writing the pen rarely lifts between letters, and the reader has little to mark where one ends.
- **By writer, stitched words:** standard 30.4%, cursive 41.1%, retrace 44.7%.

### 5.2 What each part of the simulator adds

![Ablations](figures/ablations.png)

*Figure 3. Bits heard per letter on the 67 real capitals, three seeds each.*

- Taking out the school letters, the imagined variety, the changes of speed, the taps or the wavering each costs about 0.3 of 0.74 bits, with every interval below zero.
- Borrowing real pen sound instead of made-up sound adds nothing (+0.01, −0.12 to 0.15), so the final models leave it out.
- 10 writers hear 0.53 bits, 20 and all 34 hear 0.74. A large Chinese handwriting collection with English letters (CASIA-OLHWDB [14]) was therefore not used.
- Final models trained twice as long, 8,000 steps, heard 0.64 bits on capitals, against 0.76 for the 4,000-step version in the ablations, while scoring higher on synthetic words. The final models use 4,000.

### 5.3 Does knowing English help more over longer texts?

The Time Machine [11], 4 passages of 256 words, letters in place (%):

| Passage length (words) | 1 | 2 | 4 | 8 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|---|
| Spelling model, not listening | 19.0 | 17.5 | 17.0 | 16.8 | 16.2 | 17.0 | 16.6 |
| Spelling model + `school` ears | 44.0 | 44.2 | 44.4 | 45.1 | 45.7 | 46.3 | 46.1 |
| GPT-2 + the same ears | 44.3* | 42.1 | | | 43.9 | | 45.7 |

The `school` ears alone place 15.8% of letters. \*Each word read on its own with the book's word frequencies; GPT-2 judges the first word of a passage the same way.

- Knowing English nearly triples the letters of the ears alone, but longer passages add at most 2 points.
- With simulated ears that hear 2 bits per letter, GPT-2 on 256-word passages adds 8 points (83.6% to 91.9%), and the spelling model 3.6. **Context pays off once hearing improves**; today the ears are the limit.

### 5.4 Follow-up: what misleads the model

This was done after the final test, on capitals only. Played through the simulator, the real pen movement tracked on video is heard at 1.28 bits per letter, against 0.77 for the real recordings of the same 55 letters. Rebuilding each recording step by step locates the gap:

| Version of each real capital | Bits per letter |
|---|---|
| The recording | 0.77 |
| Only its loudness in each band and frame, filled with fresh noise | 0.67 |
| The same, with the sound between strokes turned down | 1.01 |
| The same, with loudness held steady within strokes | 0.18 |
| Synthetic sound from the same movement | 1.28 |

The texture of real pen sound is not the problem; what is heard while the pen is in the air is. The gaps are 12 to 20 dB quieter than the strokes and louder when the pen moves faster through the air, which points to the hand brushing the paper. Two fixes were tested on all 67 capitals, three seeds each:

| Change | Bits per letter | Change, 95% interval |
|---|---|---|
| Final models | 0.68 | |
| Gate when reading: frames between strokes set to quiet | 0.90 | +0.22 (0.07 to 0.37) |
| Hand sound in the simulator, plus the gate | **0.98** | +0.08 (−0.01 to 0.17) over the gate alone |
| Also gating the training sound | 0.76 | −0.22 (−0.38 to −0.06) |

The gate and the hand sound are kept; gating in training is not. The gate needs only the recording, so it works on any audio.

### 5.5 Follow-up: new recordings of whole words

*Pending.* The benchmark's one-take words have been used for the final test, and no other public dataset of English handwriting with sound was found. New recordings by three writers, 50 words each, written normally next to a phone ([guide](RECORDING.md)), will show whether the changes of section 5.4 help with words written in one go. Each writer is read with settings tuned on the others.

### 5.6 Cost

A model trains in 12 minutes on an RTX 5060 Ti (16 GB); three seeds, 40 minutes. Reading all of the benchmark's words takes a few minutes. The GPT-2 experiments took 73 minutes.

## 6. Limitations

- **Three writers.** The benchmark has one writer per style and 69 lowercase recordings, so every result rests on few people, and the intervals are wide.
- **Stitched words are not natural writing.** The clear success is on words joined from single letters, with long pauses between them. On natural one-take words the gain is small and uncertain.
- **Follow-ups were chosen after the test.** Section 5.4 used only capitals, but was motivated by the final test's results. Its effect on words has not been measured on the benchmark, and won't be, because the test has been used.
- **Proxies.** The long-text experiments use real capitals as stand-ins for the sound of each letter, and the same recording returns every time a letter does. The tracked videos have no scale, so capitals are assumed to be 7 mm tall.
- **No state-of-the-art claim.** Earlier systems report far higher accuracy on their own recordings, which are not public.

## 7. Conclusion

A model that never heard a real pen reads real lowercase letters from three unfamiliar writers well enough to beat guessing by a wide margin on stitched words, and it lags on words written in one go. Each part of the simulator matters, more writers stop helping by 20, and context pays off only once the ears improve. The largest remaining gap is not in how pen sound is made but in what is heard between strokes.

## Reproduce

```
pip install -e ".[dev,report]"
python -m scratchpad.download
python -m scratchpad.train_words --name final4k-0 --seed 0 --steps 4000 --without pens --everyone
python -m scratchpad.evaluate_words --name final4k-0 final4k-1 final4k-2
python experiments/ablations.py
python experiments/compare_capitals.py
python scripts/make_report.py
```

All numbers are in `results/`, each written by a script in `experiments/` or `scratchpad`. The final test (`results/final_test.json`) was run before the gate existed; reading with `gate=False` reproduces it.

## References

1. E. Thoret, M. Aramaki, R. Kronland-Martinet, J.-L. Velay, S. Ystad. From sound to shape: auditory perception of drawing movements. Journal of Experimental Psychology: Human Perception and Performance 40(3), 983–994, 2014. https://doi.org/10.1037/a0035441
2. H. Du et al. WordRecorder: accurate acoustic-based handwriting recognition using deep learning. IEEE INFOCOM 2018. https://ubiot.ustc.edu.cn/2023/0313/c32701a594840/page.htm
3. Yin et al. WritingRecorder. ACM IMWUT, 2020. https://doi.org/10.1145/3397334
4. G. A. Yadav, N. Yilmaz, Y. Yang. The Unwritten Benchmark: a new challenge for multimodal machine learning in abstract perceptual reasoning. CVPR 2026 Findings. https://riri-y.github.io/unwritten-benchmark/
5. W. Li, T. Hammond. Recognizing text through sound alone. AAAI 2011. https://doi.org/10.1609/aaai.v25i1.7987
6. T. Yu, H. Jin, K. Nahrstedt. WritingHacker: audio based eavesdropping of handwriting via mobile devices. UbiComp 2016. https://doi.org/10.1145/2971648.2971681
7. M. Schrapel, M.-L. Stadler, M. Rohs. Pentelligence: combining pen tip motion and writing sounds for handwritten digit recognition. CHI 2018. https://www2.hci.uni-hannover.de/papers/Schrapel2018CHIPentelligence.pdf
8. F. Prat, M. J. Castro, D. Llorens, A. Marzal, J. M. Vilar. UJI Pen Characters (Version 2). UCI Machine Learning Repository, 2008. https://doi.org/10.24432/C5FG8S
9. B. Williams. Character Trajectories. UCI Machine Learning Repository, 2006. https://doi.org/10.24432/C58G7V
10. E. Fonseca et al. FSDKaggle2018. Zenodo, 2019. https://doi.org/10.5281/zenodo.2552860
11. H. G. Wells. The Time Machine. Project Gutenberg, ebook 35. https://www.gutenberg.org/ebooks/35
12. S. F. Chen, J. Goodman. An empirical study of smoothing techniques for language modeling. Computer Speech & Language, 1999. https://doi.org/10.1006/csla.1999.0128
13. A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, I. Sutskever. Language models are unsupervised multitask learners. OpenAI, 2019.
14. C.-L. Liu, F. Yin, D.-H. Wang, Q.-F. Wang. CASIA online and offline Chinese handwriting databases. ICDAR 2011, pp. 37–41.
