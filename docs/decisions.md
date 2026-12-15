# Decision log

Every choice that could change a reported number, in the order it was made. The rules come first, because they were written before any model was trained. Each entry says what was decided, on what evidence, and what it affects.

## Rules (2026-12-14, before the first model)

Written in [PLAN.md](PLAN.md) at commit `39388a1`:

1. Never train on the Unwritten Benchmark.
2. Tune on its 67 capitals. Its lowercase letters and words are read once, as the final test, with the settings that worked best on capitals.
3. Compute intervals over letter recordings, not words.
4. Report scores with and without the word length.

The checkpoint after step 3 was also set in advance: at least 7 of 67 real capitals right, which guessing reaches 1.4% of the time.

## Decisions

**2026-12-14. Recover pen timing from UJI.** Its notes say no timing was recorded, but points arrive at a steady rate: speed against curvature follows the usual power law (β = 0.29 against 0.31 in UCI, 0.09 with timing erased). Pen speed is therefore read from UJI, and only time in the air is assumed. Evidence: `experiments/uji_timing.py`.

**2026-12-14. The baseline is a guesser that never listens.** It knows only the word's length and which letters are common, and scores 12.9% on stitched words, above every AI model in the benchmark paper. The human score, 19.5%, became the one to beat.

**2026-12-14. Step 3 passed.** The first letter model named 11 of 67 real capitals (guessing: 2.6). Two later versions got 10 and 9, a difference too small to choose between. Evidence: `results/first_letter_models.json`.

**2026-12-14. Books from a mirror.** Project Gutenberg allows scripted downloads only from mirrors, so the 16 books for the spelling model come from one, with pauses between requests.

**2026-12-14. A bug in the spelling model, found before reporting.** At the start of a passage, the reader fell back to a weaker estimate for first letters, which made single words look much worse than they were (6.5% of letters in place without listening, against 19.0% once fixed) and exaggerated the gain from long passages. It was fixed, a test was added, and all long-text results were run again. Only the corrected results are reported.

**2026-12-14. CASIA-OLHWDB downloaded for research only,** to see whether more writers would help. Not redistributed.

**2026-12-15. The final recipe, from the ablations (capitals only).** Every part of the simulator helps except pen sound borrowed from real clips (+0.01 bits, interval −0.12 to 0.15). It was dropped as the simpler choice. 20 writers hear as much as all 34, so CASIA was not used for training. Evidence: `results/ablations.json`.

**2026-12-15. 4,000 training steps, not 8,000 (capitals only).** Final models trained for 8,000 steps heard 0.64 bits per letter, against 0.76 for 4,000 steps. Three seeds of 67 letters can't prove the drop, so the cheaper option was chosen.

**2026-12-15. The final test, run once.** Three models with seeds 0 to 2, averaged. Trust and bonus chosen on words joined from capitals. Results: `results/final_test.json`, commit `d33681d`. From here on, the benchmark's lowercase letters and words count as used.

**2026-12-15. GPT-2 is not part of the reader.** On real ears it adds at most 2 points over reading each word alone. It pays off only with better hearing (+8 points at 2 bits per letter). Evidence: `results/long_memory.json`.

**2026-12-15. New recordings instead of the benchmark for whole words.** The one-take words are used, and no other public dataset of English handwriting with sound was found. Three writers will record 50 words each, kept private ([guide](RECORDING.md)). Each writer will be read with settings tuned on the others.

**2026-12-15. A gate and a hand sound (capitals only).** A diagnosis showed that what is heard between strokes misleads the model. Quieting it when reading added 0.22 bits per letter (interval 0.07 to 0.37). A simulated hand brushing the paper added 0.08 more (−0.01 to 0.17). Both were kept: the gate clearly helps, and the hand sound made the three seeds agree closely (0.97 to 0.99). Gating the training sound as well lost 0.22 bits and was rejected. Commit `6915511`; evidence: `results/sound_gap.json`, `results/gate_and_hand.json`.

**2026-12-15. Older experiments stay ungated.** Reading with the gate became the default, so the ablation, long-text and movement scripts pass `gate=False`, which reproduces their saved results. The final test was run without the gate.

## Still open

- Whether the gate and the hand sound help with words written in one go. To be answered by the new recordings, not by the benchmark.
