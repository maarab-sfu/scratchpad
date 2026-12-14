# Research brief

Working title: **ScratchPad**. Recognize handwriting from the sound a pen or pencil makes on paper, captured with a phone or laptop microphone.

This is the brief the project started from, with its facts checked in December 2026. Corrections are listed [at the end](#corrections-to-the-original-brief). The current plan is in [PLAN.md](PLAN.md).

## Earlier work on pen-on-paper sound

- **Li & Hammond, "Recognizing Text Through Sound Alone", AAAI 2011.** Dynamic time warping on the sound of 26 capital letters. Works for one known writer with a fixed stroke order. https://doi.org/10.1609/aaai.v25i1.7987
- **Kitano, Nishino & Naruse, IEICE technical report, 2013.** Handwritten digits from nine people, using an HMM. Right-handed writing needed its own model, and lower-order MFCCs helped. https://ken.ieice.org/ken/paper/20131213CBhp/eng/
- **WritingHacker, UbiComp 2016** (Yu, Jin & Nahrstedt). Eavesdropping on handwriting with the microphone of a mobile device. https://doi.org/10.1145/2971648.2971681
- **WordRecorder, IEEE INFOCOM 2018** (Du et al.). Finds each letter, classifies it with a CNN, then suggests words. 81% accuracy for known users and 75% for new ones. https://ubiot.ustc.edu.cn/2023/0313/c32701a594840/page.htm
- **Pentelligence, CHI 2018** (Schrapel, Stadler & Rohs). Combines pen-tip motion with writing sound: 9,408 digits from 26 people, and 78.4% accuracy for 10 test users. https://www2.hci.uni-hannover.de/papers/Schrapel2018CHIPentelligence.pdf
- **WritingRecorder, ACM IMWUT 2020** (Yin et al.). Free-style lowercase on a smartphone, with real-time letter segmentation, an Inception-LSTM classifier and a language model. 93.2% accuracy for new users. https://doi.org/10.1145/3397334

## Most recent: the Unwritten Benchmark

CVPR 2026 Findings (Yadav, Yilmaz & Yang, Arizona State University). Work out the English word being written from pen-on-paper audio, muted video, or both.

- **Data:** one recording per letter per style, for three styles (Standard, Cursive, Retrace), each written by a different person. Stitching letters together gives 3,497 words of 2 to 5 letters. Another 103 words were recorded in one take.
- **Metric:** Ordered Letter Accuracy (OLA), the share of letters guessed correctly in the right position.
- **Audio-only results:** people 19.47%, Gemini 2.5 Pro 10.04%, Gemini 2.5 Flash 9.49%, GPT-4o 8.87%, Qwen2.5-Omni 7.83%. The AI models were told each word's length.
- **With video:** people reach 80.78% on muted video, while the best AI model gets 8.85%. Adding sound to video doesn't reliably help the models.
- **Links:** [project page](https://riri-y.github.io/unwritten-benchmark/), [dataset](https://huggingface.co/datasets/RiRi-y/unwritten-benchmark), [paper](https://riri-y.github.io/unwritten-benchmark/ub_fff.pdf)

## Related work using other signals

- **HW-Spy, ACM CCS 2025** (Huang & Shin). Reads handwriting from video of the top end of the pen. Up to 79.5% without personalization. https://doi.org/10.1145/3719027.3765109
- **TESLA, DAC 2026** (Cheng et al.). Recovers handwriting from a touchscreen's electromagnetic emissions with a transformer. https://arxiv.org/abs/2512.11484
- **AcouWrite, IEEE TMC 2024** (Zeng et al.). *Active* sensing: the phone plays a signal and listens for changes caused by a finger moving. https://doi.org/10.1109/TMC.2024.3351484
- **Acoustic attacks on keyboards.** A mature sister field. Survey: Quattrone & Badr, *Journal of Cybersecurity and Privacy*, December 2025.
- **Pen paths from motion sensors.** Imbert et al., "Mixture-of-experts for handwriting trajectory reconstruction from IMU sensors", *Pattern Recognition*, 2024. The KIHT dataset is available on request, for research only. https://www-shadoc.irisa.fr/kiht-public-dataset/

## Pen sound and pen movement

- **Thoret et al., 2014, "From sound to shape".** Listeners matched friction sounds to drawn shapes when the sound followed the speed of the pen, but confused similar shapes. This is the basis for generating training audio from pen movements. https://www.pubmed.gov/24446717/

## Why accuracy is low

The sound of writing carries a lot about **timing**: stroke length, speed, pauses, pressure and sharp turns. It carries very little about **direction or shape**, so many letters sound alike. It also varies with the writer, pen, paper, surface and microphone position. Even people score under 20% on whole words from sound alone.

## Ideas, and where they stand

1. **Synthetic training data.** Generate friction sound from recorded pen movements and train on that. *This is now the core of the project.*
2. **Word lists and language models.** Use knowledge of English to choose between letters that sound alike. *Planned for step 4.*
3. **Predict the pen's path instead of the letter,** then run ordinary handwriting recognition on it. *Not planned yet.*
4. **Pretrained audio models with quick calibration,** such as writing the alphabet once. *Possible once there are own recordings.*
5. **Two microphones,** to pick up stroke direction from tiny differences in arrival time. *Needs own recordings, since no public stereo data turned up.*

## Open questions

- Pencil or ballpoint: which gives the clearer signal?
- Phone flat on the desk, or held nearby?
- Split the sound into letters first, or read whole words in one go?

## Ethics

This is human-computer interaction and privacy research. Only consenting people are recorded. The write-up covers the eavesdropping risk and how to reduce it.

## Corrections to the original brief

- **Letter recordings.** The benchmark's "409 letter primitives" counts audio, muted video and video with audio separately. There are 136 audio recordings: 69 lowercase letters and 67 capitals.
- **Word files.** Its "10,491 synthetic word files" also counts all three formats. There are 3,497 words.
- **Training on the benchmark.** Ruled out, because every stitched word reuses the same 69 recordings.
- **IAM-OnDB.** Dropped as the source of pen movements, because it was written on a whiteboard. UJI Pen Characters and UCI Character Trajectories replace it.
- **Comparison with earlier systems.** Their accuracy was measured on their own recordings, so "beats published baselines" was narrowed to the benchmark's published scores.
- **Additions.** WritingHacker and Thoret et al. were missing.
