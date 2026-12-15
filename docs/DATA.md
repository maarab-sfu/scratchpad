# Data

This repository contains no datasets. Everything is downloaded into `data/`, which git ignores.

| Dataset | Used for | Licence |
|---|---|---|
| [UJI Pen Characters v2](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2) | Letter shapes and pen speed | CC BY 4.0 |
| [UCI Character Trajectories](https://archive.ics.uci.edu/dataset/175/character+trajectories) | Pen force | CC BY 4.0 |
| [FSDKaggle2018](https://zenodo.org/records/2552860), "Writing" class | Real pen texture | CC0 or CC BY, set per clip |
| [Unwritten Benchmark](https://huggingface.co/datasets/RiRi-y/unwritten-benchmark) | Testing only | MIT, terms must be accepted on Hugging Face |
| [GPT-2 small](https://huggingface.co/openai-community/gpt2), revision `607a30d` | A model of English for reading longer texts | MIT |
| [CASIA-OLHWDB](https://nlpr.ia.ac.cn/databases/handwriting/Home.html), English letters only | Checked as extra writers, not used for training | Academic research only, no redistribution |
| 16 [Project Gutenberg](https://www.gutenberg.org/) books, listed in `download.py` | A model of English spelling, for reading longer texts | Public domain in the US |

The books are fetched from a [mirror](https://www.gutenberg.org/MIRRORS.ALL), because Project Gutenberg's own website [is for people, not scripts](https://www.gutenberg.org/policy/robot_access.html).

## Getting access to the Unwritten Benchmark

1. Sign in to Hugging Face and accept the terms on the dataset page.
2. Run `hf auth login` in a terminal and paste a read token when asked.
3. Run `python -m scratchpad.benchmark`. It fetches the letters and one-take words (about 600 MB).

Most of these files are named `.mp3` but are really WebM or MP4 videos with a sound track, so ordinary MP3 readers can't open them. This project reads them with ffmpeg.

## What the Unwritten Benchmark contains

Counted from its public file list at revision `871b9c8`:

| Style (one writer each) | Lowercase letters | Capitals | Stitched words | One-take words |
|---|---|---|---|---|
| Standard | 26 | 26 | 1,522 | 23 |
| Cursive | 26 | 25 (no T) | 1,522 | 55 |
| Retrace | 17 | 16 | 453 | 25 |
| **Total** | **69** | **67** | **3,497** | **103** |

Each item comes as audio, muted video, and video with audio, which is why the paper counts 409 letter files and 10,491 word files. This project uses only the audio.

## Credits

- F. Prat, M. J. Castro, D. Llorens, A. Marzal and J. M. Vilar. *UJI Pen Characters (Version 2)*. UCI Machine Learning Repository, 2008. https://doi.org/10.24432/C5FG8S
- B. Williams. *Character Trajectories*. UCI Machine Learning Repository, 2006. https://doi.org/10.24432/C58G7V
- E. Fonseca, X. Favory, J. Pons, F. Font, M. Plakal, D. P. W. Ellis and X. Serra. *FSDKaggle2018*. Zenodo, 2019. https://doi.org/10.5281/zenodo.2552860
- A. Radford, J. Wu, R. Child, D. Luan, D. Amodei and I. Sutskever. *Language Models are Unsupervised Multitask Learners*. OpenAI, 2019.
- C.-L. Liu, F. Yin, D.-H. Wang and Q.-F. Wang. *CASIA online and offline Chinese handwriting databases*. Proc. 11th ICDAR, Beijing, 2011, pp. 37–41.
- G. A. Yadav, N. Yilmaz and Y. Yang. *The Unwritten Benchmark: A New Challenge for Multimodal Machine Learning in Abstract Perceptual Reasoning*. CVPR 2026 Findings. https://riri-y.github.io/unwritten-benchmark/
