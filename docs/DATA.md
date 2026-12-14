# Data

This repository contains no datasets. Everything is downloaded into `data/`, which git ignores.

| Dataset | Used for | Licence |
|---|---|---|
| [UJI Pen Characters v2](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2) | Letter shapes and pen speed | CC BY 4.0 |
| [UCI Character Trajectories](https://archive.ics.uci.edu/dataset/175/character+trajectories) | Pen force | CC BY 4.0 |
| [FSDKaggle2018](https://zenodo.org/records/2552860), "Writing" class | Real pen texture | CC0 or CC BY, set per clip |
| [Unwritten Benchmark](https://huggingface.co/datasets/RiRi-y/unwritten-benchmark) | Testing only | MIT, terms must be accepted on Hugging Face |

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
- G. A. Yadav, N. Yilmaz and Y. Yang. *The Unwritten Benchmark: A New Challenge for Multimodal Machine Learning in Abstract Perceptual Reasoning*. CVPR 2026 Findings. https://riri-y.github.io/unwritten-benchmark/
