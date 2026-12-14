"""The Unwritten Benchmark: what it contains, and how to load its recordings.

Listing the contents needs only the public file names. Downloading the recordings needs an account
that has accepted the dataset's terms (see docs/DATA.md).
"""

import json
import re
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = "RiRi-y/unwritten-benchmark"
REVISION = "871b9c8bf44c1c6ec7ec3e91a16eb3a38e00c380"
ROOT = Path("data/unwritten")
STYLES = ("standard", "cursive", "retrace")  # each style was written by a different person

_PATTERNS = (
    ("capital", re.compile(r"Letters/(\w+)/Capital-\d/([A-Z])-\w+\.mp3")),
    ("lowercase", re.compile(r"Letters/(\w+)/Small-\d/([a-z])-\w+\.mp3")),
    ("one_take", re.compile(r"Live_Words/(\w+)/Words-\d/([a-z]+)-\d\.mp3")),
    ("stitched", re.compile(r"Word_Dataset/(\w+)-\d/\d_letter/([a-z]+)/\2\.mp3")),
)


@dataclass(frozen=True)
class Recording:
    path: str
    kind: str  # "capital", "lowercase", "stitched" or "one_take"
    style: str  # "standard", "cursive" or "retrace"
    text: str  # what was written

    @property
    def sources(self) -> tuple[str, ...]:
        """The letter recordings a stitched word is made of. Anything else is its own source."""
        if self.kind == "stitched":
            return tuple(f"{self.style}/{letter}" for letter in self.text)
        return (self.path,)


def parse_path(path: str) -> Recording | None:
    """Describe an audio file from its path, or return None for videos and other files."""
    for kind, pattern in _PATTERNS:
        if match := pattern.fullmatch(path):
            return Recording(path, kind, match[1].lower(), match[2])
    return None


def list_files(cache: Path = ROOT / "files.json") -> list[str]:
    """Names of all files in the dataset, fetched once and then cached."""
    if not cache.exists():
        url = f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}"
        with urllib.request.urlopen(url, timeout=60) as response:
            names = [entry["rfilename"] for entry in json.load(response)["siblings"]]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(names), encoding="utf-8")
    return json.loads(cache.read_text(encoding="utf-8"))


def recordings(files: list[str] | None = None) -> list[Recording]:
    """Every audio recording in the benchmark."""
    names = list_files() if files is None else files
    return [r for r in map(parse_path, names) if r is not None]


def download(root: Path = ROOT) -> None:
    """Fetch the letters and the one-take words, as audio only (about 600 MB)."""
    from huggingface_hub import snapshot_download

    wanted = ["Letters/**/*.mp3", "Live_Words/**/*.mp3", "README.md"]
    snapshot_download(
        REPO, repo_type="dataset", revision=REVISION, local_dir=root, allow_patterns=wanted
    )


def load_audio(path: Path, rate: int) -> np.ndarray:
    """Decode a recording to mono samples between -1 and 1, using ffmpeg.

    Most files named .mp3 are really WebM or MP4 videos, so ordinary MP3 readers can't open them.
    """
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(rate)]
    done = subprocess.run([*command, "-f", "f32le", "-"], capture_output=True, check=True)
    return np.frombuffer(done.stdout, np.float32).copy()


if __name__ == "__main__":
    download()
