"""Download the open datasets into data/. Run with `python -m scratchpad.download`.

The pen-texture clips sit inside two large FSDKaggle2018 archives. Only the "Writing" clips are
fetched, one byte range per clip, so about 4 GB of unrelated sounds never has to be downloaded.

The books come from a Project Gutenberg mirror, because Gutenberg's own website is for people
only: https://www.gutenberg.org/policy/robot_access.html
"""

import csv
import io
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from pathlib import Path

DATA = Path("data")
UCI = "https://archive.ics.uci.edu/static/public"
TRAJECTORIES = {
    "uji": f"{UCI}/177/uji+pen+characters+version+2.zip",
    "uci": f"{UCI}/175/character+trajectories.zip",
}
FSD = "https://zenodo.org/records/2552860/files/FSDKaggle2018"
FSD_SPLITS = {
    "train": (f"{FSD}.audio_train.zip", "train_post_competition.csv"),
    "test": (f"{FSD}.audio_test.zip", "test_post_competition_scoring_clips.csv"),
}
GUTENBERG = "https://mirror.cs.odu.edu/gutenberg"
BOOKS = {  # public-domain books, for a model of English spelling
    11: "Alice's Adventures in Wonderland, Lewis Carroll",
    35: "The Time Machine, H. G. Wells",
    76: "Adventures of Huckleberry Finn, Mark Twain",
    84: "Frankenstein, Mary Shelley",
    98: "A Tale of Two Cities, Charles Dickens",
    120: "Treasure Island, Robert Louis Stevenson",
    174: "The Picture of Dorian Gray, Oscar Wilde",
    205: "Walden, Henry David Thoreau",
    219: "Heart of Darkness, Joseph Conrad",
    345: "Dracula, Bram Stoker",
    1260: "Jane Eyre, Charlotte Brontë",
    1342: "Pride and Prejudice, Jane Austen",
    1400: "Great Expectations, Charles Dickens",
    1661: "The Adventures of Sherlock Holmes, Arthur Conan Doyle",
    2701: "Moby Dick, Herman Melville",
    64317: "The Great Gatsby, F. Scott Fitzgerald",
}
GPT2 = "openai-community/gpt2"  # GPT-2 small, MIT licence
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
GPT2_FILES = ("config.json", "merges.txt", "model.safetensors", "vocab.json")


def get(url: str, start: int | None = None, end: int | None = None, tries: int = 6) -> bytes:
    """Fetch a URL, or the bytes from `start` up to but not including `end`."""
    request = urllib.request.Request(url)
    if start is not None:
        request.add_header("Range", f"bytes={start}-{end - 1}")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            wait = error.headers.get("Retry-After", "")
            time.sleep(int(wait) if wait.isdigit() else 5 * 2**attempt)
        except (TimeoutError, urllib.error.URLError):
            if attempt == tries - 1:
                raise
            time.sleep(5 * 2**attempt)
    raise RuntimeError("unreachable")


class RemoteFile(io.RawIOBase):
    """A read-only file on a web server, so zipfile can read an archive's index remotely."""

    def __init__(self, url: str):
        self.url, self.position = url, 0
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = base + offset
        return self.position

    def readinto(self, buffer) -> int:
        end = min(self.position + len(buffer), self.size)
        if end <= self.position:
            return 0
        chunk = get(self.url, self.position, end)
        buffer[: len(chunk)] = chunk
        self.position += len(chunk)
        return len(chunk)


def unpack_member(raw: bytes, info: zipfile.ZipInfo) -> bytes:
    """Decompress one archive member from its raw bytes, and check that it arrived intact."""
    skip = 30 + int.from_bytes(raw[26:28], "little") + int.from_bytes(raw[28:30], "little")
    body = raw[skip : skip + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        body = zlib.decompress(body, -15)
    if zlib.crc32(body) != info.CRC:
        raise ValueError(f"{info.filename} was damaged in transit")
    return body


def download_trajectories() -> None:
    for name, url in TRAJECTORIES.items():
        target = DATA / f"{name}.zip"
        if not target.exists():
            target.write_bytes(get(url))
        print(f"{name}: {target.stat().st_size / 1e6:.1f} MB")


def download_pen_texture(pause: float = 1.0) -> None:
    folder = DATA / "pen_texture"
    folder.mkdir(parents=True, exist_ok=True)
    meta = zipfile.ZipFile(io.BytesIO(get(f"{FSD}.meta.zip")))
    rows = []
    for split, (url, table) in FSD_SPLITS.items():
        name = next(n for n in meta.namelist() if n.endswith(table) and "__MACOSX" not in n)
        listed = csv.DictReader(io.TextIOWrapper(meta.open(name), "utf-8"))
        wanted = {r["fname"]: r for r in listed if r["label"] == "Writing"}
        archive = zipfile.ZipFile(io.BufferedReader(RemoteFile(url), 1 << 20))
        members = sorted(archive.infolist(), key=lambda m: m.header_offset)
        ends = [m.header_offset for m in members[1:]] + [archive.start_dir]
        for member, end in zip(members, ends, strict=True):
            clip = Path(member.filename).name
            if clip not in wanted:
                continue
            rows.append({"split": split, **wanted[clip]})
            if not (folder / clip).exists():
                raw = get(url, member.header_offset, end)
                (folder / clip).write_bytes(unpack_member(raw, member))
                time.sleep(pause)
        print(f"pen texture, {split}: {sum(r['split'] == split for r in rows)} clips")
    columns = ["split", "fname", "label", "manually_verified", "freesound_id", "license"]
    with (folder / "clips.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, columns, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(rows)


def book_folder(number: int) -> str:
    """The mirror's folder for a book: 1342 is in 1/3/4/1342/, a folder per digit but the last."""
    digits = str(number)
    return "/".join([*digits[:-1], digits])


def download_books(pause: float = 2.0) -> None:
    folder = DATA / "gutenberg"
    folder.mkdir(parents=True, exist_ok=True)
    for number, title in BOOKS.items():
        target = folder / f"{number}.txt"
        if not target.exists():
            where = f"{GUTENBERG}/{book_folder(number)}/"
            listing = get(where).decode("utf-8", "replace")
            time.sleep(pause)
            # -0 is UTF-8, -8 is Latin-1, and a plain number is usually ASCII
            names = (f"{number}-0.txt", f"{number}.txt", f"{number}-8.txt")
            name = next(n for n in names if f'href="{n}"' in listing)
            encoding = "latin-1" if name.endswith("-8.txt") else "utf-8"
            target.write_text(get(where + name).decode(encoding, "replace"), encoding="utf-8")
            time.sleep(pause)
        print(f"{title}: {target.stat().st_size / 1e6:.1f} MB")


def download_gpt2() -> None:
    """The weights as safetensors, which hold only numbers, not code that would run on loading."""
    from huggingface_hub import hf_hub_download

    for name in GPT2_FILES:
        hf_hub_download(GPT2, name, revision=GPT2_REVISION, local_dir=DATA / "gpt2", token=False)
    print(f"GPT-2 small: {(DATA / 'gpt2' / 'model.safetensors').stat().st_size / 1e6:.0f} MB")


def main() -> None:
    DATA.mkdir(exist_ok=True)
    download_trajectories()
    download_pen_texture()
    download_books()
    download_gpt2()


if __name__ == "__main__":
    main()
