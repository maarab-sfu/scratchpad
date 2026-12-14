"""Download the open datasets into data/. Run with `python -m scratchpad.download`.

The pen-texture clips sit inside two large FSDKaggle2018 archives. Only the "Writing" clips are
fetched, one byte range per clip, so about 4 GB of unrelated sounds never has to be downloaded.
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


def get(url: str, start: int | None = None, end: int | None = None, tries: int = 6) -> bytes:
    """Fetch a URL, or the bytes from `start` up to but not including `end`."""
    request = urllib.request.Request(url, headers={"User-Agent": "scratchpad-research"})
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


def main() -> None:
    DATA.mkdir(exist_ok=True)
    download_trajectories()
    download_pen_texture()


if __name__ == "__main__":
    main()
