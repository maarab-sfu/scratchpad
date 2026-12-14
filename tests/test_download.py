import io
import zipfile

import pytest

from scratchpad.download import unpack_member


def build_archive(method):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", method) as z:
        z.writestr("clips/a.wav", b"scratch " * 500)
        z.writestr("clips/b.wav", b"pen " * 500)
    return buffer.getvalue(), zipfile.ZipFile(buffer).infolist()


@pytest.mark.parametrize("method", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_a_single_clip_can_be_unpacked_from_its_byte_range(method):
    data, (first, second) = build_archive(method)
    raw = data[first.header_offset : second.header_offset]
    assert unpack_member(raw, first) == b"scratch " * 500


def test_damaged_clips_are_rejected():
    data, (first, second) = build_archive(zipfile.ZIP_STORED)
    raw = bytearray(data[first.header_offset : second.header_offset])
    raw[-1] ^= 0xFF
    with pytest.raises(ValueError, match="damaged"):
        unpack_member(bytes(raw), first)
