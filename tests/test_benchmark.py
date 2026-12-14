import pytest

from scratchpad.benchmark import parse_path


@pytest.mark.parametrize(
    ("path", "kind", "style", "text"),
    [
        ("Letters/Standard/Capital-1/A-1.mp3", "capital", "standard", "A"),
        ("Letters/Retrace/Capital-3/Q-3R.mp3", "capital", "retrace", "Q"),
        ("Letters/Cursive/Small-2/a-2c.mp3", "lowercase", "cursive", "a"),
        ("Live_Words/Cursive/Words-2/always-2.mp3", "one_take", "cursive", "always"),
        ("Word_Dataset/Standard-1/3_letter/abc/abc.mp3", "stitched", "standard", "abc"),
    ],
)
def test_audio_paths_are_understood(path, kind, style, text):
    r = parse_path(path)
    assert (r.kind, r.style, r.text) == (kind, style, text)


@pytest.mark.parametrize(
    "path",
    [
        "metadata.csv",
        "Letters/Standard/Capital-1/A-1.mp4",
        "Word_Dataset/Retrace-3/2_letter/at/at_muted.mp4",
    ],
)
def test_videos_and_other_files_are_skipped(path):
    assert parse_path(path) is None


def test_stitched_words_share_their_letter_recordings():
    cab = parse_path("Word_Dataset/Standard-1/3_letter/cab/cab.mp3")
    bad = parse_path("Word_Dataset/Standard-1/3_letter/bad/bad.mp3")
    cursive = parse_path("Word_Dataset/Cursive-2/3_letter/bad/bad.mp3")
    assert set(cab.sources) & set(bad.sources) == {"standard/a", "standard/b"}
    assert not set(bad.sources) & set(cursive.sources)
