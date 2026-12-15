import numpy as np

from scratchpad.pens import UJI_LINE, parse_uji

SAMPLE = """//
// UJI: 100 units per millimetre
//
WORD i trn_UJI_W01-01
  NUMSTROKES 2
  POINTS 3 # 0 0 0 100 0 300
  POINTS 1 # 50 50
// UPV: 152 units per millimetre
WORD L tst_UPV_W02-02
  NUMSTROKES 1
  POINTS 2 # 0 0 152 304
"""


def test_strokes_are_read_in_millimetres():
    i, big_l = parse_uji(SAMPLE)
    line = [0, UJI_LINE]  # heights are measured from the line people wrote on
    np.testing.assert_allclose(i.strokes[0] + line, [[0, 0], [0, 1], [0, 3]])
    np.testing.assert_allclose(i.strokes[1] + line, [[0.5, 0.5]])
    np.testing.assert_allclose(big_l.strokes[0] + line, [[0, 0], [1, 2]])


def test_writers_and_official_split_are_kept():
    i, big_l = parse_uji(SAMPLE)
    assert (i.text, i.writer, i.split) == ("i", "trn_UJI_W01", "train")
    assert (big_l.text, big_l.writer, big_l.split) == ("L", "tst_UPV_W02", "test")
