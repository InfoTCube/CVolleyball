"""Run: python tests/test_shirts.py"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from shirts import CLEAR, Follower, NumberReader, clearest


def test_read():
    reader, image = NumberReader(), np.full((400, 400, 3), (120, 40, 20), np.uint8)
    box = 120, 40, 280, 400  # their chest is around (200, 152)
    assert clearest([reader.scores(reader.cut(image, box))] * 4)[1] < CLEAR["far"]  # no number on it
    cv2.putText(image, "17", (178, 166), cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 3)
    number, ahead = clearest([reader.scores(reader.cut(image, box))] * 4)
    assert number == 17 and ahead >= CLEAR["far"]
    assert reader.cut(image, (-60, 40, 60, 400)).shape == (137, 68, 3)  # partly outside the picture


def test_follower():
    class Reader:
        def scores(self, numbers):
            return np.where(np.isin(np.arange(1, 100), numbers), 0.0, -4.0)
    track = {}
    follower = Follower(Reader(), None, track)
    follower.start = 100, 100, 180, 300
    for later in (False, True):
        assert follower.last(later) == follower.start
    assert follower.move(True, [(110, 100, 190, 300), (400, 100, 480, 300)]) == (110, 100, 190, 300)
    follower.read(True, 7)
    assert follower.number == 7 and not follower.done
    for _ in range(3):
        follower.read(True, 7)
    assert follower.done  # four pictures that agree are enough
    follower.scores = {False: [], True: []}
    follower.read(True, [7, 17, 9])
    follower.read(True, [7, 17])
    assert follower.number is None  # could be either
    assert follower.move(True, [(115, 100, 195, 300), (125, 100, 205, 300)]) is None  # could be either
    assert follower.last(True) is None
    track[8] = 300, 200, 460, 300  # only filled once the receiver is found
    follower.jump(True, 12)
    assert follower.last(True) is None  # not seen then
    follower.jump(True, 8)
    assert follower.last(True) == (300, 200, 460, 300)  # found again


if __name__ == "__main__":
    test_read()
    test_follower()
    print("ok")
