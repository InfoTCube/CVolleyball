"""Run: python tests/test_shirts.py"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from shirts import CLEAR, Follower, NumberReader, clearest, fit


def test_fit():
    steps = np.full((5, 11, 1), 0.01)  # time, nothing or a digit, window
    for time, seen in enumerate((0, 2, 0, 4, 0)):  # nothing, 1, nothing, 3, nothing
        steps[time, seen] = 0.9
    scores = {digits: fit(steps, digits)[0] for digits in ((1, 3), (3, 1), (1,), (1, 1))}
    assert max(scores, key=scores.get) == (1, 3) and scores[1, 3] > 0.5


def test_read():
    reader = NumberReader()
    shirt = np.full((200, 160, 3), (120, 40, 20), np.uint8)
    assert clearest([reader.scores(shirt)])[1] < CLEAR  # no number on it
    cv2.putText(shirt, "17", (48, 116), cv2.FONT_HERSHEY_DUPLEX, 1.6, (255, 255, 255), 4)
    number, ahead = clearest([reader.scores(shirt)])
    assert number == 17 and ahead >= CLEAR


def test_follower():
    class Reader:
        def scores(self, number):
            return np.where(np.arange(1, 100) == number, 0.0, -2.0)
    follower = Follower(Reader(), None)
    follower.start = 100, 100, 180, 300
    for later in (False, True):
        assert follower.last(later) == follower.start
    assert follower.move(True, [(110, 100, 190, 300), (400, 100, 480, 300)]) == (110, 100, 190, 300)
    follower.read(True, 7)
    assert follower.number == 7
    follower.read(False, 22)  # somebody else before the touch
    assert follower.number is None
    assert follower.move(True, [(115, 100, 195, 300), (125, 100, 205, 300)]) is None  # could be either
    assert follower.last(True) is None


if __name__ == "__main__":
    test_fit()
    test_read()
    test_follower()
    print("ok")
