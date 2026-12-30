"""Run: python tests/test_shirts.py"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from shirts import NumberReader, fit


def test_fit():
    steps = np.full((5, 11, 1), 0.01)  # time, nothing or a digit, window
    for time, seen in enumerate((0, 2, 0, 4, 0)):  # nothing, 1, nothing, 3, nothing
        steps[time, seen] = 0.9
    scores = {digits: fit(steps, digits)[0] for digits in ((1, 3), (3, 1), (1,), (1, 1))}
    assert max(scores, key=scores.get) == (1, 3) and scores[1, 3] > 0.5


def test_read():
    reader = NumberReader()
    shirt = np.full((200, 160, 3), (120, 40, 20), np.uint8)
    assert reader.read([shirt]) is None  # no number on it
    cv2.putText(shirt, "17", (48, 116), cv2.FONT_HERSHEY_DUPLEX, 1.6, (255, 255, 255), 4)
    assert reader.read([shirt]) == 17
    assert reader.read([]) is None


if __name__ == "__main__":
    test_fit()
    test_read()
    print("ok")
