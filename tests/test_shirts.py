"""Run: python tests/test_shirts.py"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from shirts import CLEAR, WIDE, Follower, NumberReader, clear_ones, clearest, liberos, maybe_half, who_waits


def test_read():
    reader, image = NumberReader(), np.full((400, 400, 3), (120, 40, 20), np.uint8)
    box = 120, 40, 280, 400  # their chest is around (200, 152)
    assert clearest([reader.read(image, box, [WIDE])] * 4)[1] < CLEAR["far"]  # no number on it
    cv2.putText(image, "17", (178, 166), cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 3)
    number, ahead = clearest([reader.read(image, box, [WIDE])] * 4)
    assert number == 17 and ahead >= CLEAR["far"]
    assert reader.cut(image, (-60, 40, 60, 400), *WIDE).shape == (137, 68, 3)  # partly outside the picture
    assert reader.read(image, (0, 0, 10, 20), [WIDE]) is None  # too small


def test_clear_ones():
    seven, both, none = scores_of(7), scores_of(77), np.full(99, -4.6)
    assert clearest(clear_ones([seven, seven, both, both, none]))[0] == 77  # half of it was hidden in two pictures
    assert clearest(clear_ones([seven, seven, both]))[0] == 7
    assert not maybe_half([seven], 7) and maybe_half([seven + both / 1.5], 7) and not maybe_half([both], 77)


def scores_of(number):
    return np.where(np.arange(1, 100) == number, 0, -4.6)


def test_follower():
    def seen(*numbers):
        return np.where(np.isin(np.arange(1, 100), numbers), 0.0, -4.0)
    track = {}
    follower = Follower(None, None, track)
    follower.start = 100, 100, 180, 300
    for later in (False, True):
        assert follower.last(later) == follower.start
    assert follower.move(True, [(110, 100, 190, 300), (400, 100, 480, 300)]) == (110, 100, 190, 300)
    follower.add(True, seen(7))
    assert follower.number == 7 and not follower.done
    for _ in range(3):
        follower.add(True, seen(7))
    assert follower.done  # four pictures that agree are enough
    follower.scores = {False: [], True: []}
    follower.add(True, seen(7, 17, 9))
    follower.add(True, seen(7, 17))
    assert follower.number is None  # could be either
    assert follower.move(True, [(115, 100, 195, 300), (125, 100, 205, 300)]) is None  # could be either
    assert follower.last(True) is None
    follower.listed = 9, 2
    assert follower.best() == 9 and follower.best([7, 17]) == 9
    follower.number = 7
    assert follower.best() == 7 and follower.best([9, 17]) == 9
    track[8] = 300, 200, 460, 300  # only filled once the receiver is found
    follower.jump(True, 12)
    assert follower.last(True) is None  # not seen then
    follower.jump(True, 8)
    assert follower.last(True) == (300, 200, 460, 300)  # found again


def test_who_waits():
    def seen(*numbers):
        return [np.where(np.isin(np.arange(1, 100), numbers), 0.0, -4.0)] * 4
    rallies = [[seen(7), seen(17), seen(18)], [seen(17), seen(18), seen(7)]]
    assert [n for n, _ in who_waits(rallies + [[seen(17), seen(1, 7), seen(18, 10)]])] == [17, 7, 18]
    assert [n for n, _ in who_waits(rallies + [[seen(17, 18), seen(17)]])] == [18, 17]  # each number only once
    (_, sure), *_ = who_waits(rallies + [[seen(7, 17)]])
    assert sure < 1  # could be either
    assert [n for n, _ in who_waits(rallies + [[seen(10), seen(17), seen(18)]] * 4)] == [10, 17, 18]  # substituted
    dark, purple = np.array([50, 130, 124]), np.array([50, 138, 112])
    odd = liberos([[dark, dark, purple], [purple, dark, dark], [dark, purple], [dark, dark + 2, dark], []], ["near", "near", "far", "near", "far"])
    assert odd == [2, 0, 1, None, None]
    rallies = [[seen(7), seen(17), seen(18)], [seen(18), seen(17), seen(7)], [seen(7, 17), seen(7, 17, 18)]]
    assert who_waits(rallies, odd=odd[:3])[1][0] == 18  # the libero again
    assert clearest(seen(77, 13), [13, 17])[0] == 13
    assert [n for n, _ in who_waits([[seen(77, 13), seen(21)]], [13, 17, 21])] == [13, 21] and who_waits(rallies + [[]]) == []


if __name__ == "__main__":
    test_read()
    test_clear_ones()
    test_follower()
    test_who_waits()
    print("ok")
