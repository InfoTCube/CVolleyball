"""Run with: python tests/test_reception.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from reception import COURT, came_down, camera_matrix, count_serves, fill_servers, fly, grade, judge_serves, per_player, summary, to_pixels

CORNERS = [(148, 997), (1743, 1001), (1243, 460), (540, 449)]  # tests/ex1.png


def flight(start, end, frames):
    """Pixels of a ball that flies between two points in metres, every frame."""
    start, end = np.array(start, float), np.array(end, float)
    speed = np.zeros(3)
    for _ in range(20):  # aim, see where it lands, correct
        path = fly(np.r_[start, speed][None], frames)[0]
        speed += (end - path[-1]) / (frames / 30)
    pixels = to_pixels(camera_matrix(CORNERS, 1920, 1080), path)
    return [(100 + i, x, y, 20) for i, (x, y) in enumerate(pixels)]


def test_camera():
    matrix = camera_matrix(CORNERS, 1920, 1080)
    # The fit assumes a perfect lens, so allow a few pixels
    assert np.abs(to_pixels(matrix, np.c_[COURT, np.zeros(4)]) - CORNERS).max() < 15
    assert to_pixels(matrix, np.array([4.5, 9, 2.43]))[1] < to_pixels(matrix, np.array([4.5, 9, 0]))[1]


def test_grade():
    size = (1920, 1080)
    for end, expected in [((6, 8.5, 2.5), "#"), ((4.2, 8, 2.5), "+"), ((3, 7, 2.5), "!"), ((3, 3.5, 2.5), "-"),
                          ((6, 8.5, 1.2), "!")]:  # at the spot, but too low
        path = flight((4, 3, 0.7), end, 40)
        path[10] = (110, 50, 50, 20)  # another ball
        got, metres, _, sure = grade(CORNERS, size, path, 100, (140, "set", "near"), "near")
        assert got == expected and sure, (end, got, metres)
    path = flight((4, 3, 0.7), (4.2, 8, 2.5), 40)  # about 1.8 m from the usual spot
    assert grade(CORNERS, size, path, 100, (140, "set", "near"), "near", spot=5)[0] == "#"
    assert grade(CORNERS, size, path, 100, (140, "set", "near"), "near", zones=(0.5, 1, 4))[0] == "!"
    assert grade(CORNERS, size, flight((4, 15, 0.7), (3.3, 9.6, 2.6), 40), 100, (140, "set", "far"), "far")[0] == "#"
    # The same pass filmed at 24 and 25 fps, so between the 1/30 s frames
    path = np.array(flight((4, 3, 0.7), (4.2, 8, 2.5), 40), float)
    expected = grade(CORNERS, size, path, 100, (140, "set", "near"), "near")[1]
    for fps in (24, 25):
        times = np.arange(100, 140, 30 / fps)
        slower = np.stack([times, *(np.interp(times, path[:, 0], path[:, i]) for i in (1, 2, 3))], 1)
        mark, metres, _, sure = grade(CORNERS, size, slower, 100, (140, "set", "near"), "near")
        assert mark == "+" and sure and abs(metres - expected) < 0.1, (fps, metres, expected)
    path = flight((4, 3, 0.7), (6, 8.5, 2.5), 40)
    assert grade(CORNERS, size, path, 100, (140, "attack", "far"), "near")[:2] == ("/", None)
    # A guess when hardly seen: from where the ball is at the next touch
    assert grade(CORNERS, size, path[:5] + path[-3:], 100, (140, "set", "near"), "near")[::3] == ("#", False)
    bounced = path[:20] + [(f, x + 15 * (f - 119), y, s) for f, x, y, s in path[20:]]
    mark, *_, sure = grade(CORNERS, size, bounced, 100, (140, "set", "near"), "near")
    assert mark and not sure  # a touch was missed


def test_per_player():
    rows = per_player([("far", None, "", "#", True), ("near", 7, "Nowak", "#", True), ("near", 9, "", "-", True),
                       ("near", 7, "Nowak", "=", False), ("near", None, "", None, False)])
    assert [(r["team"], r["number"], r["receptions"]) for r in rows] == [
        ("Team A", 7, 2), ("Team A", 9, 1), ("Team A", "unknown", 1), ("Team B", "unknown", 1)]
    assert (rows[0]["positive"], rows[0]["="], rows[0]["unsure"], rows[2]["positive"]) == ("50%", 1, 1, "")


def test_serves():
    story = [(100, "serve", "near"), (400, "serve", "far"), (440, "floor", None),  # nobody touched it and the others serve next
             (700, "serve", "near"), (725, "reception", "far"), (1000, "serve", "near"), (1030, "reception", "far"), (1070, "set", "far"),
             (1430, "reception", "near"),  # its serve was not seen
             (1700, "serve", "near"), (1730, "floor", None)]
    receptions = {725: ("far", "=", False), 1030: ("far", "+", True), 1430: ("near", "/", True)}
    rows = judge_serves(story, receptions, {1700: "Error"})
    assert rows == [(100, "near", "Error", True), (400, "far", "Error", True), (700, "near", "Ace", True), (1000, "near", "In play", True),
                    (1430, "far", "Good", True), (1700, "near", "Error", True)]
    assert count_serves([row[2:] for row in rows if row[1] == "near"]) == {
        "Serves": 4, "Ace": 1, "Good": 0, "In play": 1, "Error": 2, "Unsure": 0}
    assert judge_serves(story, receptions, {400: "Ace"})[1][2:] == ("Ace", False)  # the next server disagrees
    slow = [(1000 * i, "serve", "near") for i in range(8)]  # with the breaks left in, the next serve comes later
    assert {row[2:] for row in judge_serves(slow, {})[:-1]} == {("Ace", True)}
    assert judge_serves([*slow, (9500, "serve", "near")], {})[7][2:] == ("Ace", False)  # but not this late
    assert judge_serves(story[:2], {}, {}, [400])[0][2:] == ("In play", False)  # a new set says nothing about the last point
    assert [came_down(4, 17, "near"), came_down(4, 17.9, "near"), came_down(4, 19, "near"), came_down(4, 7, "near"), came_down(4, 7, "far")] == [
        "Ace", None, "Error", "Error", "Ace"]


def test_summary():
    assert summary([("#", True), ("+", False), ("-", True), ("!", True)]) == (
        "4 receptions, 50% positive, 25% perfect (# +? - !), 1 of them unsure")
    assert summary([]) == "0 receptions"


def test_fill_servers():
    def filled(*runs):  # the other team serves once in between
        return fill_servers([one for run in runs for one in [*(("A", 0, n) for n in run), ("B", 0, None)]])

    assert fill_servers([("A", 0, n) for n in (7, None, 7, None)]) == [7, 7, 7, None]  # a serve in between may have been missed
    order = filled([7], [6], [16], [10], [77], [5], [7], [None, None], [16])
    assert order[14:16] == [6, 6]  # who is always between 7 and 16
    assert filled([7], [6], [16], [7], [18], [16], [7], [None], [16])[14] is None  # 6 was substituted once: unclear
    assert filled([7], [6], [16], [7], [None])[8] is None and filled([7, None, 6])[1] is None


if __name__ == "__main__":
    test_camera()
    test_grade()
    test_summary()
    test_per_player()
    test_serves()
    test_fill_servers()
    print("ok")
