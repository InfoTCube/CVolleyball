"""Run: python tests/test_ball_tracking.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import ball_tracking
from ball_tracking import BallTracker, court_position, find_touches, nearest_player, order_corners, side_of, stripes, teams_of, touch_type

ball_tracking.load_model = lambda path: None  # these checks don't need the model


def test_search_window():
    tracker = BallTracker()
    for width, height in [(1920, 1080), (1440, 1080), (1080, 1920)]:
        tracker.last_center, tracker.scan_index = None, 0
        seen = np.zeros((height, width), bool)
        for _ in range(3 * 10):
            x, y, w, h = tracker.search_window(width, height)
            seen[y:y + h, x:x + w] = True
        assert seen.all(), f"scan leaves gaps at {width}x{height}"
        for center in [(0, 0), (width, height), (width // 2, height // 2)]:
            tracker.last_center = center
            x, y, w, h = tracker.search_window(width, height)
            assert 0 <= x <= width - w and 0 <= y <= height - h


def test_out_of_frame():
    def seen(x, y):
        return {'is_detected': True, 'center': (x, y), 'confidence': 1}

    missing = {'is_detected': False}
    tracker = BallTracker()
    tracker.frame_size = (1920, 1080)
    for y in (100, 70, 40):  # rising towards the top edge
        tracker.update_tracking(seen(600, y))
    for _ in range(30):
        tracker.update_tracking(missing)
    assert tracker.out_of_frame == "top" and tracker.total_out == 29
    windows = [tracker.search_window(1920, 1080)]
    tracker.update_tracking(missing)
    windows.append(tracker.search_window(1920, 1080))
    assert any(x <= 600 < x + w and y == 0 for x, y, w, h in windows)
    tracker.update_tracking(seen(610, 30))  # falls back in
    assert tracker.out_of_frame is None and len(tracker.ball_history['trajectory']) == 1

    tracker.reset_tracking()
    for x in (900, 910):  # lost mid-picture: missed, not out
        tracker.update_tracking(seen(x, 500))
    tracker.update_tracking(missing)
    assert tracker.out_of_frame is None


def test_choose_ball():
    def ball(x, y, confidence):
        return [x - 12, y - 12, x + 12, y + 12], confidence

    tracker = BallTracker()
    held = ball(300, 400, 0.9)
    for _ in range(25):
        tracker.choose_ball([held])
    assert tracker.choose_ball([held]) is None  # a ballboy's ball is ignored
    assert tracker.choose_ball([held, ball(900, 300, 0.4)])[1] == 0.4

    tracker = BallTracker()
    tracker.last_center, tracker.velocity = (500, 500), (20, 0)
    assert tracker.choose_ball([ball(522, 501, 0.15), ball(1500, 200, 0.9)])[1] == 0.15  # faint but expected
    assert tracker.choose_ball([ball(1500, 200, 0.9)]) is None  # not at once
    tracker.ball_history['missed_frames'] = 5
    assert tracker.choose_ball([ball(1500, 200, 0.9)])[1] == 0.9


def test_stripes():
    first, second = np.zeros((2, 200, 200, 3), np.uint8)
    second[50:150, 50:150] = 200
    assert stripes(second, first) < 0.05
    second[50:150:2, 50:150] = 0
    assert stripes(second, first) > 0.05


def test_find_touches():
    arc = [(t, 100 + 20 * t, 500 - 30 * t + t * t, 25) for t in range(30)]
    assert find_touches(arc) == []  # free flight, however fast
    x, y = arc[-1][1:3]
    hit = arc + [(29 + t, x - 25 * t, y - 20 * t + t * t, 25) for t in range(1, 20)]
    hit = [p for p in hit if p[0] not in (28, 31)]  # with a few missed frames
    found = find_touches(hit)
    assert len(found) == 1 and abs(found[0][0] - 29) <= 2, found
    other_ball = arc[:15] + [(t, x + 900, y, size) for t, x, y, size in arc[15:]]
    assert find_touches(other_ball) == []
    towards_camera = [(t, 100 * 1.12 ** t, 80 * 1.12 ** t, 25) for t in range(24)]
    assert find_touches(towards_camera) == []


def test_count_starts_at_serve():
    tracker = BallTracker()
    x, y, path = 600, 300, []
    # server bounces the ball straight down and up, tosses it, serves, a player passes it
    for frames, vx, vy in ((10, 0, 20), (10, 0, -20), (10, 0, 20), (15, 0, -20), (12, 0, 18), (20, 25, 2), (15, -10, -30)):
        for _ in range(frames):
            x, y = x + vx, y + vy
            path.append((x, y))
    for point in path + [None] * 20:
        tracker.frame_count += 1
        tracker.count_touches({'is_detected': point is not None, 'center': point, 'size': (20, 20)})
    assert len(tracker.touches) == 2 and len(tracker.serves) == 1, tracker.touches
    assert abs(tracker.touches[0] - 56) <= 2 and abs(tracker.touches[1] - 76) <= 2, tracker.touches


def test_nearest_player():
    player, other = [100, 200, 160, 400], [500, 200, 560, 400]
    assert nearest_player([other, player], 130, 130) == player  # overhead, within a jump
    assert nearest_player([other, player], 180, 300) == player
    assert nearest_player([other, player], 260, 380) is None  # same distance to the side: too far
    assert nearest_player([other, player], 130, 230, unlikely=[player]) == player  # nobody else in reach
    assert nearest_player([[90, 200, 150, 400], player], 130, 190, unlikely=[player]) == [90, 200, 150, 400]
    assert nearest_player([], 0, 0) is None


def test_touch_type():
    player = [500, 300, 580, 500]
    falling, up, flat = (2, 20), (-10, -20), (60, 10)
    assert touch_type(falling, up, 290, player, "serve", 30) == "reception"
    assert touch_type(falling, up, 400, player, "set", 30) == "bump"
    assert touch_type((50, 40), up, 310, player, "attack", 30) == "bump"
    assert touch_type(falling, up, 290, player, "reception", 40) == "set"
    assert touch_type(falling, flat, 290, player, "set", 40) == "attack"
    assert touch_type((30, 5), (-20, 5), 290, player, "attack", 6) == "block"
    assert touch_type((30, 5), (5, 40), 290, player, "attack", 8) == "block"  # straight down
    assert touch_type((30, 5), (5, 40), 290, None, "attack", 8) == "block"
    assert touch_type((5, 40), (5, -20), 700, None, "block", 10) == "floor"
    assert touch_type(falling, up, 290, player, "set", 50) == "attack"
    assert touch_type(falling, up, 290, player, "set", 15) == "block"  # hit up off the block at once
    assert touch_type(falling, up, 290, player, "set", 50, out_of_turn=True) == "bump"
    assert touch_type(falling, up, 400, player, "bump", 40, out_of_turn=True) == "set"
    assert touch_type(falling, up, 290, player, "attack", 40) == "bump"
    assert touch_type(falling, up, 700, None, "attack", 20) == "floor"
    assert touch_type(falling, flat, 290, None, "set", 30) == "attack"
    assert touch_type(falling, up, 290, None, "set", 30) == "unknown"


def test_order_corners():
    ordered = [[148, 997], [1743, 1001], [1243, 460], [540, 449]]
    assert order_corners(ordered) == order_corners([ordered[i] for i in (1, 0, 3, 2)]) == ordered


def test_side_of():
    corners = [(148, 997), (1743, 1001), (1243, 460), (540, 449)]  # the net is at y = 621
    seen = {"near": [np.array([200, 128, 128])] * 4 + [np.array([90, 128, 60])], "far": [np.array([40, 128, 128])] * 4}
    libero, light, dark = np.array([90, 128, 60]), np.array([190, 128, 128]), np.array([50, 128, 128])
    assert side_of(corners, [900, 500, 1000, 800], libero, seen) == "near"  # the feet decide
    assert side_of(corners, [900, 350, 1000, 490], libero, seen) == "far"
    assert side_of(corners, [900, 350, 1000, 590], light, seen) == "near"  # jumping at the net
    assert side_of(corners, [900, 350, 1000, 590], dark, seen) == "far"
    assert side_of(corners, [900, 350, 1000, 590], dark, {"near": [], "far": []}) is None


def test_teams_of():
    kinds = ["serve", "reception", "set", "attack", "block", "bump"]
    assert teams_of(kinds, ["far", None, "far", "far", None, "far"]) == ["far", "near", "near", "near", "far", "far"]
    kinds = ["serve", "reception", "bump", "attack", "floor"]  # one wrong player doesn't matter
    assert teams_of(kinds, ["far", "near", "far", "near", None]) == ["far", "near", "near", "near", None]
    assert teams_of(["set", "bump"], ["far", None]) == ["far", "near"]
    assert teams_of([], []) == []


def test_near_serve():
    # server on the camera's side: the ball drops straight down, then flies away from us
    def hit(size, top):
        return ([(t, 600, top + 30 * t, size) for t in range(10)]
                + [(9 + t, 600 - 4 * t, top + 270 - 12 * t, size) for t in range(1, 10)])

    assert find_touches(hit(42, 50))[0][1]  # serve
    assert not find_touches(hit(42, 600))[0][1]  # same, but low: a floor bounce
    assert not find_touches(hit(20, 50))[0][1]  # small, so on the far side


def test_court_position():
    # Corners and line positions read off tests/ex1.png
    corners = [(148, 997), (1743, 1001), (1243, 460), (540, 449)]
    for pixel, metres in [((365, 704), 6), ((415, 615), 9), ((470, 548), 12)]:
        x, y = court_position(corners, pixel)
        assert abs(x) < 0.5 and abs(y - metres) < 0.5, (pixel, x, y)


if __name__ == "__main__":
    test_search_window()
    test_out_of_frame()
    test_choose_ball()
    test_stripes()
    test_find_touches()
    test_count_starts_at_serve()
    test_nearest_player()
    test_touch_type()
    test_order_corners()
    test_side_of()
    test_teams_of()
    test_near_serve()
    test_court_position()
    print("ok")
