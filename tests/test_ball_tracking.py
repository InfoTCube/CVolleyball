"""Run: python tests/test_ball_tracking.py"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import ball_tracking
from ball_tracking import BallTracker, ball_height, bounced_straight, contact, court_position, ends_changed, find_receiver, hidden_touch, is_serve, kink_and_turn, order_corners, side_of, stopped_or_bounced, stripes, strongest, tossed_high, travel
from rally import KINDS, Rally
from reception import per_player

ball_tracking.load_model = lambda path: None  # these checks don't need the models
ball_tracking.load_helper = lambda: None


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
    for i in range(200):  # a yellow shirt in the crowd, looked at now and then while searching
        assert tracker.choose_ball([held] if i % 6 == 0 else []) is None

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


def test_kinks():
    def kinks(points):
        found = {frame: contact(points, frame) for frame in range(points[0][0], points[-1][0] + 1)}
        return {frame: kink_and_turn(*v)[0] for frame, v in found.items() if v and kink_and_turn(*v)[1] >= 12}

    arc = [(t, 100 + 20 * t, 500 - 30 * t + t * t, 25) for t in range(30)]
    assert max(kinks(arc).values(), default=0) < 15  # free flight, however fast
    x, y = arc[-1][1:3]
    hit = arc + [(29 + t, x - 25 * t, y - 20 * t + t * t, 25) for t in range(1, 20)]
    hit = [p for p in hit if p[0] not in (28, 31)]  # with a few missed frames
    top = strongest(kinks(hit))[0]
    assert abs(top - 29) <= 2 and kinks(hit)[top] > 30
    other_ball = arc[:15] + [(t, x + 900, y, size) for t, x, y, size in arc[15:]]
    assert max(kinks(other_ball).values(), default=0) < 15
    towards_camera = [(t, 100 * 1.12 ** t, 80 * 1.12 ** t, 25) for t in range(24)]
    assert strongest(kinks(towards_camera)) == []  # faster and faster, but no turn
    assert strongest({10: 30, 11: 40, 14: 9, 15: 20, 16: 5}) == [11, 15]


def test_hidden_touch():
    """The ball comes in from the left, is hidden for 8 frames and flies back up to the left."""
    def path(turned):
        there = [(t, 500 + 20 * (t - 50), 600 + 15 * (t - 50), 30) for t in range(35, 47)]
        side = -20 if turned else 20
        return there + [(t, 500 + side * (t - 50), 600 + (-15 if turned else 15) * (t - 50), 30) for t in range(54, 66)]
    x, y, size, before, after = hidden_touch(path(True), 50)
    assert abs(x - 500) < 5 and abs(y - 600) < 5 and size == 30 and before[0] > 0 > after[0]
    assert hidden_touch(path(True), 58) is None  # not where they meet
    assert hidden_touch(path(False), 50) is None  # it just flew on


def test_stopped_or_bounced():
    assert stopped_or_bounced(np.array([-33, 32]), np.array([-2, 19]), 35) == (True, False)  # a serve into the net
    assert stopped_or_bounced(np.array([-25, 31]), np.array([-15, -39]), 30) == (False, True)  # onto the floor
    assert stopped_or_bounced(np.array([-25, 31]), np.array([8, -30]), 30) == (False, False)  # received


def test_bounced_straight():
    def rise(top, sideways=0):  # comes up from y=700, highest after `top` frames
        return [(100 + t, 500 + sideways * t, 700 + (t - top) ** 2 - top ** 2, 30) for t in range(1, 20)]
    down, up = np.array([1, 35]), np.array([1, -30])
    assert bounced_straight(rise(16), 100, down, up, 30)
    assert not bounced_straight(rise(28), 100, down, up, 30)  # a pass
    assert not bounced_straight(rise(16, 9), 100, down, np.array([10, -30]), 30)  # turned by arms


def test_ends_changed():
    def rally(*brightness):
        return [np.array([value, 128, 128]) for value in brightness]
    light, dark = rally(120, 125, 60, 118), rally(58, 122, 62, 66)  # each with a libero in the other colour
    odd = rally(60, 62)
    assert ends_changed([light] * 9 + [odd, []] + [light] * 9 + [dark] * 20 + [light] * 6) == [False] * 20 + [True] * 20 + [False] * 6
    assert not any(ends_changed([light] * 9 + [rally(90, 95, 60)] * 9))  # a little darker is not another team
    assert ends_changed([light, dark]) == [False, False] and ends_changed([]) == []


def test_mark():
    class Known:
        done = lambda self: True
        result = lambda self: ("+", None, None, True)
    tracker = BallTracker()
    tracker.story = [(100, "serve", "far"), (125, "reception", "near"), (400, "serve", "far"), (425, "reception", "near")]
    tracker.receptions = {125: ("near", Known()), 425: ("near", Known())}
    assert tracker.mark("3", 50) is None  # nothing seen yet
    tracker.mark("3", 200)  # the later one is known already, but not on the screen
    tracker.mark("y", 200)
    tracker.mark("4", 200)  # changed their mind
    tracker.mark("0", 500)
    tracker.mark("m", 700)
    tracker.mark("6", 720)
    assert tracker.marked == [(125, "+", "-"), (425, "+", "no reception"), (700, None, "=")]
    tracker.mark("u", 720)
    tracker.mark("5", 300)  # gone back to the first one
    tracker.mark("4", 300)
    assert sorted(tracker.marked) == [(125, "+", "-"), (425, "+", "no reception")] and tracker.verdict(500) == "no reception"
    assert [(row["-"], row["receptions"]) for row in per_player(tracker.received())] == [(1, 1)]


def test_rallies():
    story = [(100, "serve", "near"), (112, "other", None), (300, "serve", "far"), (325, "reception", "near"), (370, "set", "near"),
             (395, "attack", "near"), (410, "floor", None), (600, "serve", "far"), (625, "reception", "near")]
    assert Rally.rallies(story, 640) == [(100, 112, "serve error", "far"), (300, 410, "floor", "far"), (600, None, None, None)]
    assert Rally.rallies(story, 720)[-1] == (600, 625, "untouched", None)


def test_frame_rates():
    legs = ((0.5, 0, 540), (0.7, 750, 60), (0.9, -300, -900))  # toss, serve, pass: (seconds, px/s, px/s)
    found = {}
    for fps in (24, 25, 29.97, 30, 50, 59.94, 60, 120):
        tracker = BallTracker()
        tracker.set_fps(fps)
        for i in range(0, int(2.1 * fps), tracker.step):
            left, x, y = i / fps, 600, 300
            for seconds, vx, vy in legs:
                spent = min(max(left, 0), seconds)
                x, y, left = x + vx * spent, y + vy * spent, left - spent
            tracker.frame_count += 1
            tracker.count_touches({'is_detected': True, 'center': (round(x), round(y)), 'size': (20, 20)})
        tracker.finish()
        assert 20 <= fps / tracker.step <= 45
        found[fps] = [tracker.frame_number(touch["frame"]) / fps for touch in tracker.rally.touches]
        for real in (0.5, 1.2):
            assert any(abs(time - real) < 0.07 for time in found[fps]), (fps, found[fps])


def test_helper():
    tracker, asked = BallTracker(), []
    tracker.helper = lambda images: asked.append(len(images)) or [[(100.0, 50.0, 10.0, 0.9)]] * len(images)
    tracker.last_center = (90, 50)
    answers = []
    for i, _ in enumerate(tracker.look_ahead(frame for frame in range(12))):
        tracker.ball_history['missed_frames'] = max(0, i - 1)  # lost from the third frame on
        answers.append(tracker.ask_helper())
    assert answers[:3] == [[]] * 3 and answers[3] == [([90, 40, 110, 60], 0.9)]
    assert asked == [9, 3]  # once for each group of frames
    tracker.last_center = None  # not following a ball
    assert tracker.ask_helper() == []

    # a less exact position moves the measured flight less
    path = [(i, 10 * i, 100, 25) for i in range(15)]
    path[9] = (9, 90, 140, 25)
    exact, coarse = (np.abs(np.subtract(*contact(path, 7, times))).max() for times in ((), {9}))
    assert coarse < exact / 2


def test_find_receiver():
    corners = [[400, 1000], [1500, 1000], [1250, 450], [650, 450]]
    foot = next(y for y in range(1000, 400, -1) if court_position(corners, (900, y))[1] > 14)
    net = next(y for y in range(1000, 400, -1) if court_position(corners, (900, y))[1] > 9)
    receiver, blocker = (870, foot - 130, 930, foot), (880, net - 250, 970, net)
    ball = 900, foot - 140
    assert find_receiver(corners, [(0, [(blocker, 0.9, False)])] * 3, *ball, "far") is None  # never the player in front
    seen = [(-6, [(receiver, 0.6, False), (blocker, 0.9, False)]), (0, [(blocker, 0.9, False)]), (6, [(receiver, 0.7, False)])]
    assert find_receiver(corners, seen, *ball, "far") == receiver  # hidden at the touch itself
    other = tuple(v + d for v, d in zip(receiver, (70, 0, 70, 0)))
    assert find_receiver(corners, [(0, [(receiver, 0.8, False), (other, 0.8, False)])] * 3, 930, ball[1], "far") is None  # can't tell
    low = [(0, [((860, 500, 940, 700), 0.9, False), ((800, 660, 900, 860), 0.8, False)])] * 3
    assert find_receiver(corners, low, 900, 690, "near") == (800, 660, 900, 860)  # not the one with the ball at their feet


def test_video_ends_after_reception():
    tracker = BallTracker()
    tracker.court_corners, tracker.frame_size = [[300, 1000], [1620, 1000], [1250, 500], [670, 500]], (1920, 1080)
    tracker.path.extend((100 + t, 900 + 3 * t, 600 - 12 * t, 25) for t in range(20))
    tracker.frame_count = 120
    tracker.story, tracker.contacts = [(100, "reception", "far")], [("reception", None)]
    tracker.grade_receptions()
    assert not tracker.receptions  # the next touch may still come
    tracker.ended = True
    tracker.grade_receptions()
    mark, _, _, sure = tracker.receptions[100][1].result()
    assert mark and not sure
    # Nobody played it on: lost, unless the receiving team serves next, which means it won the point
    tracker.contacts, tracker.ended = [("reception", None), ("serve", None)], False
    for server, lost in (("near", True), ("far", False)):
        tracker.story = [(100, "reception", "far"), (500, "serve", server)]
        tracker.grade_receptions()
        mark, _, _, sure = tracker.receptions[100][1].result()
        assert (mark == "=") == lost and not sure


def test_count_touches():
    tracker = BallTracker()
    x, y, path = 600, 300, []
    for frames, vx, vy in ((15, 0, 18), (20, 25, 2), (25, -10, -30)):  # toss, serve, pass
        for _ in range(frames):
            x, y = x + vx, y + vy
            path.append((x, y))
    for point in path:
        tracker.frame_count += 1
        tracker.count_touches({'is_detected': True, 'center': point, 'size': (20, 20)})
    tracker.finish()  # the pass is close to the end
    assert tracker.frame_count == len(path)
    frames = [touch["frame"] for touch in tracker.rally.touches]
    assert any(abs(f - 14) <= 2 for f in frames) and any(abs(f - 34) <= 2 for f in frames), frames
    assert len(tracker.touches) == len(tracker.contacts) == len(tracker.teams)


def rally_of(*touches):
    """A Rally that knows the order of play; each touch: (frame, kinds it looks like, side seen, ball size, speed down after it, far_server, leaves, arrives, tossed)."""
    count = len(KINDS)
    order = np.full((count, count), -4.0)
    for a, b in (("serve", "reception"), ("reception", "set"), ("set", "attack"), ("attack", "bump"), ("attack", "block")):
        order[KINDS.index(a), KINDS.index(b)] = -0.5
    rally = Rally({"mean": np.zeros(12 + count), "spread": np.ones(12 + count),
                   "weights": np.vstack([np.zeros((12, count)), np.eye(count), np.zeros(count)]),
                   "usual": np.zeros(count), "order": order, "gap_mean": np.full((count, count), 3.4),
                   "gap_spread": np.full((count, count), 0.8)})
    for touch in touches:
        frame, looks_like, side, size, falling, far_server, leaves, arrives, tossed = *touch, *(25, 0, None, None, None, 0)[len(touch) - 3:]
        features = [0] * 5 + [falling / 20] + [0] * 5 + [tossed] + [3.0 * (kind in looks_like) for kind in KINDS]
        rally.add({"frame": frame, "size": size, "features": features, "reach": [(0, side, None)] if side else [],
                   "far_server": far_server, "arrives": arrives, **({} if leaves is None else {"leaves": leaves or None})})
    return [(touch["frame"], kind, team) for touch, kind, team in rally.story()]


def test_travel():
    path = [(i, 100 + 40 * max(i - 20, 0), 100, 40 - max(i - 20, 0)) for i in range(40)]  # held, then hit away from the camera
    distance, growth = travel(path, 20, 1)
    assert distance > 10 and growth < 0.7
    distance, growth = travel(path, 20, -1)
    assert distance == 0 and growth == 1
    assert travel(path, 60, 1) is None


def test_tossed_high():
    toss = [(i, 600, 450 - 300 * np.sin(np.pi * max(i, 0) / 45), 32) for i in range(-20, 40)]
    assert tossed_high(toss, 39)
    assert not tossed_high([(i, x + 12 * i, y, size) for i, x, y, size in toss], 39)  # a set to someone else
    assert not tossed_high([(i, x, 450 - (450 - y) / 4, size) for i, x, y, size in toss], 39)  # only played with
    assert not tossed_high([(i, x + 20 * min(i, 0), y, size) for i, x, y, size in toss], 39)  # a high ball in a rally
    assert not tossed_high([], 39)


def test_rally():
    serve, reception = (10, ["serve"], 0), (35, ["reception", "bump"], 1)
    assert rally_of() == []
    # the serve decides that this is a reception, and the order of play who touched the ball
    assert rally_of(serve, reception, (80, ["set"], 0), (110, ["attack"], 0)) == [
        (10, "serve", "far"), (35, "reception", "near"), (80, "set", "near"), (110, "attack", "near")]
    # a false touch in between is left out, and one player who seems to be the wrong one doesn't matter
    assert rally_of(serve, (24, ["none"], 1), reception, (80, ["set"], -0.9), (110, ["attack"], 1))[1:] == [
        (35, "reception", "near"), (80, "set", "near"), (110, "attack", "near")]
    # but if only an opponent is there for sure, it was an overpass
    assert rally_of(serve, reception, (95, ["set"], -1), (125, ["attack"], 0))[1:3] == [(35, "reception", "near"), (95, "set", "far")]
    # A quick set never is: there the setter jumps in front of an opponent
    assert rally_of(serve, reception, (80, ["set"], -1), (110, ["attack"], 0))[1:3] == [(35, "reception", "near"), (80, "set", "near")]
    # unless the ball falls right after it: then the opponent hit the overpass back; a flat set falls a little
    assert rally_of(serve, reception, (80, ["set"], -1, 25, 1))[2:] == [(80, "set", "near")]
    assert rally_of(serve, reception, (80, ["set"], -1, 25, 30))[2:] == [(80, "attack", "far")]
    # the ball was not seen after it, so the one that served is not at the far side
    assert rally_of((10, ["serve"], 0, 36))[0][2] == "near" and rally_of((10, ["serve"], 0, 34, 0, None, (9, 1.2)))[0][2] == "far"
    assert rally_of((10, ["serve"], 0, 34, 0, None, ()))[0][2] == "near"
    # the same team serves again although nobody was seen playing its serve: a lost reception, but not if the others serve
    ace, again = (400, ["serve"], 1, 45, 0, False, None, None, 1), (690, ["serve"], 1, 45)
    assert rally_of(ace, again) == [(400, "serve", "near"), (430, "reception", "far"), (690, "serve", "near")]
    assert rally_of(ace, (690, ["serve"], -1, 20)) == [(400, "serve", "near"), (690, "serve", "far")]
    assert rally_of(ace, (1690, *again[1:])) == [(400, "serve", "near"), (1690, "serve", "near")]  # a rally may be missing
    # a large ball at the serve and a small one at the reception: served from the near side
    assert rally_of((10, ["serve"], 0, 40), (35, ["reception"], 0, 18))[1:] == [(35, "reception", "far")]
    # a blocker is nearest, but the ball drops fast towards the camera: a far attack, unless it is slow
    unclear = (10, ["serve"], 0, 36), (35, ["reception"], 0, 28), (80, ["set"], 0)
    assert rally_of(*unclear, (110, ["attack"], 0.5, 25, 50))[-1] == (110, "attack", "far")
    assert rally_of(*unclear, (110, ["attack"], 0.5, 25, 10))[-1] == (110, "attack", "near")
    # an attack at the net looks like a serve, but nobody stands behind the end line
    assert rally_of((10, ["serve", "attack"], 0, 35, 0, True))[0][1:] == ("serve", "far")
    assert rally_of((10, ["serve", "attack"], 0, 35, 0, False))[0][1:] != ("serve", "far")
    # a camera zoomed in makes a far server's ball look large, but the toss gives it away
    for tossed, team in ((0, "near"), (1, "far")):
        assert rally_of((10, ["serve"], 0, 36, 0, True, None, None, tossed))[0][1:] == ("serve", team)
    # only the first touch after a serve is a reception
    assert rally_of((35, ["reception"], 1, 36)) == [(35, "bump", "near")]
    # an unclear touch is only the next serve after a pause
    for pause, kind in ((120, "attack"), (160, "serve")):
        assert rally_of(serve, reception, (35 + pause, ["serve", "attack"], 0, 35, 0, True))[-1][1] == kind
    # no serve flies for three seconds, so the reception was missed; after a longer pause the next serve was, if the ball flew in or that wasn't seen
    for flight, arrives, kind in ((30, None, "reception"), (90, None, "bump"), (170, (10, 0.8), "reception"),
                                    (170, (3, 0.9), None), (170, None, "reception")):
        assert rally_of(serve, (10 + flight, ["reception"], 1, 36, 0, None, None, arrives))[-1][1] == (kind or "serve")
    # after a pause the ball is only passed back to the server, until the next serve
    back = 180, ["reception"], 1, 36, 0, None, None, (3, 0.9)
    assert [touch[0] for touch in rally_of(serve, back, (450, ["serve"], 0), (475, ["reception"], 1))] == [10, 450, 475]
    # unless it is played on, then only the serve was not seen; at the start of the video that can't be told
    back, played = (200, ["reception"], 1, 36, 0, None, None, (3, 0.9)), [(245, ["set"], 1), (275, ["attack"], 1)]
    for shift, kind in ((0, "reception"), (-190, "bump")):
        assert rally_of(*[(touch[0] + shift, *touch[1:]) for touch in (back, *played)])[0][1] == kind
    # a player bouncing the ball before the serve
    assert rally_of((10, ["serve", "bump"], 1, 40, 0, None, (9, 0.6)))[0][1] == "serve"
    assert rally_of((10, ["serve", "bump"], 1, 40, 0, None, (3, 1.0)))[0][1] != "serve"
    # a near server, though the ball looks as small as a far one's
    assert rally_of((10, ["serve"], 1, 25, 0, False))[0][1:] == ("serve", "near")
    # a long break between rallies doesn't wipe out the ones before it
    assert [touch[0] for touch in rally_of(serve, reception, (2000, ["serve"], 0), (2025, ["reception", "bump"], 1))] == [10, 35, 2000, 2025]
    # a rally mostly ends on the floor, but this ball was received so badly that it flew away
    unsure, later = ["floor", "reception"], (2000, ["serve"], 0)
    assert rally_of(serve, (35, unsure, 1), later)[1] == (35, "reception", "near")
    assert rally_of(serve, (35, ["floor"], 1), later)[1][1] == "floor"
    assert rally_of((10, ["attack"], 0), (35, unsure, 1), later)[:2] == [(10, "serve", "far"), (35, "reception", "near")]
    # later touches settle an unclear one
    assert rally_of(serve, (35, ["set", "reception"], 1), (80, ["set"], 1))[1][1] == "reception"


def test_order_corners():
    ordered = [[148, 997], [1743, 1001], [1243, 460], [540, 449]]
    assert order_corners(ordered) == order_corners([ordered[i] for i in (1, 0, 3, 2)]) == ordered


def test_ball_height():
    corners = [(148, 997), (1743, 1001), (1243, 460), (540, 449)]
    metre = (1743 - 148) / 9  # px at the near line
    lying = ball_height(corners, 945, 999, 0.21 * metre)
    assert abs(lying[0]) < 0.05 and lying[1] > 0.4  # on the floor, and nearer than the net
    # the same ball higher up looks as large, but the floor behind it is further away
    assert ball_height(corners, 945, 600, 0.21 * metre)[0] > 0.4
    assert ball_height(corners, 945, -500, 30)[0] <= 2  # above the horizon


def test_side_of():
    corners = [(148, 997), (1743, 1001), (1243, 460), (540, 449)]  # the net is at y = 621
    seen = {"near": [np.array([200, 128, 128])] * 6 + [np.array([90, 128, 60])], "far": [np.array([40, 128, 128])] * 6}
    libero, light, dark = np.array([90, 128, 60]), np.array([190, 128, 128]), np.array([50, 128, 128])
    assert side_of(corners, [900, 500, 1000, 800], libero, seen) == 1  # the feet decide
    assert side_of(corners, [900, 350, 1000, 455], libero, seen) == -1
    assert side_of(corners, [900, 350, 1000, 590], light, seen) > 0.5  # jumping at the net
    assert side_of(corners, [900, 350, 1000, 590], dark, seen) < -0.5
    assert side_of(corners, [900, 350, 1000, 590], dark, {"near": [], "far": []}) == 0


def test_is_serve():
    toss, away, sideways = np.array([0, 28]), np.array([-4, -11]), np.array([15, 5])
    assert is_serve(toss, away, 42, 300)  # near server: drops straight down, then flies away from us
    assert not is_serve(toss, away, 42, 800)  # same, but low: a floor bounce
    assert not is_serve(toss, away, 20, 300)  # small, so on the far side
    assert is_serve(toss, sideways, 20, 300)  # which is where the ball leaves sideways


def test_court_position():
    # Corners and line positions read off tests/ex1.png
    corners = [(148, 997), (1743, 1001), (1243, 460), (540, 449)]
    for pixel, metres in [((365, 704), 6), ((415, 615), 9), ((470, 548), 12)]:
        x, y = court_position(corners, pixel)
        assert abs(x) < 0.5 and abs(y - metres) < 0.5, (pixel, x, y)


def test_served():
    story = [(1000 * i, "serve", side) for i, side in enumerate(["near", "far", "near", "far"])]
    tracker = SimpleNamespace(court_corners=[1], story=story, final_grades=dict, end_changes=list, team_at=lambda frame, side: side,
                              server_of=lambda frame, side: {0: 7, 2000: 12}.get(frame))
    counts = {team: {number: count["Serves"] for number, count in players.items()} for team, players in BallTracker.served(tracker).items()}
    assert counts == {"near": {"All": 2, 7: 1, 12: 1}, "far": {"All": 2, None: 2}}


if __name__ == "__main__":
    test_search_window()
    test_out_of_frame()
    test_choose_ball()
    test_stripes()
    test_kinks()
    test_count_touches()
    test_video_ends_after_reception()
    test_frame_rates()
    test_travel()
    test_tossed_high()
    test_hidden_touch()
    test_rallies()
    test_ends_changed()
    test_mark()
    test_bounced_straight()
    test_stopped_or_bounced()
    test_rally()
    test_order_corners()
    test_ball_height()
    test_side_of()
    test_is_serve()
    test_court_position()
    test_served()
    print("ok")
