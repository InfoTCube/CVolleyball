import argparse
import csv
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from math import ceil, dist
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from types import SimpleNamespace

import cv2
import numpy as np
from ultralytics import YOLO

from court import GOOD_FIT, find_court
from models import HELPER_FRAMES, MODEL_SIZE, load_helper, load_model, onnxruntime
from overlay import Overlay, table_picture
from rally import SERVE_FLIGHT, SIDES, Rally
from reception import FPS, SPOT, TEAMS, ZONES, came_down, count_serves, fill_servers, grade, judge_serves, per_player, summary
from shirts import AT_TOUCH, BEFORE_SERVE, CLEAR, MOST, SURE, Follower, NumberReader, clear_ones, clearest, liberos, maybe_half, who_waits

# Possible touches; rally.py decides which are real
# "Frames" here are 1/30 s, whatever the frame rate of the video: see BallTracker.set_fps.
# ponytail: tuned on 1080p clips. Scale by resolution before using other formats.
TOUCH_WINDOW = 7  # frames looked at on each side of a touch
TOUCH_POINTS = 3  # ball positions needed on each side
TOUCH_KINK = 8  # px/frame sudden change of velocity
TOUCH_ANGLE = 12  # degrees; a ball flying at the camera speeds up without turning
TOUCH_SPACING = 4  # frames between possible touches; an attack and its block are this close
TOUCH_CONTEXT = 12  # frames looked at on each side to pick the strongest ones
HIDDEN = 5, 18  # frames; how long the ball can be hidden while it is touched
HIDDEN_KINK = 35  # px/frame, sudden change of velocity while it was hidden
MAX_SPEED = 110  # px/frame; anything faster is the tracker switching to another ball
LOW_CONFIDENCE = 0.1  # enough for a detection right where the ball should be
DELAY = 32  # frames between reading a picture and showing it; enough to find who received
FOLLOW = 90  # frames after a reception in which its player is followed, to read the number
KEPT = 4, 20  # every 4th picture is kept, 20 of them: from 2 s before a touch, which is judged 19 frames late or later
SPREAD_OUT = 70  # frames after a near serve until that team has left the net and can be told by its shirts
PLAYER = 1.9  # metres
SERVING = {"near": (-36, 4), "far": (-72, 4)}  # frames from a serve in which the server is looked at; far ones face us with the ball before they start
SAME_SERVE = 10  # frames
CLEAR_SERVER = {"near": 2, "far": 3}  # as shirts.CLEAR; the far server is alone there, so less is enough than for a receiver
LATE = 240  # frames after a serve in which it can still be recognised; then the pictures of the server are gone
WAITING = -65, -20  # frames from a reception in which its player still waits for the serve
READ = {"near": 3, "far": 4}  # pictures of each of them to read
WAITED = 2, 0.45  # metres; the furthest they go from there, and how much closer than the next one they must be
LOOKS = range(-8, 9, 2)  # frames from a reception to look for its player
WINDOW = "CVolleyball"
LOGO = Path(__file__).parents[1] / "CVolleyball.jpeg"
LOGO_TIME = 2  # seconds at the start of a saved video
GRADE_KEYS = dict(zip("123456", "#+!-/="))  # in the live view, for the last reception
KEYS = "Y right   1 #   2 +   3 !   4 -   5 /   6 =   0 no reception   M missed one   U undo   B back   P pause   Q quit"
REPLAY = 90  # seconds that can be seen again
FADE = 1  # seconds in which it disappears into the first pictures
MISSING = 2  # frames without the ball before the helper is asked, which takes as long as 4 pictures
HELPER_WEIGHT = 0.3  # of its less exact positions, when timing a touch
HELPED_BONUS = -0.5  # for rally.py: more of the ball is seen, so more looks like a touch
STILL_FRAMES = 3  # something seen this often in one spot is not a ball in flight
MEMORY = 300  # frames; a yellow shirt in the crowd is forgotten too soon with less
HELD_FRAMES = 20  # a ball seen this often in one spot is being held, not played
NEAR_BALL = 32  # px; ball size when the server is on the camera's side
TOSS, TOSS_RISE = (18, 60), 6  # 1/30 s from the start of the toss of a jump serve to the hit, and how many ball sizes it goes up at least
SERVE_Y = 450  # px from the top; serves are hit above this, floor bounces are below

# Who touched it
REACH = 0.45  # from the ball to a person, as a share of that person's height
NET = 9  # metres from the near baseline
AT_NET = 6  # metres; whoever stands closer to the net than this is rarely the receiver
PASS = 45  # frames; about how long a pass takes, for when the video ends before the next touch
LOST = 90  # frames; no pass stays in the air for three seconds, so nobody reached it
END_LINE = 17.5  # metres; the far end line is at 18, and feet are cut off by a net or a board now and then
JUMP = 8  # metres; someone jumping at the net can look this much further away than they are
FAR_COURT = 14  # metres; people beyond this are mostly from the far side, good enough to learn shirts
SHIRTS_NEEDED = 6  # seen on each side before comparing
FIRST_RALLIES = 4  # teams never change ends this early, so these show who is who
CHANGE_COST = 80  # of a change of ends, in colour difference summed over the rallies
TEAMS_APART = 45  # colour difference; 56 to 109 between the teams of six matches, up to 28 within one team

# Court floor in metres, in click order: near-left, near-right, far-right, far-left
COURT = np.array([[0, 0], [9, 0], [9, 18], [0, 18]], dtype=np.float32)
COURT_LINES = np.array([[[0, y], [9, y]] for y in (0, 6, 9, 12, 18)] + [[[x, 0], [x, 18]] for x in (0, 9)], dtype=np.float32)
BALL_WIDTH = 0.21  # metres


def read_frames(cap, step=1):
    """Yield every step-th frame, decoded in a background thread; releases cap when done."""
    # ponytail: never drops frames, so a live camera would lag if processing falls behind.
    # Drop the oldest queued frame instead when adding camera input.
    frames, stop = Queue(HELPER_FRAMES + 3), Event()  # enough for BallTracker.watch to look ahead

    def work():
        while not stop.is_set():
            ok, frame = cap.read()
            frames.put(frame if ok else None)
            if not ok:
                return
            for _ in range(step - 1):
                cap.grab()

    thread = Thread(target=work, daemon=True)
    thread.start()
    try:
        while (frame := frames.get()) is not None:
            yield frame
    finally:
        stop.set()
        try:
            while True:
                frames.get_nowait()  # unblock a waiting put()
        except Empty:
            pass
        thread.join(5)  # never ends if the program is closing after an error
        cap.release()


def stripes(frame, earlier):
    """Share of moving pixels cut into 1-line stripes: about 0.08 for interlaced video, else under 0.01."""
    now, before = (f[:, ::4, 1].astype(np.int16) for f in (frame, earlier))
    above, line, below = now[:-2], now[1:-1], now[2:]
    moving = np.abs(line - before[1:-1]) > 25
    striped = (np.abs(above - line) > 25) & (np.abs(below - line) > 25) & (np.abs(above - below) < 12)
    return (striped & moving).sum() / max(moving.sum(), 1)


def logo(width, height):
    """The logo in the middle of a picture of this size."""
    image = cv2.imread(str(LOGO))
    scale = min(width / image.shape[1], height / image.shape[0])
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    down, right = height - image.shape[0], width - image.shape[1]
    return cv2.copyMakeBorder(image, down // 2, down - down // 2, right // 2, right - right // 2, cv2.BORDER_CONSTANT, value=image[0, 0].tolist())


def show_logo():
    """Open the window with the logo, which stays until the first picture is ready."""
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(WINDOW, 20, 10)
    cv2.imshow(WINDOW, logo(1280, 720))
    cv2.waitKey(50)


def court_file(video_path):
    return Path(video_path).with_suffix(".court.json")


def order_corners(points):
    """Any 4 clicked corners as near-left, near-right, far-right, far-left."""
    far, near = sorted(sorted(points, key=lambda p: p[1])[:2]), sorted(sorted(points, key=lambda p: p[1])[2:])
    return [*near, *reversed(far)]


def pick_court(frame, video_path):
    """Show the court that was found; the user accepts it or clicks the 4 corners. Saves them next to the video."""
    names = ["near-left", "near-right", "far-right", "far-left"]
    points = []
    window = "Court corners (Esc = cancel)"
    print("Looking for the court...")
    found, _ = find_court(video_path)

    def click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([x, y])

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, click)
    while len(points) < 4:
        view = frame.copy()
        offer = found and not points
        if offer:
            lines = cv2.perspectiveTransform(COURT_LINES, cv2.getPerspectiveTransform(COURT, np.float32(found)))
            cv2.polylines(view, list(np.int32(lines)), False, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.putText(view, f"{'Enter if this is the court, or click' if offer else 'Click'} the {names[len(points)]} corner", (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
        for point in points:
            cv2.circle(view, point, 8, (0, 0, 255), -1)
        cv2.imshow(window, view)
        key = cv2.waitKey(20) & 0xFF
        if key == 13 and offer:
            points = found
        elif key == 27:
            break
    cv2.destroyWindow(window)
    if len(points) == 4:
        court_file(video_path).write_text(json.dumps(order_corners(points)))


def court_position(corners, pixel):
    """Pixel -> (x, y) metres. Only valid for points on the floor (feet, a landed ball)."""
    matrix = cv2.getPerspectiveTransform(np.float32(corners), COURT)
    return tuple(cv2.perspectiveTransform(np.float32([[pixel]]), matrix)[0, 0].tolist())


def ball_height(corners, x, y, size):
    """Log of the ball's size against (a ball lying at that spot on the floor, a ball at the net).

    About 0.2 for the first means it is on the floor; the higher the ball, the more it is.
    """
    def size_at(depth):
        matrix = cv2.getPerspectiveTransform(COURT, np.float32(corners))
        left, right = cv2.perspectiveTransform(np.float32([[[4, depth], [5, depth]]]), matrix)[0]
        return np.hypot(*(right - left)) * BALL_WIDTH

    depth = court_position(corners, (x, y))[1]
    size = max(size, 5)
    return (float(np.clip(np.log(size / size_at(depth if -8 < depth < 40 else 40)), -1, 2)),
            float(np.log(size / size_at(NET))))


def contact(points, frame, coarse=()):
    """Ball velocity just before and after a frame, in px/frame, or None if too little is known.

    Fits one flight curve (gravity included) whose velocity may jump at `frame`, so for an
    ordinary arc both are about the same however fast the ball is. coarse: times of less exact points.
    """
    points = np.array([p[:3] for p in points if abs(p[0] - frame) <= TOUCH_WINDOW], float)
    if len(points) < 2 * TOUCH_POINTS:
        return None
    t, xy = points[:, 0] - frame, points[:, 1:]
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.diff(t)
    start, end = 0, len(t)
    for i in np.flatnonzero(speed > MAX_SPEED):  # keep only the ball that is there at `frame`
        if t[i + 1] <= 0:
            start = i + 1
        elif t[i] >= 0:
            end = min(end, i + 1)
        else:
            return None
    t, xy = t[start:end], xy[start:end]
    if (t < 0).sum() < TOUCH_POINTS or (t > 0).sum() < TOUCH_POINTS:
        return None
    # Weak penalty on curvature: over a short window a kink and a bend look alike
    basis = np.column_stack([np.ones_like(t), t, t ** 2, np.maximum(t, 0)])
    weight = np.array([HELPER_WEIGHT if frame + time in coarse else 1 for time in t])[:, None]
    fit = np.linalg.lstsq(np.vstack([basis * weight, [0, 0, 30, 0]]), np.vstack([xy * weight, [0, 0]]), rcond=None)[0]
    return fit[1], fit[1] + fit[3]


def hidden_touch(points, frame):
    """A touch at this frame while the ball was hidden: (x, y, size, velocity before, after), or None.

    The flights seen before and after the gap must be smooth, meet at this frame and turn there.
    """
    points = np.array([p[:4] for p in points if abs(p[0] - frame) <= 2 * HIDDEN[1]], float).reshape(-1, 4)
    before, after = points[points[:, 0] < frame], points[points[:, 0] >= frame]
    if not len(before) or not len(after) or not HIDDEN[0] <= after[0, 0] - before[-1, 0] <= HIDDEN[1]:
        return None
    first, last = before[-1, 0], after[0, 0]
    before, after = before[before[:, 0] > first - 16][-9:], after[after[:, 0] < last + 16][:9]
    if min(len(before), len(after)) < 4:
        return None
    size = np.median(np.r_[before[:, 3], after[:, 3]])

    def fly(seen, time):  # place and velocity at this time, and the largest error
        t = seen[:, 0] - time
        basis = np.column_stack([np.ones_like(t), t, t ** 2])
        fit = np.linalg.lstsq(np.vstack([basis, [0, 0, 12]]), np.vstack([seen[:, 1:3], [0, 0]]), rcond=None)[0]
        return fit[0], fit[1], np.abs(basis @ fit - seen[:, 1:3]).max()

    def apart(time):
        return np.linalg.norm(fly(before, time)[0] - fly(after, time)[0])

    meet = min(np.arange(first, last + 0.1), key=apart)
    if abs(meet - frame) > 1.5:  # it moves a little with every new position
        return None
    (here, arriving, error), (there, leaving, other_error) = fly(before, meet), fly(after, meet)
    if apart(meet) > size or max(error, other_error) > 0.7 * size or np.linalg.norm(leaving - arriving) < HIDDEN_KINK:
        return None
    return (*((here + there) / 2).round().astype(int).tolist(), float(size), arriving, leaving)


def stopped_or_bounced(before, after, size):
    """Whether the ball died (in the net), and whether it bounced off the floor, from its velocity before and after.

    The floor keeps the ball on its line; arms nearly always turn it.
    """
    if abs(before[0]) < 0.4 * size:
        return False, False
    kept = after[0] / before[0]
    return (bool(abs(before[0]) > 0.5 * size and kept < 0.3 and after[1] > 0),
            bool(0.5 < kept < 1 and before[1] > 0.4 * size and after[1] < -0.4 * size))


def bounced_straight(path, frame, before, after, size):
    """Whether the ball came down, went up on the same line and was at its top within 20 frames, as after a floor bounce.

    A pass flies higher, so it takes longer, and arms nearly always turn the ball.
    """
    if before[1] < 0.5 * size or abs(after[0] - before[0]) > 0.2 * size:
        return False
    points = np.array([(p[0] - frame, p[2]) for p in path if frame < p[0] <= frame + 19])
    if len(points) < 6:
        return False
    weight = np.ones(len(points))
    for _ in range(4):  # so a few wrong detections don't matter
        curve = np.polyfit(*points.T, 2, w=weight)
        weight = 1 / np.maximum(np.abs(np.polyval(curve, points[:, 0]) - points[:, 1]), 3)
    return bool(curve[0] > 0.05 and 12 <= -curve[1] / (2 * curve[0]) <= 20)


def travel(path, frame, ahead):
    """How the ball flies in the half second after a touch (ahead=1) or before it (-1), or None if hardly seen:
    (how far it gets from the touch, in ball sizes, and its size there compared with at the touch)."""
    here = [p[1:4] for p in path if abs(p[0] - frame) <= 2]
    there = [p[1:4] for p in path if 3 < (p[0] - frame) * ahead <= 17]
    if not here or len(there) < 2:
        return None
    x, y, size = np.median(here, axis=0)
    furthest = max(np.hypot(p[0] - x, p[1] - y) for p in there) / size
    return float(furthest), float(np.median([p[2] for p in there[::ahead][-3:]]) / size)


def tossed_high(path, frame):
    """Whether the ball was held, then went up and down over the same spot, as in the toss of a jump serve.

    In a rally the ball looks the same before some attacks, but flies in from elsewhere first.
    """
    here = [p[1:4] for p in path if abs(p[0] - frame) <= 2]
    if not here:
        return False
    x, _, size = np.median(here, axis=0)
    column = []  # back in time, while the ball is over this spot
    for point in sorted((p for p in path if 0 <= frame - p[0] <= TOSS[1]), reverse=True):
        if abs(point[1] - x) > 2.5 * size:
            break
        column.append(point)
    if len(column) < 8:
        return False
    top = min(range(len(column)), key=lambda i: column[i][2])
    start = max(column[top:], key=lambda p: p[2])
    if start[2] - column[top][2] < TOSS_RISE * size or frame - start[0] < TOSS[0]:
        return False
    before = [dist(p[1:3], start[1:3]) for p in path if 4 <= start[0] - p[0] <= 30]
    return len(before) >= 3 and bool(np.median(before) < 4 * size)


def is_serve(before, after, size, y):
    """The toss falls almost straight down, then the hit sends the ball away.

    From the far side the ball leaves sideways. From the near side it flies away from the
    camera, so it just stops falling, and it is large then.
    """
    far = before[1] > 3 and abs(before[0]) < before[1] / 2 and abs(after[0]) > 6 and after[1] < before[1]
    near = (before[1] > 15 and abs(before[0]) < before[1] / 5 and after[1] < before[1] / 3
            and size >= NEAR_BALL)
    return bool(y < SERVE_Y and (far or near))


def kink_and_turn(before, after):
    """Change of velocity in px/frame and of direction in degrees."""
    cosine = before @ after / (np.linalg.norm(before) * np.linalg.norm(after) + 1e-9)
    return float(np.linalg.norm(after - before)), float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def strongest(kinks):
    """Frames of the possible touches in {frame: kink}, strongest first, TOUCH_SPACING apart."""
    frames = []
    for frame in sorted(kinks, key=kinks.get, reverse=True):
        if kinks[frame] >= TOUCH_KINK and all(abs(frame - other) >= TOUCH_SPACING for other in frames):
            frames.append(frame)
    return frames


def shirt_colour(image, box):
    """Typical colour (LAB) of the middle of the chest or back."""
    left, top, right, bottom = box
    w, h = right - left, bottom - top
    shirt = image[top + h // 5:top + h // 2, left + w // 4:right - w // 4]
    return np.median(cv2.cvtColor(shirt, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0)


def side_of(corners, box, shirt, seen):
    """Side of the net a player is on, from 1 (surely near) to -1 (surely far); 0 is unsure.

    The feet decide, so a libero's different shirt doesn't matter. A player who seems to stand
    just behind the net may be a near one jumping, so there the shirt is compared with the ones
    seen on each side. seen: {"near": shirt colours, "far": shirt colours}.
    """
    y = court_position(corners, ((box[0] + box[2]) / 2, box[3]))[1]
    if y < NET:
        return 1.0
    if y > NET + JUMP:
        return -1.0
    if min(len(shirts) for shirts in seen.values()) < SHIRTS_NEEDED:
        return 0.0
    # The median is a team shirt even with a libero or a referee among them
    near, far = (np.linalg.norm(shirt - np.median(seen[side], axis=0)) for side in ("near", "far"))
    return float(np.clip(2 * (far - near) / max(far + near, 1), -1, 1))


def ends_changed(rallies):
    """For each rally, whether the teams have swapped sides since the first one.

    rallies: the shirt colours of the near team in each. They are sorted into two groups that change as rarely
    as possible; a libero in the other team's colour is outvoted. If the groups look alike, nobody changed.
    """
    typical = np.array([np.median(shirts, axis=0) if len(shirts) >= 2 else [np.nan] * 3 for shirts in rallies]).reshape(-1, 3)
    known = ~np.isnan(typical[:, 0])
    nobody = [False] * len(rallies)
    if known[:FIRST_RALLIES].sum() < 2:
        return nobody
    first = np.median(typical[:FIRST_RALLIES][known[:FIRST_RALLIES]], axis=0)
    away = np.where(known, np.linalg.norm(typical - first, axis=1), -1)
    teams = [first, np.median(typical[np.argsort(-away)[:max(2, len(rallies) // 5)]], axis=0)]
    for _ in range(8):
        cost = np.nan_to_num(np.stack([np.linalg.norm(typical - team, axis=1) for team in teams], axis=1))
        total, came_from = np.array([cost[0, 0], np.inf]), []
        for now in cost[1:]:
            swapped = total[::-1] + CHANGE_COST
            came_from.append(swapped < total)
            total = np.minimum(total, swapped) + now
        found = [int(total.argmin())]
        for change in reversed(came_from):
            found.append(found[-1] ^ int(change[found[-1]]))
        found = np.array(found[::-1])
        groups = [typical[known & (found == team)] for team in (0, 1)]
        if min(map(len, groups)) < 3:
            return nobody
        teams = [np.median(group, axis=0) for group in groups]
    return (found == 1).tolist() if np.linalg.norm(teams[0] - teams[1]) > TEAMS_APART else nobody


def find_receiver(corners, sightings, x, y, team, track=None):
    """The box of whoever of this team received at (x, y), or None if that is not clear.

    On the far side blockers often hide them at the touch itself, so everyone seen around it is added up by where they are.
    sightings: [(frames from the touch, [(box, confidence, whether the picture cuts their feet off), ...]), ...]
    track: a dict that gets their box in each of these pictures, by the frames from the touch.
    """
    places = []  # [(score, box, frames from the touch), ...] of the same person
    seen = []
    feet = [[court_position(corners, ((box[0] + box[2]) / 2, box[3])) for box, _, _ in people] for _, people in sightings]
    # Blockers hardly move, so those of all pictures count in each
    front = [box for (_, people), spots in zip(sightings, feet) for (box, confidence, cut), (_, v) in zip(people, spots)
             if confidence > 0.5 and (cut or v < 11)]
    for (away, people), spots in zip(sightings, feet):
        for (box, confidence, cut), (u, v) in zip(people, spots):
            left, top, right, bottom = box
            hidden = max((max(0, min(right, b[2]) - max(left, b[0])) * max(0, min(bottom, b[3]) - max(top, b[1]))
                          for b in front), default=0)
            if not -3 < u < 12 or y > top + 0.75 * (bottom - top):
                continue  # nobody receives with the ball at their feet
            if team == "near" and not -4 < v < NET or team == "far" and (
                    cut or not 11 <= v < 25 or hidden > 0.8 * (right - left) * (bottom - top)):
                continue  # on the other side, or just a part of the player in front
            height = max(bottom - top, 110)  # often only the upper body is seen
            distance = np.hypot(max(left - x, 0, x - right), max(top - y, 0, y - bottom) / 2) / height
            likely = 1
            if team == "near":  # seen from behind the ball is at their head or back, and lower on somebody further away
                likely = np.clip((0.75 - (y - top) / (bottom - top)) / 0.4, 0.05, 1) * (0.6 if v > AT_NET else 1)
            seen.append((likely * confidence * np.exp(-(distance / 0.35) ** 2) * (1 - 0.04 * abs(away)), box, away))
    for score, box, away in sorted(seen, key=lambda one: -one[0]):
        for place in places:
            best = place[0][1]
            if np.hypot((box[0] + box[2] - best[0] - best[2]) / 2, box[1] - best[1]) < 0.45 * max(best[3] - best[1], 110):
                place.append((score, box, away))
                break
        else:
            places.append([(score, box, away)])
    totals = sorted(((sum(one[0] for one in place), place[0][1], i) for i, place in enumerate(places)), reverse=True)
    if not totals or totals[0][0] < 0.8 or len(totals) > 1 and totals[0][0] < (1.25 if team == "near" else 1.6) * totals[1][0]:
        return None
    if track is not None:
        for _, box, away in places[totals[0][2]]:
            track.setdefault(away, box)  # the best come first
    return totals[0][1]


def touch_features(before, after, y, size, player, inside, height_signs=(0.8, 0.2)):
    """What rally.py judges a possible touch by. After changing this, run tools/train_rally.py.

    player: (distance, ball height from head 0 to feet 1) of the nearest person, or None.
    inside: whether the ball is over the court or just around it, if it is on the floor.
    height_signs: from ball_height; the default is a usual touch, for when the court is not known.
    """
    kink, turn = kink_and_turn(before, after)
    distance, height = player or (2, 0)
    level = (y - 400) / 200
    floor, net = height_signs
    return [float(value) for value in (
        np.log(kink), turn / 90, abs(before[0]) / 20, before[1] / 20, abs(after[0]) / 20, after[1] / 20,
        np.log1p(np.linalg.norm(before)) / 2, np.log1p(np.linalg.norm(after)) / 2, level, level ** 2, size / 30,
        is_serve(before, after, size, y), min(distance, 1.5), distance > 0.4, np.clip(height, -1, 1.5),
        height > 0.2 and distance < 0.3, inside, after[1] < -6,
        inside and before[1] > 8 and after[1] < -4 and distance > 0.25, abs(before[0]) < before[1] / 2,
        floor, np.exp(-(floor / 0.25) ** 2), net, abs(net))]


class BallTracker:
    def __init__(self, ball_model_path="models/yolo11n-volleyball.pt", person_model_path="models/yolo11n.pt"):
        # Ball detection model
        self.ball_model = load_model(ball_model_path)
        self.person_model = load_model(person_model_path)
        self.helper = None if isinstance(self.ball_model, YOLO) else load_helper()  # needs the graphics chip
        self.ahead, self.at = [], 0  # the frames read together, and which of them is next
        self.helped = None  # what the helper sees in them, once it was asked
        self.coarse = set()  # times of the positions in path that came from it
        self.last_center = None  # last real detection, centre of the search window
        self.velocity = (0, 0)  # px/frame between the last real detections
        self.frame_size = None
        self.out_of_frame = None  # edge the ball left through: top, bottom, left or right
        self.scan_index = 0
        self.court_corners = None
        self.striped_frames = 0  # frames that looked interlaced
        self.checked_frame = None
        self.frames_seen = 0
        self.recent = deque(maxlen=MEMORY)  # ball positions seen in each of the last frames
        self.path = deque()  # (time, x, y, size) in the last 10 s of real detections, for finding touches and grading passes
        self.spots = {}  # for each possible touch: where on the court it was if that was on the floor
        self.ended = False
        self.judged = -TOUCH_WINDOW - 1  # the last moment looked at for a touch
        self.kinks = deque(maxlen=2 * TOUCH_CONTEXT + 1)  # (frame, kink, (velocity before, after))
        self.rally = Rally()
        if self.helper:
            self.rally.bonus = HELPED_BONUS
        # The story so far; earlier touches can still change when later ones are seen
        self.touches = []  # frame numbers (from 0) of touches and bounces
        self.contacts = []  # for each touch: (type, player's box or None)
        self.teams = []  # for each touch: "near", "far" or None
        self.serves = []  # the touches that started a rally
        self.setter_spot, self.zones = SPOT, ZONES  # what receptions are graded by
        self.receptions = {}  # frame: (team, a future of what grade gives)
        self.grading = ThreadPoolExecutor(1)  # takes up to a second or two, so off the main loop
        self.graded = {}  # what has been graded already
        self.marked = []  # [(frame, what the program said, what the viewer said), ...], see mark
        self.receivers = {}  # (frame, team) of a reception: a future of the player's box or None
        self.numbers = {}  # the same: a Follower, whose number is None until it is clear
        self.servers = {}  # (frame, side) of a serve: (number, how far ahead it is) of the server
        self.waited = {side: deque(maxlen=15) for side in SIDES}  # for each team: (scores, shirt colours, side) of those who waited in the last rallies
        self.libero = {}  # (frame, side) of a reception: what was read on the libero of that team
        self.kept = deque(maxlen=KEPT[1])  # (time, copy of the image), as the others are drawn on
        self.end_lines = deque(maxlen=LATE // KEPT[0])  # the same, but only around both end lines ({side: image}) and for longer
        self.names = {}  # {"near": {"9": "Ngapeth", ...}, "far": {...}}, if known; by the side a team starts on
        self.team_names = TEAMS
        self.names_at = {}  # (frame, side) of a reception: the names of the team there
        self.number_reader = NumberReader() if onnxruntime else None
        self.looking = ThreadPoolExecutor(1)
        self.person_lock = Lock()  # the model can only look at one picture at a time
        self.story = []  # (frame, type, team) of each touch
        # Shirt colours seen on each side of the net; short, so it follows a change of ends
        self.shirts = {side: deque(maxlen=100) for side in SIDES}
        self.near_shirts = []  # (frame, colours of the near team) at each serve or reception, to notice a change of ends
        self.ends = []  # [(frame of a serve or reception, whether the teams have changed ends by then), ...]
        self.looked = -np.inf  # time of the last serve or reception at which the whole near team was looked at
        self.frames = deque(maxlen=DELAY + 1)  # (time, image); touches are judged 19 frames late
        
        # Ball tracking
        self.ball_history = {
            'positions': deque(maxlen=30),  # last 30 positions
            'velocities': deque(maxlen=10),  # last 10 velocities
            'trajectory': deque(maxlen=50),  # full trajectory
            'smoothed_positions': deque(maxlen=30),  # smoothed positions
            'detection_confidence': deque(maxlen=10),  # confidence history
            'color': (0, 255, 0),  # green for ball
            'is_tracking': False,
            'missed_frames': 0,
            'predicted_position': None
        }
        
        # Kalman filter parameters (simplified)
        self.kalman_state = np.array([0, 0, 0, 0], dtype=np.float32)  # x, y, vx, vy
        self.kalman_covariance = np.eye(4) * 10
        
        # Statistics
        self.frame_count = 0
        self.total_detections = 0
        self.total_missed = 0
        self.total_out = 0  # frames where the ball had left the picture
        
        # Thresholds
        self.MIN_CONFIDENCE = 0.3
        self.step, self.tick = 1, 1  # see set_fps
        self.MAX_MISSED_FRAMES = 10  # how many frames without detection before we stop tracking
        self.MAX_OUT_FRAMES = 90  # how long to wait for a ball that left the picture (3 s at 30 fps)
        self.SMOOTHING_FACTOR = 0.3  # for smoothing positions
        
    def set_fps(self, fps):
        """Call before the first frame if the video is not 30 fps.

        All times are kept in 1/30 s, so the limits and models/rally.json fit any frame rate. A faster video
        is read with steps, to about 30 frames a second: more would not be live, and too fine for the limits.
        """
        self.step = max(1, round(fps / FPS))
        self.tick = self.step * FPS / fps  # time between the frames that are used, in 1/30 s
        if abs(self.tick - 1) < 0.01:  # 29.97
            self.tick = 1
        self.recent = deque(maxlen=round(MEMORY / self.tick))
        self.frames = deque(maxlen=ceil(DELAY / self.tick) + 1)
        self.MAX_MISSED_FRAMES = round(10 / self.tick)
        self.MAX_OUT_FRAMES = round(90 / self.tick)

    def watch(self, cap, fps=None):
        """The frames of this video to process, with the frame rate given or the one the file states."""
        stated = cap.get(cv2.CAP_PROP_FPS)
        if not fps and not 10 <= stated <= 250:
            print(f"The file states {stated:.0f} FPS, which can't be right, so 30 is used. Set it with --fps.")
        self.set_fps(fps or (stated if 10 <= stated <= 250 else FPS))
        return self.look_ahead(read_frames(cap, self.step))

    def look_ahead(self, frames):
        """Read a few frames at once, for the helper."""
        try:
            while ahead := list(islice(frames, HELPER_FRAMES)):
                self.ahead, self.helped = ahead, None
                for self.at, frame in enumerate(ahead):
                    yield frame
        finally:
            frames.close()

    def ask_helper(self):
        """[(bbox, confidence), ...] in this frame, if our own model has lost the ball it was following."""
        if not self.helper or not self.ahead or not self.last_center:
            return []
        if self.helped is None:
            if self.ball_history['missed_frames'] < MISSING:
                return []
            self.helped = self.helper(self.ahead)
        return [([int(x - radius), int(y - radius), int(x + radius), int(y + radius)], confidence)
                for x, y, radius, confidence in self.helped[self.at]]

    @property
    def now(self):
        return (self.frame_count - 1) * self.tick

    def frame_number(self, time):
        """The frame of the video at this time."""
        return round(time / self.tick) * self.step

    def predict_next_position(self):
        if len(self.ball_history['positions']) < 3:
            return None
            
        positions = list(self.ball_history['positions'])
        
        # Linear extrapolation
        dx = positions[-1][0] - positions[-2][0]
        dy = positions[-1][1] - positions[-2][1]
        
        predicted_x = positions[-1][0] + dx
        predicted_y = positions[-1][1] + dy
        
        return (int(predicted_x), int(predicted_y))
    
    def smooth_position(self, current_pos, alpha=0.3):
        if not self.ball_history['smoothed_positions']:
            return current_pos
        
        last_smoothed = self.ball_history['smoothed_positions'][-1]
        smoothed_x = alpha * current_pos[0] + (1 - alpha) * last_smoothed[0]
        smoothed_y = alpha * current_pos[1] + (1 - alpha) * last_smoothed[1]
        
        return (int(smoothed_x), int(smoothed_y))
    
    def search_window(self, width, height):
        """Quarter-ish of the frame to search: around the ball, or the next scan tile if it is lost."""
        w, h = width // 2, min(height, width * 3 // 10)
        missed = self.ball_history['missed_frames']
        if self.out_of_frame and missed % 2:
            # Watch where it should come back; every other frame scans the rest of the picture
            x = self.last_center[0] + self.velocity[0] * missed - w // 2
            y = self.last_center[1] + self.velocity[1] * missed - h // 2
            if self.out_of_frame in ("top", "bottom"):
                y = 0 if self.out_of_frame == "top" else height - h
            else:
                x, y = (0 if self.out_of_frame == "left" else width - w), self.last_center[1] - h // 2
        elif self.last_center and not self.out_of_frame:
            # ponytail: a false detection (yellow shoe) can hold the window until it is missed
            # for MAX_MISSED_FRAMES. Better training data is the fix.
            x, y = self.last_center[0] - w // 2, self.last_center[1] - h // 2
        else:
            rows = ceil(height / h)
            row, col = divmod(self.scan_index % (3 * rows), 3)
            self.scan_index += 1
            x, y = col * (width - w) // 2, row * (height - h) // max(1, rows - 1)
        return int(min(max(x, 0), width - w)), int(min(max(y, 0), height - h)), w, h

    def exit_edge(self):
        """Edge the ball has crossed if it kept its last velocity, or None if still in the picture."""
        if not self.last_center:
            return None
        missed = self.ball_history['missed_frames']
        x = self.last_center[0] + self.velocity[0] * missed
        y = self.last_center[1] + self.velocity[1] * missed
        width, height = self.frame_size
        if y < 0:
            return "top"
        if x < 0:
            return "left"
        if x >= width:
            return "right"
        if y >= height:
            return "bottom"
        return None

    def choose_ball(self, found):
        """Pick the ball in play from [(bbox, confidence), ...], or None."""
        balls = [(np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]), b, c) for b, c in found]
        balls_before = list(self.recent)
        self.recent.append([tuple(center.tolist()) for center, _, _ in balls])

        def times_seen_here(center, bbox):
            radius = 0.7 * max(bbox[2] - bbox[0], bbox[3] - bbox[1])
            here = tuple(center.tolist())
            return sum(any(dist(here, other) < radius for other in frame) for frame in balls_before)

        balls = [(center, b, c, times_seen_here(center, b)) for center, b, c in balls]
        balls = [ball for ball in balls if ball[3] < HELD_FRAMES / self.tick]
        missed = self.ball_history['missed_frames']
        if self.last_center and not self.out_of_frame:
            gap = missed + 1
            last = np.array(self.last_center)
            expected = last + np.array(self.velocity) * gap
            reach = MAX_SPEED * self.tick * min(gap, 3)
            near = []
            for center, bbox, confidence, seen in balls:
                off = np.hypot(*(center - expected))
                on_path = off <= 25 * self.tick * gap
                # On its path a ball may be faint, or still (the top of an arc). Elsewhere it must
                # be clear and moving, or it is probably a shoe.
                if on_path or (confidence >= self.MIN_CONFIDENCE and seen < STILL_FRAMES
                               and np.hypot(*(center - last)) <= reach):
                    near.append((confidence - 0.5 * off / reach, bbox, confidence))
            if near:
                return max(near, key=lambda ball: ball[0])[1:]
            if missed < 3:
                return None  # more likely hidden for a moment than somewhere else
        sure = [(b, c) for _, b, c, _ in balls if c >= self.MIN_CONFIDENCE]
        return max(sure, key=lambda ball: ball[1], default=None)

    def detect_ball_in_frame(self, frame):
        """Wykryj piłkę w klatce"""
        self.frame_size = (frame.shape[1], frame.shape[0])
        x0, y0, w, h = self.search_window(*self.frame_size)
        if self.frames_seen % (5 if self.frames_seen < MEMORY else 30) == 0 and self.striped_frames < 3:
            if self.checked_frame is not None and stripes(frame, self.checked_frame) > 0.05:
                self.striped_frames += 1
            self.checked_frame = frame.copy()  # the caller may draw on the original
        self.frames_seen += 1

        crop = frame[y0:y0 + h, x0:x0 + w]
        if self.striped_frames >= 3:
            crop = cv2.resize(crop[::2], (w, h))  # keep one of the two interlaced pictures
        boxes = self.ball_model(crop, imgsz=MODEL_SIZE,
                                verbose=False, conf=LOW_CONFIDENCE)[0].boxes
        found = [([int(left) + x0, int(top) + y0, int(right) + x0, int(bottom) + y0], confidence)
                 for (left, top, right, bottom), confidence in zip(boxes.xyxy.tolist(), boxes.conf.tolist())]
        coarse = not found
        best = self.choose_ball(found or self.ask_helper())
        if best is None:
            return {'is_detected': False}
        bbox, confidence = best

        self.total_detections += 1
        self.ball_history['detection_confidence'].append(confidence)

        return {
            'bbox': bbox,
            'center': ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
            'confidence': confidence,
            'size': (bbox[2] - bbox[0], bbox[3] - bbox[1]),
            'coarse': coarse,
            'is_detected': True
        }
    
    def update_tracking(self, detection_result):
        if detection_result['is_detected']:
            center, gap = detection_result['center'], self.ball_history['missed_frames'] + 1
            if self.out_of_frame:
                # Back in the picture: start a new path instead of joining it across the gap
                for key in ('positions', 'velocities', 'smoothed_positions', 'trajectory'):
                    self.ball_history[key].clear()
            if self.last_center and not self.out_of_frame:
                self.velocity = ((center[0] - self.last_center[0]) / gap,
                                 (center[1] - self.last_center[1]) / gap)
            else:
                self.velocity = (0, 0)
            self.out_of_frame = None
            self.last_center = center

            # Reset missed frames counter
            self.ball_history['missed_frames'] = 0
            self.ball_history['is_tracking'] = True
            
            # Add position to history
            current_pos = detection_result['center']
            smoothed_pos = self.smooth_position(current_pos, self.SMOOTHING_FACTOR)
            
            self.ball_history['positions'].append(current_pos)
            self.ball_history['smoothed_positions'].append(smoothed_pos)
            self.ball_history['predicted_position'] = None
            
            # Calculate speed if we have enough positions
            if len(self.ball_history['positions']) > 1:
                last_pos = self.ball_history['positions'][-2]
                current_pos = self.ball_history['positions'][-1]
                
                distance = np.sqrt((current_pos[0] - last_pos[0])**2 + 
                                  (current_pos[1] - last_pos[1])**2)
                self.ball_history['velocities'].append(distance)
            
            # Update trajectory
            self.ball_history['trajectory'].append(smoothed_pos)
            
        else:
            # No detection in this frame
            self.ball_history['missed_frames'] += 1
            self.out_of_frame = self.out_of_frame or self.exit_edge()
            if self.out_of_frame:
                self.total_out += 1
                self.ball_history['predicted_position'] = None
                if self.ball_history['missed_frames'] > self.MAX_OUT_FRAMES:
                    self.reset_tracking()
                return
            self.total_missed += 1
            
            # If predicting and no detection for X frames
            if self.ball_history['is_tracking']:
                if self.ball_history['missed_frames'] <= self.MAX_MISSED_FRAMES:
                    predicted = self.predict_next_position()
                    if predicted:
                        self.ball_history['predicted_position'] = predicted
                        self.ball_history['positions'].append(predicted)
                        
                        # Add to trajectory as prediction
                        self.ball_history['trajectory'].append(predicted)
                else:
                    # Too long without detection - reset tracking
                    self.reset_tracking()
    
    def reset_tracking(self):
        self.last_center = None
        self.velocity = (0, 0)
        self.out_of_frame = None
        self.ball_history['positions'].clear()
        self.ball_history['velocities'].clear()
        self.ball_history['trajectory'].clear()
        self.ball_history['smoothed_positions'].clear()
        self.ball_history['detection_confidence'].clear()
        self.ball_history['is_tracking'] = False
        self.ball_history['missed_frames'] = 0
        self.ball_history['predicted_position'] = None
    
    def count_touches(self, detection_result):
        """Look for a possible touch once enough frames have passed to be sure (about 0.6 s)."""
        now = self.now
        if detection_result['is_detected']:
            self.path.append((now, *detection_result['center'], max(detection_result['size'])))
            if detection_result.get('coarse'):
                self.coarse.add(now)
        while self.path and self.path[0][0] < now - 300:
            self.coarse.discard(self.path.popleft()[0])
        while self.judged + 1 + TOUCH_WINDOW <= now + 1e-6:
            self.judged += 1
            self.look_for_touch(self.judged)

    def look_for_touch(self, time):
        velocities = contact(self.path, time, self.coarse)
        kink, turn = kink_and_turn(*velocities) if velocities else (0, 0)
        if turn < TOUCH_ANGLE:
            kink = 0
        self.kinks.append((time, kink, velocities))
        if len(self.kinks) < self.kinks.maxlen:
            return
        frame, _, velocities = self.kinks[TOUCH_CONTEXT]
        last = self.rally.touches[-1]["frame"] if self.rally.touches else -TOUCH_SPACING
        if frame - last < TOUCH_SPACING:
            return
        seen = any(kink >= TOUCH_KINK and abs(other - frame) <= 6 for other, kink, _ in self.kinks)
        if hidden := None if seen else hidden_touch(self.path, frame):
            *place, size, before, after = hidden
            velocities = before, after
            self.path.insert(sum(point[0] < frame for point in self.path), (frame, *place, size))
            self.coarse.add(frame)
        elif frame not in strongest({f: kink for f, kink, _ in self.kinks}):
            return
        self.rally.add(self.measure_touch(frame, *velocities))
        story = self.rally.story()
        self.touches = [touch["frame"] for touch, _, _ in story]
        self.teams = [team for _, _, team in story]
        self.serves = [touch["frame"] for touch, kind, _ in story if kind == "serve"]
        self.contacts = []
        for touch, kind, team in story:
            # The nearest person, or the next one if that is from the other team
            toward = {"near": 1, "far": -1, None: 0}[team]
            reach = touch["reach"] if team else []
            player = min(reach, key=lambda person: 3 * person[0] - 1.2 * person[1] * toward, default=None)
            self.contacts.append((kind, player[2] if player else None))
        self.story = [(touch["frame"], kind, team) for touch, kind, team in story]
        self.find_receivers()
        self.grade_receptions()

    def find_receivers(self):
        for frame, kind, team in self.story:
            # Some serves are only known when their picture is gone, but then the reception will do
            if kind in ("serve", "reception") and self.court_corners and frame > self.looked + SERVE_FLIGHT:
                near_serves = (kind == "serve") == (team == "near")
                at = frame + (SPREAD_OUT - (kind == "reception") * SERVE_FLIGHT // 2 if near_serves else 0)
                away, image = min(((abs(time - at), image) for time, image in [*self.frames, *self.kept]), key=lambda one: one[0], default=(np.inf, None))
                if away <= 15:
                    self.looked = frame
                    self.looking.submit(self.look_at_near_team, frame, image[-576:].copy(), image.shape[0] - 576)
            if kind != "reception" or not team or (frame, team) in self.receivers:
                continue
            _, x, y, _ = min(self.path, key=lambda point: abs(point[0] - frame))
            crops = []
            kept = dict(self.kept)  # all that is left if the touch was only recognised late
            for time, image in {**kept, **dict(self.frames)}.items():
                if any(abs(time - frame - look) <= self.tick / 2 for look in LOOKS) or time in kept and abs(time - frame) <= max(LOOKS):
                    crop, corner = self.crop_around(image, x, y, *((800, 480) if team == "near" else (480, 340)))
                    crops.append((time - frame, crop.copy(), corner))  # the picture itself will be drawn on
            track = {}
            self.receivers[frame, team] = receiver = self.looking.submit(self.look_again, crops, x, y, team, track)
            if self.number_reader:
                self.numbers[frame, team] = Follower(self.number_reader, receiver, track, team)
                self.names_at[frame, team] = self.names.get(self.team_at(frame, team), {})
                waiting = [(time - frame, image) for time, image in kept.items() if WAITING[0] <= time - frame <= WAITING[1]]
                self.looking.submit(self.look_at_waiting, waiting[::2], x, frame, team)

    def find_servers(self):
        """Read the numbers of the servers: near ones have their back to the camera, far ones stand clear of the net's middle."""
        for frame, kind, side in self.story:
            # At once, as its pictures are soon gone, even if the serve still moves a little or is dropped for a while
            if (kind == "serve" and side and SERVING[side][1] < self.now - frame <= LATE + SERVING[side][0]
                    and all(abs(frame - other) > SAME_SERVE or side != there for other, there in self.servers)):
                self.servers[frame, side] = None, 0
                x = min(self.path, key=lambda point: abs(point[0] - frame))[1]
                pictures = [(time - frame, strips[side]) for time, strips in self.end_lines if SERVING[side][0] <= time - frame <= SERVING[side][1]]
                self.looking.submit(self.look_at_server, pictures, x, frame, side)

    def end_line(self, side):
        """Of the picture around the end line there: (left, top, right, bottom) with all of a server in it, and how long a metre is."""
        (x1, y1), (x2, y2) = sorted(map(tuple, self.court_corners[:2] if side == "near" else self.court_corners[2:]))
        metre = (x2 - x1) / 9
        top = max(int(min(y1, y2) - (2.5 if side == "near" else 3.5) * metre), 0)
        if side == "near":  # to the edges of the picture
            return (0, top, None, None), metre
        return (max(int(x1 - 2 * metre), 0), top, int(x2 + 2 * metre), int(max(y1, y2) + metre)), metre

    def look_at_server(self, pictures, x, frame, side):
        """Read whoever is behind the end line, nearest to where the ball is hit: no teammate may be there."""
        seen = []  # for everyone there: [(time, box, image), ...]
        (left, top, _, _), metre = self.end_line(side)
        x -= left
        for away, image in pictures:
            bottom, x0 = image.shape[0], 0
            if side == "far":  # small, so nothing else in the picture
                x0 = max(int(x - 3 * metre), 0)
                image = image[:, x0:int(max(x + 3 * metre, 1))]
                if not image.size:
                    continue
            for a, b, c, d in self.people_in(image, 0.35).xyxy.tolist():
                u, v = court_position(self.court_corners, ((a + c) / 2 + x0 + left, d + top))
                cut = side == "near" and d > bottom - 6  # their legs are below the picture, but they are as tall as anyone there
                if not (-0.5 < u < 9.5 and (cut or (v < 1 if side == "near" else v > 17.5))):
                    continue
                box = a, b, c, max(d, b + PLAYER * metre) if cut else d
                if box[3] - b < 0.75 * PLAYER * metre:  # only legs or a head
                    continue
                step, same = min(((abs(one[-1][1][0] + one[-1][1][2] - a - c) / 2, one) for one in seen if one[-1][0] != away),
                                 key=lambda one: one[0], default=(np.inf, None))
                if step > 0.8 * metre:
                    seen.append(same := [])
                same.append((away, box, image))
            x_here = x - x0
        off, server = min(((abs(sum(one[-1][1][::2]) / 2 - x_here), one) for one in seen), key=lambda one: one[0], default=(np.inf, None))
        if off > 2 * metre:
            return
        scores = [score for _, box, image in server if (score := self.number_reader.read(image, box, AT_TOUCH[side])) is not None]
        if scores:
            number, ahead = clearest(scores := clear_ones(scores))
            self.servers[frame, side] = number, 0 if maybe_half(scores, number) else ahead

    def look_at_near_team(self, frame, image, y0):
        """Everyone in the near half but at the net, where the other team is close."""
        found = []
        for x0 in range(0, max(image.shape[1] - 960, 0) + 1, 480):
            crop = image[:, x0:x0 + 960]
            for left, top, right, bottom in self.people_in(crop, 0.4).xyxy.tolist():
                box = [int(left) + x0, int(top), int(right) + x0, int(bottom)]
                x, y = court_position(self.court_corners, ((box[0] + box[2]) / 2, box[3] + y0))
                whole = left > 3 and right < crop.shape[1] - 3 and 3 < top and bottom < len(crop) - 4
                if whole and -0.5 < x < 9.5 and 0 < y < 7.5 and all(dist(box[:2], other[:2]) > 40 for other in found):
                    found.append(box)
        self.near_shirts.append((frame, [shirt_colour(image, box) for box in found]))
        before = self.ends[-1][1] if self.ends else False
        self.ends = list(zip([frame for frame, _ in self.near_shirts], ends_changed([colours for _, colours in self.near_shirts])))
        if self.ends[-1][1] != before:  # the shirts seen on each side so far are now on the other one
            self.shirts = {side: deque(maxlen=100) for side in SIDES}

    def look_again(self, crops, x, y, team, track=None):
        sightings = []
        for away, crop, (x0, y0) in crops:
            found = self.people_in(crop, 0.15)
            sightings.append((away, [((a + x0, b + y0, c + x0, d + y0), float(confidence), d > crop.shape[0] - 4)
                                     for (a, b, c, d), confidence in zip(found.xyxy.tolist(), found.conf)]))
        return find_receiver(self.court_corners, sightings, x, y, team, track)

    def look_at_waiting(self, pictures, x, frame, side):
        """Read everyone who waits at the back for the serve, and find out which of them received.

        That is whoever waited closest to where they were found at the touch, or to where the ball came down.
        """
        follower, corners, standing = self.numbers[frame, side], self.court_corners, []
        box, far = follower.receiver.result(), side == "far"
        left, right = (corners[3], corners[2]) if far else (corners[0], corners[1])
        metre = (right[0] - left[0]) / 9
        for away, image in pictures:
            x0, y0, x1, y1 = 0, len(image) - 620, image.shape[1], len(image)
            if far:
                x0, y0 = int(max(left[0] - metre, 0)), int(max(min(left[1], right[1]) - 3 * metre, 0))
                x1, y1 = int(right[0] + metre), int(0.45 * corners[0][1] + 0.55 * corners[3][1])
            for a, b, c, d in self.people_in(image[y0:y1, x0:x1], 0.35).xyxy.tolist():
                found = a + x0, b + y0, c + x0, d + y0
                u, v = court_position(corners, ((found[0] + found[2]) / 2, found[3]))
                # Not the line judge, who stands just outside the sideline
                if not (-0.3 < u < 9.3 and 5 < abs(v - 9) < 12 and (v > 9) == far) or d > y1 - y0 - 3:
                    continue
                if far:  # their legs are often hidden, which would put the number too high up
                    found = *found[:3], max(found[3], found[1] + 1.7 * metre)
                same = next((one for one in standing if dist(found[:2], one[-1][1][:2]) < 0.3 * (d - b) and one[-1][0] != away), None)
                if len(same or ()) < READ[side] and (scores := self.number_reader.read(image, found, BEFORE_SERVE[side])) is not None:
                    if same is None:
                        standing.append(same := [])
                    same.append((away, found, scores, shirt_colour(image, [int(edge) for edge in found])))
        standing = sorted((one for one in standing if len(one) >= 3), key=len, reverse=True)[:3]
        scores = [[score for *_, score, _ in one] for one in standing]
        team = self.team_at(frame, side)
        self.waited[team].append((scores, [np.median([colour for *_, colour in one], axis=0) for one in standing], side))
        rallies, colours, sides = zip(*self.waited[team])
        odd = liberos(colours, sides)
        listed = who_waits(rallies, self.known(frame, side), odd)
        if odd[-1] is not None:
            self.libero[frame, side] = scores[odd[-1]]
        middle = (box[0] + box[2]) / 2 if box else x
        near = sorted((abs((one[-1][1][0] + one[-1][1][2]) / 2 - middle) / metre, i) for i, one in enumerate(standing))
        if near and near[0][0] < WAITED[0] and (len(near) < 2 or near[1][0] - near[0][0] > WAITED[1]):
            follower.listed, follower.libero = listed[near[0][1]], near[0][1] == odd[-1]

    def known(self, frame, side):
        """The numbers in the team, if they were given; one or two are just names, not the whole team."""
        numbers = [int(number) for number in self.names_at.get((frame, side), {})]
        return numbers if len(numbers) >= 3 else []

    def follow_receivers(self):
        """Read the shirts of the last receivers in each new picture, until it is clear enough or they are lost."""
        for (frame, team), follower in self.numbers.items():
            for time, image in self.kept:
                if follower.seen + 1.5 * KEPT[0] < time <= frame + FOLLOW:  # every second one will do
                    follower.seen = time
                    self.looking.submit(self.follow, follower, time - frame, image)

    def follow(self, follower, away, image):
        if follower.start is None:
            follower.start = follower.receiver.result() or ()
        if not follower.start or follower.done:
            return
        # Pictures from before the touch come oldest first, but have to be followed back from it
        if away <= 0:
            follower.before.append((away, image))
            return
        for earlier, picture in reversed(follower.before):
            self.follow_to(follower, False, earlier, picture)
        follower.before = []
        self.follow_to(follower, True, away, image)

    def follow_to(self, follower, later, away, image):
        if follower.done or len(follower.scores[later]) >= MOST:
            return
        follower.jump(later, away)
        box = follower.last(later)
        if not box:
            return
        left, top, right, _ = box
        around, (x0, y0) = self.crop_around(image, int((left + right) / 2), int(top + 60), 640, 480)
        people = [(a + x0, b + y0, c + x0, d + y0) for a, b, c, d in self.people_in(around, 0.3).xyxy.tolist()]
        if box := follower.move(later, people):
            scores = follower.reader.read(around, (box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0), AT_TOUCH[follower.side])
            if scores is not None:
                follower.add(later, scores)

    def team_at(self, frame, side):
        """The team on this side then, called by the side it started on."""
        swapped = next((now for start, now in reversed(self.ends) if start <= frame + SERVE_FLIGHT), False)
        return {"near": "far", "far": "near"}[side] if swapped else side

    def number_of(self, frame, side):
        """The number of who received then; None if it is not clear."""
        follower, known = self.numbers.get((frame, side)), self.known(frame, side)
        if follower and follower.libero:
            # The same in all rallies, so a clear reading in one of them, such as after the change of ends, is enough for all
            team = self.team_at(frame, side)
            read = [(at[1], score) for at, scores in list(self.libero.items()) if self.team_at(*at) == team for score in scores]
            near = [score for where, score in read if where == "near"]
            number, ahead = clearest(near, known) if near else (None, 0)
            ahead -= CLEAR["near"]
            if ahead < 0:  # the blurry ones from the far side only if needed
                number, ahead = clearest([score for _, score in read], known)
                ahead -= CLEAR["far"]
            follower.listed = number, ahead + SURE
        return follower and follower.best(known)

    def last_seen(self, shown):
        """(frame, whether the viewer added it) of the last reception by this time, or None."""
        seen = [(f, False) for f, kind, _ in list(self.story) if kind == "reception"] + [(f, True) for f, said, _ in self.marked if not said]
        return max((one for one in seen if one[0] <= shown), default=None)

    def verdict(self, shown):
        """What the viewer said about it, or None."""
        last = self.last_seen(shown)
        return next((right for frame, _, right in self.marked if last and frame == last[0]), None)

    def mark(self, key, shown):
        """The viewer judges the last reception seen by this time. Returns a line saying what was noted, or None.

        1 to 6 give the right grade, y says the program is right, 0 that it was no reception,
        m that one was missed just now, which can be graded next, and u takes back what was said.
        """
        if key == "m":
            self.marked.append((shown, None, "missed"))
            return "Missed reception noted, 1-6 to grade it, U to undo"
        if not (last := self.last_seen(shown)):
            return None
        frame, added = last
        others = [old for old in self.marked if old[0] != frame]
        if key == "u":
            undone, self.marked = len(others) < len(self.marked), others
            return "Undone, not judged now" if undone else "Nothing to undo for this one"
        said = self.receptions[frame][1] if frame in self.receptions else None
        said = said.result()[0] if said and said.done() else None
        right = GRADE_KEYS.get(key) or (None if added else {"0": "no reception", "y": said}.get(key))
        if right is None:
            return "You added this one: 1-6 to grade it, U to undo" if added else "No grade to confirm yet"
        self.marked = others + [(frame, None if added else said or "none", right)]
        if added:
            return f"Missed reception noted as {right}"
        return f"Noted: {said} is right" if right == said else f"Noted: {right} instead of {said or 'no grade'}"

    def received(self):
        """[(team, number or None, name, grade, whether that is sure), ...] of all receptions, with the viewer's corrections."""
        rows = []
        for frame, (side, mark, sure) in self.final_grades().items():
            number, team = self.number_of(frame, side), self.team_at(frame, side)
            rows.append((team, number, self.names.get(team, {}).get(str(number), ""), mark, sure))
        return rows

    def final_grades(self):
        """{frame: (side, grade, whether that is sure)} of all receptions, with the viewer's corrections."""
        found, judged = {}, {frame: right for frame, said, right in self.marked if said}
        for frame, (side, result) in sorted(self.receptions.items()):
            if judged.get(frame) == "no reception":
                continue
            mark, _, _, sure = result.result()
            found[frame] = side, judged.get(frame, mark), sure or frame in judged
        return found

    def server_of(self, frame, side):
        """The number of who served then; None if it is not clear."""
        near = [at for at in self.servers if at[1] == side and -SERVE_FLIGHT <= at[0] - frame <= SAME_SERVE]  # the serve itself may only be known by its reception
        number, ahead = self.servers[max(near)] if near else (None, 0)
        return number if ahead >= CLEAR_SERVER[side] else None

    def served(self):
        """{team: {number: count_serves of that player, None: of unknown ones, "All": of the team}}; empty without the court corners."""
        if not self.court_corners:
            return {}
        landed = {}
        for (frame, kind, side), (after, what, _) in zip(self.story, self.story[1:]):
            if kind == "serve" and what == "floor" and after - frame <= SERVE_FLIGHT:
                landed[frame] = came_down(*self.spots[after], side)
        serves = judge_serves(self.story, self.final_grades(), landed, self.end_changes())
        changes, counts = self.end_changes(), {}
        numbers = fill_servers([(self.team_at(*row[:2]), sum(change <= row[0] + 1 for change in changes), self.server_of(*row[:2])) for row in serves])
        for team in TEAMS:
            rows = [(number, row[2:]) for number, row in zip(numbers, serves) if self.team_at(*row[:2]) == team]
            players = sorted({number for number, _ in rows}, key=lambda n: (n is None, -sum(number == n for number, _ in rows), n))
            counts[team] = {"All": count_serves([row for _, row in rows]),
                            **{n: count_serves([row for number, row in rows if number == n]) for n in players}}
        return counts

    def end_changes(self):
        """Frames of the first serve or reception after each change of ends."""
        return [start for (_, before), (start, now) in zip(self.ends, self.ends[1:]) if now != before]

    def grade_receptions(self):
        """Grade each reception by where the next touch is; again if the story has changed."""
        self.receptions = {}
        if not self.court_corners:
            return
        for (frame, kind, team), following, (_, player) in zip(self.story, [*self.story[1:], None], self.contacts):
            if kind != "reception" or not team:
                continue
            lost = (following[0] if following else self.now) - frame >= LOST or following and following[1] == "serve"
            next_server = next((side for later, what, side in self.story if later > frame and what == "serve"), None)
            if lost and next_server != team:
                self.receptions[frame] = team, self.grading.submit(lambda: ("=", None, None, False))
                continue
            if lost:  # they serve next, so they won the point: the ball was played on, but that was not seen
                following = None
            cut = not following
            if cut and not lost and not self.ended:
                continue
            following = following or (frame + PASS, "set", team)
            receiver = None
            if player and team == "near":  # on the far side the net and other players hide the feet
                x, y = court_position(self.court_corners, ((player[0] + player[2]) / 2, player[3]))
                if y < NET:
                    receiver = float(x), float(y) + 0.5  # the ball is met in front of the body
            key = frame, team, following, receiver
            if key not in self.graded:
                self.graded[key] = self.grading.submit(
                    grade, self.court_corners, self.frame_size, list(self.path), frame, following, team, receiver,
                    self.setter_spot, self.zones)
            result = self.graded[key]
            self.receptions[frame] = team, self.grading.submit(lambda r=result: (*r.result()[:3], False)) if cut else result

    def finish(self):
        """Judge the last touches; call when the video ends."""
        frames = self.frame_count
        for _ in range(ceil((TOUCH_WINDOW + TOUCH_CONTEXT) / self.tick)):
            self.frame_count += 1
            self.count_touches({'is_detected': False})
        self.frame_count = frames
        self.ended = True
        self.grade_receptions()
        self.follow_receivers()
        if self.number_reader and self.court_corners:
            self.find_servers()
        self.looking.shutdown()  # waits until the last numbers are read

    def measure_touch(self, frame, before, after):
        """Everything rally.py needs, with one zoomed-in look at the people around the ball."""
        _, x, y, _ = min(self.path, key=lambda point: abs(point[0] - frame))
        size = float(np.median([size for number, _, _, size in self.path if frame - TOUCH_WINDOW <= number <= frame]))
        people = self.people_around(frame, x, y)
        nearest = people[0] if people else None
        inside, height_signs = True, ()
        if self.court_corners:
            height_signs = [ball_height(self.court_corners, x, y, size)]
            floor_x, floor_y = court_position(self.court_corners, (x, y))
            self.spots[frame] = court_position(self.court_corners, (x, y + size / 2))
            inside = -3 < floor_x < 12 and -4 < floor_y < 22
        player = (nearest[0], (y - nearest[2][1]) / max(nearest[2][3] - nearest[2][1], 1)) if nearest else None
        reach = [person for person in people if person[0] < REACH]
        touch = {"frame": frame, "size": size, "features": touch_features(before, after, y, size, player, inside, *height_signs),
                "reach": reach, "leaves": travel(self.path, frame, 1), "arrives": travel(self.path, frame, -1),
                "tossed": tossed_high(self.path, frame)}
        touch["stopped"], touch["bounced"] = stopped_or_bounced(before, after, size)
        touch["bounced"] |= bounced_straight(self.path, frame, before, after, size)
        if self.court_corners and reach:  # a near server jumps too close to the camera to tell
            touch["far_server"] = any(court_position(self.court_corners, ((box[0] + box[2]) / 2, box[3]))[1] > END_LINE
                                      for _, _, box in reach)
        return touch

    def people_around(self, number, x, y):
        """[(distance to the ball in body heights, side_of, box), ...], nearest first."""
        time, image = min(self.frames, key=lambda frame: abs(frame[0] - number), default=(0, None))
        if image is None or abs(time - number) > self.tick:
            return []
        crop, (x0, y0) = self.crop_around(image, x, y, 800, 480)
        h = crop.shape[0]
        found = self.people_in(crop, 0.25)
        boxes = [[int(a) + x0, int(b) + y0, int(c) + x0, int(d) + y0] for a, b, c, d in found.xyxy.tolist()]
        shirts = [shirt_colour(image, box) for box in boxes]
        if self.court_corners:
            for box, shirt in zip(boxes, shirts):
                # Feet cut off by the crop are lower than they seem, which only matters on the far side
                foot_x, foot_y = court_position(self.court_corners, ((box[0] + box[2]) / 2, box[3]))
                on_court = -1 < foot_x < 10 and foot_y < 20  # not a referee or someone on the bench
                if on_court and (foot_y < NET or foot_y > FAR_COURT and box[3] < y0 + h - 5):
                    self.shirts["near" if foot_y < NET else "far"].append(shirt)
        people = []
        for box, shirt in zip(boxes, shirts):
            left, top, right, bottom = box
            distance = np.hypot(max(left - x, 0, x - right), max(top - y, 0, y - bottom)) / max(bottom - top, 1)
            side = side_of(self.court_corners, box, shirt, self.shirts) if self.court_corners else 0.0
            people.append((float(distance), side, box))
        return sorted(people)

    def crop_around(self, image, x, y, w, h):
        height, width = image.shape[:2]
        w, h = min(w, width), min(h, height)
        x0 = min(max(x - w // 2, 0), width - w)
        y0 = min(max(y - h // 3, 0), height - h)  # more room below: the player is under the ball
        crop = image[y0:y0 + h, x0:x0 + w]
        return cv2.resize(crop[::2], (w, h)) if self.striped_frames >= 3 else crop, (x0, y0)

    def people_in(self, crop, confidence):
        with self.person_lock:
            return self.person_model(crop, imgsz=MODEL_SIZE, classes=[0], conf=confidence, verbose=False)[0].boxes

    def process_frame(self, frame):
        self.frame_count += 1
        
        detection_result = self.detect_ball_in_frame(frame)
        self.update_tracking(detection_result)
        self.frames.append((self.now, frame))
        if self.number_reader and self.frame_count % round(KEPT[0] / self.tick) == 0:
            self.kept.append((self.now, frame.copy()))
            if self.court_corners:
                strips = {side: self.end_line(side)[0] for side in SIDES}
                self.end_lines.append((self.now, {side: frame[top:bottom, left:right].copy() for side, (left, top, right, bottom) in strips.items()}))
        self.count_touches(detection_result)
        self.follow_receivers()
        if self.number_reader and self.court_corners:
            self.find_servers()
        last, kind, _ = self.story[-1] if self.story else (0, None, None)
        if kind == "reception" and self.now - last >= LOST and last not in self.receptions:
            self.grade_receptions()

    def pictures(self, frames):
        """Track the ball in these frames and draw on them; each comes 1.1 s late, when its touches are known."""
        overlay, drawing, drawn = Overlay(self), ThreadPoolExecutor(1), None

        def draw(known, image, number):
            overlay.tracker = known
            return overlay.draw(image, number)

        for frame in frames:
            self.process_frame(frame)  # while the picture before is drawn
            if drawn:
                yield drawn.result()
                drawn = None
            if len(self.frames) == self.frames.maxlen:
                number, image = self.frames.popleft()  # not looked at any more, so it can be drawn on
                known = SimpleNamespace(**{**vars(self), "path": list(self.path), "receptions": dict(self.receptions),
                                           "receivers": dict(self.receivers), "numbers": dict(self.numbers), "team_at": self.team_at, "number_of": self.number_of})
                drawn = drawing.submit(draw, known, image, number)
        if drawn:
            yield drawn.result()
        overlay.tracker = self
        self.finish()
        for number, image in self.frames:
            yield overlay.draw(image, number)
    
    def run_tracking(self, video_path, output_path=None, show=True, pick_corners=False, fps=None, skip=0):
        """Uruchom śledzenie piłki na wideo"""
        # 2 decoder threads: the default takes cores away from the model
        cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        
        if not cap.isOpened():
            print(f"Nie można otworzyć wideo: {video_path}")
            return
        
        # Get video parameters
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"=== BALL TRACKING ===")
        print(f"Video: {video_path}")
        print(f"Size: {width}x{height}, FPS: {fps or cap.get(cv2.CAP_PROP_FPS):.1f}, Frames: {total_frames}")
        print(f"Running on: {'graphics chip' if self.helper else 'processor'}")
        print("Keys:")
        print("  'q' - quit")
        print("  'p' - pause")
        print("  'r' - reset tracking")
        print("  's' - save frame")
        print("  '+'/- - increase/decrease confidence threshold")
        print("  For the last reception, saved next to the video:")
        print("  1 to 6 - the right grade: 1 #  2 +  3 !  4 -  5 /  6 =")
        print("  'y' - the program is right, '0' - it was no reception, 'm' - one was missed")
        print(f"  'u' - undo, 'b' - back to the reception before, up to {REPLAY} seconds")
        
        if pick_corners or show and not court_file(video_path).exists():
            ret, first = cap.read()
            if ret:
                pick_court(first, video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if court_file(video_path).exists():
            self.court_corners = json.loads(court_file(video_path).read_text())
        elif not show:  # nobody can check it
            found, fit = find_court(video_path)
            self.court_corners = found if fit >= GOOD_FIT else None
            print(f"Court found: {found}" if self.court_corners else "No court found, so no teams or grades: mark it with --court")
        names = Path(video_path).with_suffix(".players.json")
        if names.exists():
            self.names = json.loads(names.read_text(encoding="utf-8"))

        frames = self.watch(cap, fps)
        if skip:
            self.frame_count = round(skip * (fps or cap.get(cv2.CAP_PROP_FPS)) / self.step)
            cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_count * self.step)
        shown_fps = FPS / self.tick
        if self.step > 1:
            print(f"Using 1 of every {self.step} frames, {shown_fps:.1f} per second")

        title, fade = logo(width, height), 1  # how much of the logo is still seen
        if output_path:
            writer = ThreadPoolExecutor(1)  # encoding is slow, keep it off the main loop
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, shown_fps, (width, height))
            for _ in range(round(LOGO_TIME * shown_fps)):
                writer.submit(out.write, title)
        
        marks_file = Path(video_path).with_suffix(".marks.json")
        if marks_file.exists():
            self.marked = [(mark["frame"] / self.step * self.tick, mark["program"], mark["right"]) for mark in json.loads(marks_file.read_text())]

        paused = False
        pictures = self.pictures(frames)
        tracking = ThreadPoolExecutor(1)  # works on the next picture while this one is shown
        upcoming = tracking.submit(next, pictures, None)
        paused_time = 0
        pictures_shown, note, note_until = self.frame_count, None, 0
        replay = deque(maxlen=round(REPLAY * shown_fps))  # the last pictures as shown, as JPEG
        behind = 0  # how many pictures ago the one on the screen was new

        def show_picture(small=None):
            small = cv2.imdecode(replay[-1 - behind], cv2.IMREAD_COLOR) if small is None else small
            noted = note and time.perf_counter() < note_until
            bar = np.full((32, small.shape[1], 3), (40, 90, 30) if noted else (90, 50, 20) if behind else (28, 18, 13), np.uint8)
            cv2.putText(bar, note if noted else KEYS, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            state = f"{'AGAIN   ' if behind else ''}you: {self.verdict((pictures_shown - 1 - behind) * self.tick) or 'not judged'}"
            cv2.putText(bar, state, (small.shape[1] - 250, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 230, 255), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, np.vstack([small, bar]))

        due = 0  # when to show the next picture, so a fast computer doesn't play the video too fast
        shrink = min(1, 1280 / width, 720 / height)  # fits a laptop screen
        start = time.perf_counter()
        
        while True:
            if not paused and behind:
                behind -= 1
                paused_time += 1 / shown_fps
                time.sleep(max(0, due - time.perf_counter()))
                due = max(due, time.perf_counter() - 1) + 1 / shown_fps
                show_picture()
            elif not paused:
                processed_frame = upcoming.result()
                if processed_frame is None:
                    break
                upcoming = tracking.submit(next, pictures, None)
                pictures_shown += 1
                fade -= 1 / (FADE * shown_fps)
                if fade > 0:
                    processed_frame = cv2.addWeighted(title, fade, processed_frame, 1 - fade, 0)

                if output_path:
                    writer.submit(out.write, processed_frame)
                
                if show:
                    time.sleep(max(0, due - time.perf_counter()))
                    due = max(due, time.perf_counter() - 1) + 1 / shown_fps  # up to a second late can be caught up
                    # Letting the window shrink the picture takes twice as long
                    small = cv2.resize(processed_frame, None, fx=shrink, fy=shrink)
                    replay.append(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])[1])
                    show_picture(small)
            
            if not show:
                continue

            # Key handling
            waited = time.perf_counter()
            key = (cv2.waitKey(0) if paused else cv2.pollKey()) & 0xFF  # waitKey(1) can sleep ~15 ms on Windows
            if paused:
                paused_time += time.perf_counter() - waited
            
            if key in map(ord, "qr+-"):
                upcoming.exception()  # wait: these change what the tracker is working with
            if key == ord('q'):
                break
            elif chr(key) in "0123456ymu":
                if said := self.mark(chr(key), (pictures_shown - 1 - behind) * self.tick):
                    note, note_until = said, time.perf_counter() + 2
                    show_picture()
                    marks_file.write_text(json.dumps([{"frame": self.frame_number(f), "program": program, "right": right}
                                                      for f, program, right in self.marked]))
            elif key == ord('b'):
                # A second before the last reception; the one before it, if that one has only just been seen
                last = self.last_seen((pictures_shown - 1 - behind) * self.tick - 1.5 * FPS)
                back = pictures_shown - 1 - round((last[0] - FPS) / self.tick) if last else 0
                behind, paused, note_until = min(max(back, behind), len(replay) - 1), False, 0
                show_picture()
            elif key == ord('p'):
                paused = not paused
                print(f"{'Paused' if paused else 'Resumed'}")
            elif key == ord('r'):
                self.reset_tracking()
                print("Tracking reset")
            elif key == ord('s'):
                # Save current frame
                filename = f"ball_tracking_frame_{self.frame_count}.jpg"
                cv2.imwrite(filename, processed_frame)
                print(f"Saved: {filename}")
            elif key == ord('+'):
                self.MIN_CONFIDENCE = min(0.9, self.MIN_CONFIDENCE + 0.05)
                print(f"Confidence threshold: {self.MIN_CONFIDENCE:.2f}")
            elif key == ord('-'):
                self.MIN_CONFIDENCE = max(0.1, self.MIN_CONFIDENCE - 0.05)
                print(f"Confidence threshold: {self.MIN_CONFIDENCE:.2f}")
        
        elapsed = time.perf_counter() - start - paused_time
        frames.close()
        if output_path:
            writer.shutdown()
            out.release()
        # Summary
        print("\n=== TRACKING SUMMARY ===")
        print(f"Processed frames: {self.frame_count} ({self.frame_count / elapsed:.1f} FPS)")
        print(f"Ball detections: {self.total_detections}")
        print(f"Missed detections: {self.total_missed}")
        print(f"Out of frame: {self.total_out}")
        print(f"Touches and bounces: {len(self.touches)} at frames {[self.frame_number(t) for t in self.touches]}")
        for number, (kind, _), team in zip(self.touches, self.contacts, self.teams):
            print(f"  frame {self.frame_number(number)}: {kind}" + (f" ({team} team)" if team else ""))
        print(f"Rallies: {len(self.serves)}, starting at frames {[self.frame_number(t) for t in self.serves]}")
        changes = self.end_changes()
        rallies = Rally.rallies(self.story, self.now)
        for (start, end, how, won), (following, *_) in zip(rallies, [*rallies[1:], (self.now, None)]):
            if any(start - 1 <= change <= following + 1 for change in changes):
                won = None  # the first serve of a set does not go to who won the last point
            print(f"  rally from frame {self.frame_number(start)} " + ("still on" if end is None else f"to {self.frame_number(end)}: {how}")
                  + (f", won by {self.team_names[self.team_at(start, won)]}" if won else ""))
        received = self.received()
        for team, name in self.team_names.items():
            print(f"{name}, on the {team} side at the start: {summary([row[3:] for row in received if row[0] == team])}")
        served = self.served()
        for team, players in served.items():
            for number, counts in players.items():
                print(f"{self.team_names[team]} serving, {number or 'unknown'}: " + ", ".join(f"{name.lower()} {count}" for name, count in counts.items()))
        for change in changes:
            print(f"Teams changed ends before frame {self.frame_number(change)}")
        if players := per_player(received, self.team_names):
            for row in [{key: key for key in players[0]}, *players]:
                print("  " + "".join(f"{str(value):{max(len(key), 4) + (8 if key in ('team', 'name') else 2)}}" for key, value in row.items()))
            table = Path(video_path).with_suffix(".players.csv")
            with table.open("w", newline="", encoding="utf-8-sig") as file:  # so Excel reads the names right
                writer = csv.DictWriter(file, players[0])
                writer.writeheader()
                writer.writerows(players)
            print(f"Saved to: {table}")
        print(f"Detection rate: {self.total_detections/max(1, self.frame_count - self.total_out)*100:.1f}%")
        
        if self.ball_history['velocities']:
            velocities = list(self.ball_history['velocities'])
            print(f"Average speed: {np.mean(velocities):.2f} px/frame")
            print(f"Maximum speed: {np.max(velocities):.2f} px/frame")
        
        if output_path:
            print(f"\nOutput saved to: {output_path}")
        if show:
            if players:
                cv2.imshow(WINDOW, table_picture(received, self.team_names, served, self.names))
                while cv2.waitKey(100) == -1 and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1:
                    pass  # until a key is pressed or the window is closed
            cv2.destroyAllWindows()

# RUN
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Track the ball in a volleyball video")
    parser.add_argument("video", nargs="?", default="tests/ex1.mp4")
    parser.add_argument("-o", "--output", help="save the annotated video here")
    parser.add_argument("--court", action="store_true", help="find or click the 4 court corners again")
    parser.add_argument("--no-show", action="store_true", help="run without a window")
    parser.add_argument("--setter", type=float, default=SPOT, metavar="M",
                        help="metres from the right sideline to the setter's spot (default: %(default)s)")
    parser.add_argument("--zones", type=float, nargs=3, default=ZONES, metavar=("PERFECT", "POSITIVE", "NEUTRAL"),
                        help="how far from that spot, in metres, a pass still gets each grade (default: 1.25 2.75 4.5)")
    parser.add_argument("--fps", type=float, help="frame rate of the video, if the file states a wrong one")
    parser.add_argument("--teams", nargs=2, metavar=("NEAR", "FAR"), help="names of the teams, by the side they start on")
    parser.add_argument("--start", type=float, default=0, metavar="S", help="skip this many seconds; the results only cover the rest")
    args = parser.parse_args()
    if args.fps is not None and not 10 <= args.fps <= 250:
        parser.error("--fps must be between 10 and 250")
    if not 0 <= args.setter <= 9:
        parser.error("--setter must be between 0 and 9, the width of the court")
    if not 0 < args.zones[0] < args.zones[1] < args.zones[2]:
        parser.error("--zones must grow, for example: --zones 1.25 2.75 4.5")

    if not args.no_show:
        show_logo()
    tracker = BallTracker()  # takes a few seconds
    tracker.setter_spot, tracker.zones = args.setter, args.zones
    if args.teams:
        tracker.team_names = dict(zip(TEAMS, args.teams))
    tracker.run_tracking(args.video, args.output, show=not args.no_show,
                         pick_corners=args.court, fps=args.fps, skip=args.start)
