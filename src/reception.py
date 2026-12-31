"""Grades receptions by how close the pass gets to the setter's spot.

One camera can't see depth, but between the reception and the next touch the ball flies freely.
The court corners give the camera's position, and with gravity and air resistance only one
flight in metres fits the path in the picture.

The zones are those of the German league's scouting codebook 2026/27 (page 4), which are 1, 2.75
and 4.5 m around a spot at the net. The codebook has it 3 m from the right sideline; here it is a little
nearer the middle, and the perfect zone is 1.25 m, to fit the passes graded perfect by hand.
"""
import cv2
import numpy as np

from rally import one_rally

COURT = np.array([[0, 0], [9, 0], [9, 18], [0, 18]], dtype=np.float32)  # near-left, near-right, far-right, far-left
SPOT = 3.25  # metres from the right sideline to the setter's spot
ZONES = (1.25, 2.75, 4.5)  # metres from there that are still perfect, positive and neutral; the rest is poor
POSITIVE = ("#", "+")
SERVES = {"Ace": ("=",), "Good": ("!", "-", "/"), "In play": POSITIVE}  # a serve is as good as the reception is bad
NO_SERVE = 150  # frames; no rally starts this soon after another serve or reception
ON_LINE = 0.4  # metres from a line that are too close to call
TEAMS = {"near": "Team A", "far": "Team B"}  # by the side they start on
# Usual height of a set and its spread, in metres
# ponytail: matched by eye to 5 setters on the far side; finding their feet before the jump would replace the guess
NEAR_SET, FAR_SET = (2.5, 0.25), (2.8, 0.15)
BALL = 0.15  # metres; the middle of the ball is at least this far from the net
LOW = 1.6  # metres; a pass this low at the setter is neutral at best; fits the grades given by hand best
FPS = 30  # what a "frame" of time means everywhere, whatever the frame rate of the video
DRAG = 0.01  # 1/m, slows the ball by this times its speed squared; fits passes from receivers with visible feet best
STRAY = 9  # px; detections further than this from the flight are not the ball
FITTING, FEWEST = 0.6, 12  # share and number of detections that must fit, or the grade is unsure


def camera_matrix(corners, width, height):
    """3x4 matrix from court metres (x, y, height) to pixels, or None if the corners make no sense.

    Assumes square pixels and a lens centred on the picture.
    """
    middle = np.array([width, height]) / 2
    a, b, t = cv2.getPerspectiveTransform(COURT, np.float32(np.float32(corners) - middle)).T
    focal = (a[:2] @ a[:2] - b[:2] @ b[:2]) / (b[2] ** 2 - a[2] ** 2 + 1e-18)
    if not focal > 0:
        return None
    lens = np.diag([focal ** 0.5, focal ** 0.5, 1])
    a, b, t = (np.linalg.solve(lens, v) for v in (a, b, t))
    up = np.cross(a, b) / np.linalg.norm(a)
    matrix = np.array([[1, 0, middle[0]], [0, 1, middle[1]], [0, 0, 1]]) @ lens @ np.c_[a, b, up, t]
    if to_pixels(matrix, np.array([4.5, 9, 2]))[1] > to_pixels(matrix, np.array([4.5, 9, 0]))[1]:
        matrix[:, 2] *= -1
    return matrix


def to_pixels(matrix, points):
    p = points @ matrix[:, :3].T + matrix[:, 3]
    return p[..., :2] / p[..., 2:]


def fly(starts, frames):
    """Positions 0 to `frames` frames after each start (x, y, height and their speeds): [start, frame, xyz]."""
    place, speed, step = starts[:, :3].copy(), starts[:, 3:].copy(), 1 / FPS / 2
    path = [place.copy()]
    for i in range(2 * frames):
        pull = -DRAG * np.minimum(np.linalg.norm(speed, axis=1, keepdims=True), 60) * speed - [0, 0, 9.81]
        place += step * speed + step ** 2 / 2 * pull
        speed += step * pull
        if i % 2:
            path.append(place.copy())
    return np.stack(path, 1)


def fit_flight(matrix, points, frames, near, set_height, receiver=None, over=None):
    """Flight that fits the ball's path [(frames since the reception, x, y)] best: (path in metres, errors in px).

    over: whether it crossed the net, None if that is not known.
    """
    when, seen = points[:, 0], points[:, 1:3]
    before = np.minimum(when.astype(int), frames - 1)
    part = (when - before)[:, None]

    def at_points(path):  # the ball may be seen between two frames of 1/30 s
        return path[..., before, :] * (1 - part) + path[..., before + 1, :] * part

    usual, spread = set_height or (1.8, 0.8)
    if over:
        net, net_spread = 0, 0.5
    elif set_height and not near:  # hard to tell from a low camera, so lean on where setters usually are
        net, net_spread = 1, 1
    else:
        net, net_spread = 1.5, 2.5

    def misses(starts, stray):
        path = fly(starts, frames)
        error = ((to_pixels(matrix, at_points(path)) - seen) ** 2).sum(-1)
        from_net = (9 - path[..., 1]) if near else (path[..., 1] - 9)
        # Loosely, what any pass looks like. It matters when the ball was hardly seen
        where = [(from_net[:, 0] - 6) / 2.5] if receiver is None else list((path[:, 0, :2] - receiver).T / 0.5)
        if over is not None:  # it can't stop at the net or go through it
            past = np.maximum(BALL + from_net[:, -1], 0) if over else np.maximum(BALL - from_net, 0).max(1)
            where.append(past / 0.15)
        likely = np.stack([(path[:, 0, 2] - 0.7) / (0.5 if near else 0.3), *where,
                           (from_net[:, -1] - net) / net_spread, (path[:, -1, 2] - usual) / spread,
                           (path[:, -1, 2] - 1.8) / 0.8], 1)
        return np.c_[np.sqrt(np.log1p(error / stray ** 2)) * stray / 5 * 30 / len(when), likely]

    start = np.array([4.5, 4 if near else 14, 1, 0, 1 if near else -1, 8.0])
    for stray in (200, 40, 12, 5):  # px; first roughly, then ever stricter about stray detections
        damping, nudge = 1e-2, 1e-4
        for _ in range(25):  # Levenberg-Marquardt
            now = misses(np.vstack([start, start + nudge * np.eye(6)]), stray)
            slope = (now[1:] - now[0]) / nudge
            square = slope @ slope.T
            better = start - np.linalg.solve(square + damping * np.diag(np.diag(square) + 1e-9), slope @ now[0])
            gain = (now[0] ** 2).sum() - (misses(better[None], stray)[0] ** 2).sum()
            if gain > 0:
                start, damping = better, damping / 5
                if gain < 1e-5:
                    break
            else:
                damping *= 8
                if damping > 1e6:
                    break
    path = fly(start[None], frames)[0]
    return path, np.linalg.norm(to_pixels(matrix, at_points(path)) - seen, axis=1)


def at_height(matrix, pixel, height):
    """[(x, y, height)] in court metres of the point at that height seen at this pixel."""
    across = matrix[:2] - np.outer(pixel, matrix[2])
    x, y = np.linalg.solve(across[:, :2], -across[:, 2] * height - across[:, 3])
    return np.array([[x, y, height]])


def grade(corners, frame_size, path, reception, following, side, receiver=None, spot=SPOT, zones=ZONES):
    """(grade, metres from the setter's spot or None, [(x, y, height), ...] of the ball, whether that is sure).

    When the ball was hardly seen the grade is only the best guess, wrong about half the time.
    None only if the court corners make no sense.

    path: [(frame, x, y, ...)] of the ball. following: (frame, type, team) of the next touch.
    receiver: where their feet are, in court metres, if known. spot, zones: see SPOT and ZONES.
    """
    frame, kind, team = following
    points = np.array([(p[0] - reception, p[1], p[2]) for p in path if reception + 2 <= p[0] <= frame - 2], float)
    matrix = camera_matrix(corners, *frame_size)
    if matrix is None:
        return None, None, None, False
    near = side == "near"
    height = None if kind != "set" else NEAR_SET if near else FAR_SET
    sure = False
    if len(points) < FEWEST:  # where the ball is at the next touch, if that is at the usual height
        _, *pixel = min(path, key=lambda p: abs(p[0] - frame))[:3]
        usual = height[0] if height else 1
        flight = at_height(matrix, pixel, usual)
        if team == side:  # it can't be past the net, so it is higher or lower
            places = [at_height(matrix, pixel, z) for z in np.arange(0.1, 4, 0.1)]
            own = [place for place in places if (9 - place[0, 1] if near else place[0, 1] - 9) >= BALL]
            flight = min(own, key=lambda place: abs(place[0, 2] - usual), default=flight)
    for feet in [] if len(points) < FEWEST else [None] if receiver is None else [receiver, None]:  # they may be someone else's
        flight, errors = fit_flight(matrix, points, frame - reception, near, height, feet,
                                    over=team != side if team else None)
        fitting = (errors < STRAY).sum()
        sure = bool(fitting >= max(FEWEST, FITTING * len(points)))
        if sure:
            break  # otherwise the ball was lost, or a touch in between was missed
    x, y, _ = flight[-1]
    from_net = 9 - y if near else y - 9
    if kind == "floor":
        return ("=" if from_net > 0 else "/"), None, flight, sure
    if team and team != side:
        return "/", None, flight, sure
    sure = bool(sure and team and from_net >= -1)
    metres = float(np.hypot(x - (9 - spot if near else spot), max(from_net, 0)))
    mark = "#+!-"[sum(metres > limit for limit in zones)]
    if kind == "set" and flight[-1][2] < LOW and mark in POSITIVE:
        mark = "!"
    return mark, metres, flight, sure


def per_player(receptions, teams=TEAMS):
    """Rows for a table, most receptions first, from [(team, number or None, name, grade, whether that is sure), ...].

    A lost ball is "=", an overpass "/". Shares are of the graded receptions.
    """
    players = {}
    for team, number, name, mark, sure in receptions:
        players.setdefault((team, number), []).append((name, mark, sure))
    rows = []
    for (team, number), seen in sorted(players.items(), key=lambda p: (p[0][0] != "near", p[0][1] is None, -len(p[1]), p[0][1] or 0)):
        marks = [mark for _, mark, _ in seen if mark]
        share = lambda good: f"{sum(mark in good for mark in marks) / len(marks):.0%}" if marks else ""
        rows.append({"team": teams[team], "number": number or "unknown", "name": seen[0][0], "receptions": len(seen),
                     "positive": share(POSITIVE), "perfect": share("#"), **{mark: marks.count(mark) for mark in "#+!-/="},
                     "unsure": sum(not sure for _, _, sure in seen)})
    return rows


def came_down(x, y, side):
    """Whether a serve from this side that nobody touched and that bounced here, in court metres, is an "Ace" or "Error"; None if too close."""
    y = y - 9 if side == "near" else 9 - y  # from the net into the court of the opponents
    inside = min(x, 9 - x, y, 9 - y)
    return "Ace" if inside > ON_LINE else "Error" if inside < -ON_LINE else None


def judge_serves(story, receptions, landed=None, changes=()):
    """[(frame, side, "Ace", "Good", "In play" or "Error", whether that is sure), ...] of all serves.

    A serve is worth the opposite of its reception, as scouts do it. If nobody touched it, where it landed and who
    serves next tell whether it was an ace or an error: whoever wins a point serves next.

    story: [(frame, type, side), ...]. receptions: {frame: (side, grade, whether that is sure)}.
    landed: {frame of a serve: "Ace" or "Error"} by came_down. changes: frames of the first serve after a change of ends.
    """
    found, last, other = [], None, {"near": "far", "far": "near"}
    for frame, kind, side in sorted([touch for touch in story if touch[1] != "reception"]
                                    + [(frame, "reception", side) for frame, (side, *_) in receptions.items()], key=lambda t: t[0]):
        if kind == "serve":
            last = [frame, side, None, False]  # frame, side, frame of the reception, whether they played on
            found.append(last)
        elif kind == "reception":
            if not last or frame - (last[2] or last[0]) > NO_SERVE:  # its serve was not seen
                last = [frame, other[side], None, False]
                found.append(last)
            last[2] = last[2] or frame
        elif side and last:
            last[3] = True
    serves, limit = [], one_rally([frame for frame, *_ in found])
    for (frame, side, received, played), following in zip(found, [*found[1:], None]):
        new_set = following and any(frame < change <= following[0] + 1 for change in changes)
        won = following[1] == side if following and not new_set else None
        close = won is not None and following[0] - frame <= limit  # otherwise a rally may have been missed in between
        spot = (landed or {}).get(frame)
        if received:
            _, mark, sure = receptions[received]
            if mark == "=" and (played or won is False):  # they won the point, so the ball was not lost
                mark, sure = "-", False
            elif mark == "=":
                sure = won is True and close
            kind = next((name for name, marks in SERVES.items() if mark in marks), "In play")
        elif played:
            kind, sure = "In play", False
        elif spot:
            kind, sure = spot, not close or won == (spot == "Ace")
        else:
            kind, sure = ("In play" if won is None else "Ace" if won else "Error"), close
        serves.append((frame, side, kind, bool(sure)))
    return serves


def fill_servers(serves):
    """The number of who hit each serve, with unread ones worked out from the serving order where it is clear.

    One player serves until the other team wins a point, and the six of a team always serve in the same order. As
    serves in between may have been missed, those before and after an unread one both have to fit.
    serves: [(team, set, number or None), ...] of the whole match, in order.
    """
    numbers, runs, between = [number for _, _, number in serves], [], {}  # runs: [(team, set), places in serves]
    for i, serve in enumerate(serves):
        if not runs or runs[-1][0] != serve[:2]:
            runs.append((serve[:2], []))
        runs[-1][1].append(i)
    for _, run in runs:
        read = [i for i in run if numbers[i]]
        for a, b in zip(read, read[1:]):
            if numbers[a] == numbers[b]:
                numbers[a:b] = [numbers[a]] * (b - a)
    threes = [three for key in {key for key, _ in runs} for own in [[run for other, run in runs if other == key]]
              for three in zip([key[0]] * len(own), own, own[1:], own[2:])]
    for team, a, b, c in threes:
        if numbers[b[0]] == numbers[b[-1]]:
            between.setdefault((team, numbers[a[-1]], numbers[c[0]]), set()).add(numbers[b[0]])
    for team, a, b, c in threes:
        found = between.get((team, numbers[a[-1]], numbers[c[0]]), set()) - {None}
        if numbers[a[-1]] and numbers[c[0]] and len(found) == 1 and not any(numbers[i] for i in b):
            for i in b:
                numbers[i] = min(found)
    return numbers


def count_serves(serves):
    """{"Serves": how many, "Ace": ..., "Good": ..., "In play": ..., "Error": ..., "Unsure": ...} from [(type, whether that is sure), ...]."""
    kinds = [kind for kind, _ in serves]
    return {"Serves": len(kinds), **{name: kinds.count(name) for name in (*SERVES, "Error")}, "Unsure": sum(not sure for _, sure in serves)}


def summary(grades):
    """One line for a team's [(grade, whether that is sure), ...]."""
    known = [g for g, _ in grades if g]
    unsure = sum(not sure for _, sure in grades)
    line = f"{len(grades)} receptions"
    if known:
        line += (f", {sum(g in POSITIVE for g in known) / len(known):.0%} positive, "
                 f"{known.count('#') / len(known):.0%} perfect ({' '.join(g + '?' * (not sure) for g, sure in grades if g)})")
    return line + (f", {unsure} of them unsure" if unsure else "")
