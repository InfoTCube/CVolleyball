"""Finds the most likely story of a rally: which possible touches are real, their types and teams.

Every possible touch is scored on its own (how the ball moves, where it is, who is near), then the
best whole sequence wins, so a later touch can correct an earlier one. The numbers are learned
from hand-marked clips by tools/train_rally.py and stored in models/rally.json.
"""
import json
from pathlib import Path

import numpy as np

KINDS = ["none", "serve", "reception", "bump", "set", "attack", "block", "floor", "other"]
SERVE, RECEPTION, BLOCK = (KINDS.index(kind) for kind in ("serve", "reception", "block"))
FALLING = 5  # in the features: how fast the ball moves down after the touch, in 20 px/frame
HIGH_TOSS = 4  # added to the score of a far serve after a high toss; 3 to 6 find about the same serves
LOST_SERVE = 3  # taken from the score of a far serve after which the ball is not seen; 3 and 6 do the same
TOSSED = 11  # and whether it looks like a toss and a serve
SIDES = ["near", "far"]
NO_TEAM = ("floor", "other")
LANDED = [KINDS.index(kind) for kind in NO_TEAM]
# Chance that the next touch is by the same team, after each type of touch
SAME_TEAM = {"serve": 0.03, "reception": 0.96, "set": 0.96, "attack": 0.04, "bump": 0.85}
# Ball sizes in px halfway between the near and the far side
# ponytail: fits 1080p from behind the court; scale by the court corners for other set-ups
NEAR_SERVER = 36  # 40 to 57 for a near server, 15 to 32 for a far one
NOT_FAR = 46  # no far server hits a ball this large
NEAR_PASS = 28  # receptions and bumps; near and far overlap, so it only counts a little
TOWARD_CAMERA = 28  # px/frame downwards; an attack leaving faster than this comes from the far side
# Frames of 1/30 s, whatever the frame rate of the video
RALLY_BREAK = 110  # frames without a touch after which anything before says little
SERVE_PAUSE = 150  # frames; a serve rarely comes sooner after another touch, 100 was the shortest in the marked clips
TOO_SOON = 90  # frames; no serve comes this soon after another touch: it went over the net off a block
NET_AFTER = 8, 20  # frames from a serve to the net
SERVE_FLIGHT = 60  # frames; the reception comes 16 to 38 after the serve in the marked clips
FORGET = 400  # frames after which only the best story so far counts
START, START_AT_SERVE = -3, -1.5  # a story should start at a serve
ENDS = 1.75  # a rally mostly ends with the ball on the floor, so before a pause that is likelier
UNTOUCHED = 90  # frames; no pass stays in the air this long, so the rally is over
FOLLOWED, NOT_FOLLOWED = 1, -2  # something always happens after a reception, at least the ball lands
CLEARLY = 1  # a ball that ends a rally was received, not just landed, if that fits this much better; less took serves into the net
RECEIVED = 4  # own score of a surely received ball, which counts without a serve if it is set next
AT_BALL, SURE_SIDE = 0.05, 0.99  # body heights from the ball, and how sure the side of everybody that close must be to see an overpass
HIT_BACK = 4  # px/frame downwards after a touch that looks like a set; real sets had at most 0.7, the 4 overpasses hit back at least 7.7
QUICK_SET = 55  # frames; a ball set this soon after a reception was passed to the setter, whoever stands behind them
NEXT_SERVE = 450  # frames from one serve to the next in videos without the breaks; if it is longer, a rally may be missing between
TOUCH_BONUS = 1  # above 0 finds more touches and more false ones
SETTINGS = Path(__file__).parents[1] / "models" / "rally.json"


def one_rally(serves):
    """How many frames after a serve the next one comes at most if no rally was missed between; serves: their frames.

    After an ace it comes sooner than usual, and how soon that is depends on whether the breaks are cut out.
    """
    return 1.25 * float(np.median(np.diff(serves))) if len(serves) > 5 else NEXT_SERVE


def same_team_table():
    table = np.full((len(KINDS), len(KINDS)), 0.5)
    for kind, chance in SAME_TEAM.items():
        table[KINDS.index(kind)] = chance
    table[KINDS.index("set"), KINDS.index("bump")] = 0.15  # the attack between them was missed
    table[RECEPTION, KINDS.index("attack")] = 0.3  # an overpass, mostly
    table[:, BLOCK] = 0.03
    table[:, SERVE] = 0.5
    return table


class Rally:
    def __init__(self, settings=None):
        settings = settings or json.loads(SETTINGS.read_text())
        self.mean, self.spread, self.weights, self.usual, self.order, self.gap_mean, self.gap_spread = (
            np.array(settings[name]) for name in ("mean", "spread", "weights", "usual", "order", "gap_mean", "gap_spread"))
        self.same = same_team_table()
        self.bonus = TOUCH_BONUS
        self.touches = []  # everything added so far
        self.best = []  # for each: score of the best story ending there, by [kind, side]
        self.value = []  # for each: the highest of those scores
        self.came_from = []  # for each: (touch, kind, side) before it in that story, by [kind, side]

    def own_score(self, touch):
        """How well each [kind, side] fits this touch on its own, compared with no touch at all."""
        x = np.append((np.array(touch["features"]) - self.mean) / self.spread, 1) @ self.weights
        x = x - x[0] - 0.5 * (self.usual - self.usual[0]) + self.bonus
        score = np.repeat(x[:, None], 2, axis=1)
        toward_near = np.array([1, -1])
        for i, kind in enumerate(KINDS):
            if kind == "serve":
                score[i] += 1.5 * np.clip((touch["size"] - NEAR_SERVER) / 4, -2, 2) * toward_near
            if kind == "attack":  # the player nearest the ball is often a blocker
                score[i, SIDES.index("near")] -= 3 * np.clip((touch["features"][FALLING] * 20 - TOWARD_CAMERA) / 5, 0, 1)
            if kind in ("reception", "bump"):
                score[i] += np.clip((touch["size"] - NEAR_PASS) / 6, -1, 1) * toward_near
            if kind not in ("serve", *NO_TEAM) and touch["reach"]:
                nearest = touch["reach"][0][0]
                score[i] += np.max([1.2 * side * toward_near - 3 * (distance - nearest)
                                    for distance, side, _ in touch["reach"]], axis=0)
        if touch.get("far_server") is False:  # everyone at the ball stands in the court: an attack, not a serve
            if touch["reach"] and touch["reach"][0][1] > 0.5:  # or a near serve, with the ball seen too small
                score[SERVE, 0] = max(score[SERVE, 0], score[SERVE, 1] - 2)
            score[SERVE, 1] -= 4
        if touch.get("far_server") and touch["features"][TOSSED]:  # surely far, even if the camera is zoomed in
            score[SERVE, 1] += 2
        if touch.get("leaves"):  # a server bouncing or tossing the ball keeps it close
            distance, growth = touch["leaves"]
            if touch.get("tossed") and touch.get("far_server") is not False and distance > 6 and growth > 0.95 and touch["size"] < NOT_FAR:
                score[SERVE, 1] += HIGH_TOSS  # a jump serve, hit toward the camera
            score[SERVE] -= 4 * np.array([growth > 0.93, distance < 5])
        elif "leaves" in touch:
            score[SERVE, 1] -= LOST_SERVE
        score[0] = -np.inf
        return score

    @staticmethod
    def flew_in(touch):
        """For [near, far]: whether the ball comes from across the net, as every reception marked by hand does.
        Unknown counts as yes, so a good rally is not thrown away because the ball was lost for a moment."""
        if not touch.get("arrives"):
            return np.array([True, True])
        distance, size_before = touch["arrives"]
        return np.array([distance > 6, size_before > 1.05])

    def follow(self, gap):
        """Score of going from [kind before] to [kind] in this many frames."""
        if gap > RALLY_BREAK:
            score = np.full_like(self.order, -3.0)
            score[:, SERVE] = -0.7
            score[RECEPTION] += NOT_FOLLOWED
            score[LANDED] += ENDS
        else:
            score = self.order - 0.5 * ((np.log(gap) - self.gap_mean) / self.gap_spread) ** 2 - np.log(self.gap_spread / 0.8)
            score[RECEPTION] += FOLLOWED
        if gap < SERVE_PAUSE:
            score[:, SERVE] -= 3 if gap >= TOO_SOON else 13
        return score

    def add(self, touch):
        """Add the next possible touch: {frame, size, features, reach: [(distance, side, box)]}.

        reach: people near the ball, nearest first; side goes from 1 (surely near) to -1 (far).
        leaves, arrives: ball_tracking.travel after and before it, None if the ball was hardly seen; left out if unknown.
        stopped, bounced: ball_tracking.stopped_or_bounced; left out if unknown.
        tossed: ball_tracking.tossed_high; left out if unknown.
        far_server: whether one of them is behind the far end line; left out if unknown.
        """
        kinds = len(KINDS)
        best = np.full((kinds, 2), float(START))
        best[SERVE] = START_AT_SERVE
        came_from = {}
        recent = [i for i, earlier in enumerate(self.touches) if touch["frame"] - earlier["frame"] <= FORGET]
        long_ago = range(recent[0] if recent else len(self.touches))
        if long_ago:  # after a break this long it no longer matters what came last, so one is enough
            recent.append(max(long_ago, key=self.value.__getitem__))
        for i in recent:
            gap = touch["frame"] - self.touches[i]["frame"]
            same = self.same if gap <= RALLY_BREAK else np.full_like(self.same, 0.5)
            team = np.log(np.stack([np.stack([same, 1 - same], -1), np.stack([1 - same, same], -1)], 1))
            total = self.best[i][:, :, None, None] + self.follow(gap)[:, None, :, None] + team  # [before, side, kind, side]
            flat = total.reshape(-1, kinds, 2)
            top = flat.argmax(0)
            value = np.take_along_axis(flat, top[None], 0)[0]
            for kind, side in zip(*np.nonzero(value > best)):
                came_from[kind, side] = (i, *divmod(int(top[kind, side]), 2))
            best = np.maximum(best, value)
        self.touches.append(touch)
        self.best.append(best + self.own_score(touch))
        self.value.append(self.best[-1].max())
        self.came_from.append(came_from)

    @staticmethod
    def rallies(story, now):
        """[(start, end, how, won), ...] of the rallies in this story [(frame, kind, team), ...]; no end while it is on.

        how: "serve error", "floor", or "untouched" when it is not known where the ball went.
        won: the side that serves next, as whoever wins a rally does; None after the last one.
        """
        found = []
        for i, (frame, kind, team) in enumerate(story):
            before = story[i - 1] if i else None
            if not before or kind == "serve" or frame - before[0] >= SERVE_PAUSE:
                if found and kind == "serve":
                    found[-1][3] = team
                found.append([frame, None, None, None])
            following = story[i + 1] if i + 1 < len(story) else (now, None, None)
            if following[1] == "serve" or following[0] - frame >= UNTOUCHED:
                served = kind in NO_TEAM and before and before[1] == "serve" and frame - before[0] <= SERVE_FLIGHT
                found[-1][1:3] = frame, "serve error" if served else "floor" if kind in NO_TEAM else "untouched"
        return [tuple(rally) for rally in found]

    def story(self):
        """[(touch, kind, "near", "far" or None), ...]"""
        if not self.best:
            return []
        ends = np.array(self.best)  # [touch, kind, side]: the story can end at any touch
        over = [self.touches[-1]["frame"] - touch["frame"] > RALLY_BREAK for touch in self.touches]
        ends[over, RECEPTION] += NOT_FOLLOWED
        ends[np.ix_(over, LANDED)] += ENDS
        step = tuple(map(int, np.unravel_index(ends.argmax(), ends.shape)))
        story = []
        while step:
            i, kind, side = step
            story.append((self.touches[i], KINDS[kind], None if KINDS[kind] in NO_TEAM else SIDES[side]))
            step = self.came_from[i].get((kind, side))
        story = story[::-1]
        for i, (touch, kind, team) in enumerate(story):
            if kind in ("reception", "bump"):  # only the first touch after a serve is a reception
                before, kind_before, _ = story[i - 1] if i else ({"frame": 0}, None, None)
                pause = touch["frame"] - before["frame"]
                following, after, by = story[i + 1] if i + 1 < len(story) else (None, None, None)
                # Nobody sets a ball that is only passed back to the server
                played = (after == "set" and by == team and following["frame"] - touch["frame"] <= UNTOUCHED
                          and self.own_score(touch)[RECEPTION, SIDES.index(team)] >= RECEIVED)
                served = kind_before == "serve" and pause <= SERVE_FLIGHT
                unseen_serve = pause >= SERVE_PAUSE and (played or i and self.flew_in(touch)[SIDES.index(team)])
                story[i] = (touch, "reception" if served and kind == "reception" or unseen_serve else "bump", team)
        # A lost reception ends on the floor too, so there only the touch itself can tell which of the two it was
        for i, (touch, kind, team) in enumerate(story):
            following, after, _ = story[i + 1] if i + 1 < len(story) else (None, "floor", None)
            if kind == "floor" and touch["reach"] and not touch.get("bounced") and (after == "floor" or following["frame"] - touch["frame"] >= UNTOUCHED):
                before, kind_before, server = story[i - 1] if i else (None, None, None)
                pause = touch["frame"] - before["frame"] if before else np.inf
                own = self.own_score(touch)
                # No rally starts with an attack, so that was the serve
                first = i < 2 or before and before["frame"] - story[i - 2][0]["frame"] >= SERVE_PAUSE
                if (kind_before == "serve" or kind_before == "attack" and first) and pause <= SERVE_FLIGHT:
                    side = 1 - SIDES.index(server)
                elif pause >= SERVE_PAUSE:
                    side = int((own[RECEPTION] - 99 * ~self.flew_in(touch)).argmax())
                else:
                    continue
                if own[RECEPTION, side] > own[LANDED[0], side] + CLEARLY:
                    story[i] = (touch, "reception", SIDES[side])
                    if kind_before == "attack" and pause <= SERVE_FLIGHT:
                        story[i - 1] = (before, "serve", server)
        # After a pause nothing counts until the next serve: the ball is only being passed back to the server
        # Nor after a serve that hit the net or the floor
        rallies, playing = [], True
        for i, (touch, kind, team) in enumerate(story):
            served = rallies[-1][0]["frame"] if playing and rallies and rallies[-1][1] == "serve" else None
            if served is not None and kind != "serve":
                net = next((t for t in self.touches if t.get("stopped") and NET_AFTER[0] <= t["frame"] - served <= NET_AFTER[1]
                            and t["frame"] <= touch["frame"] - 7), None)
                plays_on = i + 1 < len(story) and story[i + 1][1] in ("set", "attack")
                if net or kind == "reception" and touch.get("bounced") and not plays_on:
                    rallies.append((net, "other", None) if net else (touch, "floor", None))
                    playing = False
                    continue
            if kind == "reception" and served is not None and touch["frame"] - served <= SERVE_FLIGHT:
                team = SIDES[rallies[-1][2] == "near"]  # a serve always crosses the net, and its side is the surer one
            if kind in ("serve", "reception"):
                playing = True
            elif i and touch["frame"] - story[i - 1][0]["frame"] >= SERVE_PAUSE:
                playing = False
            if playing:
                if team and kind != "serve" and rallies and rallies[-1][1] == "reception":
                    at_ball = [side for distance, side, _ in touch["reach"] if distance <= AT_BALL]
                    if kind == "set" and touch["features"][FALLING] * 20 > HIT_BACK:  # an opponent hit the pass back at the net
                        kind, team = "attack", SIDES[rallies[-1][2] == "near"]
                    elif kind == "set" and touch["frame"] - rallies[-1][0]["frame"] <= QUICK_SET:
                        team = rallies[-1][2]
                    elif at_ball and abs(sum(at_ball)) >= SURE_SIDE * len(at_ball):
                        team = SIDES[at_ball[0] < 0]  # teams mostly play on after a reception, but not if only an opponent is there
                rallies.append((touch, kind, team))
        return self.with_aces(rallies)

    @staticmethod
    def with_aces(story):
        """The story with a lost reception after each serve that nobody played although the same team serves next.

        That team won the point then, so the ball was received badly, even if it was not seen.
        """
        found, limit = [], one_rally([touch["frame"] for touch, kind, _ in story if kind == "serve"])
        for i, (touch, kind, team) in enumerate(story):
            found.append((touch, kind, team))
            following, landed = next(((later, story[i + 1:j]) for j, later in enumerate(story) if j > i and later[1] == "serve"), (None, []))
            if (kind == "serve" and touch["features"][TOSSED] and following and following[2] == team
                    and following[0]["frame"] - touch["frame"] <= limit and all(what == "floor" for _, what, _ in landed)):
                at = min([touch["frame"] + SERVE_FLIGHT // 2, *(ball["frame"] - 1 for ball, _, _ in landed)])
                found.append(({"frame": at, "reach": []}, "reception", SIDES[team == "near"]))
        return found
