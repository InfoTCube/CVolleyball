"""Finds the most likely story of a rally: which possible touches are real, their types and teams.

Every possible touch is scored on its own (how the ball moves, where it is, who is near), then the
best whole sequence wins, so a later touch can correct an earlier one. The numbers are learned
from hand-marked clips by tools/train_rally.py and stored in models/rally.json.
"""
import json
from pathlib import Path

import numpy as np

KINDS = ["none", "serve", "reception", "bump", "set", "attack", "block", "floor", "other"]
SERVE, BLOCK = KINDS.index("serve"), KINDS.index("block")
FALLING = 5  # in the features: how fast the ball moves down after the touch, in 20 px/frame
SIDES = ["near", "far"]
NO_TEAM = ("floor", "other")
# Chance that the next touch is by the same team, after each type of touch
SAME_TEAM = {"serve": 0.03, "reception": 0.96, "set": 0.96, "attack": 0.04, "bump": 0.85}
# Ball sizes in px halfway between the near and the far side
# ponytail: fits 1080p from behind the court; scale by the court corners for other set-ups
NEAR_SERVER = 36  # 40 to 57 for a near server, 15 to 32 for a far one
NEAR_PASS = 28  # receptions and bumps; near and far overlap, so it only counts a little
TOWARD_CAMERA = 28  # px/frame downwards; an attack leaving faster than this comes from the far side
RALLY_BREAK = 110  # frames without a touch after which anything before says little
FORGET = 400  # frames
START, START_AT_SERVE = -3, -1.5  # a story should start at a serve
TOUCH_BONUS = 1  # above 0 finds more touches and more false ones
SETTINGS = Path(__file__).parents[1] / "models" / "rally.json"


def same_team_table():
    table = np.full((len(KINDS), len(KINDS)), 0.5)
    for kind, chance in SAME_TEAM.items():
        table[KINDS.index(kind)] = chance
    table[KINDS.index("set"), KINDS.index("bump")] = 0.15  # the attack between them was missed
    table[:, BLOCK] = 0.03
    table[:, SERVE] = 0.5
    return table


class Rally:
    def __init__(self, settings=None):
        settings = settings or json.loads(SETTINGS.read_text())
        self.mean, self.spread, self.weights, self.usual, self.order, self.gap_mean, self.gap_spread = (
            np.array(settings[name]) for name in ("mean", "spread", "weights", "usual", "order", "gap_mean", "gap_spread"))
        self.same = same_team_table()
        self.touches = []  # everything added so far
        self.best = []  # for each: score of the best story ending there, by [kind, side]
        self.came_from = []  # for each: (touch, kind, side) before it in that story, by [kind, side]

    def own_score(self, touch):
        """How well each [kind, side] fits this touch on its own, compared with no touch at all."""
        x = np.append((np.array(touch["features"]) - self.mean) / self.spread, 1) @ self.weights
        x = x - x[0] - 0.5 * (self.usual - self.usual[0]) + TOUCH_BONUS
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
        score[0] = -np.inf
        return score

    def follow(self, gap):
        """Score of going from [kind before] to [kind] in this many frames."""
        if gap > RALLY_BREAK:
            score = np.full_like(self.order, -3.0)
            score[:, SERVE] = -0.7
            return score
        score = self.order - 0.5 * ((np.log(gap) - self.gap_mean) / self.gap_spread) ** 2 - np.log(self.gap_spread / 0.8)
        if gap < 60:
            score[:, SERVE] -= 3
        return score

    def add(self, touch):
        """Add the next possible touch: {frame, size, features, reach: [(distance, side, box)]}.

        reach: people near the ball, nearest first; side goes from 1 (surely near) to -1 (far).
        """
        kinds = len(KINDS)
        best = np.full((kinds, 2), float(START))
        best[SERVE] = START_AT_SERVE
        came_from = {}
        for i, earlier in enumerate(self.touches):
            gap = touch["frame"] - earlier["frame"]
            if gap > FORGET:
                continue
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
        self.came_from.append(came_from)

    def story(self):
        """[(touch, kind, "near", "far" or None), ...]"""
        if not self.best:
            return []
        i = max(range(len(self.best)), key=lambda i: self.best[i].max())
        step = (i, *divmod(int(self.best[i].argmax()), 2))
        story = []
        while step:
            i, kind, side = step
            story.append((self.touches[i], KINDS[kind], None if KINDS[kind] in NO_TEAM else SIDES[side]))
            step = self.came_from[i].get((kind, side))
        return story[::-1]
