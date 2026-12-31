"""Reads the number on a shirt, front or back, from a few pictures of the same player."""
from itertools import combinations, permutations
from pathlib import Path

import cv2
import numpy as np

from models import onnxruntime

MODELS = Path(__file__).parents[1] / "models"
CLEAR = {"near": 2, "far": 5}  # how far ahead of the next best a number must be, by the side of the net; tuned on marked players
# Where to look for the number, see NumberReader.cut. Those who lean forward have it on one side
WIDE, CLOSE = (0.38, 0.31, 0), (0.27, 0.28, 0)
AT_TOUCH = {"near": (WIDE, CLOSE), "far": (WIDE,)}
BEFORE_SERVE = {"near": ((0.27, 0.24, -0.07), (0.27, 0.24, 0.07)), "far": (WIDE,)}
DOUBT = 2  # a 7 that is not this far ahead of 77 may be half of it
HALF = 3  # rallies after which an old one counts half as much for who receives
ODD = {"near": 14, "far": 8}  # how far a libero's shirt is from the usual colour of the team at least; far ones look paler
SURE = 1.5  # how much worse any other of the three must fit
ENOUGH = 4, 2  # pictures, and how far above CLEAR, to stop reading
MOST = 3  # pictures to read before the touch and after it; later ones are more often of somebody else


class NumberReader:
    """PARSeq tiny (Apache 2.0), trained on made-up shirts behind a net and on marked players."""

    def __init__(self):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2  # leaves the rest to the tracker
        self.model = onnxruntime.InferenceSession(str(MODELS / "shirt_numbers.onnx"), options, providers=["CPUExecutionProvider"])

    def read(self, image, box, cuts):
        """How well each of 1..99 fits the player in this box, on average over these cut-outs; None if they are too small."""
        shirts = [self.cut(image, box, *cut) for cut in cuts]
        if min(min(shirt.shape[:2]) for shirt in shirts) > 20:
            return np.mean([self.scores(shirt) for shirt in shirts], axis=0)

    def cut(self, image, box, size, down, aside):
        """A square of the picture; all in heights of the player, down from the top and aside to the right of the middle."""
        left, top, right, bottom = box
        tall = bottom - top
        x, y, half = (left + right) / 2 + aside * tall, top + down * tall, size / 2 * tall
        return image[int(max(y - half, 0)):int(max(y + half, 0)), int(max(x - half, 0)):int(max(x + half, 0))]

    def scores(self, picture):
        """How well each of 1..99 fits; none does if there is no number."""
        x = cv2.resize(picture, (128, 128), interpolation=cv2.INTER_CUBIC)[:, :, ::-1].transpose(2, 0, 1)[None]
        return np.log(self.model.run(None, {"x": x.astype(np.float32)})[0][0, 1:] + 0.01)


def clearest(scores, known=()):
    """(the best number, how far ahead it is) after these pictures: many poor ones can add up to a clear one."""
    score = np.sum(scores, axis=0) / np.sqrt(len(scores))
    if known:
        score = np.where(np.isin(np.arange(1, 100), known), score, score.min())
    best = int(np.argmax(score)) + 1
    # A picture that cuts off half of 17 shows a 7, which is no reason to doubt the 17
    return best, score[best - 1] - max(score[n - 1] for n in range(1, 100) if n != best and str(n) not in str(best))


def clear_ones(scores, most=4):
    """The clearest of these pictures of one player, as others only show an arm or half of the number."""
    read = sorted(((*clearest([score]), score) for score in scores), key=lambda one: -one[1])
    whole = [str(number) for number, ahead, _ in read if number > 9 and ahead >= CLEAR["near"]]
    # Half of 77 is a very clear 7
    return [score for number, _, score in read if not any(str(number) != one and str(number) in one and whole.count(one) > 1 for one in whole)][:most]


def maybe_half(scores, number):
    """Whether this may be half of a longer number, as the reader sees some 77s as a 7."""
    score = np.mean(scores, axis=0)
    return any(str(number) in str(n) and score[number - 1] - score[n - 1] < DOUBT for n in range(10, 100) if number < 10)


def liberos(rallies, sides):
    """Who is the libero in each of these rallies, None if unclear; each is a list of the shirt colours (LAB) of up to 3 players.

    sides: the side of the net the team was on in each.
    """
    everyone = [colour for colours in rallies for colour in colours]
    if not everyone:
        return [None] * len(rallies)
    usual, found = np.median(everyone, axis=0), []  # at most one in three is a libero
    for colours, side in zip(rallies, sides):
        away = [np.hypot(*(colour - usual)[1:]) + abs(colour[0] - usual[0]) / 5 for colour in colours]  # how light it is depends on the place
        *_, second, first = sorted([0, 0, *away])
        found.append(away.index(first) if first > max(ODD[side], 1.5 * second) else None)
    return found


def who_waits(rallies, known=(), odd=()):
    """[(number, how sure), ...] for those who wait in the last of these rallies; each is a list of the scores of up to 3 players.

    Mostly the same three receive all the time, so take the three numbers that fit the last rallies best, each worn by one of them.
    known: the numbers in the team, if given. odd: from liberos, as they wear the same number each time and nobody else does.
    How sure: how much worse it fits if that player wears another of the three, or if the three are others.
    """
    def fits(players):
        together = [np.sum(scores, axis=0) / np.sqrt(len(scores)) for scores in players]
        # One bad reading must not outweigh the other rallies
        return np.array([np.maximum(score - score.max(), -5) for score in together] + [np.zeros(99)] * (3 - len(players)))

    if not rallies[-1]:
        return []
    odd = odd or [None] * len(rallies)
    weights = 0.5 ** (np.arange(len(rallies))[::-1] / HALF)  # who receives can be substituted
    fit = [fits(players) for players in rallies]
    total = sum(weight * one for weight, one in zip(weights, fit))
    likely = [n - 1 for n in known] if known else np.argsort(-total.sum(axis=0))[:14]
    threes = np.array([(*three[:i], *three[i + 1:], three[i]) for three in combinations(likely, 3) for i in range(3)])  # the libero last
    orders = list(permutations(range(3)))

    def each(one, libero):
        """How well the three fit in each order, by three; the libero can only wear their number."""
        return np.array([one[range(3), threes[:, order]].sum(axis=1) if libero is None or order[libero] == 2 else np.full(len(threes), -np.inf)
                         for order in orders])

    last = each(fit[-1], odd[-1])
    best = sum(weight * each(one, libero).max(axis=0) for weight, one, libero in zip(weights, fit, odd))
    three = threes[np.argmax(best)]
    now = last[:, np.argmax(best)]
    top, result = int(np.argmax(now)), []
    for i in range(len(rallies[-1])):
        number = three[orders[top][i]]
        other = max(score for score, order in zip(now, orders) if order[i] != orders[top][i])
        without = max(best[(threes != number).all(axis=1)], default=-np.inf)
        result.append((int(number) + 1, min(best.max() - without, now[top] - other)))
    return result


class Follower:
    """Follows one player back and forth from a touch and adds up what is read on their shirt."""

    def __init__(self, reader, receiver, track=None, side="near"):
        self.reader, self.receiver, self.side = reader, receiver, side  # receiver: a future of the box at the touch
        self.track = {} if track is None else track  # their box in the pictures around it, by the time from the touch; filled later
        self.start, self.before = None, []
        self.seen = -np.inf  # time of the last picture
        self.ends = {}  # after the touch or not: [box, speed, pictures without them], or None once lost
        self.scores = {False: [], True: []}
        self.number = None
        self.listed = None  # (number, how sure) as one of the three receivers, from who_waits
        self.libero = False
        self.done = False  # sure enough of it

    def best(self, known=()):
        """Their number, if clear by itself, or else as one of the three who receive."""
        if self.number and (not known or self.number in known):
            return self.number
        return self.listed[0] if self.listed and self.listed[1] >= SURE else None

    def last(self, later):
        end = self.ends.setdefault(later, [self.start, np.zeros(2), 0])
        return end and end[0]

    def jump(self, later, away):
        """Go on from where they are known to be: somebody who lunges for the ball is hard to follow."""
        known = min(self.track, key=lambda time: abs(time - away), default=None)
        if known is not None and abs(known - away) <= 1:
            _, speed, _ = self.ends.get(later) or [None, np.zeros(2), 0]
            self.ends[later] = [self.track[known], speed, 0]

    def move(self, later, people):
        """Their box among these people in the next picture; None if hidden, or if it could be somebody else."""
        box, speed, hidden = self.ends[later]
        place, height = np.array([(box[0] + box[2]) / 2, box[1]]), box[3] - box[1]
        away = [np.hypot(*(((p[0] + p[2]) / 2, p[1]) - place - speed)) / max(height, 60)
                + 0.5 * abs(np.log((p[3] - p[1]) / height)) for p in people]
        near = np.argsort(away)
        if not people or away[near[0]] > 0.35:
            self.ends[later] = [box, speed, hidden + 1] if hidden < 2 else None
            return None
        if len(near) > 1 and away[near[1]] < away[near[0]] + 0.12:
            self.ends[later] = None
            return None
        found = people[near[0]]
        moved = np.clip(((found[0] + found[2]) / 2, found[1]) - place, -80, 80) * (1, 0.5)
        self.ends[later] = [found, 0.6 * speed + 0.4 * moved, 0]
        return found

    def add(self, later, scores):
        self.scores[later].append(scores)
        self.number = self.guess()
        scores = self.scores[False] + self.scores[True]
        self.done = len(scores) >= ENOUGH[0] and clearest(scores)[1] >= CLEAR[self.side] + ENOUGH[1]

    def guess(self):
        """Their number, or None if it is not clear."""
        scores = self.scores[False] + self.scores[True]
        if not scores:
            return None
        number, ahead = clearest(scores)
        return number if ahead >= CLEAR[self.side] else None
