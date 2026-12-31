"""Reads the number on a shirt, front or back, from a few pictures of the same player."""
from pathlib import Path

import cv2
import numpy as np

from models import onnxruntime

MODELS = Path(__file__).parents[1] / "models"
CLEAR = {"near": 3, "far": 5}  # how far ahead of the next best a number must be, by the side of the net; tuned on marked players
ENOUGH = 4, 2  # pictures, and how far above CLEAR, to stop reading: more only slows down the ball model


class NumberReader:
    """PARSeq tiny (Apache 2.0), trained on made-up shirts behind a net and on marked players."""

    def __init__(self):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2  # leaves the rest to the tracker
        self.model = onnxruntime.InferenceSession(str(MODELS / "shirt_numbers.onnx"), options, providers=["CPUExecutionProvider"])

    def cut(self, image, box):
        """What to read of the player in this box: a square around the chest or back, 0.38 of their height."""
        left, top, right, bottom = box
        tall = bottom - top
        x, y, half = (left + right) / 2, top + 0.31 * tall, 0.19 * tall
        return image[int(max(y - half, 0)):int(max(y + half, 0)), int(max(x - half, 0)):int(max(x + half, 0))]

    def scores(self, picture):
        """How well each of 1..99 fits; none does if there is no number."""
        x = cv2.resize(picture, (128, 128), interpolation=cv2.INTER_CUBIC)[:, :, ::-1].transpose(2, 0, 1)[None]
        return np.log(self.model.run(None, {"x": x.astype(np.float32)})[0][0, 1:] + 0.01)


def clearest(scores):
    """(the best number, how far ahead it is) after these pictures: many poor ones can add up to a clear one."""
    score = np.sum(scores, axis=0) / np.sqrt(len(scores))
    best = int(np.argmax(score)) + 1
    # A picture that cuts off half of 17 shows a 7, which is no reason to doubt the 17
    return best, score[best - 1] - max(score[n - 1] for n in range(1, 100) if n != best and str(n) not in str(best))


class Follower:
    """Follows one player back and forth from a touch and adds up what is read on their shirt."""

    def __init__(self, reader, receiver, track=None, clear=CLEAR["near"]):
        self.reader, self.receiver, self.clear = reader, receiver, clear  # receiver: a future of the box at the touch
        self.track = {} if track is None else track  # their box in the pictures around it, by the time from the touch; filled later
        self.start, self.before = None, []
        self.seen = -np.inf  # time of the last picture
        self.ends = {}  # after the touch or not: [box, speed, pictures without them], or None once lost
        self.scores = {False: [], True: []}
        self.number = None
        self.done = False  # sure enough of it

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

    def read(self, later, shirt):
        self.scores[later].append(self.reader.scores(shirt))
        self.number = self.guess()
        scores = self.scores[False] + self.scores[True]
        self.done = len(scores) >= ENOUGH[0] and clearest(scores)[1] >= self.clear + ENOUGH[1]

    def guess(self):
        """Their number, or None if it is not clear."""
        scores = self.scores[False] + self.scores[True]
        if not scores:
            return None
        number, ahead = clearest(scores)
        return number if ahead >= self.clear else None
