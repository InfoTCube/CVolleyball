"""Reads the number on the back of a shirt from a few pictures of the same player."""
from pathlib import Path

import cv2
import numpy as np

from models import onnxruntime

MODELS = Path(__file__).parents[1] / "models"
UPPER = 0.65  # share of a player's height that is cut out: from the head to the waist
CLEAR = 1.5  # how far ahead of the next best a number must be; tuned on 17 hand-checked players
WIDTHS = (0.38, 0.5, 0.62)  # where to look across the back


class NumberReader:
    """Two readers, a text reader (PaddleOCR, Apache 2.0) and one trained on made-up shirts, must agree."""

    def __init__(self):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2  # leaves the rest to the tracker
        self.text, self.shirt = (onnxruntime.InferenceSession(str(MODELS / name), options, providers=["CPUExecutionProvider"])
                                 for name in ("ppocr_v3_rec.onnx", "shirt_numbers.onnx"))
        letters = self.text.get_modelmeta().custom_metadata_map["character"].splitlines()
        self.classes = [0] + [letters.index(str(digit)) + 1 for digit in range(10)]  # 0 is "nothing here"

    def scores(self, picture):
        """How well each of 1..99 fits. picture: the upper body, blue first."""
        return np.log(self.as_text(picture) + 0.05) + np.log(self.as_shirt(picture) + 0.05)

    def as_text(self, picture):
        """How well each of 1..99 fits."""
        x = windows(picture, (0.22, 0.27, 0.32, 0.37, 0.42), (0.12, 0.16), 1.6, (80, 48))
        output = self.text.run(None, {self.text.get_inputs()[0].name: (x / 255 - 0.5) / 0.5})[0]
        steps = output[:, :, self.classes].transpose(1, 2, 0)  # time, class, window
        return np.array([fit(steps, [int(digit) for digit in str(number)]).max() for number in range(1, 100)])

    def as_shirt(self, picture):
        x = windows(picture, (0.25, 0.31, 0.37, 0.43), (0.24, 0.32), 1, (64, 64))[:, ::-1]
        return np.sort(self.shirt.run(None, {"x": x})[0], axis=0)[-4:].mean(axis=0)[1:]


def clearest(scores):
    """(the best number, how far ahead it is) after these pictures: many poor ones can add up to a clear one."""
    score = np.sum(scores, axis=0) / np.sqrt(len(scores))
    best = int(np.argmax(score)) + 1
    # A window that cuts off half of 17 shows a 7, which is no reason to doubt the 17
    return best, score[best - 1] - max(score[n - 1] for n in range(1, 100) if n != best and str(n) not in str(best))


class Follower:
    """Follows one player back and forth from a touch and adds up what is read on their shirt."""

    def __init__(self, reader, receiver):
        self.reader, self.receiver = reader, receiver  # receiver: a future of the box at the touch
        self.start, self.before = None, []
        self.seen = -np.inf  # time of the last picture
        self.ends = {}  # after the touch or not: [box, speed, pictures without them], or None once lost
        self.scores = {False: [], True: []}
        self.number = None

    def last(self, later):
        end = self.ends.setdefault(later, [self.start, np.zeros(2), 0])
        return end and end[0]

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
        sides = [clearest(scores) for scores in self.scores.values() if scores]
        number, ahead = clearest(self.scores[False] + self.scores[True])
        # Two numbers mean it went over to somebody else on the way
        mixed = len(sides) == 2 and sides[0][0] != sides[1][0] and min(sides[0][1], sides[1][1]) > 0.7
        self.number = number if ahead >= CLEAR and not mixed else None


def windows(picture, heights, sizes, wide, shape):
    """Every place where the number may be, as a batch for a model. Shares are of the player's height."""
    height, width = picture.shape[:2]
    tall, cuts = height / UPPER, []
    for down in heights:
        for size in sizes:
            for across in WIDTHS:
                h, w, x, y = size * tall / 2, size * tall * wide / 2, across * width, down * tall
                cut = picture[int(max(y - h, 0)):int(y + h), int(max(x - w, 0)):int(x + w)]
                if min(cut.shape[:2]) < 8:
                    cut = np.zeros((8, 8, 3), np.uint8)
                shrinks = shape[0] == shape[1] and cut.shape[0] > shape[1]
                cuts.append(cv2.resize(cut, shape, interpolation=cv2.INTER_AREA if shrinks else cv2.INTER_CUBIC))
    return np.stack(cuts).transpose(0, 3, 1, 2).astype(np.float32)


def fit(steps, digits):
    """The probability of these digits in each window (CTC). steps: [time, nothing or a digit, window]."""
    path = [0]
    for digit in digits:
        path += [digit + 1, 0]
    now = np.zeros((len(path), steps.shape[2]))
    now[:2] = steps[0, path[:2]]
    for step in steps[1:]:
        before, now = now, now.copy()
        now[1:] += before[:-1]
        for i in range(2, len(path)):
            if path[i] and path[i] != path[i - 2]:
                now[i] += before[i - 2]
        now *= step[path]
    return now[-1] + now[-2]
