"""Reads the number on the back of a shirt from a few pictures of the same player."""
from pathlib import Path

import cv2
import numpy as np

from models import onnxruntime

MODELS = Path(__file__).parents[1] / "models"
UPPER = 0.65  # share of a player's height that is cut out: from the head to the waist
CLEAR = 1.0  # how far ahead of the next best a number must be; clear ones were all right in 15 hand-checked players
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

    def read(self, pictures):
        """The number, or None if it is not clear. pictures: the upper body in each, blue first."""
        if not pictures:
            return None
        score = np.mean([np.log(self.as_text(picture) + 0.01) + np.log(self.as_shirt(picture) + 0.02) for picture in pictures], axis=0)
        best = int(np.argmax(score)) + 1
        # A window that cuts off half of 17 shows a 7, which is no reason to doubt the 17
        others = [score[number - 1] for number in range(1, 100) if number != best and str(number) not in str(best)]
        return best if score[best - 1] - max(others) >= CLEAR else None

    def as_text(self, picture):
        """How well each of 1..99 fits."""
        x = windows(picture, (0.22, 0.27, 0.32, 0.37, 0.42), (0.12, 0.16), 1.6, (80, 48))
        output = self.text.run(None, {self.text.get_inputs()[0].name: (x / 255 - 0.5) / 0.5})[0]
        steps = output[:, :, self.classes].transpose(1, 2, 0)  # time, class, window
        return np.array([fit(steps, [int(digit) for digit in str(number)]).max() for number in range(1, 100)])

    def as_shirt(self, picture):
        x = windows(picture, (0.25, 0.31, 0.37, 0.43), (0.24, 0.32), 1, (64, 64))[:, ::-1]
        return np.sort(self.shirt.run(None, {"x": x})[0], axis=0)[-4:].mean(axis=0)[1:]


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
