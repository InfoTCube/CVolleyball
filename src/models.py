"""Loads the models, on the graphics chip if there is a good enough one (Windows only), else on the processor."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
from ultralytics import YOLO

try:
    import onnxruntime
except ImportError:  # only installed on Windows
    onnxruntime = None

MODEL_SIZE = (384, 640)  # height, width; 16:9-ish so no compute is wasted on padding
SLOW = 0.035  # seconds; a graphics chip slower than this per picture is no better than the processor

CHIP = Lock()  # the driver crashes when two threads use the graphics chip at once

HELPER = Path(__file__).parents[1] / "models" / "vballnet.onnx"
HELPER_FRAMES = 9  # it looks at this many at once
HELPER_SIZE = (768, 432)  # width, height
HELPER_SURE = 0.5
HELPER_BALLS = 3  # at most this many in one picture
SHRINKING = ThreadPoolExecutor(4)  # one after another takes 25 ms longer


def on_graphics_chip(path, shape):
    """A function that runs this .onnx model there, or None."""
    if onnxruntime is None or "DmlExecutionProvider" not in onnxruntime.get_available_providers():
        return None
    options = onnxruntime.SessionOptions()
    options.enable_mem_pattern = False  # required there
    options.log_severity_level = 3
    try:
        session = onnxruntime.InferenceSession(str(path), options, providers=["DmlExecutionProvider"])
        name = session.get_inputs()[0].name

        def run(x):
            with CHIP:
                return session.run(None, {name: x})[0]

        run(np.zeros(shape, np.float32))  # compile now, not on frame 1
    except Exception as error:  # no usable chip or driver
        print(f"The graphics chip can't run {Path(path).name}, so the processor does: {error}")
        return None
    return run


def newer(made, pt):
    return made.exists() and made.stat().st_mtime >= pt.stat().st_mtime


def load_model(path):
    """Load a .pt model, converting it on first use or after retraining."""
    pt = Path(path)
    if onnxruntime is not None:
        onnx = pt.with_suffix(".onnx")
        if not newer(onnx, pt):
            YOLO(path).export(format="onnx", imgsz=MODEL_SIZE, simplify=False)
        blank = np.zeros((1, 3, *MODEL_SIZE), np.float32)
        run = on_graphics_chip(onnx, blank.shape)
        if run:
            times = []
            for _ in range(7):
                start = perf_counter()
                run(blank)
                times.append(perf_counter() - start)
            if min(times) < SLOW:  # not the usual time: it may be busy with something else right now
                return lambda image, conf=0.25, **_: detect(run, image, conf)
    exported = pt.with_name(pt.stem + "_openvino_model")
    if not newer(exported / "metadata.yaml", pt):
        YOLO(path).export(format="openvino", imgsz=MODEL_SIZE)
    model = YOLO(str(exported), task="detect")
    model(np.zeros((*MODEL_SIZE, 3), np.uint8), imgsz=MODEL_SIZE, verbose=False)  # compile now, not on frame 1
    return model


def detect(run, image, conf):
    """What YOLO(...)(image) gives, for the first class only."""
    height, width = image.shape[:2]
    scale = min(MODEL_SIZE[0] / height, MODEL_SIZE[1] / width)
    w, h = round(width * scale), round(height * scale)
    left, top = (MODEL_SIZE[1] - w) // 2, (MODEL_SIZE[0] - h) // 2
    padded = np.full((*MODEL_SIZE, 3), 114, np.uint8)
    padded[top:top + h, left:left + w] = cv2.resize(image, (w, h))
    found = run(cv2.dnn.blobFromImage(padded, 1 / 255, swapRB=True))[0].T  # x, y, w, h, a score for each class
    found = found[(found[:, 4] >= conf) & (found[:, 4] == found[:, 4:].max(1))]
    corners = found[:, :2] - found[:, 2:4] / 2
    keep = np.array(cv2.dnn.NMSBoxes(np.c_[corners, found[:, 2:4]].tolist(), found[:, 4].tolist(), conf, 0.7), int)
    boxes = (np.c_[corners, corners + found[:, 2:4]][keep] - [left, top, left, top]) / scale
    return [SimpleNamespace(boxes=SimpleNamespace(xyxy=boxes.clip(0, [width, height] * 2), conf=found[keep, 4]))]


def load_helper():
    """VballNet by Alexander Sigatchov (models/vballnet.LICENSE), or None: it is too slow for the processor.

    It gives the balls in each of 9 pictures in a row, as [(x, y, radius, confidence), ...] in px. Seeing how
    things move, it finds balls that a single picture hides, but less exactly.
    """
    run = on_graphics_chip(HELPER, (1, HELPER_FRAMES, *HELPER_SIZE[::-1]))
    return run and (lambda images: find_moving_balls(run, images))


def find_moving_balls(run, images):
    small = list(SHRINKING.map(lambda image: cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), HELPER_SIZE, interpolation=cv2.INTER_AREA), images))
    small += small[-1:] * (HELPER_FRAMES - len(small))
    grids = run(np.stack(small)[None].astype(np.float32) / 255)[0]
    height, width = images[0].shape[:2]
    rows, columns = grids.shape[1:]
    balls = []
    for sure, right, down, radius in grids.reshape(HELPER_FRAMES, 4, rows, columns)[:len(images)]:
        sure, here = sure.copy(), []
        for _ in range(HELPER_BALLS):
            row, column = np.unravel_index(sure.argmax(), sure.shape)
            if sure[row, column] < HELPER_SURE:
                break
            here.append((float(column + right[row, column]) * width / columns, float(row + down[row, column]) * height / rows,
                         float(radius[row, column]) * width, float(sure[row, column])))
            sure[max(row - 1, 0):row + 2, max(column - 1, 0):column + 2] = 0  # the same ball
        balls.append(here)
    return balls
