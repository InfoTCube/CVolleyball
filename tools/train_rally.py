"""Learn models/rally.json from all clips marked with label.py: python tools/train_rally.py [--fresh]

Runs the tracker on each marked clip once and keeps what it measured in data/rally; --fresh does
that again (needed after changing the ball model or anything measured in ball_tracking.py).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from label import load_touches
from rally import KINDS, SETTINGS, Rally
from score_touches import marked_clips, match

MEASURED = ROOT / "data" / "rally"
SMOOTHING = 0.005  # keeps the weights small, so a few odd touches don't decide much
# What normally follows what, counted as this many extra examples
USUAL_ORDER = {
    "serve": {"reception": 6, "floor": 1, "other": 1}, "reception": {"set": 5, "bump": 1, "attack": 0.5},
    "bump": {"set": 4, "bump": 2, "attack": 1}, "set": {"attack": 6, "bump": 0.4},
    "attack": {"bump": 3, "block": 2, "floor": 2}, "block": {"bump": 2, "floor": 2},
    "floor": {"serve": 3, "floor": 3}, "other": {"serve": 1, "bump": 1, "floor": 1}}


def measure(clip):
    from ball_tracking import BallTracker, court_file, read_frames
    tracker = BallTracker()
    tracker.rally.add = tracker.rally.touches.append  # only collect: the saved settings may be for other features
    tracker.court_corners = json.loads(court_file(clip).read_text())
    for frame in read_frames(cv2.VideoCapture(str(clip))):
        tracker.process_frame(frame)
    tracker.finish()
    MEASURED.mkdir(parents=True, exist_ok=True)
    (MEASURED / f"{clip.stem}.json").write_text(json.dumps(tracker.rally.touches))


def learn(clips):
    """Settings from [(possible touches, marks), ...]."""
    features, kinds = [], []
    order = np.full((len(KINDS), len(KINDS)), 0.15)
    for kind, following in USUAL_ORDER.items():
        for other, count in following.items():
            order[KINDS.index(kind), KINDS.index(other)] += count
    gaps = {}
    for touches, marks in clips:
        real = {b: a for a, b in match(list(marks), [t["frame"] for t in touches]).items()}
        for touch in touches:
            features.append(touch["features"])
            kinds.append(KINDS.index(marks[real[touch["frame"]]][0] or "other") if touch["frame"] in real else 0)
        frames = sorted(marks)
        for a, b in zip(frames, frames[1:]):
            if marks[a][0] and marks[b][0]:
                pair = KINDS.index(marks[a][0]), KINDS.index(marks[b][0])
                order[pair] += 1
                gaps.setdefault(pair, []).append(np.log(b - a))
    features, kinds = np.array(features), np.array(kinds)
    mean, spread = features.mean(0), features.std(0) + 1e-6

    x = torch.tensor(np.c_[(features - mean) / spread, np.ones(len(features))], dtype=torch.float64)
    y = torch.tensor(kinds)
    weights = torch.zeros(x.shape[1], len(KINDS), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights], max_iter=80, line_search_fn="strong_wolfe")

    def step():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(x @ weights, y) + SMOOTHING * (weights[:-1] ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(step)
    order[:, 0] = 0
    gap_mean, gap_spread = np.full_like(order, 3.4), np.full_like(order, 0.8)  # about 30 frames
    for pair, values in gaps.items():
        if len(values) >= 4:
            gap_mean[pair], gap_spread[pair] = np.mean(values), max(np.std(values), 0.3)
    usual = np.log((np.bincount(kinds, minlength=len(KINDS)) + 2) / (len(kinds) + 2 * len(KINDS)))
    settings = {"mean": mean, "spread": spread, "weights": weights.detach().numpy(), "usual": usual,
                "order": np.log(np.maximum(order / order.sum(1, keepdims=True), 1e-9)),
                "gap_mean": gap_mean, "gap_spread": gap_spread}
    return {name: np.round(value, 4).tolist() for name, value in settings.items()}


def score(settings, touches, marks):
    rally = Rally(settings)
    for touch in touches:
        rally.add(touch)
    story = {touch["frame"]: (kind, team) for touch, kind, team in rally.story()}
    pairs = match(list(marks), list(story))
    sided = [a for a in pairs if marks[a][1]]
    return np.array([len(pairs), len(marks), len(story) - len(pairs), sum(marks[a][0] == story[b][0] for a, b in pairs.items()),
                     sum(marks[a][1] == story[pairs[a]][1] for a in sided), len(sided)])


if __name__ == "__main__":
    torch.set_num_threads(4)
    clips = {}
    for clip in marked_clips():
        if "--fresh" in sys.argv or not (MEASURED / f"{clip.stem}.json").exists():
            print(f"Measuring {clip.name}", flush=True)
            measure(clip)
        clips[clip.stem] = json.loads((MEASURED / f"{clip.stem}.json").read_text()), load_touches(clip.with_suffix(".touches.json"))
    total = 0
    for name, (touches, marks) in clips.items():
        result = score(learn([other for key, other in clips.items() if key != name]), touches, marks)
        total += result
        print("{}: found {} of {}, {} false, {} right types, {} of {} right sides".format(name, *result))
    print("TOTAL, each clip judged without learning from it: found {} of {}, {} false, {} right types, {} of {} right sides".format(*total))
    SETTINGS.write_text(json.dumps(learn(list(clips.values()))))
    print(f"Saved {SETTINGS}")
