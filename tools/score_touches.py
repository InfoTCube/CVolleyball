"""Score the touch counter against clips marked with label.py: python tools/score_touches.py [clip.mp4 ...]"""
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ball_tracking import BallTracker, read_frames

TOLERANCE = 5  # frames


def match(real, counted):
    """Pair each real touch with at most one counted touch, closest first."""
    pairs = {}
    for distance, a, b in sorted((abs(a - b), a, b) for a in real for b in counted):
        if distance <= TOLERANCE and a not in pairs and b not in pairs.values():
            pairs[a] = b
    return pairs


if __name__ == "__main__":
    clips = [Path(p) for p in sys.argv[1:]] or [p.with_suffix("").with_suffix(".mp4") for p in sorted((ROOT / "tests").glob("*.touches.json"))]
    found = total = false = 0
    for clip in clips:
        real = json.loads(clip.with_suffix(".touches.json").read_text())
        tracker = BallTracker()
        for frame in read_frames(cv2.VideoCapture(str(clip))):
            tracker.process_frame(frame)
        pairs = match(real, tracker.touches)
        extra = sorted(set(tracker.touches) - set(pairs.values()))
        print(f"{clip.name}: found {len(pairs)} of {len(real)}, missed {sorted(set(real) - set(pairs))}, false {extra}")
        found, total, false = found + len(pairs), total + len(real), false + len(extra)
    print(f"TOTAL: found {found} of {total}, {false} false alarms")
