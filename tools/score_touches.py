"""Score the touch counter against clips marked with label.py: python tools/score_touches.py [clip.mp4 ...]"""
import json
import sys
from functools import cache
from pathlib import Path

import cv2

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ball_tracking import BallTracker, court_file
from label import load_touches
from reception import POSITIVE

TOLERANCE = 5  # frames
GRADES = "#+!-/="


def marked_clips():
    return [p.with_suffix("").with_suffix(".mp4") for folder in ("tests", "data/clips")
            for p in sorted((ROOT / folder).glob("*.touches.json"))]


def match(real, counted):
    """Pair real and counted touches in order: as many as possible, then as close as possible."""
    @cache
    def best(i, j):
        if i == len(real) or j == len(counted):
            return 0, 0, ()
        options = [best(i + 1, j), best(i, j + 1)]
        distance = abs(real[i] - counted[j])
        if distance <= TOLERANCE:
            pairs, closeness, rest = best(i + 1, j + 1)
            options.append((pairs + 1, closeness - distance, ((real[i], counted[j]), *rest)))
        return max(options)

    real, counted = sorted(real), sorted(counted)
    return dict(best(0, 0)[2])


if __name__ == "__main__":
    clips = [Path(p) for p in sys.argv[1:]] or marked_clips()
    found = total = false = right = typed = same_side = sided = 0
    graded = []  # (your grade, the program's, whether it was sure)
    for clip in clips:
        real = load_touches(clip.with_suffix(".touches.json"))
        tracker = BallTracker()
        if court_file(clip).exists():
            tracker.court_corners = json.loads(court_file(clip).read_text())
        for frame in tracker.watch(cv2.VideoCapture(str(clip))):
            tracker.process_frame(frame)
        tracker.finish()
        pairs = match(real, tracker.touches)
        extra = sorted(set(tracker.touches) - set(pairs.values()))
        print(f"{clip.name}: found {len(pairs)} of {len(real)}, missed {sorted(set(real) - set(pairs))}, false {extra}")
        kinds = dict(zip(tracker.touches, (kind for kind, _ in tracker.contacts)))
        sides = dict(zip(tracker.touches, tracker.teams))
        for a, b in sorted(pairs.items()):
            kind, side = real[a]
            if kind:
                typed += 1
                right += kind == kinds[b]
                if kind != kinds[b]:
                    print(f"  frame {a}: {kind}, but called {kinds[b]}")
            if side:
                sided += 1
                same_side += side == sides[b]
                if side != sides[b]:
                    print(f"  frame {a}: {side} side, but called {sides[b]}")
        marks = clip.with_suffix(".receptions.json")
        yours = json.loads(marks.read_text()) if marks.exists() else {}
        for a, (kind, _) in sorted(real.items()):
            if kind == "reception":
                team, result = tracker.receptions.get(pairs.get(a), (None, None))
                mark, metres, _, sure = result.result() if result else ("not found", None, None, True)
                print(f"  reception {a}: {mark}" + "?" * (not sure) + (f" {metres:.1f} m" if metres is not None else "")
                      + (f", yours {yours[str(a)]}" if str(a) in yours else ""))
                if str(a) in yours:
                    graded.append((yours[str(a)], mark, sure))
        found, total, false = found + len(pairs), total + len(real), false + len(extra)
    print(f"TOTAL: found {found} of {total}, {false} false alarms")
    if typed:
        print(f"TYPES: {right} of {typed} found touches named correctly")
    if sided:
        print(f"SIDES: {same_side} of {sided} found touches on the right side")
    if graded:
        for name, wanted in ("GRADES", True), ("UNSURE", False):
            known = [(a, b) for a, b, sure in graded if b in GRADES and sure == wanted]
            print(f"{name}: {sum(a == b for a, b in known)} of {len(known)} the same as yours, "
                  f"{sum((a in POSITIVE) == (b in POSITIVE) for a, b in known)} agree on positive or not")
