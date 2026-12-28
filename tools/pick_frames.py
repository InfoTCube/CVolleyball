"""Pick the frames most worth labelling: missed, uncertain and suspicious ball detections.

python tools/pick_frames.py match1.mp4 match2.mp4 --count 800
Then label them with: python tools/label.py frames
Running it again adds frames from parts of the videos not used yet.
"""
import argparse
import random
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ball_tracking import BallTracker

DATA = ROOT / "data" / "ball"  # data/ is gitignored
CHUNK = 150  # frames tracked in a row
MIN_GAP = 5  # frames between picks, so they are not near-duplicates
PATTERN = ["missed", "unsure", "missed", "suspicious", "missed", "random"]


def read_chunk(video, start):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for i in range(CHUNK):
        ok, frame = cap.read()
        if not ok:
            break
        yield i, frame
    cap.release()


def classify(confidences, out):
    """Group frame indexes by why they are worth labelling. Confidence is None if nothing was found."""
    groups = {"missed": [], "unsure": [], "suspicious": [], "random": []}
    found = {i for i, c in enumerate(confidences) if c is not None}
    for i, confidence in enumerate(confidences):
        near = lambda distance: any(j in found for j in range(i - distance, i + distance + 1) if j != i)
        if confidence is None:
            lost = found & set(range(i - 10, i)) and found & set(range(i + 1, i + 11))  # seen before and after
            groups["missed" if lost and not out[i] else "random"].append(i)
        elif not near(2):
            groups["suspicious"].append(i)  # a lone detection is often a shoe or a shirt
        elif confidence < 0.5:
            groups["unsure"].append(i)
        else:
            groups["random"].append(i)
    return groups


def choose(groups, limit, rng):
    """Take turns between the groups, with at most 2 random frames."""
    groups = {name: rng.sample(items, len(items)) for name, items in groups.items()}
    groups["random"] = groups["random"][:2]
    picked = {}
    while any(groups.values()):
        for name in PATTERN:
            while groups[name] and len(picked) < limit:
                i = groups[name].pop()
                if all(abs(i - j) >= MIN_GAP for j in picked):
                    picked[i] = name
                    break
        if len(picked) >= limit:
            break
    return picked


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--count", type=int, default=800)
    args = parser.parse_args()

    chunks = []
    for video in args.videos:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            sys.exit(f"Cannot open {video}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        chunks += [(video, start) for start in range(0, total, CHUNK)]
        cap.release()
    rng = random.Random(0)
    rng.shuffle(chunks)
    per_chunk = max(10, -(-args.count // len(chunks)))

    todo = DATA / "todo"
    todo.mkdir(parents=True, exist_ok=True)
    (DATA / "data.yaml").write_text("train: images/train\nval: images/val\nnames: [ball]\n")
    tracker, saved = BallTracker(), dict.fromkeys(PATTERN, 0)

    for video, start in chunks:
        if sum(saved.values()) >= args.count:
            break
        prefix = f"{video.stem}_{start:07d}"
        if any(DATA.rglob(f"{glob_safe(prefix)}_*.jpg")):
            continue
        tracker.reset_tracking()
        detections, out = [], []
        for _, frame in read_chunk(video, start):
            detections.append(tracker.detect_ball_in_frame(frame))
            tracker.update_tracking(detections[-1])
            out.append(tracker.out_of_frame is not None)

        picked = choose(classify([d.get("confidence") for d in detections], out),
                        min(per_chunk, args.count - sum(saved.values())), rng)
        for i, frame in read_chunk(video, start):  # decode again rather than hold ~1 GB of frames
            if i not in picked:
                continue
            path = todo / f"{prefix}_{i:03d}.jpg"
            # not cv2.imwrite: it can fail on non-ASCII paths on Windows
            path.write_bytes(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
            if detections[i]["is_detected"]:
                x1, y1, x2, y2 = detections[i]["bbox"]
                path.with_suffix(".txt").write_text(f"{x1} {y1} {x2} {y2}")
            saved[picked[i]] += 1
        print(f"{sum(saved.values())}/{args.count}", end="\r", flush=True)

    print(f"Saved {sum(saved.values())} frames to {todo}: {saved}")
    if sum(saved.values()) < args.count:
        print("Ran out of footage; add more videos to get more frames.")


def glob_safe(text):
    return "".join(f"[{c}]" if c in "[]*?" else c for c in text)


if __name__ == "__main__":
    main()
