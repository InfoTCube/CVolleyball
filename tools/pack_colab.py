"""Pack the labelled frames for tools/train_colab.ipynb: python tools/pack_colab.py

Adds a motion image per frame (what changed since 1/30 s earlier), so the ball's movement can be
used in training. Needs the original videos in data/videos or tests.
"""
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2

from pick_frames import DATA, ROOT, read_chunk

SIZE = (1280, 720)  # what training uses anyway, and a much smaller upload
SKIP = {"bielsko_0000000_000"}  # mascot's head labelled as a ball


def motion(frame, other):
    """Brightness change between two frames, amplified. Works because the cameras are fixed."""
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (frame, other)]
    return cv2.convertScaleAbs(cv2.absdiff(*gray), alpha=3)


def pack_chunk(item):
    (stem, start), wanted = item
    video = next(p for p in (ROOT / "data/videos" / f"{stem}.mp4", ROOT / "tests" / f"{stem}.mp4") if p.exists())
    cap = cv2.VideoCapture(str(video))
    gap = max(1, round(cap.get(cv2.CAP_PROP_FPS) / 30))
    cap.release()
    other = {i: i - gap if i >= gap else i + gap for i in wanted}
    needed = set(other) | set(other.values())
    frames = {i: cv2.resize(f, SIZE, interpolation=cv2.INTER_AREA) for i, f in read_chunk(video, start) if i in needed}
    files = []
    for i, path in wanted.items():
        split, name = path.parent.name, path.stem
        for folder, image in (("images", frames[i]), ("motion", motion(frames[i], frames.get(other[i], frames[i])))):
            data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
            files.append((f"{folder}/{split}/{name}.jpg", data))
        files.append((f"labels/{split}/{name}.txt", (DATA / "labels" / split / f"{name}.txt").read_bytes()))
    return files


if __name__ == "__main__":
    chunks = defaultdict(dict)
    for path in DATA.glob("images/*/*.jpg"):
        if path.stem not in SKIP:
            stem, start, i = path.stem.rsplit("_", 2)
            chunks[stem, int(start)][int(i)] = path
    output = DATA / "colab_ball.zip"
    with zipfile.ZipFile(output, "w") as archive, ThreadPoolExecutor(3) as pool:
        archive.write(DATA / "data.yaml", "data.yaml")
        archive.write(ROOT / "models/yolo11n-volleyball.pt", "ball.pt")
        for files in pool.map(pack_chunk, chunks.items()):
            for name, data in files:
                archive.writestr(name, data)
    print(f"{sum(map(len, chunks.values()))} frames in {output} ({output.stat().st_size / 1e6:.0f} MB)")
