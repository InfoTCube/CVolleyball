"""Label ball boxes, or mark the real touches or the court in a clip.

python tools/label.py frames            boxes for the frames from pick_frames.py
python tools/label.py touches clip.mp4  touches, their types and sides, saved to clip.touches.json
python tools/label.py court clip.mp4    the 4 court corners, saved to clip.court.json
python tools/label.py receptions        grades for the receptions in all marked clips, saved to clip.receptions.json
python tools/label.py receptions a.mp4 b.mp4    the same for new clips: accept or correct the program's own grades
python tools/label.py numbers           shirt numbers of the players in data/far (clips, cleaned pictures and guesses.json), saved there
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

DATA = Path(__file__).parents[1] / "data" / "ball"
WINDOW = "Label"
TYPES = ["serve", "reception", "bump", "set", "attack", "block", "floor", "other"]  # keys 1 to 8
GRADES = ["# perfect", "+ positive: a quick attack is possible", "! neutral: only high sets",
          "- poor: emergency set", "/ over the net", "= point lost"]  # keys 1 to 6


def text(image, line):
    cv2.rectangle(image, (0, image.shape[0] - 45), (image.shape[1], image.shape[0]), (0, 0, 0), -1)
    cv2.putText(image, line, (10, image.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)


def yolo_line(box, width, height):
    x1, y1, x2, y2 = box
    return f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}\n"


def split_of(name):
    """Whole chunks go to train or val, so val never holds near-copies of training frames."""
    return "val" if int(name.split("_")[-2]) // 150 % 5 == 4 else "train"


def save(image_path, boxes, width, height):
    split = split_of(image_path.stem)
    images, labels = DATA / "images" / split, DATA / "labels" / split
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    label = labels / f"{image_path.stem}.txt"
    label.write_text("".join(yolo_line(box, width, height) for box in boxes))  # empty = no ball
    return image_path.rename(images / image_path.name), label


def draw_box(image, x, y):
    """Zoom in around the click and let the user drag the box."""
    size, zoom = 160, 5
    x0 = min(max(x - size // 2, 0), image.shape[1] - size)
    y0 = min(max(y - size // 2, 0), image.shape[0] - size)
    crop = cv2.resize(image[y0:y0 + size, x0:x0 + size], None, fx=zoom, fy=zoom)
    window = "Drag a box, SPACE = ok, C = cancel"
    bx, by, bw, bh = cv2.selectROI(window, crop, showCrosshair=False)
    try:
        cv2.destroyWindow(window)
    except cv2.error:
        pass  # the user already closed it
    if not bw or not bh:
        return None
    return [x0 + bx / zoom, y0 + by / zoom, x0 + (bx + bw) / zoom, y0 + (by + bh) / zoom]


def play_around(path):
    """The moments before and after a frame: a ball is easiest to spot by its movement."""
    name, start, number = path.stem.rsplit("_", 2)
    frame = int(start) + int(number)
    cap = cv2.VideoCapture(str(DATA.parent / "videos" / f"{name}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(frame - 12, 0))
    for i in range(max(frame - 12, 0), frame + 13):
        ok, view = cap.read()
        if not ok:
            return
        text(view, "THIS FRAME" if i == frame else f"{i - frame:+d}")
        cv2.imshow(WINDOW, view)
        cv2.waitKey(700 if i == frame else 70)


def label_frames():
    todo = sorted((DATA / "todo").glob("*.jpg"))
    if not todo:
        print("Nothing to label. Run tools/pick_frames.py first.")
        return
    clicks, done, index = [], [], 0
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, lambda e, x, y, *_: clicks.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
    while index < len(todo):
        path = todo[index]
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        height, width = image.shape[:2]
        guess = path.with_suffix(".txt")
        boxes = [[float(v) for v in guess.read_text().split()]] if guess.exists() else []
        clicks.clear()
        while True:
            view = image.copy()
            for box in boxes:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(view, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 255, 0), 2)
            text(view, f"{index + 1}/{len(todo)}  SPACE = {'save' if boxes else '(click a ball first)'}   "
                       "click = add box   X = clear   N = no ball   P = play   Z = undo   Esc = quit")
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(20) & 0xFF
            if clicks:
                box = draw_box(image, *clicks[-1])
                boxes += [box] if box else []
                clicks.clear()
            elif (key == ord(" ") and boxes) or key == ord("n"):
                done.append((path, *save(path, boxes if key == ord(" ") else [], width, height)))
                index += 1
                break
            elif key == ord("x"):
                boxes = []
            elif key == ord("p"):
                play_around(path)
            elif key == ord("z") and done:
                original, moved, label = done.pop()
                moved.rename(original)
                label.unlink()
                index -= 1
                break
            elif key == 27:
                return


def load_touches(path):
    """{frame: [type, side]}; None for what older files don't have."""
    marks = json.loads(path.read_text())
    if isinstance(marks, list):
        marks = dict.fromkeys(marks)
    return {int(frame): mark if isinstance(mark, list) else [mark, None] for frame, mark in marks.items()}


def label_touches(video):
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or total < 1:
        raise SystemExit(f"Cannot open {video}")
    output = video.with_suffix(".touches.json")
    touches = load_touches(output) if output.exists() else {}
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    index, shown, frame = 0, -1, None
    while True:
        if index != shown:
            if index != shown + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, new = cap.read()
            if ok:
                frame = new
            shown = index
        view = frame.copy()
        text(view, f"{index}/{total - 1}  touches: {len(touches)}  D/A = next/back  E/Q = 10 frames  N = next touch  "
                   "W/S = far/near side  "
                   "SPACE = remove  Esc = quit")
        for i, kind in enumerate(TYPES):
            chosen = index in touches and touches[index][0] == kind
            cv2.putText(view, f"{i + 1} {kind}", (30, 60 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                        (0, 0, 255) if chosen else (0, 255, 255), 3)
        for i, (key_name, side) in enumerate((("W", "far"), ("S", "near"))):
            chosen = index in touches and touches[index][1] == side
            cv2.putText(view, f"{key_name} {side} side", (30, 450 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                        (0, 0, 255) if chosen else (0, 255, 255), 3)
        if index in touches:
            cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), (0, 0, 255), 20)
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(0) & 0xFF
        step = {ord("d"): 1, ord("a"): -1, ord("e"): 10, ord("q"): -10}.get(key, 0)
        index = min(max(index + step, 0), total - 1)
        if key == ord("n"):
            index = min((frame for frame in touches if frame > index), default=index)
        elif key == ord(" ") or 0 <= key - ord("1") < len(TYPES):
            if key == ord(" "):
                touches.pop(index, None)
            else:
                touches[index] = [TYPES[key - ord("1")], touches.get(index, [None, None])[1]]
            output.write_text(json.dumps(dict(sorted(touches.items()))))
        elif key in (ord("w"), ord("s")) and index in touches:
            touches[index][1] = "far" if key == ord("w") else "near"
            output.write_text(json.dumps(dict(sorted(touches.items()))))
        elif key == 27:
            print(f"{len(touches)} touches in {output}")
            return


def program_receptions(clip):
    """[[frame, frame of the next touch, grade or None], ...] by the program, kept in clip.program.json.

    Also where a reception should be after a serve, if none was found, so the missed ones can be marked.
    """
    saved = clip.with_suffix(".program.json")
    if not saved.exists():
        from ball_tracking import BallTracker, court_file
        if not court_file(clip).exists():
            raise SystemExit(f"Mark the court first: python tools/label.py court {clip}")
        print(f"Grading {clip.name}, about as long as the clip itself", flush=True)
        tracker = BallTracker()
        tracker.court_corners = json.loads(court_file(clip).read_text())
        for frame in tracker.watch(cv2.VideoCapture(str(clip))):
            tracker.process_frame(frame)
        tracker.finish()
        kinds = [kind for kind, _ in tracker.contacts]
        saved.write_text(json.dumps([
            [tracker.frame_number(frame + 22), tracker.frame_number(frame + 70), None] if kind == "serve" else
            [tracker.frame_number(frame), tracker.frame_number(min((t for t in tracker.touches if t > frame), default=frame + 45)),
             tracker.receptions[frame][1].result()[0] if frame in tracker.receptions else None]
            for frame, kind, following in zip(tracker.touches, kinds, [*kinds[1:], None])
            if kind == "reception" or kind == "serve" and following != "reception"]))
    return json.loads(saved.read_text())


def ask_number(views):
    """The shirt number typed while the reception plays on, or "" if it can't be told."""
    number = ""
    while True:
        for view in views:
            view = view.copy()
            cv2.putText(view, f"Number of the player who received: {number}_", (30, 420), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 4)
            cv2.putText(view, "type it, then ENTER   (only ENTER = can't tell)", (30, 470), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(33) & 0xFF
            if key in (13, 27):
                return number
            if key == 8:
                number = number[:-1]
            elif chr(key).isdigit() and key < 128 and len(number) < 2:
                number += chr(key)


def label_receptions(clips):
    """Plays each reception in a loop until it is graded.

    In marked clips the program's own grade is never shown, so those stay a fair check.
    """
    todo = [(clip, *reception) for clip in clips for reception in program_receptions(clip)]
    if not clips:
        from score_touches import marked_clips  # slow to load, and only needed here
        for clip in marked_clips():
            touches = load_touches(clip.with_suffix(".touches.json"))
            todo += [(clip, frame, min((f for f in touches if f > frame), default=frame + 45), None)
                     for frame, (kind, _) in sorted(touches.items()) if kind == "reception"]
    grades = {clip: json.loads(clip.with_suffix(".receptions.json").read_text())
              if clip.with_suffix(".receptions.json").exists() else {} for clip, *_ in todo}
    index = next((i for i, (clip, frame, *_) in enumerate(todo) if str(frame) not in grades[clip]), 0)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    while 0 <= index < len(todo):
        clip, frame, after, guess = todo[index]
        cap = cv2.VideoCapture(str(clip))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(frame - 30, 0))
        views = []
        for number in range(max(frame - 30, 0), min(after, frame + 90) + 25):  # a next touch later than that was missed
            ok, view = cap.read()
            if not ok:
                break
            for i, name in enumerate(GRADES):
                chosen = grades[clip].get(str(frame), guess) == name[0]
                cv2.putText(view, f"{i + 1}  {name}", (30, 60 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                            (0, 0, 255) if chosen else (0, 255, 255), 3)
            if number in (frame, after):
                cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), (0, 0, 255), 20)
            text(view, f"{index + 1}/{len(todo)}  {clip.stem}   {'SPACE = accept   ' if guess else ''}1 to 6 = grade   "
                       f"{'X = not a reception   ' if clips else ''}A/D = back/next   Esc = quit")
            if clips:
                state = "saved: " + grades[clip][str(frame)] if str(frame) in grades[clip] else f"program: {guess or 'unsure'}"
                cv2.putText(view, state, (30, 350), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
            views += [view] * (15 if number == after else 1)  # hold the picture at the next touch
        key = 255
        answers = {ord("1") + i: name[0] for i, name in enumerate(GRADES)}
        if guess:
            answers[ord(" ")] = guess
        if clips:
            answers[ord("x")] = "x"
        while key not in (27, ord("a"), ord("d"), *answers):
            for view in views:
                cv2.imshow(WINDOW, view)
                key = cv2.waitKey(33) & 0xFF
                if key != 255:
                    break
        if key == 27:
            return
        if key in answers:
            grades[clip][str(frame)] = answers[key]
            clip.with_suffix(".receptions.json").write_text(json.dumps(grades[clip]))
            if clips and answers[key] != "x":
                saved = clip.with_suffix(".numbers.json")
                numbers = json.loads(saved.read_text()) if saved.exists() else {}
                numbers[str(frame)] = ask_number(views)
                saved.write_text(json.dumps(numbers))
        index = max(index + (-1 if key == ord("a") else 1), 0)
        while key in answers and index < len(todo) and str(todo[index][1]) in grades[todo[index][0]]:
            index += 1  # on to the next one without a grade
    print("All receptions graded")


def label_numbers(folder=DATA.parent / "far"):
    """Accept or correct the number of each player in guesses.json, seen in a looping video and cleaned pictures."""
    saved = folder / "numbers.json"  # {player: number, or 0 if it can't be read}
    numbers = json.loads(saved.read_text()) if saved.exists() else {}
    guesses = json.loads((folder / "guesses.json").read_text())  # the same, with 0 for no guess
    players = list(guesses)
    index, typed = next((i for i, player in enumerate(players) if player not in numbers), len(players)), ""
    key = None
    while index < len(players) and key != 27:
        player, video, turn = players[index], [], 0
        cap = cv2.VideoCapture(str(folder / f"{player}.avi"))
        while (read := cap.read())[0]:
            n = len(read[1])
            video.append(read[1][int(0.08 * n):int(0.7 * n), int(0.19 * n):int(0.81 * n)])  # as in the cleaned pictures
        pictures = [cv2.imread(str(folder / f"{player}_{kind}.png")) for kind in ("clean", "sharp")]
        pictures = [cv2.resize(picture, (470, 470), interpolation=cv2.INTER_CUBIC) for picture in pictures]
        key = None
        while key not in (27, ord(" "), ord("a"), ord("d"), 13):
            moving = cv2.resize(video[turn % len(video)], (470, 470), interpolation=cv2.INTER_CUBIC)
            view = np.vstack([np.hstack([moving, *pictures]), np.zeros((90, 1410, 3), np.uint8)])
            guess = guesses[player]
            state = (typed or (numbers[player] or "can't read") if typed or player in numbers
                     else f"{guess}?  (Enter = yes)" if guess else "-")
            cv2.putText(view, f"{index + 1} of {len(players)}  {player.split('_')[0]}   number: {state}", (10, 507),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 255, 255), 2)
            cv2.putText(view, "type it + Enter   SPACE can't read / no player   Backspace delete   A back   D next   Esc stop",
                        (10, 545), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, view)
            key, turn = cv2.waitKey(33) & 0xFF, turn + 1
            if chr(key).isdigit() and len(typed) < 2:
                typed += chr(key)
            elif key == 8:
                typed = typed[:-1]
            elif key == 13 and not (int(typed or 0) or numbers.get(player) or guess):
                key = None  # nothing to accept
        if key in (ord(" "), 13):
            numbers[player] = 0 if key == ord(" ") else int(typed or 0) or numbers.get(player) or guess
            saved.write_text(json.dumps(numbers))
        index, typed = max(index + (-1 if key == ord("a") else 1), 0), ""
    print(f"{len(numbers)} of {len(players)} players marked, {sum(map(bool, numbers.values()))} with a number")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["frames", "touches", "court", "receptions", "numbers"])
    parser.add_argument("videos", nargs="*", type=Path)
    args = parser.parse_args()
    args.video = args.videos[0] if args.videos else None
    if args.mode == "frames":
        label_frames()
    elif args.mode == "numbers":
        label_numbers()
    elif args.mode == "receptions":
        label_receptions(args.videos)
    elif not args.video:
        parser.error(f"{args.mode} needs a video")
    elif args.mode == "touches":
        label_touches(args.video)
    else:
        from ball_tracking import court_file, pick_court  # slow to load, and only needed here
        for video in args.videos:
            if len(args.videos) > 1 and court_file(video).exists():
                continue
            ok, first = cv2.VideoCapture(str(video)).read()
            if not ok:
                parser.error(f"cannot open {video}")
            pick_court(first, video)
    cv2.destroyAllWindows()
