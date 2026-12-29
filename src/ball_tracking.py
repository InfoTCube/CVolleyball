import argparse
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread

import cv2
import numpy as np
from ultralytics import YOLO

from rally import Rally
from reception import grade, summary

MODEL_SIZE = (384, 640)  # height, width; 16:9-ish so no compute is wasted on padding

# Possible touches; rally.py decides which are real
# ponytail: tuned on 1080p/30 fps clips. Scale by fps and resolution before using other formats.
TOUCH_WINDOW = 7  # frames looked at on each side of a touch
TOUCH_POINTS = 3  # ball positions needed on each side
TOUCH_KINK = 8  # px/frame sudden change of velocity
TOUCH_ANGLE = 12  # degrees; a ball flying at the camera speeds up without turning
TOUCH_SPACING = 4  # frames between possible touches; an attack and its block are this close
TOUCH_CONTEXT = 12  # frames looked at on each side to pick the strongest ones
MAX_SPEED = 110  # px/frame; anything faster is the tracker switching to another ball
LOW_CONFIDENCE = 0.1  # enough for a detection right where the ball should be
STILL_FRAMES = 3  # something seen this often in one spot is not a ball in flight
HELD_FRAMES = 20  # a ball seen this often in one spot is being held, not played
NEAR_BALL = 32  # px; ball size when the server is on the camera's side
SERVE_Y = 450  # px from the top; serves are hit above this, floor bounces are below

# Who touched it
REACH = 0.45  # from the ball to a person, as a share of that person's height
NET = 9  # metres from the near baseline
JUMP = 8  # metres; someone jumping at the net can look this much further away than they are
FAR_COURT = 14  # metres; people beyond this are mostly from the far side, good enough to learn shirts
SHIRTS_NEEDED = 6  # seen on each side before comparing

# Court floor in metres, in click order: near-left, near-right, far-right, far-left
COURT = np.array([[0, 0], [9, 0], [9, 18], [0, 18]], dtype=np.float32)
BALL_WIDTH = 0.21  # metres


def load_model(path):
    """Load the OpenVINO version of a .pt model, exporting it on first use or after retraining."""
    pt = Path(path)
    exported = pt.with_name(pt.stem + "_openvino_model")
    meta = exported / "metadata.yaml"
    if not meta.exists() or meta.stat().st_mtime < pt.stat().st_mtime:
        YOLO(path).export(format="openvino", imgsz=MODEL_SIZE)
    model = YOLO(str(exported), task="detect")
    model(np.zeros((*MODEL_SIZE, 3), np.uint8), imgsz=MODEL_SIZE, verbose=False)  # compile now, not on frame 1
    return model


def read_frames(cap):
    """Yield frames decoded in a background thread; releases cap when done."""
    # ponytail: never drops frames, so a live camera would lag if processing falls behind.
    # Drop the oldest queued frame instead when adding camera input.
    frames, stop = Queue(8), Event()

    def work():
        while not stop.is_set():
            ok, frame = cap.read()
            frames.put(frame if ok else None)
            if not ok:
                return

    thread = Thread(target=work, daemon=True)
    thread.start()
    try:
        while (frame := frames.get()) is not None:
            yield frame
    finally:
        stop.set()
        try:
            while True:
                frames.get_nowait()  # unblock a waiting put()
        except Empty:
            pass
        thread.join()
        cap.release()


def stripes(frame, earlier):
    """Share of moving pixels cut into 1-line stripes: about 0.08 for interlaced video, else under 0.01."""
    now, before = (f[:, ::4, 1].astype(np.int16) for f in (frame, earlier))
    above, line, below = now[:-2], now[1:-1], now[2:]
    moving = np.abs(line - before[1:-1]) > 25
    striped = (np.abs(above - line) > 25) & (np.abs(below - line) > 25) & (np.abs(above - below) < 12)
    return (striped & moving).sum() / max(moving.sum(), 1)


def court_file(video_path):
    return Path(video_path).with_suffix(".court.json")


def order_corners(points):
    """Any 4 clicked corners as near-left, near-right, far-right, far-left."""
    far, near = sorted(sorted(points, key=lambda p: p[1])[:2]), sorted(sorted(points, key=lambda p: p[1])[2:])
    return [*near, *reversed(far)]


def pick_court(frame, video_path):
    """Let the user click the 4 court corners and save them next to the video."""
    names = ["near-left", "near-right", "far-right", "far-left"]
    points = []
    window = "Court corners (Esc = cancel)"

    def click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([x, y])

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, click)
    while len(points) < 4:
        view = frame.copy()
        cv2.putText(view, f"Click the {names[len(points)]} corner", (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
        for point in points:
            cv2.circle(view, point, 8, (0, 0, 255), -1)
        cv2.imshow(window, view)
        if cv2.waitKey(20) & 0xFF == 27:
            break
    cv2.destroyWindow(window)
    if len(points) == 4:
        court_file(video_path).write_text(json.dumps(order_corners(points)))


def court_position(corners, pixel):
    """Pixel -> (x, y) metres. Only valid for points on the floor (feet, a landed ball)."""
    matrix = cv2.getPerspectiveTransform(np.float32(corners), COURT)
    return tuple(cv2.perspectiveTransform(np.float32([[pixel]]), matrix)[0, 0].tolist())


def ball_height(corners, x, y, size):
    """Log of the ball's size against (a ball lying at that spot on the floor, a ball at the net).

    About 0.2 for the first means it is on the floor; the higher the ball, the more it is.
    """
    def size_at(depth):
        matrix = cv2.getPerspectiveTransform(COURT, np.float32(corners))
        left, right = cv2.perspectiveTransform(np.float32([[[4, depth], [5, depth]]]), matrix)[0]
        return np.hypot(*(right - left)) * BALL_WIDTH

    depth = court_position(corners, (x, y))[1]
    size = max(size, 5)
    return (float(np.clip(np.log(size / size_at(depth if -8 < depth < 40 else 40)), -1, 2)),
            float(np.log(size / size_at(NET))))


def contact(points, frame):
    """Ball velocity just before and after a frame, in px/frame, or None if too little is known.

    Fits one flight curve (gravity included) whose velocity may jump at `frame`, so for an
    ordinary arc both are about the same however fast the ball is.
    """
    points = np.array([p[:3] for p in points if abs(p[0] - frame) <= TOUCH_WINDOW], float)
    if len(points) < 2 * TOUCH_POINTS:
        return None
    t, xy = points[:, 0] - frame, points[:, 1:]
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.diff(t)
    start, end = 0, len(t)
    for i in np.flatnonzero(speed > MAX_SPEED):  # keep only the ball that is there at `frame`
        if t[i + 1] <= 0:
            start = i + 1
        elif t[i] >= 0:
            end = min(end, i + 1)
        else:
            return None
    t, xy = t[start:end], xy[start:end]
    if (t < 0).sum() < TOUCH_POINTS or (t > 0).sum() < TOUCH_POINTS:
        return None
    # Weak penalty on curvature: over a short window a kink and a bend look alike
    basis = np.column_stack([np.ones_like(t), t, t ** 2, np.maximum(t, 0)])
    fit = np.linalg.lstsq(np.vstack([basis, [0, 0, 30, 0]]), np.vstack([xy, [0, 0]]), rcond=None)[0]
    return fit[1], fit[1] + fit[3]


def is_serve(before, after, size, y):
    """The toss falls almost straight down, then the hit sends the ball away.

    From the far side the ball leaves sideways. From the near side it flies away from the
    camera, so it just stops falling, and it is large then.
    """
    far = before[1] > 3 and abs(before[0]) < before[1] / 2 and abs(after[0]) > 6 and after[1] < before[1]
    near = (before[1] > 15 and abs(before[0]) < before[1] / 5 and after[1] < before[1] / 3
            and size >= NEAR_BALL)
    return bool(y < SERVE_Y and (far or near))


def kink_and_turn(before, after):
    """Change of velocity in px/frame and of direction in degrees."""
    cosine = before @ after / (np.linalg.norm(before) * np.linalg.norm(after) + 1e-9)
    return float(np.linalg.norm(after - before)), float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def strongest(kinks):
    """Frames of the possible touches in {frame: kink}, strongest first, TOUCH_SPACING apart."""
    frames = []
    for frame in sorted(kinks, key=kinks.get, reverse=True):
        if kinks[frame] >= TOUCH_KINK and all(abs(frame - other) >= TOUCH_SPACING for other in frames):
            frames.append(frame)
    return frames


def shirt_colour(image, box):
    """Typical colour (LAB) of the middle of the chest or back."""
    left, top, right, bottom = box
    w, h = right - left, bottom - top
    shirt = image[top + h // 5:top + h // 2, left + w // 4:right - w // 4]
    return np.median(cv2.cvtColor(shirt, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0)


def side_of(corners, box, shirt, seen):
    """Side of the net a player is on, from 1 (surely near) to -1 (surely far); 0 is unsure.

    The feet decide, so a libero's different shirt doesn't matter. A player who seems to stand
    just behind the net may be a near one jumping, so there the shirt is compared with the ones
    seen on each side. seen: {"near": shirt colours, "far": shirt colours}.
    """
    y = court_position(corners, ((box[0] + box[2]) / 2, box[3]))[1]
    if y < NET:
        return 1.0
    if y > NET + JUMP:
        return -1.0
    if min(len(shirts) for shirts in seen.values()) < SHIRTS_NEEDED:
        return 0.0
    # The median is a team shirt even with a libero or a referee among them
    near, far = (np.linalg.norm(shirt - np.median(seen[side], axis=0)) for side in ("near", "far"))
    return float(np.clip(2 * (far - near) / max(far + near, 1), -1, 1))


def touch_features(before, after, y, size, player, inside, height_signs=(0.8, 0.2)):
    """What rally.py judges a possible touch by. After changing this, run tools/train_rally.py.

    player: (distance, ball height from head 0 to feet 1) of the nearest person, or None.
    inside: whether the ball is over the court or just around it, if it is on the floor.
    height_signs: from ball_height; the default is a usual touch, for when the court is not known.
    """
    kink, turn = kink_and_turn(before, after)
    distance, height = player or (2, 0)
    level = (y - 400) / 200
    floor, net = height_signs
    return [float(value) for value in (
        np.log(kink), turn / 90, abs(before[0]) / 20, before[1] / 20, abs(after[0]) / 20, after[1] / 20,
        np.log1p(np.linalg.norm(before)) / 2, np.log1p(np.linalg.norm(after)) / 2, level, level ** 2, size / 30,
        is_serve(before, after, size, y), min(distance, 1.5), distance > 0.4, np.clip(height, -1, 1.5),
        height > 0.2 and distance < 0.3, inside, after[1] < -6,
        inside and before[1] > 8 and after[1] < -4 and distance > 0.25, abs(before[0]) < before[1] / 2,
        floor, np.exp(-(floor / 0.25) ** 2), net, abs(net))]


class BallTracker:
    def __init__(self, ball_model_path="models/yolo11n-volleyball.pt", person_model_path="models/yolo11n.pt"):
        # Ball detection model
        self.ball_model = load_model(ball_model_path)
        self.person_model = load_model(person_model_path)
        self.last_center = None  # last real detection, centre of the search window
        self.velocity = (0, 0)  # px/frame between the last real detections
        self.frame_size = None
        self.out_of_frame = None  # edge the ball left through: top, bottom, left or right
        self.scan_index = 0
        self.court_corners = None
        self.striped_frames = 0  # frames that looked interlaced
        self.checked_frame = None
        self.frames_seen = 0
        self.recent = deque(maxlen=60)  # ball positions seen in each of the last frames
        self.path = deque(maxlen=300)  # (frame, x, y, size) of real detections, for finding touches and grading passes
        self.kinks = deque(maxlen=2 * TOUCH_CONTEXT + 1)  # (frame, kink, (velocity before, after))
        self.rally = Rally()
        # The story so far; earlier touches can still change when later ones are seen
        self.touches = []  # frame numbers (from 0) of touches and bounces
        self.contacts = []  # for each touch: (type, player's box or None)
        self.teams = []  # for each touch: "near", "far" or None
        self.serves = []  # the touches that started a rally
        self.receptions = {}  # frame: (team, its grade as a future of (grade or None, metres or None))
        self.grading = ThreadPoolExecutor(1)  # takes up to a second or two, so off the main loop
        self.graded = {}  # what has been graded already
        # Shirt colours seen on each side of the net; short, so it follows a change of ends
        self.shirts = {"near": deque(maxlen=100), "far": deque(maxlen=100)}
        self.frames = deque(maxlen=25)  # (frame number, image); touches are judged 19 frames late
        
        # Ball tracking
        self.ball_history = {
            'positions': deque(maxlen=30),  # last 30 positions
            'velocities': deque(maxlen=10),  # last 10 velocities
            'trajectory': deque(maxlen=50),  # full trajectory
            'smoothed_positions': deque(maxlen=30),  # smoothed positions
            'detection_confidence': deque(maxlen=10),  # confidence history
            'color': (0, 255, 0),  # green for ball
            'is_tracking': False,
            'missed_frames': 0,
            'predicted_position': None
        }
        
        # Kalman filter parameters (simplified)
        self.kalman_state = np.array([0, 0, 0, 0], dtype=np.float32)  # x, y, vx, vy
        self.kalman_covariance = np.eye(4) * 10
        
        # Statistics
        self.frame_count = 0
        self.total_detections = 0
        self.total_missed = 0
        self.total_out = 0  # frames where the ball had left the picture
        
        # Thresholds
        self.MIN_CONFIDENCE = 0.3
        self.MAX_MISSED_FRAMES = 10  # how many frames without detection before we stop tracking
        self.MAX_OUT_FRAMES = 90  # how long to wait for a ball that left the picture (3 s at 30 fps)
        self.SMOOTHING_FACTOR = 0.3  # for smoothing positions
        
    def predict_next_position(self):
        if len(self.ball_history['positions']) < 3:
            return None
            
        positions = list(self.ball_history['positions'])
        
        # Linear extrapolation
        dx = positions[-1][0] - positions[-2][0]
        dy = positions[-1][1] - positions[-2][1]
        
        predicted_x = positions[-1][0] + dx
        predicted_y = positions[-1][1] + dy
        
        return (int(predicted_x), int(predicted_y))
    
    def smooth_position(self, current_pos, alpha=0.3):
        if not self.ball_history['smoothed_positions']:
            return current_pos
        
        last_smoothed = self.ball_history['smoothed_positions'][-1]
        smoothed_x = alpha * current_pos[0] + (1 - alpha) * last_smoothed[0]
        smoothed_y = alpha * current_pos[1] + (1 - alpha) * last_smoothed[1]
        
        return (int(smoothed_x), int(smoothed_y))
    
    def calculate_ball_statistics(self):
        stats = {
            'speed': 0,
            'acceleration': 0,
            'direction': 0,
            'is_moving': False
        }
        
        if len(self.ball_history['velocities']) > 1:
            velocities = list(self.ball_history['velocities'])
            
            # Instantaneous speed (last)
            stats['speed'] = velocities[-1] if velocities else 0
            
            # Average speed
            avg_speed = np.mean(velocities) if velocities else 0
            
            # Direction (if we have enough positions)
            if len(self.ball_history['positions']) > 2:
                positions = list(self.ball_history['positions'])
                dx = positions[-1][0] - positions[-2][0]
                dy = positions[-1][1] - positions[-2][1]
                
                if dx != 0 or dy != 0:
                    stats['direction'] = np.arctan2(dy, dx) * 180 / np.pi
                    stats['is_moving'] = stats['speed'] > 2.0  # threshold in pixels/frame
            
            if len(velocities) > 2:
                stats['acceleration'] = velocities[-1] - velocities[-2]
        
        return stats
    
    def search_window(self, width, height):
        """Quarter-ish of the frame to search: around the ball, or the next scan tile if it is lost."""
        w, h = width // 2, min(height, width * 3 // 10)
        missed = self.ball_history['missed_frames']
        if self.out_of_frame and missed % 2:
            # Watch where it should come back; every other frame scans the rest of the picture
            x = self.last_center[0] + self.velocity[0] * missed - w // 2
            y = self.last_center[1] + self.velocity[1] * missed - h // 2
            if self.out_of_frame in ("top", "bottom"):
                y = 0 if self.out_of_frame == "top" else height - h
            else:
                x, y = (0 if self.out_of_frame == "left" else width - w), self.last_center[1] - h // 2
        elif self.last_center and not self.out_of_frame:
            # ponytail: a false detection (yellow shoe) can hold the window until it is missed
            # for MAX_MISSED_FRAMES. Better training data is the fix.
            x, y = self.last_center[0] - w // 2, self.last_center[1] - h // 2
        else:
            rows = ceil(height / h)
            row, col = divmod(self.scan_index % (3 * rows), 3)
            self.scan_index += 1
            x, y = col * (width - w) // 2, row * (height - h) // max(1, rows - 1)
        return int(min(max(x, 0), width - w)), int(min(max(y, 0), height - h)), w, h

    def exit_edge(self):
        """Edge the ball has crossed if it kept its last velocity, or None if still in the picture."""
        if not self.last_center:
            return None
        missed = self.ball_history['missed_frames']
        x = self.last_center[0] + self.velocity[0] * missed
        y = self.last_center[1] + self.velocity[1] * missed
        width, height = self.frame_size
        if y < 0:
            return "top"
        if x < 0:
            return "left"
        if x >= width:
            return "right"
        if y >= height:
            return "bottom"
        return None

    def choose_ball(self, found):
        """Pick the ball in play from [(bbox, confidence), ...], or None."""
        balls = [(np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]), b, c) for b, c in found]
        balls_before = list(self.recent)
        self.recent.append([center for center, _, _ in balls])

        def times_seen_here(center, bbox):
            radius = 0.7 * max(bbox[2] - bbox[0], bbox[3] - bbox[1])
            return sum(any(np.hypot(*(center - other)) < radius for other in frame) for frame in balls_before)

        balls = [(center, b, c, times_seen_here(center, b)) for center, b, c in balls]
        balls = [ball for ball in balls if ball[3] < HELD_FRAMES]
        missed = self.ball_history['missed_frames']
        if self.last_center and not self.out_of_frame:
            gap = missed + 1
            last = np.array(self.last_center)
            expected = last + np.array(self.velocity) * gap
            reach = MAX_SPEED * min(gap, 3)
            near = []
            for center, bbox, confidence, seen in balls:
                off = np.hypot(*(center - expected))
                on_path = off <= 25 * gap
                # On its path a ball may be faint, or still (the top of an arc). Elsewhere it must
                # be clear and moving, or it is probably a shoe.
                if on_path or (confidence >= self.MIN_CONFIDENCE and seen < STILL_FRAMES
                               and np.hypot(*(center - last)) <= reach):
                    near.append((confidence - 0.5 * off / reach, bbox, confidence))
            if near:
                return max(near, key=lambda ball: ball[0])[1:]
            if missed < 3:
                return None  # more likely hidden for a moment than somewhere else
        sure = [(b, c) for _, b, c, _ in balls if c >= self.MIN_CONFIDENCE]
        return max(sure, key=lambda ball: ball[1], default=None)

    def detect_ball_in_frame(self, frame):
        """Wykryj piłkę w klatce"""
        self.frame_size = (frame.shape[1], frame.shape[0])
        x0, y0, w, h = self.search_window(*self.frame_size)
        if self.frames_seen % 5 == 0 and self.striped_frames < 3:
            if self.checked_frame is not None and stripes(frame, self.checked_frame) > 0.05:
                self.striped_frames += 1
            self.checked_frame = frame.copy()  # the caller may draw on the original
        self.frames_seen += 1

        crop = frame[y0:y0 + h, x0:x0 + w]
        if self.striped_frames >= 3:
            crop = cv2.resize(crop[::2], (w, h))  # keep one of the two interlaced pictures
        boxes = self.ball_model(crop, imgsz=MODEL_SIZE,
                                verbose=False, conf=LOW_CONFIDENCE)[0].boxes
        found = [([int(left) + x0, int(top) + y0, int(right) + x0, int(bottom) + y0], confidence)
                 for (left, top, right, bottom), confidence in zip(boxes.xyxy.tolist(), boxes.conf.tolist())]
        best = self.choose_ball(found)
        if best is None:
            return {'is_detected': False}
        bbox, confidence = best

        self.total_detections += 1
        self.ball_history['detection_confidence'].append(confidence)

        return {
            'bbox': bbox,
            'center': ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
            'confidence': confidence,
            'size': (bbox[2] - bbox[0], bbox[3] - bbox[1]),
            'is_detected': True
        }
    
    def update_tracking(self, detection_result):
        if detection_result['is_detected']:
            center, gap = detection_result['center'], self.ball_history['missed_frames'] + 1
            if self.out_of_frame:
                # Back in the picture: start a new path instead of joining it across the gap
                for key in ('positions', 'velocities', 'smoothed_positions', 'trajectory'):
                    self.ball_history[key].clear()
            if self.last_center and not self.out_of_frame:
                self.velocity = ((center[0] - self.last_center[0]) / gap,
                                 (center[1] - self.last_center[1]) / gap)
            else:
                self.velocity = (0, 0)
            self.out_of_frame = None
            self.last_center = center

            # Reset missed frames counter
            self.ball_history['missed_frames'] = 0
            self.ball_history['is_tracking'] = True
            
            # Add position to history
            current_pos = detection_result['center']
            smoothed_pos = self.smooth_position(current_pos, self.SMOOTHING_FACTOR)
            
            self.ball_history['positions'].append(current_pos)
            self.ball_history['smoothed_positions'].append(smoothed_pos)
            self.ball_history['predicted_position'] = None
            
            # Calculate speed if we have enough positions
            if len(self.ball_history['positions']) > 1:
                last_pos = self.ball_history['positions'][-2]
                current_pos = self.ball_history['positions'][-1]
                
                distance = np.sqrt((current_pos[0] - last_pos[0])**2 + 
                                  (current_pos[1] - last_pos[1])**2)
                self.ball_history['velocities'].append(distance)
            
            # Update trajectory
            self.ball_history['trajectory'].append(smoothed_pos)
            
        else:
            # No detection in this frame
            self.ball_history['missed_frames'] += 1
            self.out_of_frame = self.out_of_frame or self.exit_edge()
            if self.out_of_frame:
                self.total_out += 1
                self.ball_history['predicted_position'] = None
                if self.ball_history['missed_frames'] > self.MAX_OUT_FRAMES:
                    self.reset_tracking()
                return
            self.total_missed += 1
            
            # If predicting and no detection for X frames
            if self.ball_history['is_tracking']:
                if self.ball_history['missed_frames'] <= self.MAX_MISSED_FRAMES:
                    predicted = self.predict_next_position()
                    if predicted:
                        self.ball_history['predicted_position'] = predicted
                        self.ball_history['positions'].append(predicted)
                        
                        # Add to trajectory as prediction
                        self.ball_history['trajectory'].append(predicted)
                else:
                    # Too long without detection - reset tracking
                    self.reset_tracking()
    
    def reset_tracking(self):
        self.last_center = None
        self.velocity = (0, 0)
        self.out_of_frame = None
        self.ball_history['positions'].clear()
        self.ball_history['velocities'].clear()
        self.ball_history['trajectory'].clear()
        self.ball_history['smoothed_positions'].clear()
        self.ball_history['detection_confidence'].clear()
        self.ball_history['is_tracking'] = False
        self.ball_history['missed_frames'] = 0
        self.ball_history['predicted_position'] = None
    
    def draw_tracking_info(self, frame, detection_result):
        height, width = frame.shape[:2]

        stats_bg = np.zeros((150, 300, 3), dtype=np.uint8)
        stats_bg[:] = (40, 40, 40)

        stats_x = 10
        stats_y = 10

        frame[stats_y:stats_y+150, stats_x:stats_x+300] = cv2.addWeighted(
            frame[stats_y:stats_y+150, stats_x:stats_x+300], 0.7,
            stats_bg, 0.3, 0
        )
        
        # Retrieve statistics
        stats = self.calculate_ball_statistics()
        
        # Display statistics
        y_offset = 30
        line_height = 25
        
        # Tracking status
        status_color = (0, 255, 0) if self.ball_history['is_tracking'] else (0, 0, 255)
        status_text = "TRACKING" if self.ball_history['is_tracking'] else "NOT TRACKING"
        if self.out_of_frame:
            status_color, status_text = (0, 165, 255), f"OUT OF FRAME ({self.out_of_frame})"
        cv2.putText(frame, f"Status: {status_text}", 
                   (stats_x + 10, stats_y + y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        y_offset += line_height
        
        # Statistics only if tracking
        if self.ball_history['is_tracking']:
            # Speed
            cv2.putText(frame, f"Speed: {stats['speed']:.1f} px/frame", 
                       (stats_x + 10, stats_y + y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += line_height
            
            # Acceleration
            cv2.putText(frame, f"Acceleration: {stats['acceleration']:.1f}", 
                       (stats_x + 10, stats_y + y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += line_height
            
            # Direction
            cv2.putText(frame, f"Direction: {stats['direction']:.0f}°", 
                       (stats_x + 10, stats_y + y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += line_height
            
            # Confidence
            if self.ball_history['detection_confidence']:
                avg_conf = np.mean(list(self.ball_history['detection_confidence'])[-5:])
                conf_color = (0, 255, 0) if avg_conf > 0.5 else (0, 165, 255) if avg_conf > 0.3 else (0, 0, 255)
                cv2.putText(frame, f"Confidence: {avg_conf:.2f}", 
                           (stats_x + 10, stats_y + y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, conf_color, 1)
                y_offset += line_height
            
            # Missed frames
            missed_color = (0, 165, 255) if self.ball_history['missed_frames'] > 0 else (0, 255, 0)
            cv2.putText(frame, f"Missed frames: {self.ball_history['missed_frames']}/{self.MAX_MISSED_FRAMES}", 
                       (stats_x + 10, stats_y + y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, missed_color, 1)
            y_offset += line_height
        
        if self.court_corners:
            cv2.polylines(frame, [np.int32(self.court_corners)], True, (255, 255, 0), 2)

        # Draw detection/bbox if it exists
        if detection_result['is_detected']:
            bbox = detection_result['bbox']
            center = detection_result['center']
            confidence = detection_result['confidence']
            
            # Draw bbox
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), 
                         self.ball_history['color'], 2)
            
            # Draw center
            cv2.circle(frame, center, 5, self.ball_history['color'], -1)
            cv2.circle(frame, center, 8, (255, 255, 255), 2)
            
            # Label with confidence
            cv2.putText(frame, f"Ball: {confidence:.2f}", 
                       (bbox[0], bbox[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.ball_history['color'], 2)
        
        # Draw predicted position if it exists
        if self.ball_history['predicted_position']:
            pred_pos = self.ball_history['predicted_position']
            cv2.circle(frame, pred_pos, 10, (0, 165, 255), 2)
            cv2.putText(frame, "PREDICTED", 
                       (pred_pos[0] - 40, pred_pos[1] - 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        
        # Draw trajectory
        if len(self.ball_history['trajectory']) > 1:
            trajectory = list(self.ball_history['trajectory'])
            
            # Draw trajectory line
            for i in range(1, len(trajectory)):
                # Transparency based on the "age" of the point
                alpha = i / len(trajectory)
                color = (
                    int(self.ball_history['color'][0] * alpha),
                    int(self.ball_history['color'][1] * alpha),
                    int(self.ball_history['color'][2] * alpha)
                )
                
                thickness = max(1, int(3 * alpha))
                cv2.line(frame, trajectory[i-1], trajectory[i], 
                        color, thickness, cv2.LINE_AA)
            
            # Draw points on the trajectory every few steps
            for i in range(0, len(trajectory), 5):
                if i < len(trajectory):
                    point = trajectory[i]
                    cv2.circle(frame, point, 2, (255, 255, 255), -1)
        
        if self.touches and self.frame_count - self.touches[-1] < 45:
            kind, player = self.contacts[-1]
            cv2.putText(frame, f"Last touch: {kind} {self.teams[-1] or ''}", (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            if player:
                cv2.rectangle(frame, tuple(player[:2]), tuple(player[2:]), (0, 0, 255), 2)

        if self.receptions:
            frame_number, (team, result) = max(self.receptions.items())
            if self.frame_count - frame_number < 150 and result.done():
                mark, metres = result.result()
                cv2.putText(frame, f"Reception {team}: {mark or 'unsure'}" + (f" {metres:.1f} m" if metres is not None else ""),
                            (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        global_stats = [
            f"Frame: {self.frame_count}",
            f"Detections: {self.total_detections}",
            f"Missed: {self.total_missed}",
            f"Rally {len(self.serves)}: {sum(t >= self.serves[-1] for t in self.touches) if self.serves else 0} touches",
            f"Detection rate: {self.total_detections/max(1, self.frame_count - self.total_out)*100:.1f}%"
        ]
        
        y_offset_bottom = height - 125
        for stat in global_stats:
            cv2.putText(frame, stat, (width - 250, y_offset_bottom),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            y_offset_bottom += 20
        
        legend = [
            ("Ball detection", self.ball_history['color']),
            ("Predicted position", (0, 165, 255)),
            ("Trajectory", (0, 200, 0))
        ]
        
        y_offset_legend = height - 180
        for text, color in legend:
            cv2.putText(frame, text, (width - 250, y_offset_legend),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            y_offset_legend += 20
        
        return frame
    
    def count_touches(self, detection_result):
        """Look for a possible touch once enough frames have passed to be sure (about 0.6 s)."""
        now = self.frame_count - 1
        if detection_result['is_detected']:
            self.path.append((now, *detection_result['center'], max(detection_result['size'])))
        while self.path and self.path[0][0] < now - 300:
            self.path.popleft()
        velocities = contact(self.path, now - TOUCH_WINDOW)
        kink, turn = kink_and_turn(*velocities) if velocities else (0, 0)
        if turn < TOUCH_ANGLE:
            kink = 0
        self.kinks.append((now - TOUCH_WINDOW, kink, velocities))
        if len(self.kinks) < self.kinks.maxlen:
            return
        frame, _, velocities = self.kinks[TOUCH_CONTEXT]
        last = self.rally.touches[-1]["frame"] if self.rally.touches else -TOUCH_SPACING
        if frame - last < TOUCH_SPACING or frame not in strongest({f: kink for f, kink, _ in self.kinks}):
            return
        self.rally.add(self.measure_touch(frame, *velocities))
        story = self.rally.story()
        self.touches = [touch["frame"] for touch, _, _ in story]
        self.teams = [team for _, _, team in story]
        self.serves = [touch["frame"] for touch, kind, _ in story if kind == "serve"]
        self.contacts = []
        for touch, kind, team in story:
            # The nearest person, or the next one if that is from the other team
            toward = {"near": 1, "far": -1, None: 0}[team]
            reach = touch["reach"] if team else []
            player = min(reach, key=lambda person: 3 * person[0] - 1.2 * person[1] * toward, default=None)
            self.contacts.append((kind, player[2] if player else None))
        self.grade_receptions([(touch["frame"], kind, team) for touch, kind, team in story],
                              [player for _, player in self.contacts])

    def grade_receptions(self, story, players):
        """Grade each reception by where the next touch is; again if the story has changed."""
        self.receptions = {}
        if not self.court_corners:
            return
        for (frame, kind, team), following, player in zip(story, story[1:], players):
            if kind != "reception" or not team or following[1] == "serve":
                continue
            receiver = None
            if player and team == "near":  # on the far side the net and other players hide the feet
                x, y = court_position(self.court_corners, ((player[0] + player[2]) / 2, player[3]))
                if y < NET:
                    receiver = float(x), float(y) + 0.5  # the ball is met in front of the body
            key = frame, team, following, receiver
            if key not in self.graded:
                self.graded[key] = self.grading.submit(
                    grade, self.court_corners, self.frame_size, list(self.path), frame, following, team, receiver)
            self.receptions[frame] = team, self.graded[key]

    def finish(self):
        """Judge the last touches; call when the video ends."""
        frames = self.frame_count
        for _ in range(TOUCH_WINDOW + TOUCH_CONTEXT):
            self.frame_count += 1
            self.count_touches({'is_detected': False})
        self.frame_count = frames

    def measure_touch(self, frame, before, after):
        """Everything rally.py needs, with one zoomed-in look at the people around the ball."""
        _, x, y, _ = min(self.path, key=lambda point: abs(point[0] - frame))
        size = float(np.median([size for number, _, _, size in self.path if frame - TOUCH_WINDOW <= number <= frame]))
        people = self.people_around(frame, x, y)
        nearest = people[0] if people else None
        inside, height_signs = True, ()
        if self.court_corners:
            height_signs = [ball_height(self.court_corners, x, y, size)]
            floor_x, floor_y = court_position(self.court_corners, (x, y))
            inside = -3 < floor_x < 12 and -4 < floor_y < 22
        player = (nearest[0], (y - nearest[2][1]) / max(nearest[2][3] - nearest[2][1], 1)) if nearest else None
        return {"frame": frame, "size": size, "features": touch_features(before, after, y, size, player, inside, *height_signs),
                "reach": [person for person in people if person[0] < REACH]}

    def people_around(self, number, x, y):
        """[(distance to the ball in body heights, side_of, box), ...], nearest first."""
        image = dict(self.frames).get(number)
        if image is None:
            return []
        height, width = image.shape[:2]
        w, h = min(800, width), min(480, height)
        x0 = min(max(x - w // 2, 0), width - w)
        y0 = min(max(y - h // 3, 0), height - h)  # more room below: the player is under the ball
        crop = image[y0:y0 + h, x0:x0 + w]
        if self.striped_frames >= 3:
            crop = cv2.resize(crop[::2], (w, h))
        found = self.person_model(crop, imgsz=MODEL_SIZE, classes=[0], conf=0.25, verbose=False)[0].boxes
        boxes = [[int(a) + x0, int(b) + y0, int(c) + x0, int(d) + y0] for a, b, c, d in found.xyxy.tolist()]
        shirts = [shirt_colour(image, box) for box in boxes]
        if self.court_corners:
            for box, shirt in zip(boxes, shirts):
                # Feet cut off by the crop are lower than they seem, which only matters on the far side
                foot_x, foot_y = court_position(self.court_corners, ((box[0] + box[2]) / 2, box[3]))
                on_court = -1 < foot_x < 10 and foot_y < 20  # not a referee or someone on the bench
                if on_court and (foot_y < NET or foot_y > FAR_COURT and box[3] < y0 + h - 5):
                    self.shirts["near" if foot_y < NET else "far"].append(shirt)
        people = []
        for box, shirt in zip(boxes, shirts):
            left, top, right, bottom = box
            distance = np.hypot(max(left - x, 0, x - right), max(top - y, 0, y - bottom)) / max(bottom - top, 1)
            side = side_of(self.court_corners, box, shirt, self.shirts) if self.court_corners else 0.0
            people.append((float(distance), side, box))
        return sorted(people)

    def process_frame(self, frame):
        self.frame_count += 1
        
        detection_result = self.detect_ball_in_frame(frame)
        self.update_tracking(detection_result)
        self.frames.append((self.frame_count - 1, frame))
        self.count_touches(detection_result)
        processed_frame = self.draw_tracking_info(frame.copy(), detection_result)
        
        return processed_frame
    
    def run_tracking(self, video_path, output_path=None, show=True, pick_corners=False):
        """Uruchom śledzenie piłki na wideo"""
        # 2 decoder threads: the default takes cores away from the model
        cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        
        if not cap.isOpened():
            print(f"Nie można otworzyć wideo: {video_path}")
            return
        
        # Get video parameters
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"=== BALL TRACKING ===")
        print(f"Video: {video_path}")
        print(f"Size: {width}x{height}, FPS: {fps:.1f}, Frames: {total_frames}")
        print(f"Ball model: {self.ball_model.__class__.__name__}")
        print("Keys:")
        print("  'q' - quit")
        print("  'p' - pause")
        print("  'r' - reset tracking")
        print("  's' - save frame")
        print("  '+'/- - increase/decrease confidence threshold")
        
        if pick_corners:
            ret, first = cap.read()
            if ret:
                pick_court(first, video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if court_file(video_path).exists():
            self.court_corners = json.loads(court_file(video_path).read_text())

        if output_path:
            writer = ThreadPoolExecutor(1)  # encoding is slow, keep it off the main loop
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        paused = False
        frames = read_frames(cap)
        paused_time = 0
        start = time.perf_counter()
        
        while True:
            if not paused:
                frame = next(frames, None)
                if frame is None:
                    self.finish()
                    break

                processed_frame = self.process_frame(frame)

                if output_path:
                    writer.submit(out.write, processed_frame)
                
                if show:
                    cv2.imshow("Ball Tracking - Advanced", processed_frame)
            
            if not show:
                continue

            # Key handling
            waited = time.perf_counter()
            key = (cv2.waitKey(0) if paused else cv2.pollKey()) & 0xFF  # waitKey(1) can sleep ~15 ms on Windows
            if paused:
                paused_time += time.perf_counter() - waited
            
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                print(f"{'Paused' if paused else 'Resumed'}")
            elif key == ord('r'):
                self.reset_tracking()
                print("Tracking reset")
            elif key == ord('s'):
                # Save current frame
                filename = f"ball_tracking_frame_{self.frame_count}.jpg"
                cv2.imwrite(filename, processed_frame)
                print(f"Saved: {filename}")
            elif key == ord('+'):
                self.MIN_CONFIDENCE = min(0.9, self.MIN_CONFIDENCE + 0.05)
                print(f"Confidence threshold: {self.MIN_CONFIDENCE:.2f}")
            elif key == ord('-'):
                self.MIN_CONFIDENCE = max(0.1, self.MIN_CONFIDENCE - 0.05)
                print(f"Confidence threshold: {self.MIN_CONFIDENCE:.2f}")
        
        elapsed = time.perf_counter() - start - paused_time
        frames.close()
        if output_path:
            writer.shutdown()
            out.release()
        if show:
            cv2.destroyAllWindows()
        
        # Summary
        print("\n=== TRACKING SUMMARY ===")
        print(f"Processed frames: {self.frame_count} ({self.frame_count / elapsed:.1f} FPS)")
        print(f"Ball detections: {self.total_detections}")
        print(f"Missed detections: {self.total_missed}")
        print(f"Out of frame: {self.total_out}")
        print(f"Touches and bounces: {len(self.touches)} at frames {self.touches}")
        for number, (kind, _), team in zip(self.touches, self.contacts, self.teams):
            print(f"  frame {number}: {kind}" + (f" ({team} team)" if team else ""))
        print(f"Rallies: {len(self.serves)}, starting at frames {self.serves}")
        for side in ("near", "far"):
            print(f"Receptions, {side} side: {summary([r.result()[0] for team, r in self.receptions.values() if team == side])}")
        print(f"Detection rate: {self.total_detections/max(1, self.frame_count - self.total_out)*100:.1f}%")
        
        if self.ball_history['velocities']:
            velocities = list(self.ball_history['velocities'])
            print(f"Average speed: {np.mean(velocities):.2f} px/frame")
            print(f"Maximum speed: {np.max(velocities):.2f} px/frame")
        
        if output_path:
            print(f"\nOutput saved to: {output_path}")

# RUN
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Track the ball in a volleyball video")
    parser.add_argument("video", nargs="?", default="tests/ex1.mp4")
    parser.add_argument("-o", "--output", help="save the annotated video here")
    parser.add_argument("--court", action="store_true", help="click the 4 court corners first")
    parser.add_argument("--no-show", action="store_true", help="run without a window")
    args = parser.parse_args()

    BallTracker().run_tracking(args.video, args.output, show=not args.no_show,
                               pick_corners=args.court)
