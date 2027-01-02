"""Finds the volleyball court in a video: the camera whose view of a 9 x 18 m court fits the lines on the floor best.

Tried on 26 marked videos, each without its own marks: 21 right to within 25 px, and most others with a poor fit.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 960, 540  # the picture is shrunk to this
PICTURES, APART = 9, 15  # this many, seconds apart; their median has no players
GOOD_FIT = 0.65  # below this the court is probably wrong
USUAL = Path(__file__).parents[1] / "models" / "court.json"  # cameras of the marked videos: mean and spread of the numbers in project()
UNUSUAL = 0.006  # cost of a camera unlike those
CORNERS = np.array([[0, 0, 0], [9, 0, 0], [9, 18, 0], [0, 18, 0]], float)
ALONG = np.linspace(0.02, 0.98, 40)
FLOOR_LINES = [np.c_[9 * ALONG, 0 * ALONG + y, 0 * ALONG] for y in (0, 6, 12, 18)] + [np.c_[0 * ALONG + x, 18 * ALONG, 0 * ALONG] for x in (0, 9)]
NETS = 2.43, 2.24  # metres, of men and women
IMPORTANT = np.array([1.5, 1, 0.7, 1, 1.5, 1.5, 1.5, 0.7]) / 9.4  # of each of these lines


def net_edges(height):
    return [np.c_[9 * ALONG, 0 * ALONG + 9, 0 * ALONG + z] for z in (height, height - 1)]


def project(cameras, points):
    """Pixels of points in metres. A camera: metres from the left sideline, log of metres behind the court and
    above it, turned right, down and sideways in radians, log of the focal length in picture widths."""
    x, behind, up, right, down, roll, focal = cameras.T
    cos, sin = np.cos, np.sin
    ahead = np.stack([sin(right) * cos(down), cos(right) * cos(down), -sin(down)], 1)
    side = np.stack([cos(right), -sin(right), 0 * x], 1)
    below = np.cross(ahead, side)
    side, below = side * cos(roll)[:, None] + below * sin(roll)[:, None], below * cos(roll)[:, None] - side * sin(roll)[:, None]
    seen = points - np.stack([x, -np.exp(behind), np.exp(up)], 1)[:, None]
    u, v, depth = (np.einsum("nki,ni->nk", seen, axis) for axis in (side, below, ahead))
    zoom = np.exp(focal)[:, None] * WIDTH / np.maximum(depth, 0.1)
    return np.stack([WIDTH / 2 + zoom * u, HEIGHT / 2 + zoom * v], 2)


def line_maps(image):
    """Where it is brighter than on both sides, as painted lines are, and where there are level edges, as of the net."""
    grey = image.min(2).astype(np.float32)
    lines = np.zeros_like(grey)
    for dx, dy in ((5, 0), (0, 5), (4, 4), (4, -4)):
        lines = np.maximum(lines, grey - np.maximum(np.roll(grey, (dy, dx), (0, 1)), np.roll(grey, (-dy, -dx), (0, 1))))
    edges = np.abs(cv2.Sobel(cv2.GaussianBlur(image, (0, 0), 1), cv2.CV_32F, 0, 1)).max(2)
    return np.clip((lines - 6) / 20, 0, 1), np.clip((edges - 20) / 80, 0, 1)


def slide_far_line(cameras):
    """The same cameras with the far line moved along the sidelines: it is easily taken for another line across."""
    near_left, near_right, far_right, far_left = project(cameras, CORNERS).transpose(1, 0, 2)
    targets = [np.stack([near_left, near_right, far_right + share * (near_right - far_right), far_left + share * (near_left - far_left)], 1)
               for share in np.linspace(-0.315, 0.56, 70)]
    target, found = np.concatenate(targets), np.tile(cameras, (len(targets), 1))
    keep = np.diag((np.array([0.1, 0.6, 0.6, 0.6, 0.6, 6, 0.6])) ** 2)
    for _ in range(12):  # Gauss-Newton
        off = (project(found, CORNERS) - target).reshape(-1, 8)
        slope = np.stack([((project(found + step, CORNERS) - target).reshape(-1, 8) - off) / 1e-4 for step in np.eye(7) * 1e-4], 2)
        change = np.linalg.solve(slope.transpose(0, 2, 1) @ slope + keep, np.einsum("nki,nk->ni", slope, off)[..., None])[..., 0]
        found = found - np.clip(change, -0.4, 0.4)
    return found[(np.abs(project(found, CORNERS) - target).max((1, 2)) < 6) & (np.abs(found[:, 5]) < 0.1)]


def fit_court(image):
    """(corners in this picture of WIDTH x HEIGHT, how well they fit from 0 to 1), with the net that fits better."""
    with ThreadPoolExecutor() as pool:
        return max(pool.map(lambda net: fit_with_net(image, net), NETS), key=lambda found: found[1])


def fit_with_net(image, net):
    points = np.concatenate(FLOOR_LINES + net_edges(net))
    random = np.random.default_rng(0)
    usual = json.loads(USUAL.read_text())
    mean, spread = np.array(usual["mean"]), np.array(usual["cov"]) + np.diag([0.1, 0.02, 0.02, 0.02, 0.02, 0.005, 0.02]) ** 2
    inverse, root, single = np.linalg.inv(spread), np.linalg.cholesky(spread), np.sqrt(np.diag(spread))
    maps = line_maps(image)

    def score(cameras, blurred):
        total = []
        for some in np.array_split(cameras, len(cameras) // 1500 + 1):
            x, y = np.round(project(some, points)).astype(int).transpose(2, 0, 1)
            inside = (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT)
            x, y, floor = x.clip(0, WIDTH - 1), y.clip(0, HEIGHT - 1), len(FLOOR_LINES) * len(ALONG)
            hits = np.concatenate([blurred[0][y[:, :floor], x[:, :floor]], blurred[1][y[:, floor:], x[:, floor:]]], 1) * inside
            total.append(hits.reshape(len(some), len(IMPORTANT), -1).mean(2) @ IMPORTANT)
        away = cameras - mean
        return np.concatenate(total) - UNUSUAL * np.einsum("ni,ij,nj->n", away, inverse, away)

    found = random.multivariate_normal(mean, spread * 1.3, 20000)
    # From blurred to sharp: blur, its gain, rounds, how many go on, the largest step
    for i, (blur, gain, rounds, keep, largest) in enumerate(((9, 5, 14, 250, 0.5), (5, 4, 16, 100, 0.4), (2.5, 2.5, 16, 30, 0.2), (1.2, 1.5, 25, 1, 0.1))):
        blurred = [np.minimum(1, cv2.GaussianBlur(one, (0, 0), blur) * gain) for one in maps]
        if i == 0:
            found = found[np.argsort(-score(found, blurred))[:500]]
        best = score(found, blurred)
        for _ in range(rounds):  # each camera tries 4 random changes and keeps the best
            shape = len(found), 4, 1
            step, how, noise = np.exp(random.uniform(np.log(0.01), np.log(largest), shape)), random.random(shape), random.normal(size=(len(found), 4, 7))
            others = found[random.integers(0, len(found), (2, len(found), 4))]
            change = np.where(how < 0.4, noise @ root.T, np.where(how < 0.8, noise * (random.random(noise.shape) < 0.35) * single, 1.5 * (others[0] - others[1])))
            tried = found[:, None] + step * change
            scores = score(tried.reshape(-1, 7), blurred).reshape(-1, 4)
            top = scores.argmax(1)
            row = np.flatnonzero(scores.max(1) > best)
            found[row], best[row] = tried[row, top[row]], scores[row, top[row]]
        found = found[np.argsort(-best)[:keep]]
        if i in (1, 2) and len(slid := slide_far_line(found[:12])):
            found = np.concatenate([found, slid[np.argsort(-score(slid, blurred))[:150]]])
    return project(found, CORNERS)[0], float(best.max())


def find_court(video_path):
    """(the 4 corners in pixels of this video, how well they fit); takes about 10 seconds."""
    cap = cv2.VideoCapture(str(video_path))
    count, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 30
    pictures = []
    for at in np.linspace(0, min(count - 1, PICTURES * APART * fps), PICTURES):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(at))
        ok, image = cap.read()
        if ok:
            pictures.append(cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA))
    size = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    if not pictures:
        return None, 0
    corners, fit = fit_court(np.median(pictures, axis=0).astype(np.uint8))
    return (corners * size / (WIDTH, HEIGHT)).round().astype(int).tolist(), fit
