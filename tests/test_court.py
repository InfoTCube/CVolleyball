import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from court import CORNERS, FLOOR_LINES, GOOD_FIT, HEIGHT, NET_EDGES, WIDTH, fit_court, project


def test_fit_court():
    camera = np.array([[4.8, 2.6, 1.7, 0.03, 0.17, 0, 0.4]])  # not quite in the middle
    picture = np.full((HEIGHT, WIDTH, 3), (60, 90, 120), np.uint8)
    for line in FLOOR_LINES + NET_EDGES:
        ends = np.int32(project(camera, line[[0, -1]])[0].round())
        cv2.line(picture, *map(tuple, ends.tolist()), (250, 250, 250), 2)
    cv2.line(picture, (0, 500), (959, 380), (250, 250, 250), 2)  # lines of other games
    cv2.ellipse(picture, (480, 420), (200, 60), 0, 0, 360, (250, 250, 250), 2)
    corners, fit = fit_court(picture)
    assert fit > GOOD_FIT and np.abs(corners - project(camera, CORNERS)[0]).max() < 8
    assert fit_court(np.full((HEIGHT, WIDTH, 3), 90, np.uint8))[1] < GOOD_FIT  # no court


if __name__ == "__main__":
    test_fit_court()
    print("ok")
