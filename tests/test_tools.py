"""Run: python tests/test_tools.py"""
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import label
from pick_frames import MIN_GAP, choose, classify
from score_touches import match


def test_pick():
    conf = [None] * 60
    conf[10:20] = [0.9] * 10
    conf[12] = conf[18] = None
    conf[15] = 0.35
    conf[50] = 0.8
    out = [False] * 60
    out[18] = True
    groups = classify(conf, out)
    assert 15 in groups["unsure"] and 50 in groups["suspicious"] and 12 in groups["missed"]
    assert 18 in groups["random"] and 22 in groups["random"]  # out of frame / not seen again
    picked = sorted(choose(groups, 8, random.Random(0)))
    assert 0 < len(picked) <= 8
    assert all(b - a >= MIN_GAP for a, b in zip(picked, picked[1:]))


def test_save():
    with tempfile.TemporaryDirectory() as folder:
        label.DATA = Path(folder)
        for name, boxes, split, expected in [("a_b_0000600_004", [[10, 20, 30, 60]] * 2, "val", "0 0.200000 0.400000 0.200000 0.400000\n" * 2),
                                           ("a_b_0000150_004", [], "train", "")]:
            image = Path(folder) / f"{name}.jpg"
            image.touch()
            moved, text = label.save(image, boxes, 100, 100)
            assert moved.exists() and not image.exists() and moved.parent.name == split
            assert text.read_text() == expected


def test_load_touches():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "a.touches.json"
        path.write_text("[5, 9]")
        assert label.load_touches(path) == {5: [None, None], 9: [None, None]}
        path.write_text('{"5": "serve", "9": ["set", "near"]}')
        assert label.load_touches(path) == {5: ["serve", None], 9: ["set", "near"]}


def test_match():
    assert match([213, 214], [214, 215]) == {213: 214, 214: 215}  # in order, not crossed
    assert match([10, 50], [12, 30, 49]) == {10: 12, 50: 49}
    assert match([10], [16]) == {}


if __name__ == "__main__":
    test_pick()
    test_save()
    test_load_touches()
    test_match()
    print("ok")
