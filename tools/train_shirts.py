"""Train models/shirt_numbers.onnx, which reads shirt numbers, on made-up shirts. Needs Windows fonts.

python tools/train_shirts.py --minutes 12
Backgrounds are cut from the videos in data/videos.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from torch.nn.functional import log_softmax, nll_loss

SIZE, CANVAS = 64, 160  # px, what the model sees and what a shirt is drawn on
FONTS = [path for name in ("arialbd ariblk impact bahnschrift verdanab tahomabd trebucbd calibrib seguibl segoeuib framd "
                           "GOTHICB consolab courbd georgiab corbelb candarab lucon").split()
         if (path := Path(f"C:/Windows/Fonts/{name}.ttf")).exists()]
fonts = {}


def font(r, size):
    key = int(r.integers(len(FONTS))), int(size)
    if key not in fonts:
        fonts[key] = ImageFont.truetype(str(FONTS[key[0]]), key[1])
    return fonts[key]


def colour(r):
    if r.random() < 0.5:
        return tuple(int(v) for v in r.integers(0, 256, 3))
    return (int(r.integers(0, 60) if r.random() < 0.5 else r.integers(190, 256)),) * 3


def brightness(rgb):
    return 0.3 * rgb[0] + 0.59 * rgb[1] + 0.11 * rgb[2]


def shirt(r, backgrounds):
    """(picture, number), with 0 for a shirt without one."""
    number = 0 if r.random() < 0.18 else int(r.integers(1, 26) if r.random() < 0.6 else r.integers(1, 100))
    cloth, print_ = colour(r), colour(r)
    while abs(brightness(cloth) - brightness(print_)) <= 70:
        print_ = colour(r)
    image = np.full((CANVAS, CANVAS, 3), cloth, float)
    if r.random() < 0.35:  # a second colour fading in
        down = np.linspace(0, 1, CANVAS)[:, None, None] ** r.uniform(1, 3)
        image = image * (1 - down) + np.array(colour(r), float) * down
    image = Image.fromarray(image.astype(np.uint8))
    draw = ImageDraw.Draw(image)
    size, x, y = r.uniform(58, 110), 80 + r.normal(0, 13), 80 + r.normal(0, 13)
    if number:
        edge = int(r.integers(0, 6)) if r.random() < 0.3 else 0
        draw.text((x, y), str(number), font=font(r, size), fill=print_, anchor="mm", stroke_width=edge, stroke_fill=colour(r) if edge else None)
    above, below = y - size * 0.36, y + size * 0.36
    for line, chance in ((above - r.uniform(8, 26), 0.8), (below + r.uniform(10, 24), 0.7), (below + r.uniform(28, 50), 0.6)):
        if r.random() < chance:  # the name and sponsors
            text = "".join(chr(r.integers(65, 91)) for _ in range(r.integers(3, 11)))
            draw.text((x, line), text, font=font(r, r.integers(9, 24)), fill=print_ if r.random() < 0.8 else colour(r), anchor="mm")

    # The player turns and leans, in front of something else
    turn = np.float32([[r.uniform(0.5, 1.1), r.normal(0, 0.13), 0], [r.normal(0, 0.13), r.uniform(0.85, 1.1), 0]])
    turn[:, 2] = 80 - turn[:, :2] @ [80, 80]
    body = np.zeros((CANVAS, CANVAS), np.uint8)
    cv2.ellipse(body, (80, 95), (int(r.uniform(55, 120)), int(r.uniform(85, 150))), 0, 0, 360, 255, -1)
    body = cv2.warpAffine(body, turn, body.shape)[..., None] / 255
    behind = cv2.resize(backgrounds[r.integers(len(backgrounds))], (CANVAS, CANVAS))
    image = cv2.warpAffine(np.array(image), turn, (CANVAS, CANVAS), borderMode=cv2.BORDER_REPLICATE) * body + behind * (1 - body)

    # Creases, light, blur, few pixels, noise
    creases = cv2.resize(r.normal(1, 0.16, (5, 5)).astype(np.float32), (CANVAS, CANVAS), interpolation=cv2.INTER_CUBIC)
    image = image.astype(np.float32) * creases[..., None] * r.uniform(0.6, 1.15) + r.uniform(-15, 25)
    image = cv2.GaussianBlur(image, (0, 0), r.uniform(0.3, 2.8))
    if r.random() < 0.3:
        length = int(r.integers(3, 12))
        image = cv2.blur(image, (length, 1) if r.random() < 0.6 else (1, length))
    pixels = int(r.integers(22, 64))
    image = cv2.resize(image, (pixels, pixels), interpolation=cv2.INTER_AREA)
    image = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC) + r.normal(0, r.uniform(1, 9), (SIZE, SIZE, 3))
    image = image.clip(0, 255).astype(np.uint8)
    if r.random() < 0.5:
        image = cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(r.integers(25, 90))])[1], 1)
    return image, number


def cut_backgrounds():
    r, cuts = np.random.default_rng(1), []
    for video in sorted(Path("data/videos").glob("*.mp4")):
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.integers(100, 1500)))
        ok, frame = cap.read()
        for _ in range(12 if ok else 0):
            size = int(r.integers(50, 160))
            y, x = int(r.integers(0, frame.shape[0] - size)), int(r.integers(0, frame.shape[1] - size))
            cuts.append(cv2.cvtColor(cv2.resize(frame[y:y + size, x:x + size], (SIZE, SIZE)), cv2.COLOR_BGR2RGB))
    return cuts


class Shirts(torch.utils.data.IterableDataset):
    def __init__(self, backgrounds):
        self.backgrounds = backgrounds

    def __iter__(self):
        r = np.random.default_rng([torch.utils.data.get_worker_info().id, time.time_ns()])
        cv2.setNumThreads(1)
        while True:
            image, number = shirt(r, self.backgrounds)
            yield torch.from_numpy(image.transpose(2, 0, 1).copy()).float(), number


class Reader(nn.Module):
    """Probabilities of no number and 1..99, from RGB pictures."""

    def __init__(self):
        super().__init__()
        layers, last = [nn.Conv2d(3, 24, 5, stride=2, padding=2, bias=False), nn.BatchNorm2d(24), nn.ReLU()], 24
        for width in (48, 96, 128):
            for channels in (last, width):
                layers += [nn.Conv2d(channels, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU()]
            layers.append(nn.MaxPool2d(2))
            last = width
        self.net = nn.Sequential(*layers, nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 16, 256), nn.ReLU(), nn.Linear(256, 21))
        self.register_buffer("tens", torch.tensor([10 if n < 10 else n // 10 for n in range(100)]))  # 10 is none
        self.register_buffer("units", torch.tensor([n % 10 for n in range(100)]))

    def forward(self, x):
        out = self.net((x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 5))
        return (log_softmax(out[:, :11], 1)[:, self.tens] + log_softmax(out[:, 11:], 1)[:, self.units]).exp()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the reader of shirt numbers")
    parser.add_argument("--minutes", type=float, default=12)
    parser.add_argument("-o", "--output", default="models/shirt_numbers.onnx")
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = Reader()
    optimizer = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.01)
    batches = iter(torch.utils.data.DataLoader(Shirts(cut_backgrounds()), 128, num_workers=4))
    start, step, right = time.time(), 0, []
    while (done := (time.time() - start) / 60 / args.minutes) < 1:
        optimizer.param_groups[0]["lr"] = 2e-3 * min(1, (step + 1) / 100) * (1 + np.cos(np.pi * done)) / 2 + 1e-5
        images, numbers = next(batches)
        found = model(images)
        loss = nll_loss((found + 1e-9).log(), numbers)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        right.append((found.argmax(1) == numbers).float().mean().item())
        step += 1
        if step % 100 == 0:
            print(f"{done:.0%}, {np.mean(right[-100:]):.0%} of made-up shirts read right", flush=True)
    model.eval()
    torch.onnx.export(model, torch.zeros(2, 3, SIZE, SIZE), args.output, input_names=["x"], output_names=["p"],
                      dynamic_axes={"x": {0: "n"}, "p": {0: "n"}}, dynamo=False)
    print(f"Saved {args.output}")
