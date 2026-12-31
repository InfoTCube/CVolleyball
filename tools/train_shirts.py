"""Train the reader of far-side shirt numbers: PARSeq tiny (Apache 2.0), made-up shirts behind a net, and marked players.

python train_shirts.py --minutes 60 -o /kaggle/working
For a graphics card, as on Kaggle. Needs next to it: strhub and parseq_tiny.pt from https://github.com/baudm/parseq, fonts/*.ttf,
players/*.jpg (pictures of one player side by side), numbers.json with their numbers and back.npy with backgrounds.
Tested twice, each time on teams it has not seen; then trained once more on everything for the program.
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn.functional import cross_entropy, interpolate

from strhub.models.parseq.model import PARSeq

HERE = Path(__file__).parent
P = 128  # px, what the reader sees: 0.38 of the player's height around the chest
BOS, EOS = 95, 0  # digit d is d + 1
FONTS = sorted((HERE / "fonts").glob("*.ttf"))
fonts = {}


class Reader(PARSeq):
    def __init__(self):
        super().__init__(97, 25, (P, P), (4, 8), 192, 3, 4, 12, 6, 4, 1, True, 1, 0.1)

    def start(self):
        weights = torch.load(HERE / "parseq_tiny.pt", map_location="cpu", weights_only=True)
        weights = {key.removeprefix("model."): value for key, value in weights.items()}
        places = weights["encoder.pos_embed"].reshape(1, 8, 16, -1).permute(0, 3, 1, 2)
        weights["encoder.pos_embed"] = interpolate(places, (P // 4, P // 8), mode="bicubic").flatten(2).transpose(1, 2)
        self.load_state_dict(weights)
        return self

    def steps(self, memory, digits):
        """Scores of nothing, 0..9 at each place, given the digits before it."""
        context = torch.cat([torch.full_like(digits[:, :1], BOS), digits], 1)
        size = context.shape[1]
        mask = torch.triu(torch.ones(size, size, dtype=torch.bool, device=memory.device), 1)
        return self.head(self.decode(context, memory, mask, tgt_query_mask=mask))[..., :11]

    def forward(self, images):
        """Probabilities of no number and 1..99."""
        memory, result = self.encode(images), []
        for digit in range(1, 10):
            p = self.steps(memory, torch.full((len(images), 1), digit + 1, device=images.device)).softmax(-1)
            result.append((p[:, 0], p[:, 1]))
        first = result[0][0]
        ones = torch.stack([first[:, EOS]] + [first[:, d + 1] * result[d - 1][1][:, EOS] for d in range(1, 10)], 1)
        return torch.cat([ones] + [first[:, d + 1:d + 2] * result[d - 1][1][:, 1:] for d in range(1, 10)], 1)


def font(r, size):
    key = int(r.integers(len(FONTS))), int(size), r.random() < 0.5
    if key not in fonts:
        fonts[key] = ImageFont.truetype(str(FONTS[key[0]]), key[1])
        try:  # fonts with a choice of weights
            low, high = fonts[key].get_variation_axes()[0]["minimum"], fonts[key].get_variation_axes()[0]["maximum"]
            fonts[key].set_variation_by_axes([high if key[2] else (low + high) / 2])
        except OSError:
            pass
    return fonts[key]


def colour(r):
    if r.random() < 0.5:
        return tuple(int(v) for v in r.integers(0, 256, 3))
    return (int(r.integers(0, 60) if r.random() < 0.5 else r.integers(190, 256)),) * 3


def light(rgb):
    return 0.3 * rgb[0] + 0.59 * rgb[1] + 0.11 * rgb[2]


def made_up(r, back):
    number, C = 0 if r.random() < 0.12 else int(r.integers(1, 26) if r.random() < 0.5 else r.integers(1, 100)), 192
    cloth, ink = colour(r), colour(r)
    apart = 60
    if r.random() < 0.35:  # pale digits, such as grey on white
        apart, tone = 20, r.choice([-1, 1]) * r.uniform(25, 60)
        ink = tuple(int(v) for v in np.clip(np.array(cloth) + tone, 0, 255))
    while abs(light(cloth) - light(ink)) <= apart:
        ink = colour(r)
    image = Image.new("RGB", (C, C), cloth)
    draw = ImageDraw.Draw(image)
    x, y, size = C / 2 + r.normal(0, 12), C * r.uniform(0.3, 0.65), r.uniform(26, 58)
    if r.random() < 0.35:
        cut = int(r.integers(0, C))
        draw.rectangle((0, cut, C, C) if r.random() < 0.5 else (cut, 0, C, C), fill=colour(r))
    under = light(np.array(image)[int(y), int(x)])
    if abs(under - light(ink)) <= apart:
        ink = (255,) * 3 if under < 128 else (0,) * 3
    if r.random() < 0.7:
        draw.ellipse((C / 2 - 24, -26, C / 2 + 24, 20), fill=(190, 140, 115))
    for _ in range(r.integers(1, 6)):  # the name and sponsors
        word = "".join(chr(r.integers(65, 91)) for _ in range(r.integers(2, 9)))
        down = y + r.choice([-1, 1]) * (size * 0.5 + r.uniform(8, 60))
        draw.text((C / 2 + r.normal(0, 30), down), word, font=font(r, r.integers(8, 28)), fill=ink if r.random() < 0.7 else colour(r), anchor="mm")
    if number:
        edge = int(r.integers(1, 4)) if r.random() < 0.25 else 0
        draw.text((x, y), str(number), font=font(r, size), fill=ink, anchor="mm", stroke_width=edge, stroke_fill=colour(r) if edge else None)
    turn = np.float32([[r.uniform(0.55, 1.1), r.normal(0, 0.1), 0], [r.normal(0, 0.08), r.uniform(0.8, 1.1), 0]])
    turn[:, 2] = C / 2 - turn[:, :2] @ [C / 2, C / 2]
    body = np.zeros((C, C), np.uint8)
    cv2.ellipse(body, (C // 2, int(C * 0.6)), (int(r.uniform(60, 105)), int(r.uniform(100, 150))), 0, 0, 360, 255, -1)
    body = cv2.warpAffine(body, turn, (C, C))[..., None] / 255
    image = cv2.warpAffine(np.array(image), turn, (C, C), borderMode=cv2.BORDER_REPLICATE) * body
    image = image + cv2.resize(back[r.integers(len(back))], (C, C)) * (1 - body)
    image = image * cv2.resize(r.normal(1, 0.14, (6, 6)).astype(np.float32), (C, C), interpolation=cv2.INTER_CUBIC)[..., None]
    if r.random() < 0.65:  # the net
        gap, net = r.uniform(9, 24), np.zeros((C, C), np.float32)
        a, b = r.uniform(0, gap, 2)
        for k in range(int(C / gap) + 1):
            cv2.line(net, (int(a + k * gap), 0), (int(a + k * gap + r.normal(0, 1)), C), 1.0, 1 + int(r.random() < 0.3))
            cv2.line(net, (0, int(b + k * gap)), (C, int(b + k * gap)), 1.0, 1 + int(r.random() < 0.3))
        net = cv2.GaussianBlur(net, (0, 0), r.uniform(0.5, 1.3))[..., None] * r.uniform(0.15, 0.9)
        image = image * (1 - net) + net * (r.uniform(0, 70) if r.random() < 0.75 else r.uniform(180, 255))
    if r.random() < 0.3:  # its tape
        top = int((r.uniform(0, 0.2) if r.random() < 0.5 else r.uniform(0.75, 1)) * C)
        cv2.rectangle(image, (0, top), (C, top + int(r.uniform(10, 20))), (205, 40, 95) if r.random() < 0.7 else (235,) * 3, -1)
    pixels = int(r.integers(38, 120))
    image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), r.uniform(0.3, 2.8))
    image = cv2.resize(cv2.resize(image, (pixels, pixels), interpolation=cv2.INTER_AREA), (P, P), interpolation=cv2.INTER_CUBIC)
    image = image.clip(0, 255).astype(np.uint8)
    if r.random() < 0.4:
        image = cv2.imdecode(cv2.imencode(".jpg", image, [1, int(r.integers(30, 90))])[1], 1)
    return image, number


def chest(image, r=None):
    """The middle 0.38 of the player's height from a 160 px picture, which shows 0.55."""
    scale = P / (160 * 0.38 / 0.55)
    turn, x, y = np.eye(2, dtype=np.float32) * scale, 80, 80
    if r is not None:
        turn = np.float32([[r.uniform(0.85, 1.15), r.normal(0, 0.08)], [r.normal(0, 0.06), 1]]) * scale * r.uniform(0.85, 1.2)
        x, y = 80 + r.normal(0, 7), 80 + r.normal(0, 7)
    move = np.array([P / 2, P / 2]) - turn @ [x, y]
    return cv2.warpAffine(image, np.float32(np.hstack([turn, move[:, None]])), (P, P), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def spoil(image, r):
    image = image.astype(np.float32)
    if r.random() < 0.5:
        image = image[:, :, r.permutation(3)]
    if r.random() < 0.15:
        image = 255 - image
    image = image * r.uniform(0.6, 1.3, 3 if r.random() < 0.5 else 1) + r.uniform(-25, 25)
    if r.random() < 0.3:
        image = cv2.GaussianBlur(image, (0, 0), r.uniform(0.3, 1.4))
    return (image + r.normal(0, r.uniform(0, 8), image.shape)).clip(0, 255).astype(np.uint8)


class Pictures(torch.utils.data.IterableDataset):
    def __init__(self, players, back, real):
        self.back, self.real, self.by = back, real, {}
        for name, number in players.items():
            self.by.setdefault(number, []).append(strip(name))

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        r = np.random.default_rng([info.id if info else 0, time.time_ns()])
        cv2.setNumThreads(1)
        kinds = sorted(self.by)
        many = np.array([len(self.by[n]) for n in kinds]) ** 0.5
        while True:
            if r.random() >= self.real:
                image, number = made_up(r, self.back)
            else:
                number = kinds[r.choice(len(kinds), p=many / many.sum())]
                pictures = self.by[number][r.integers(len(self.by[number]))]
                some = r.permutation(len(pictures))[:1 if r.random() < 0.6 else r.integers(2, 17)]
                image = chest(pictures[some].mean(0).astype(np.uint8), r)
            yield torch.from_numpy(spoil(image, r).transpose(2, 0, 1).copy()), number


def strip(name):
    image = cv2.imread(str(HERE / "players" / f"{name}.jpg"))[:, :, ::-1]
    return np.stack(np.split(image, image.shape[1] // 160, axis=1))


def ready(images, device):
    return images.to(device, non_blocking=True).float() / 127.5 - 1


def train(model, data, minutes, rate, device, workers, batch, name):
    loader = iter(torch.utils.data.DataLoader(data, batch, num_workers=workers, pin_memory=device == "cuda"))
    optimizer = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.05)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    begin, step, right, told = time.time(), 0, [], 0
    model.train()
    while (done := (time.time() - begin) / 60 / minutes) < 1:
        for group in optimizer.param_groups:
            group["lr"] = rate * min(1, (step + 1) / 200) * (1 + np.cos(np.pi * done)) / 2 + 1e-6
        images, numbers = next(loader)
        numbers = numbers.to(device)
        two = numbers >= 10
        first = torch.where(two, numbers // 10, numbers) + 1
        first[numbers == 0] = EOS
        second = torch.where(two, numbers % 10 + 1, EOS)
        with torch.autocast(device, enabled=device == "cuda"):
            scores = model.steps(model.encode(ready(images, device)), first.clamp(min=1)[:, None]).float()
        loss = cross_entropy(scores[:, 0], first, label_smoothing=0.05)
        loss = loss + cross_entropy(scores[:, 1], torch.where(numbers > 0, second, -100), label_smoothing=0.05)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        if step % 10 == 0:
            right.append(((scores[:, 0].argmax(1) == first) & ((numbers == 0) | (scores[:, 1].argmax(1) == second))).float().mean().item())
        if done * 5 >= told + 1 and right:
            told += 1
            print(f"{name}: {done:.0%}, {step} steps, {np.mean(right[-20:]):.0%} of the training pictures read right", flush=True)


@torch.no_grad()
def test(model, players, device):
    """{player: (number, probabilities in up to 8 single pictures and then in all of them combined)}"""
    model.eval()
    result = {}
    for name, number in players.items():
        pictures = strip(name)
        some = [pictures[i] for i in np.unique(np.linspace(0, len(pictures) - 1, 8).astype(int))]
        ordered = np.sort(pictures, 0)
        cut = len(pictures) // 4
        images = np.stack([chest(image) for image in some + [ordered[cut:len(pictures) - cut].mean(0).astype(np.uint8)]])
        result[name] = number, model(ready(torch.from_numpy(images.transpose(0, 3, 1, 2)), device)).float().cpu().numpy()
    return result


def show(result, name):
    for way, scores in (("single pictures", lambda p: np.log(p[:-1] + 0.01).mean(0)), ("combined picture", lambda p: np.log(p[-1] + 0.01)),
                        ("both", lambda p: np.log(p[:-1] + 0.01).mean(0) + np.log(p[-1] + 0.01))):
        found = []
        for number, p in result.values():
            order = np.argsort(-scores(p))
            found.append((number, order[0], scores(p)[order[0]] - scores(p)[order[1]]))
        real = [f for f in found if f[0]]
        line = f"RESULT {name}, {way}: {sum(n == b for n, b, _ in real)} of {len(real)} right"
        for sure in (1, 2):
            line += f" | sure {sure}: {sum(n == b and s > sure for n, b, s in real)} right"
            line += f" {sum(b not in (0, n) and s > sure for n, b, s in real)} wrong"
            line += f" {sum(b > 0 and s > sure for n, b, s in found if not n)} on unreadable"
        print(line, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("-o", "--output", type=Path, default=Path("."))
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    players = json.loads((HERE / "numbers.json").read_text())
    back = np.load(HERE / "back.npy")
    groups = {name: name.startswith(("matchset", "warszawa", "rzeszow")) for name in players}
    print(device, len(players), "players,", len(FONTS), "fonts", flush=True)
    model = Reader().start().to(device)
    share = args.minutes / 10
    options = dict(device=device, workers=args.workers, batch=args.batch)
    train(model, Pictures({}, back, 0), share * 4, 4e-4, name="made-up shirts", **options)
    base = {key: value.clone() for key, value in model.state_dict().items()}
    show(test(model, players, device), "made-up shirts only")
    results = {}
    for big in (True, False):
        model.load_state_dict(base)
        name = "big match not seen" if big else "other matches not seen"
        train(model, Pictures({p: n for p, n in players.items() if groups[p] != big}, back, 0.5), share * 2, 2e-4, name=name, **options)
        found = test(model, {p: n for p, n in players.items() if groups[p] == big}, device)
        show(found, name)
        results |= found
    show(results, "ALL")
    pickle.dump(results, open(args.output / "far_results.pkl", "wb"))
    model.load_state_dict(base)
    train(model, Pictures(players, back, 0.5), share * 2, 2e-4, name="for the program", **options)
    torch.save(model.state_dict(), args.output / "far.pt")
    print("Done: far.pt and far_results.pkl", flush=True)
