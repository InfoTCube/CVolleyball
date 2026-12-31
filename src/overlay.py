"""Draws the live view of receptions. Cards are painted only when what they show changes, then pasted on every frame."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from reception import POSITIVE, TEAMS, camera_matrix, per_player, to_pixels

GRADES = {"#": ("Perfect", (52, 211, 120)), "+": ("Positive", (250, 204, 60)), "!": ("Neutral", (251, 146, 60)),
          "-": ("Poor", (248, 92, 92)), "/": ("Overpass", (178, 130, 255)), "=": ("Lost", (248, 92, 92))}  # RGB
WHITE, DIM, DARK = (255, 255, 255), (160, 170, 185), (13, 18, 28)
ZOOM = 0.7  # of the cards at the bottom left, drawn at full size
GRADE_PLACE, PLAYER_PLACE = (40, 879), (586, 879)
SERVED, LOST_SEEN, PENDING, FLIGHT, CARD = 45, 60, 115, 60, 150  # 1/30 s; how long each stays in the picture


def font(size, bold=True):
    try:
        return ImageFont.truetype("segoeuib.ttf" if bold else "seguisb.ttf", size)
    except OSError:  # not on Windows
        return ImageFont.load_default(size)


def fitting(draw, text, size, width):
    """The biggest bold font up to this size in which the text is not wider than this."""
    while size > 8 and draw.textlength(text, font=font(size)) > width:
        size -= 2
    return font(size)


class Overlay:
    def __init__(self, tracker):
        self.tracker = tracker
        self.cards = {}  # place: (what it shows, colours times opacity, the rest of the opacity)

    def paste(self, frame, place, shows, size, paint, zoom=1):
        """Put a card at a place given for a 1920x1080 picture; paint(draw, *shows) draws its inside."""
        if self.cards.get(place, (None,))[0] != shows:
            image = Image.new("RGBA", size)
            draw = ImageDraw.Draw(image, "RGBA")
            draw.rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), 22, fill=(*DARK, 215), outline=(255, 255, 255, 45), width=2)
            paint(draw, *shows)
            scale = zoom * frame.shape[0] / 1080
            card = cv2.resize(np.asarray(image), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            opacity = np.repeat(card[..., 3:], 3, axis=2)
            self.cards[place] = shows, cv2.multiply(card[..., 2::-1], opacity, scale=1 / 255), 255 - opacity
        _, colours, rest = self.cards[place]
        x, y = (int(v * frame.shape[0] / 1080) for v in place)
        part = frame[y:y + colours.shape[0], x:x + colours.shape[1]]
        colours, rest = colours[:part.shape[0], :part.shape[1]], rest[:part.shape[0], :part.shape[1]]
        cv2.add(cv2.multiply(part, rest, scale=1 / 255), colours, dst=part)

    def draw(self, frame, now):
        """Draw on the picture of frame number now everything that is known about it by now."""
        tracker = self.tracker
        touches = [touch for touch in zip(tracker.touches, (kind for kind, _ in tracker.contacts), tracker.teams) if touch[0] <= now]
        graded = {}  # reception: (team, what grade gave, frames since the next touch); only what is known by now
        for reception, (team, result) in sorted(tracker.receptions.items()):
            following = next((touch[0] for touch in touches if touch[0] > reception), now + 1)
            lost = result.done() and result.result()[0] == "="
            following = min(following, reception + (LOST_SEEN if lost else PENDING))  # nobody reached it
            if following <= now and result.done():
                graded[reception] = team, result.result(), now - following

        last = max((i for i, touch in enumerate(touches) if touch[1] in ("serve", "reception")), default=None)
        start, kind, team = touches[last] if last is not None else (-CARD, None, None)
        self.draw_ball(frame, now, touches[last - 1][0] if kind == "reception" and last and touches[last - 1][1] == "serve" else start,
                       kind == "serve" and now - start < SERVED or kind == "reception" and start not in graded and now - start < PENDING)
        if kind == "reception" and start in graded and graded[start][2] < CARD:
            _, (mark, metres, flight, sure), shown = graded[start]
            if mark and flight is not None:
                if shown < FLIGHT:
                    self.draw_zones(frame, team)
                    self.draw_flight(frame, mark, flight)
                self.paste(frame, (1530, 650), (team, mark, tuple(map(tuple, np.round(flight[:, :2], 2)))), (350, 390), self.paint_court)
            peak = None if flight is None or len(flight) < 2 else round(float(flight[:, 2].max()), 1)
            self.paste(frame, GRADE_PLACE, (mark, sure, metres and round(metres, 1), peak, team), (760, 230), self.paint_grade, ZOOM)
            if number := tracker.number_of(start, team):
                name = tracker.names_at.get((start, team), {}).get(str(number), "")
                self.paste(frame, PLAYER_PLACE, (number, name), (280, 230), self.paint_player, ZOOM)
        elif kind == "reception" and start not in graded and now - start < PENDING:
            self.draw_zones(frame, team)
            self.paste(frame, (1530, 650), (team, None, ()), (350, 390), self.paint_court)
            self.paste(frame, GRADE_PLACE, ("Pass in the air", f"Reception, {team} side", int(now - start) // 5 % 3), (760, 230), self.paint_waiting, ZOOM)
        elif kind == "serve" and now - start < SERVED:
            self.paste(frame, GRADE_PLACE, ("Serve", "Reception coming", int(now - start) // 5 % 3), (760, 230), self.paint_waiting, ZOOM)

        for (reception, team), box in tracker.receivers.items():
            if -4 <= now - reception <= 12 and (reception, "reception", team) in touches and box.done() and box.result():
                self.draw_receiver(frame, box.result())
        marks = {team: () for team in TEAMS}
        for reception, (side, result, _) in graded.items():
            marks[tracker.team_at(reception, side)] += result[::3],
        self.paste(frame, (40, 40), (*tracker.team_names.values(), *marks.values(), tracker.team_at(now, "near")), (1020, 164), self.paint_marks)
        return frame

    def draw_ball(self, frame, now, since, moving):
        """A ring around the ball, and its path since the serve until the pass is over."""
        scale = frame.shape[0] / 1080
        path = [point for point in self.tracker.path if since <= point[0] <= now]
        for a, b in zip(path, path[1:]) if moving else ():
            if b[0] - a[0] <= 6:
                cv2.line(frame, a[1:3], b[1:3], (255, 255, 255), max(2, round(4 * scale)), cv2.LINE_AA)
        for number, x, y, size in path[-1:]:
            if number == now:
                cv2.circle(frame, (x, y), int(size / 2 + 8 * scale), (60, 230, 255), max(2, round(4 * scale)), cv2.LINE_AA)

    def draw_receiver(self, frame, box):
        left, _, right, bottom = map(int, box)
        size = (right - left) // 2, max((right - left) // 7, 3)
        cv2.ellipse(frame, ((left + right) // 2, bottom), size, 0, 0, 360, (255, 255, 255), max(2, round(4 * frame.shape[0] / 1080)), cv2.LINE_AA)

    def pixels(self, frame, points):
        matrix = camera_matrix(self.tracker.court_corners, frame.shape[1], frame.shape[0])
        return np.int32(np.clip(to_pixels(matrix, np.asarray(points, float)), -5000, 9000))

    def draw_zones(self, frame, team):
        """Their edges only: colouring the floor behind the players needs another model."""
        if camera_matrix(self.tracker.court_corners, frame.shape[1], frame.shape[0]) is None:
            return
        spot, away = (9 - self.tracker.setter_spot, -1) if team == "near" else (self.tracker.setter_spot, 1)
        angle = np.linspace(0, np.pi, 40)
        for name, radius in zip("#+!", self.tracker.zones):
            arc = np.stack([spot + radius * np.cos(angle), 9 + away * radius * np.sin(angle), 0 * angle], axis=1)
            cv2.polylines(frame, [self.pixels(frame, arc)], False, GRADES[name][1][::-1], max(1, round(3 * frame.shape[0] / 1080)), cv2.LINE_AA)

    def draw_flight(self, frame, mark, flight):
        """The pass, and the spot on the floor under the place where it was met."""
        scale = frame.shape[0] / 1080
        colour = GRADES[mark][1][::-1]
        cv2.polylines(frame, [self.pixels(frame, flight)], False, colour, max(2, round(5 * scale)), cv2.LINE_AA)
        top, floor = (tuple(map(int, point)) for point in self.pixels(frame, [flight[-1], (*flight[-1][:2], 0)]))
        cv2.line(frame, top, floor, (255, 255, 255), max(1, round(2 * scale)), cv2.LINE_AA)
        for size, fill in ((1.3, (255, 255, 255)), (1, colour)):
            cv2.ellipse(frame, floor, (int(20 * size * scale), int(8 * size * scale)), 0, 0, 360, fill, -1, cv2.LINE_AA)

    def paint_marks(self, draw, first_name, second_name, first, second, near):
        """The last receptions of each team, and the side it is on now."""
        for y, team, name, marks in zip((46, 118), TEAMS, (first_name, second_name), (first, second)):
            known = [mark for mark, _ in marks if mark]
            draw.text((26, y), name, font=fitting(draw, name, 28, 190), fill=WHITE, anchor="lm")
            draw.text((228, y + 1), "near" if team == near else "far", font=font(20, False), fill=DIM, anchor="lm")
            for i, (mark, sure) in enumerate(marks[-7:]):
                x = 290 + i * 66
                self.paint_mark(draw, (x, y - 28, x + 56, y + 28), mark, sure)
            if known:
                share = sum(mark in POSITIVE for mark in known) / len(known)
                draw.text((994, y), f"{share:.0%} positive", font=font(28), fill=WHITE, anchor="rm")

    def paint_mark(self, draw, box, mark, sure):
        """A filled tile, or only its edge and a question mark for a guess."""
        colour, size = GRADES.get(mark, ("", DIM))[1], box[3] - box[1]
        middle = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2 - size * 0.02
        draw.rounded_rectangle(box, size // 5, fill=colour if sure else DARK, outline=colour, width=max(3, size // 26))
        text = (mark or "") + ("" if sure else "?")
        draw.text(middle, text, font=font(int(size * (0.7 if sure else 0.54))), fill=DARK if sure else colour, anchor="mm")

    def paint_waiting(self, draw, title, text, dot):
        draw.rounded_rectangle((35, 35, 195, 195), 32, outline=(255, 255, 255, 90), width=4)
        for i in range(3):
            draw.ellipse((75 + i * 32, 107, 91 + i * 32, 123), fill=(255, 255, 255, 230 if i == dot else 80))
        draw.text((230, 88), title, font=font(60), fill=WHITE, anchor="lm")
        draw.text((232, 154), text, font=font(34, False), fill=DIM, anchor="lm")

    def paint_grade(self, draw, mark, sure, metres, peak, team):
        name, colour = GRADES.get(mark, ("Unsure", DIM))
        self.paint_mark(draw, (35, 35, 195, 195), mark, sure)
        draw.text((230, 66), name + ("" if sure or not mark else "?"), font=font(68), fill=colour, anchor="lm")
        text = (f"{'' if sure else '≈ '}{metres:.1f} m from the setter's spot" if metres is not None else "No grade" if not mark
                else "Straight back over the net" if mark == "/" else "Nobody reached the pass")
        draw.text((232, 134), text, font=font(34, False), fill=WHITE, anchor="lm")
        draw.text((232, 180), "Not sure, the ball was partly hidden" if not sure else f"Pass peaked at {peak:.1f} m" if peak else f"Reception, {team} side", font=font(30, False), fill=DIM, anchor="lm")

    def paint_player(self, draw, number, name):
        """Who received: a shirt with their number, and the name if it is known."""
        shirt = [(105, 24), (140, 42), (175, 24), (232, 56), (212, 96), (190, 86), (190, 162), (90, 162), (90, 86), (68, 96), (48, 56)]
        draw.polygon(shirt, fill=(238, 242, 248))
        draw.line([*shirt, shirt[0]], fill=(238, 242, 248), width=10, joint="curve")
        draw.text((140, 102), str(number), font=font(82), fill=DARK, anchor="mm")
        draw.text((140, 198), name or "Received", font=fitting(draw, name, 36, 250) if name else font(36, False), fill=WHITE if name else DIM, anchor="mm")

    def paint_court(self, draw, team, mark, flight):
        """The receiving half from above, facing the same way as the video."""
        size, left, top = 32, 31, 60
        near = team == "near"
        draw.text((left, 30), "From above", font=font(24, False), fill=DIM, anchor="lm")
        net = top if near else top + 9 * size
        spot = left + (9 - self.tracker.setter_spot if near else self.tracker.setter_spot) * size
        draw.rectangle((left, top, left + 9 * size, top + 9 * size), fill=(38, 52, 72))
        half = Image.new("RGBA", (9 * size, 9 * size))  # cuts the zones off at the sidelines
        inside = ImageDraw.Draw(half)
        for name, radius in reversed(list(zip("#+!", self.tracker.zones))):
            r = radius * size
            inside.ellipse((spot - left - r, net - top - r, spot - left + r, net - top + r), fill=(*GRADES[name][1], 110),
                           outline=GRADES[name][1], width=3)
        draw._image.alpha_composite(half, (left, top))
        draw.rectangle((left, top, left + 9 * size, top + 9 * size), outline=WHITE, width=2)
        draw.line((left - 10, net, left + 9 * size + 10, net), fill=WHITE, width=6)
        points = [(left + np.clip(x, -0.5, 9.5) * size, top + np.clip(9 - y if near else 18 - y, -0.7, 9.7) * size) for x, y in flight]
        if not points:  # still in the air
            return
        if len(points) > 1:
            draw.line(points, fill=WHITE, width=4)
        x, y = points[-1]
        draw.ellipse((x - 11, y - 11, x + 11, y + 11), fill=GRADES[mark][1], outline=WHITE, width=3)


def table_picture(received, teams=TEAMS, served=None, names=None):
    """What each player of both teams received and how the teams served, for the end of a match.

    received: as for per_player. served: {team: {number: count_serves, ...}}. names: {team: {number: name}}.
    """
    image = Image.new("RGB", (1280, 720), DARK)
    draw = ImageDraw.Draw(image)
    draw.text((40, 44), "Receptions", font=font(36), fill=WHITE, anchor="lm")
    draw.text((1240, 46), "Press any key to close", font=font(18, False), fill=DIM, anchor="rm")
    for left, (side, team) in zip((40, 660), teams.items()):
        own = [row for row in received if row[0] == side]
        together = [{**row, "number": "All"} for row in per_player([(side, 0, "", *row[3:]) for row in own])]
        draw.text((left, 104), team, font=fitting(draw, team, 28, 580), fill=WHITE, anchor="lm")
        columns = [("receptions", 220, "Total"), ("positive", 290, "Positive"), ("perfect", 365, "Perfect")]
        columns += [(mark, 415 + 33 * i, mark) for i, mark in enumerate(GRADES)]
        for key, x, title in columns:
            draw.text((left + x, 146), title, font=font(20 if key in GRADES else 15), fill=GRADES[key][1] if key in GRADES else DIM, anchor="mm")
        # ponytail: room for 6 players a team here and 7 below, the ones with the fewest receptions are left out
        players = per_player(own)
        for y, row in zip(range(180, 720, 36), together + players[:6]):
            if row["number"] == "All":
                draw.rounded_rectangle((left - 10, y - 17, left + 595, y + 17), 8, fill=(38, 52, 72))
            name = f"{row['number']}  {row['name']}" if row["name"] else str(row["number"]).capitalize()
            draw.text((left, y), name, font=fitting(draw, name, 20, 185), fill=WHITE, anchor="lm")
            for key, x, _ in columns:
                draw.text((left + x, y), str(row[key] or "·"), font=font(18, False), fill=WHITE if row[key] else DIM, anchor="mm")
        rows = list((served or {}).get(side, {}).items())
        for y, (number, counts) in zip(range(462, 720, 32), rows[:8]):
            if number == "All":
                draw.rounded_rectangle((left - 10, y - 15, left + 595, y + 15), 8, fill=(38, 52, 72))
            player = (names or {}).get(side, {}).get(str(number), "")
            draw.text((left, y), f"{number or 'Unknown'}  {player}".strip(), font=font(20), fill=WHITE, anchor="lm")
            for i, (name, count) in enumerate(counts.items()):
                if number == "All":
                    draw.text((left + 220 + 70 * i, 432), name, font=font(15), fill=DIM, anchor="mm")
                draw.text((left + 220 + 70 * i, y), str(count or "·"), font=font(18, False), fill=WHITE if count else DIM, anchor="mm")
    return np.asarray(image)[..., ::-1].copy()
