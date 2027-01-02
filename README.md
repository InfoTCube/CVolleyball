![CVolleyball - open source volleyball analytics](CVolleyball.jpeg)

# CVolleyball - Automated Volleyball Reception Analysis System

## 📌 Overview
Goal of this program is to automate the technical assessment of volleyball reception by analyzing video footage. Its core function is to objectively evaluate the quality and effectiveness of a player's reception based on computer vision analysis of ball trajectory, player positioning, and timing.

![Seven receptions with the grade and who received](examples/players.gif)

*The live view: each reception is graded, and the program finds who received and reads the number on their shirt. The receptions were picked from five matches where this worked. The names were typed in, everything else was found automatically. The overpass was found in the processor mode; the graphics chip mode missed it when this was recorded, which is fixed since.*

![Six receptions graded, from perfect to an overpass](examples/receptions.gif)

*Receptions graded by how close the pass gets to the setter's spot, using the zones from the [German league's scouting codebook](https://rtk.volleyball.sport-iat.de/fileadmin/user_upload/DVV-Volleyball/26-05-18_Codebook_2027.pdf). The touches in this video were marked by hand and its graphics were added for it; the live view has simpler ones.*

![A rally with each touch named and given to a team](examples/touch_teams.gif)

*One rally, with the type and team (near or far side) of each touch found automatically. A light touch between the serve and the reception is missed. The coloured labels were added for this video; the live view shows only serves and receptions.*

## ✅ What works now
- **Ball tracking in real time on a laptop:** 25 to 34 FPS on 1080p video, using the graphics built into the processor (Ryzen 5 PRO 4650U). A 3-minute match played at 30 FPS with the live view open.
- **Live reception view:** 1.1 s behind the video, it shows the pass in the air, where it lands between the zones, its grade and distance, and all grades so far for each team.
- **Touch counting:** each rally starts at the serve, then every touch and bounce is counted.
- **Touch types:** serve, reception, set, attack, bump, block and floor.
- **Who touched it:** the player at the ball is found with one zoomed-in look per touch.
- **Who received:** looked for again in 9 pictures around the touch, as blockers often hide them, and marked with a ring. In the marked clips someone was found in 15 of 18 receptions on the near side and 15 of 24 on the far side; by eye most of them are right.
- **Shirt numbers of the receivers:** the receiver is followed from 2 seconds before the touch to 3 seconds after it, and the number is shown once the readings add up to a clear one. On the far side blockers and the net often hide them at the touch, so the players who wait at the back are read before each serve, on both sides. Mostly the same three receive, so the program looks for the three numbers that fit the last rallies best, and follows substitutions. No squad list needed, but if at least three numbers of a team are given in `video.players.json` (see below), only those are considered. On the near side, 68 of 71 receptions of a full match were read right and 1 wrong, and 15 of 24 on 19 other videos, with 1 wrong. This was measured on saved pictures of receptions the program had found, which were also used to choose the limits, so expect less on new videos: in the first set of another match, with pale digits on white shirts, 11 of 17 were right and none wrong. On the far side of that set 12 of 21 receptions got a number; about half of those look right, 1 is wrong and the others are hard to tell even for a person. With pale digits on the far side nearly all stay unknown. The libero is recognised by the different shirt, so one clear reading near the camera also gives the number for their receptions on the far side, before and after the change of ends.
- **Statistics per player:** how many receptions each number had and how good they were, shown at the end and saved as `video.players.csv`. Receptions without a clear number are counted as unknown. Teams are followed when they change ends, by the shirts of the near team in each rally, so a whole match gets one table; the teams are called A (near side at the start) and B, or by the names given with `--teams`. In pictures from six matches (21 changes) the side was right in nearly all, except in one match when there were only 40 pictures of it: too few to be sure, so no change was reported.
- **End of a rally:** when the ball lands or dies in the net, or nobody has touched it for 3 seconds. Serve errors are recognised about half the time. The side that serves next won it, so the last rally of a set or video has no winner, and if a whole rally was missed the one before it can get the wrong one.
- **Which team:** near or far side, from where the player stands relative to the net. Needs the court corners (`--court`).
- **Reception grades:** `#` perfect, `+` positive, `!` neutral, `-` poor, `/` over the net, `=` point lost. Every reception found gets a grade; a `?` marks a best guess, when the ball was not seen well enough. A summary for each team is printed at the end. Needs the court corners.
- **Serves:** aces, good serves (the reception was not positive), serves in play and errors are shown at the end, for each team and each player. A serve is worth the opposite of its reception; if nobody touched it, who serves next and where it landed decide. Checked against the score of a match of two sets and one set of another: 10 of 11 aces and 21 of 23 serve errors found, no false ace, 1 false error. Both were also used while improving it, and have the breaks between rallies cut out. In 12 minutes of an uncut match, checked by eye, all 20 serves were found, with 1 false one. Serves from the far side are missed most. Needs the court corners.
- **Who served:** the number is read while the server is behind the end line, where no teammate may be. In four matches the near side got a number in 24 of 26, 20 of 24, 10 of 14 and 8 of 10 serves, but in none of about 25 with pale digits on white shirts. A 77 that looks like a 7 stays unknown. On the far side it was 9 of 11 and 14 of 23 in two bright matches, right wherever the number could be checked by eye, and none of 28 with dark digits on dark shirts. The limits were chosen on these same videos, so expect less on new ones. Unread servers are filled in from the serving order only if the serves before and after both fit, which is rare.
- **Difficult footage:** handles the ball leaving the picture, spare balls held by ball kids, and interlaced video.

**A fair test**, on 19 videos (17 minutes) that none of the rules were tuned on, checked by hand: 53 of 56 receptions found, with 8 false ones, 6 of them marked as unsure. Of the 35 grades the program was sure about, 31 agree on positive or not and 26 are the same; of its 18 guesses (`?`), 10 and 8. All 3 missed receptions were lost balls (`=`). After fixes made on these same videos, 4 false ones are left. Only rallies in which the program found at least the serve were checked, so it may miss a few more. Frames from some of these videos may have been used to train the ball model.

**A full match**, four sets watched live and every reception judged by hand: 142 of 158 receptions found, with 10 false ones, and all three changes of ends noticed, one of them two rallies late. Of the 142 grades, 83 were the same as the viewer's and 111 agreed on positive or not; grading by eye is subjective too. After fixes made on this match, replayed on 134 of these receptions, 85 grades are the same (76 before) and 120 agree on positive or not (108 before). Replaying the saved touches of the whole match, 148 receptions are now found, with 11 false ones, and 5 of 7 overpasses (1 before).

**A set from a match and a gym the program had never seen**, watched live and judged the same way: 32 of 35 receptions found with 1 false one, 25 of the 32 grades the same and 30 agreeing on positive or not. After fixes made on this set: 33 found, none false, 26 the same and 32 agreeing.

**A set of a women's match**, uncut and new to the program, which had only been tried on men's matches, watched live and judged the same way: 35 of 38 receptions found with 4 false ones, 25 of the 35 grades the same and 29 agreeing on positive or not. None of the 4 overpasses was recognised. After fixes made on this set, 3 of them are, and two false serves are gone. The court corners were set by hand.

In the full match, the number of the receiver is still unknown for more than half of the receptions, mostly on the far side.

**Accuracy on the marked clips**, measured before the latest rules, on 297 hand-marked touches and bounces in 19 clips, each clip judged by touch settings learned only from the other 18: 204 found with 10 false alarms, 173 of those 204 with the right type, and 184 of 189 on the right side of the net. It found 49 of 54 serves with 3 false ones, and 36 of 42 receptions with 5 false ones. This is with the graphics chip. The rules on top of those settings were chosen on these same clips. Expect less in a new gym: in the last test on three gyms the program had never seen, several versions ago, it found 40 of 55 with 8 false alarms.

Of 39 receptions graded by hand in these clips, the program found 37. It was sure about 25: 24 agree on positive or not, and 21 have exactly the same grade. Its 12 best guesses (`?`) are less reliable: 9 agree and 4 are the same. The settings were chosen on these same clips, so expect less on new ones.

## 🏐 How it works
1. A small YOLO model looks for the ball in a window around its last position, or scans the whole picture when it is lost.
2. The tracker picks the ball that fits the expected path and ignores ones that stay still.
3. A free ball follows a smooth curve, so a sudden kink in its path is a touch or a bounce.
4. Each possible touch is scored by how the ball moves, where it is and who is near. The court corners also tell how large a ball lying on the floor would look there, which gives away floor bounces. Then the most likely story of the whole rally wins, so later touches can correct earlier ones: a reception follows a serve, an attack follows a set, and the ball changes sides after an attack.
5. For a reception, the court corners give the camera's position, and gravity and air resistance then leave only one flight in metres that fits the pass. Where it meets the next touch gives the distance from the setter's spot, 3.25 m from the right sideline: up to 1.25 m is perfect, 2.75 m positive, 4.5 m neutral. A pass lower than about 2 m at the setter is neutral at best.

The model started from `yolo11n-volleyball.pt` in [jadidimohammad/volleyball-tracking](https://github.com/jadidimohammad/volleyball-tracking), trained on the "Volleyvision" dataset (~17,000 images). It was then retrained in two rounds on 1,083 labelled frames from this kind of footage. On 251 held-out frames, many picked because the ball is hard to see, its precision is 0.84 and its recall 0.70.

Players are found with the standard `yolo11n.pt` from [Ultralytics](https://github.com/ultralytics/ultralytics). Shirt numbers are read by the small version of [PARSeq](https://github.com/baudm/parseq) (Apache 2.0), trained further with `tools/train_shirts.py` on made-up shirts, some with pale digits, behind a net and on marked players. For now this works on Windows only.

The touch counter is tuned for a fixed camera behind the court, at 1080p. The frame rate is read from the video; from about 45 FPS up only every 2nd, 3rd, ... frame is used, so about 30 a second.

## 🚀 Getting Started
#### Prerequisites
Ensure you have Python installed, then install the required dependencies from requirements.txt.

#### Installation
Clone or download this repository.

#### Install dependencies:

```bash
pip install -r requirements.txt
```
Ensure your trained model file (e.g., yolo11n-volleyball.pt) is in the correct project directory.

### Usage
Run the main analysis script, specifying the path to your volleyball video.

```bash
python src/ball_tracking.py path/to/video.mp4
```
Options: `-o out.mp4` saves the annotated video, `--court` finds the court again (the first time this happens by itself: `Enter` accepts the court it shows, or click the 4 corners; they are saved next to the video and needed to tell the teams apart and to grade receptions), `--no-show` runs without a window. `--setter 3.25` sets the setter's spot, in metres from the right sideline, and `--zones 1.25 2.75 4.5` how far from it a pass is still perfect, positive and neutral. To show names, put them in `video.players.json` next to `video.mp4`: `{"near": {"9": "Ngapeth"}, "far": {}}`. `--teams Warszawa Rzeszów` names the teams, the near one at the start first. `--start 600` skips the first 600 seconds. `--fps 50` sets the frame rate if the file states a wrong one. On Windows the models run on the graphics chip if it is fast enough, together with a second ball model, [VballNet](https://github.com/asigatchov/fast-volleyball-tracking-inference), which looks at 9 frames at once and helps out when the ball is lost. Otherwise only our own model runs, on the processor. The first run converts the models, which takes a moment.

### Correcting the grades while watching
The keys are always shown under the picture. They are about the last reception on the screen:

| Key | Meaning |
|---|---|
| `y` | the grade is right |
| `1` to `6` | the right grade: `#` `+` `!` `-` `/` `=` |
| `0` | it was no reception |
| `m` | a reception was missed; then `1` to `6` to grade it |
| `u` | undo |
| `b` | back to the reception before, up to 90 seconds |
| `p`, `q` | pause, quit |

Corrections are used in the statistics per player and saved as `video.marks.json`, so they are still there the next time the video is run. Missed receptions are only saved, they are not in the statistics yet.

### Improving ball detection
```bash
python tools/pick_frames.py match.mp4 --count 800   # pick the most useful frames
python tools/label.py frames                        # label them
python tools/pack_colab.py                          # pack them for training
```
Then open `tools/train_colab.ipynb` in [Google Colab](https://colab.research.google.com) or [Kaggle](https://www.kaggle.com) and follow the steps at the top.

`python tools/label.py touches rally.mp4` marks the real touches in a clip with their type (keys 1 to 8) and side of the net (W far, S near). `python tools/label.py court rally.mp4` marks the 4 court corners, and `python tools/label.py receptions` lets you grade the marked receptions yourself. With videos after it, the program guesses first, and you accept or correct each grade and type the number of who received. `python tools/score_touches.py` then checks the touches and grades against every marked clip in `tests` and `data/clips`, and `python tools/train_rally.py` learns from them. The more rallies are marked, the better it gets.

### Checks
```bash
python tests/test_ball_tracking.py
python tests/test_court.py
python tests/test_reception.py
python tests/test_shirts.py
python tests/test_tools.py
python tools/score_touches.py   # touch counter against the hand-marked clips
```

## 🔧 Needs improving
Most important first. Frame numbers are from the hand-marked clips.
1. **Blocks:** often missed. The hit and the block are 1 to 4 frames apart and look like one touch.
2. **Missed attacks and serves:** gentle hits barely bend the ball's path, and a serve straight at the camera hardly moves sideways, so some are found about 10 frames late.
3. **Lost ball:** some fast attacks are missed because the ball is not detected (Poznań 688 and 692). More labelled frames of fast balls near the net should help.
4. **Shirt numbers:** most far-side numbers are still unknown: they are small, and the net and blockers cover them. On the near side pale digits are hard, and 21 can look like 27. When two players go for the same ball it is not always clear who received; where the arms are could tell. For touches other than receptions the player can still be the wrong one.
5. **Lost receptions and overpasses:** a serve that nobody was seen playing counts as a lost reception (`=`) if the same team serves next, so it only shows up after that serve, and an ace that nobody touched counts too. 2 of 7 overpasses (`/`) in the full match and 1 of 4 in the women's set still get another grade, mostly when players of both teams are at the ball or the opponent's hit is not seen.
6. **Change of ends:** only noticed if the teams' shirts look clearly different, sometimes a rally too early or late, and live only after a few rallies, so until then names can be from the wrong team.
7. **Overhand or underhand:** a high bump can be called a set (Radom 392, Poznań 639). Seeing the arms (pose detection) would settle it.
8. **End of a rally:** the ball landing is seen in only about a third of the cases; otherwise the rally ends when nobody touches it any more.
9. **Court corners:** found right in 21 of 26 videos. A camera off to the side or a lens that bends the lines still needs 4 clicks. The nets of men and women are both tried; for women this was only checked on one match.
10. **Other formats:** the limits are in pixels, so only 1080p from behind the court works well. Below about 20 FPS there are too few frames to find touches.
11. **Reception grades on the far side:** the low camera makes the distance from the net uncertain there, by up to about a metre, so a grade can be one step off.
12. **More marked rallies:** 19 clips are few to learn from, especially blocks.

## 🔮 Next
- Match reports.
