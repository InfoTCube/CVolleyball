# CVolleyball - Automated Volleyball Reception Analysis System

## 📌 Overview
Goal of this program is to automate the technical assessment of volleyball reception by analyzing video footage. Its core function is to objectively evaluate the quality and effectiveness of a player's reception based on computer vision analysis of ball trajectory, player positioning, and timing.

![Six receptions graded, from perfect to an overpass](examples/receptions.gif)

*Receptions graded by how close the pass gets to the setter's spot, using the zones from the [German league's scouting codebook](https://rtk.volleyball.sport-iat.de/fileadmin/user_upload/DVV-Volleyball/26-05-18_Codebook_2027.pdf). The touches in this video were marked by hand and its graphics were added for it; the live view shows the grade and the distance as text.*

![A rally with each touch named and given to a team](examples/touch_teams.gif)

*One rally, with the type and team (near or far side) of each touch found automatically. A light touch between the serve and the reception is missed. The coloured labels were added for this video; the live view shows the count and the last touch.*

## ✅ What works now
- **Ball tracking in real time on a laptop CPU:** about 30 FPS on 1080p video (Ryzen 5 PRO 4650U, no GPU).
- **Touch counting:** each rally starts at the serve, then every touch and bounce is counted.
- **Touch types:** serve, reception, set, attack, bump, block and floor.
- **Who touched it:** the player at the ball is found with one zoomed-in look per touch.
- **Which team:** near or far side, from where the player stands relative to the net. Needs the court corners (`--court`).
- **Reception grades:** `#` perfect, `+` positive, `!` neutral, `-` poor, `/` over the net, `=` point lost, or unsure when the ball was not seen well enough. A summary for each side is printed at the end. Needs the court corners.
- **Difficult footage:** handles the ball leaving the picture, spare balls held by ball kids, and interlaced video.

**Accuracy so far**, on 240 hand-marked touches and bounces in 16 clips, each clip judged by touch settings learned only from the other 15: 186 found with 19 false alarms, 163 of those 186 with the right type, and 162 of 171 on the right side of the net. Expect less in a new gym: in the last test on three gyms the program had never seen, just before the latest changes, it found 40 of 55 with 8 false alarms.

Of 39 receptions graded by hand, the program graded 23 on its own: 22 agree on positive or not, 16 have exactly the same grade. It was unsure about 8 and did not find 8. The settings were chosen on these same clips, so expect less on new ones.

## 🏐 How it works
1. A small YOLO model looks for the ball in a window around its last position, or scans the whole picture when it is lost.
2. The tracker picks the ball that fits the expected path and ignores ones that stay still.
3. A free ball follows a smooth curve, so a sudden kink in its path is a touch or a bounce.
4. Each possible touch is scored by how the ball moves, where it is and who is near. The court corners also tell how large a ball lying on the floor would look there, which gives away floor bounces. Then the most likely story of the whole rally wins, so later touches can correct earlier ones: a reception follows a serve, an attack follows a set, and the ball changes sides after an attack.
5. For a reception, the court corners give the camera's position, and gravity and air resistance then leave only one flight in metres that fits the pass. Where it meets the next touch gives the distance from the setter's spot: up to 1 m is perfect, 2.75 m positive, 4.5 m neutral. A pass lower than about 2 m at the setter is neutral at best.

The model started from `yolo11n-volleyball.pt` in [jadidimohammad/volleyball-tracking](https://github.com/jadidimohammad/volleyball-tracking), trained on the "Volleyvision" dataset (~17,000 images). It was then retrained in two rounds on 1,083 labelled frames from this kind of footage. On 251 held-out frames, many picked because the ball is hard to see, its precision is 0.84 and its recall 0.70.

Players are found with the standard `yolo11n.pt` from [Ultralytics](https://github.com/ultralytics/ultralytics).

The touch counter is tuned for a fixed camera behind the court, at 1080p and 30 FPS.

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
Options: `-o out.mp4` saves the annotated video, `--court` lets you click the 4 court corners (saved next to the video, needed to tell the teams apart and to grade receptions), `--no-show` runs without a window. The first run exports the model to OpenVINO, which makes it faster on a CPU.

### Improving ball detection
```bash
python tools/pick_frames.py match.mp4 --count 800   # pick the most useful frames
python tools/label.py frames                        # label them
python tools/pack_colab.py                          # pack them for training
```
Then open `tools/train_colab.ipynb` in [Google Colab](https://colab.research.google.com) and follow the steps at the top.

`python tools/label.py touches rally.mp4` marks the real touches in a clip with their type (keys 1 to 8) and side of the net (W far, S near). `python tools/label.py court rally.mp4` marks the 4 court corners, and `python tools/label.py receptions` lets you grade the marked receptions yourself. `python tools/score_touches.py` then checks the touches and grades against every marked clip in `tests` and `data/clips`, and `python tools/train_rally.py` learns from them. The more rallies are marked, the better it gets.

### Checks
```bash
python tests/test_ball_tracking.py
python tests/test_reception.py
python tests/test_tools.py
python tools/score_touches.py   # touch counter against the hand-marked clips
```

## 🔧 Needs improving
Most important first. Frame numbers are from the hand-marked clips.
1. **Blocks:** often missed. The hit and the block are 1 to 4 frames apart and look like one touch.
2. **Missed attacks and serves:** gentle hits barely bend the ball's path, and a serve straight at the camera hardly moves sideways, so some are found about 10 frames late.
3. **Lost ball:** some fast attacks are missed because the ball is not detected (Poznań 688 and 692). More labelled frames of fast balls near the net should help.
4. **Wrong player:** the box can be around someone standing in front of the one who touched the ball, even when the team is right. This has to work before counting statistics per player.
5. **Overhand or underhand:** a high bump can be called a set (Radom 392, Poznań 639). Seeing the arms (pose detection) would settle it.
6. **End of a rally:** many false touches come when the ball is already dead, because the last bounce was missed or called something else. Who won the rally is not known yet either.
7. **Court corners:** have to be clicked once per video.
8. **Other formats:** the limits are in pixels and frames, so only 1080p at 30 FPS from behind the court works well.
9. **Reception grades on the far side:** the low camera makes the distance from the net uncertain there, by up to about a metre, so a grade can be one step off.
10. **More marked rallies:** 16 clips are few to learn from, especially blocks.

## 🔮 Next
- Match reports.
