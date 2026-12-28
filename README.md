# CVolleyball - Automated Volleyball Reception Analysis System

## 📌 Overview
Goal of this program is to automate the technical assessment of volleyball reception by analyzing video footage. Its core function is to objectively evaluate the quality and effectiveness of a player's reception based on computer vision analysis of ball trajectory, player positioning, and timing.

![A rally with each touch named and given to a team](examples/touch_teams.gif)

*One rally, with the type and team (near or far side) of each touch found automatically. A light touch between the serve and the reception is missed. The coloured labels were added for this video; the live view shows the count and the last touch.*

## ✅ What works now
- **Ball tracking in real time on a laptop CPU:** about 30 FPS on 1080p video (Ryzen 5 PRO 4650U, no GPU).
- **Touch counting:** each rally starts at the serve, then every touch and bounce is counted.
- **Touch types:** serve, reception, set, attack, bump, block and floor.
- **Who touched it:** the player at the ball is found with one zoomed-in look per touch.
- **Which team:** near or far side, from where the player stands relative to the net. Needs the court corners (`--court`).
- **Difficult footage:** handles the ball leaving the picture, spare balls held by ball kids, and interlaced video.

**Accuracy so far**, on 69 hand-marked touches and bounces in seven clips from five gyms: 52 found with 4 false alarms, 47 of those 52 with the right type, and 48 of 49 on the right side of the net. The same clips were used for tuning, so expect less on new matches. Most blocks are still missed.

## 🏐 How it works
1. A small YOLO model looks for the ball in a window around its last position, or scans the whole picture when it is lost.
2. The tracker picks the ball that fits the expected path and ignores ones that stay still.
3. A free ball follows a smooth curve, so a sudden kink in its path is a touch or a bounce.
4. A toss falling almost straight down, followed by a hit, is a serve and starts a new rally.
5. The type comes from the order of play, the ball's height against the player, and how it leaves: the first touch after a serve is the reception, a set goes up, an attack goes flat or down.

The model started from `yolo11n-volleyball.pt` in [jadidimohammad/volleyball-tracking](https://github.com/jadidimohammad/volleyball-tracking), trained on the "Volleyvision" dataset (~17,000 images). It was then retrained on 643 labelled frames from this kind of footage. On 148 held-out frames, precision rose from 0.48 to 0.84 and recall from 0.58 to 0.73.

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
Options: `-o out.mp4` saves the annotated video, `--court` lets you click the 4 court corners (saved next to the video, needed to tell the teams apart), `--no-show` runs without a window. The first run exports the model to OpenVINO, which makes it faster on a CPU.

### Improving ball detection
```bash
python tools/pick_frames.py match.mp4 --count 800   # pick the most useful frames
python tools/label.py frames                        # label them
python tools/pack_colab.py                          # pack them for training
```
Then open `tools/train_colab.ipynb` in [Google Colab](https://colab.research.google.com) and follow the steps at the top.

`python tools/label.py touches rally.mp4` marks the real touches in a clip with their type (keys 1 to 8) and side of the net (W far, S near). `python tools/label.py court rally.mp4` marks the 4 court corners. `python tools/score_touches.py` then checks the touch counter against every marked clip in `tests`.

### Checks
```bash
python tests/test_ball_tracking.py
python tests/test_tools.py
python tools/score_touches.py   # touch counter against the hand-marked clips
```

## 🔧 Needs improving
Most important first. Frame numbers are from the hand-marked clips.
1. **Blocks:** 2 of 3 are missed. The hit and the block are 1 to 4 frames apart and get counted as one touch, and a block that drops straight down is not recognised at all (Radom 336).
2. **Missed attacks and serves:** gentle hits barely bend the ball's path (Gorzów 253, Jaworzno 560), and a serve straight at the camera hardly moves sideways (Jaworzno 169). A looser serve rule found that one but added a false serve in Poznań.
3. **Lost ball:** some fast attacks are missed because the ball is not detected (Poznań 688 and 692). More labelled frames of fast balls near the net should help.
4. **Wrong player:** the box can be around someone standing in front of the one who touched the ball, even when the team is right. This has to work before counting statistics per player.
5. **Overhand or underhand:** a high bump can be called a set (Radom 392, Poznań 639). Seeing the arms (pose detection) would settle it.
6. **Floor bounces:** often missed or called something else, so the end of a rally and who won it are not known yet.
7. **Court corners:** have to be clicked once per video.
8. **Other formats:** the limits are in pixels and frames, so only 1080p at 30 FPS from behind the court works well.
9. **Testing:** the rules were tuned on the same clips they are scored on. New marked rallies are needed for a fair accuracy figure.

## 🔮 Next
- **Reception scoring:** rate each reception by how close it gets to the setter.
- Match reports.
