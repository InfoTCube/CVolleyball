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

**Accuracy so far**, on three clips from gyms the program had never seen (51 hand-marked touches and bounces): 30 found with 1 false alarm, 25 of those 30 with the right type, and 27 of 30 on the right side of the net. So what it finds is mostly right, but it still misses many touches, often because the ball is lost for a moment.

## 🏐 How it works
1. A small YOLO model looks for the ball in a window around its last position, or scans the whole picture when it is lost.
2. The tracker picks the ball that fits the expected path and ignores ones that stay still.
3. A free ball follows a smooth curve, so a sudden kink in its path is a touch or a bounce.
4. Each possible touch is scored by how the ball moves, where it is and who is near. Then the most likely story of the whole rally wins, so later touches can correct earlier ones: a reception follows a serve, an attack follows a set, and the ball changes sides after an attack.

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

`python tools/label.py touches rally.mp4` marks the real touches in a clip with their type (keys 1 to 8) and side of the net (W far, S near). `python tools/label.py court rally.mp4` marks the 4 court corners. `python tools/score_touches.py` then checks the touch counter against every marked clip in `tests` and `data/clips`, and `python tools/train_rally.py` learns from them. The more rallies are marked, the better it gets.

### Checks
```bash
python tests/test_ball_tracking.py
python tests/test_tools.py
python tools/score_touches.py   # touch counter against the hand-marked clips
```

## 🔧 Needs improving
Most important first. Frame numbers are from the hand-marked clips.
1. **Blocks:** often missed. The hit and the block are 1 to 4 frames apart and look like one touch.
2. **Missed attacks and serves:** gentle hits barely bend the ball's path, and a serve straight at the camera hardly moves sideways.
3. **Lost ball:** some fast attacks are missed because the ball is not detected (Poznań 688 and 692). More labelled frames of fast balls near the net should help.
4. **Wrong player:** the box can be around someone standing in front of the one who touched the ball, even when the team is right. This has to work before counting statistics per player.
5. **Overhand or underhand:** a high bump can be called a set (Radom 392, Poznań 639). Seeing the arms (pose detection) would settle it.
6. **Floor bounces:** often missed or called something else, so the end of a rally and who won it are not known yet.
7. **Court corners:** have to be clicked once per video.
8. **Other formats:** the limits are in pixels and frames, so only 1080p at 30 FPS from behind the court works well.
9. **More marked rallies:** ten clips are few to learn from, especially blocks.

## 🔮 Next
- **Reception scoring:** rate each reception by how close it gets to the setter.
- Match reports.
