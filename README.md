# Eyrov: Standing vs Walking

A deep learning system that labels each person as **Standing** or **Walking**: trained on about 100 images
per class, then run on video files, a webcam and a **live street camera**, with every person tracked and
labelled separately.

## Summary for reviewers

| | |
|---|---|
| **Demo video** | [`samples/demo.mp4`](samples/demo.mp4) (32 s, 6 MB): every person tracked and labelled, on clips the model never trained on |
| **Final model** | YOLO26-pose keypoints → small MLP on torso and leg positions (single frame), plus a motion model on 1 s of leg movement that decides the label on video |
| **Data** | 100 Standing + 100 Walking images from KTH Actions (25 people × 4 scenes per class) |
| **Validation** | 5-fold cross-validation **split by person** (20 + 20 images per fold): **96.0% ± 2.0** |
| **Outside test** | 90 images from 7 new Wikimedia Commons clips, never used for training: 55.6% single frame. Why it drops is the main finding below |
| **Live stream** | `demo.bat` → 1 runs on the EarthCam Abbey Road live camera at 13–15 FPS |
| **Run** | `python scripts/run_video.py --source samples/demo_input.mp4 --show` (more below) |

![Confusion matrices](reports/figures/confusion.png)

Validation confusion matrix (left): 93 of 100 standing and 99 of 100 walking correct. 
Sample test frames with credits: [`samples/test_frames/`](samples/test_frames).

![Results on clips the model never saw](reports/figures/demo_board.jpg)

## The key finding

Most image classifiers for this task score very well on a random validation split and fail on new
footage. This project measures why, and fixes part of it.

1. **Validation is split by person.** Frames of one person never appear on both sides, so the
   score is not inflated by near-identical frames.
2. **There is a second, outside test** on footage from other sources: colour, new people, new places,
   new camera angles. It is never used for training.
3. **Every model drops from 88–99% to 26–58% on the outside test.** The cause is a shortcut in
   the training data. In KTH every standing person faces the camera and every walker is filmed from
   the side. A one-line rule, *"wide shoulders on screen = standing"*, scores **90%** on KTH and
   **43%** on the new footage. The models learned the camera angle, not the action.
4. **Walking is movement, which one photo cannot show.** On video, each person is tracked and the
   last second of leg movement decides the label. A person standing with legs apart looks like a
   walker in one frame; in one minute of a live street camera, 17 such people were shown as
   walking **86%** of the time by an equal vote of photo and motion, and **22%** when motion decides.
   People whose legs clearly moved stayed labelled walking (86% → 87%).

## How the video pipeline works

For every frame:

1. **Find people.** YOLO26-pose returns a box and 17 body keypoints per person.
2. **Track them.** ByteTrack gives each person an ID that stays with them across frames.
3. **First guess from one frame.** A small neural network on the person's normalised hip, knee and
   ankle positions gives P(walking).
4. **Watch the legs for one second.** How much the gap between the ankles, the knee angles and the
   left/right leg lengths change over the last second gives a second P(walking). Walking legs swing;
   standing legs stay still. Once this is available it decides the label.
5. **Smooth.** A moving average over time, plus a margin before switching (above 60% to become
   Walking, below 40% to become Standing), so labels do not flicker.

It runs at 40–50 FPS on video files on a laptop RTX 3050 (4 GB), and 13–15 FPS on the live
1080p stream with the larger detector.

## Results

### Image models (one frame at a time)

Home test: 5-fold cross-validation on KTH, split by person. Outside test: 90 images from 7
Wikimedia Commons clips.

| Model | Home test | Outside test |
|---|---|---|
| SigLIP 2 zero-shot (no training) | 87.5% ± 2.2 | 56.7% |
| MobileNetV3, fine-tuned on the full frame (the usual approach) | 95.5% ± 3.3 | 57.8% |
| MobileNetV3, fine-tuned on the person crop | 97.5% ± 1.6 | 41.1% |
| DINOv3 ViT-S/16 frozen features + linear head | 98.5% ± 2.0 | 25.6% |
| Pose keypoints, torso and legs only + MLP | 96.0% ± 2.0 | 55.6% |
| Pose keypoints, whole body + MLP | 97.5% ± 1.6 | 46.7% |

Full table with AUC and F1: [`reports/results.md`](reports/results.md).

### Motion model

Accuracy on unseen KTH people (5 folds by person): **96.0% ± 2.9** on one-second windows.

### Full video pipeline, outside clips

Share of frames where the label shown is correct ([`reports/video_results.md`](reports/video_results.md)):

| Clip | True label | One frame only | Final video label |
|---|---|---|---|
| Beach, walking side-on | walking | 100% | **100%** |
| Bagrati, standing still | standing | 99% | **100%** |
| Crossing, three people waiting | standing | 100% | **100%** |
| Hong Kong, walking away, small | walking | 29% | 50% |
| Geghard, standing and moving her arms | standing | 0% | 22% |
| Kobuleti, walking straight away | walking | 41% | 0% |
| Bagrati, walking toward the camera, tiny | walking | 0% | 0% |

### Detector settings for a live street camera

On 12 frames of the Abbey Road camera, the default detector found 5.4 people per frame. The larger
YOLO26s-pose at 1280 px with a 0.15 confidence cut-off found 9.2. `demo.bat` uses these settings
for the live option.

## Limitations

- **Walking straight toward or away from the camera** is the main failure. From the front, leg
  swing is hard to see in 2D, and KTH has no such walkers. The clips above show it plainly.
- **Arm movement while standing** can look like walking to the motion model (Geghard clip).
- **Very small or heavily overlapping people** are missed or get unstable labels.
- The outside test set is small (7 clips), so its numbers are rough.

## Next steps

1. **Camera-motion compensation:** measure how the background moves and use the person's growth in
   size and movement relative to the ground. This targets walking toward or away from the camera.
2. **More varied labelled people:** the JAAD pedestrian dataset has standing/walking labels for
   hundreds of people from every angle.
3. **3D pose lifting**, so leg swing can be measured from any viewpoint.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

On Windows, double-click:

- **`demo.bat`**: live street camera, webcam, your own video file, or render the demo videos.
- **`train.bat`**: rebuild the dataset and retrain every model, with progress bars and accuracy shown.

Or from the command line:

```bash
python scripts/run_video.py --source 0 --show                       # webcam
python scripts/run_video.py --source clip.mp4 --save out.mp4        # video file
python scripts/run_video.py --source "https://www.youtube.com/live/zMCea32gpmg" --show \
       --pose-model yolo26s-pose --imgsz 1280 --conf 0.15 --max-height 1080   # live camera
```

The trained heads are in `models/`; the YOLO weights download on first run. Retraining needs the raw
videos: `python scripts/download_data.py` (about 640 MB).

## Data and licences

| Data | Use | Licence |
|---|---|---|
| [KTH Actions](https://www.csc.kth.se/cvap/actions/): "walking" → Walking; "handwaving", "handclapping" → Standing | training, home test | Non-commercial use. C. Schuldt, I. Laptev, B. Caputo, ICPR 2004 |
| 7 Wikimedia Commons clips | outside test | CC BY / CC BY-SA, authors listed in `data/processed/stock_test/metadata.csv` |
| "People Walking Past the Camera", Brollstock.com | motion training, auto-labelled | CC BY |
| "Mangalore Airport Railway Station", Jomy Pullokaran's World | demo | CC BY |
| EarthCam Abbey Road live stream | live demo only, nothing recorded in this repo | no reuse licence |

The reported results also used 40 images and 1-second clips from the author's own recordings, added to
training to cover front and back views. They are not published here, so a retrain from this
repository gives slightly different numbers.

## Repository layout

```
evora/            pose detection, features, models, motion model, video pipeline
scripts/          download, dataset build, training, evaluation, demo rendering
data/processed/   the images used for training and testing
models/           trained heads (pose MLPs, DINOv3 probes, motion models)
reports/          results tables, predictions and figures
train.bat         training in a visible window
demo.bat          live camera, webcam and file demos
```
