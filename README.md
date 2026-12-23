# Eyrov: Standing vs Walking

Labels every person in a video as **Standing** or **Walking**. Trained on 100 images per class.
Runs on video files, a webcam, or a live street camera.

![Demo: every person tracked and labelled](samples/demo_preview.gif)

**Full demo video (32 s, MP4):** [watch / download](https://raw.githubusercontent.com/electrifiedchan/Eyrov/main/samples/demo.mp4).
GitHub does not play MP4 files on its file pages, so this link opens the video file directly.

| | |
|---|---|
| Demo video | [32 s MP4](https://raw.githubusercontent.com/electrifiedchan/Eyrov/main/samples/demo.mp4), on clips the model never trained on (preview above) |
| Validation accuracy | **96.0% ± 2.0**, 5-fold cross-validation, split by person |
| Setup (Windows) | double-click `setup.bat`, then `demo.bat` |

---

## Quick start

**Windows:** double-click **`setup.bat`**. It checks Python, creates a virtual environment,
installs PyTorch (with CUDA if you have an NVIDIA GPU), downloads the YOLO26 models, and runs a
self-test on `samples/demo_input.mp4`. Then double-click **`demo.bat`**:

```
1  Live street camera (Abbey Road, London)
2  Laptop webcam
3  Render the annotated demo videos
4  Your own video file
```

**Any OS:**

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # or plain "pip install torch torchvision" for CPU
pip install -r requirements.txt

python scripts/run_video.py --source samples/demo_input.mp4 --show       # a video file
python scripts/run_video.py --source 0 --show                            # webcam
python scripts/run_video.py --source clip.mp4 --save out.mp4             # save the annotated video
python scripts/run_video.py --source "https://www.youtube.com/live/zMCea32gpmg" --show \
       --pose-model yolo26s-pose --imgsz 1280 --conf 0.15 --max-height 1080   # live camera
```

Press `q` to close the video window. Python 3.10 or newer.

---

## How it works

For each video frame:

1. **Find people.** YOLO26-pose gives a box and 17 body points per person.
2. **Track them.** ByteTrack keeps the same ID on the same person across frames.
3. **Guess from one frame.** A small neural network looks at the hip, knee and ankle positions.
   It never sees the arms or the background.
4. **Watch the legs for one second.** Walking legs swing open and closed. Standing legs stay still,
   even when they are apart. Once a person has been visible for half a second, this decides the label.
5. **Smooth the label** over time, and only switch when the evidence is clear (above 60% to become
   Walking, below 40% to become Standing). This stops flicker.

Speed on a laptop RTX 3050 (4 GB): 40–50 FPS on video files, 13–15 FPS on the live 1080p stream.

---

## Data

| Set | Standing | Walking | Source | Used for |
|---|---|---|---|---|
| Training / validation | 100 | 100 | [KTH Actions](https://www.csc.kth.se/cvap/actions/), 25 people × 4 scenes | training, 5-fold validation |
| Outside test | 44 | 46 | 7 Wikimedia Commons clips: colour, new people, new places | testing only |

- **Walking** = KTH "walking". **Standing** = KTH "handwaving" and "handclapping", where the person
  stands in one place. The models only use the legs and torso, so the arm movement does not matter.
- A frame is kept only if the pose model finds the whole body with confident leg points.
  Empty and cut-off frames are dropped.
- **Validation is split by person:** each fold holds out 5 people (20 + 20 images). Frames of one
  person never appear in both training and validation, which would inflate the score.
- The outside test set is never used for training or for choosing settings.

The final models also used 40 images and short clips of my own recordings (front and back views).
They are not published, so retraining from this repository gives slightly different numbers.

---

## Results

### Validation

![Confusion matrices](reports/figures/confusion.png)

Final single-frame model (pose keypoints + MLP), 5-fold cross-validation by person:
**96.0% ± 2.0**. 93 of 100 standing and 99 of 100 walking images correct.

### Six approaches compared

| Model | Validation (KTH, by person) | Outside test (new clips) |
|---|---|---|
| SigLIP 2, zero-shot, no training | 87.5% | 56.7% |
| MobileNetV3 fine-tuned on the whole frame (the usual approach) | 95.5% | 57.8% |
| MobileNetV3 fine-tuned on the person crop | 97.5% | 41.1% |
| DINOv3 ViT-S/16 features + linear classifier | 98.5% | 25.6% |
| **Pose keypoints, torso and legs + MLP (chosen)** | **96.0%** | **55.6%** |
| Pose keypoints, whole body + MLP | 97.5% | 46.7% |

All six score 87–99% on validation and 26–58% on the new clips. The next section explains why.
I chose the pose model because it ignores background and clothing, it is small and fast, and its
inputs can be explained (knee angles, ankle gap). Full table with AUC and F1:
[`reports/results.md`](reports/results.md).

---

## What I found

**The training data contains a shortcut.** In KTH, every standing person faces the camera and every
walker is filmed from the side. So "standing" looks like *wide shoulders on screen* and "walking"
looks like *narrow shoulders*.

I tested this with a one-line rule that looks only at shoulder width:

| | KTH validation | New clips |
|---|---|---|
| "Shoulders wide on screen = Standing" | **90%** | **43%** |

A rule that knows nothing about walking scores 90% on KTH. The models learned the camera angle, and
it breaks as soon as people walk toward or away from the camera. A random validation split would
never show this. Only the outside test does.

**What helps: walking is movement, and one photo cannot show movement.** A person standing with
legs apart looks like a walker in a single frame. On one minute of the live Abbey Road camera, I
found 17 such people (photo says walking, legs not moving):

| | Photo and motion vote equally | Leg movement decides |
|---|---|---|
| Those 17 people shown as Walking | 86% of the time | **22%** |
| 26 people whose legs clearly moved, shown as Walking | 86% | 87% |

So the video pipeline lets leg movement decide.

### Full video pipeline on the outside clips

Share of frames where the label shown is correct ([`reports/video_results.md`](reports/video_results.md)):

| Clip | True label | One frame only | Video pipeline |
|---|---|---|---|
| Beach, walking side-on | Walking | 100% | **100%** |
| Bagrati, standing still | Standing | 99% | **100%** |
| Street crossing, three people waiting | Standing | 100% | **100%** |
| Hong Kong, walking away, small in frame | Walking | 29% | 50% |
| Geghard, standing, moving her arms | Standing | 0% | 22% |
| Kobuleti, walking straight away | Walking | 41% | 0% |
| Bagrati, walking toward the camera, tiny | Walking | 0% | 0% |

### Live camera

The Abbey Road camera is high and far away, so people are small. On the same 12 frames, the default
detector found 5.4 people per frame. The larger YOLO26s-pose at 1280 px with a 0.15 confidence
cut-off found 9.2. `demo.bat` uses these settings for the live option.

---

## Limitations

- **Walking straight toward or away from the camera fails.** From the front, leg swing is hard to
  see in 2D, and KTH has no such walkers. The last three rows of the clip table show it.
- **Moving the arms while standing** can look like walking (Geghard clip).
- **Very small or heavily overlapping people** are missed or get unstable labels.
- The outside test is 7 clips, so its numbers are rough.

## Next steps

1. **Measure camera movement from the background and subtract it.** Then use how fast a person grows
   in the frame and moves along the ground. That is the clearest sign of walking toward or away from
   the camera, and it works for both fixed and handheld cameras.
2. **Train on more varied people.** The JAAD pedestrian dataset has standing / walking labels for
   hundreds of people seen from every angle.
3. **Lift the 2D pose to 3D**, so leg swing can be measured from any viewpoint.

---

## Retraining

**`train.bat`** runs each step in a window with progress bars and accuracy:

```
1  Build the dataset         about 5 min
2  Train the image models    about 25 min
3  Train the motion model    about 5 min
4  Test on video clips       about 3 min
```

Retraining needs the raw videos first: `python scripts/download_data.py` (about 640 MB).
The scripts, in order: `build_dataset.py`, `train_eval.py`, `train_motion.py`, `eval_video.py`.

---

## Repository layout

```
setup.bat          one-click install and self-test
demo.bat           live camera, webcam, video file
train.bat          retrain everything with progress bars
eyrov/             pose detection, features, models, motion model, video pipeline
scripts/           download, dataset build, training, evaluation, demo rendering
data/processed/    the 200 training images and 90 test images, with metadata
models/            trained classifier weights (YOLO weights download on first run)
samples/           demo video, demo input clip, sample test frames
reports/           results tables, predictions, figures
```

## Credits and licences

| Data | Used for | Licence |
|---|---|---|
| [KTH Actions](https://www.csc.kth.se/cvap/actions/), C. Schuldt, I. Laptev, B. Caputo, ICPR 2004 | training, validation | non-commercial use |
| 7 Wikimedia Commons clips, authors in `data/processed/stock_test/metadata.csv` | outside test, demo | CC BY / CC BY-SA |
| "People Walking Past the Camera", Brollstock.com | motion training, demo | CC BY |
| "Mangalore Airport Railway Station", Jomy Pullokaran's World | demo | CC BY |
| EarthCam Abbey Road live stream | live demo only, nothing recorded here | no reuse licence |

Models: [YOLO26-pose](https://docs.ultralytics.com/tasks/pose) (Ultralytics),
[DINOv3](https://github.com/facebookresearch/dinov3) (Meta), SigLIP 2 via OpenCLIP, MobileNetV3 via timm.
