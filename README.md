# Eyrov: Standing vs Walking

Classify a person as **Standing** or **Walking** from an image, trained on ~100 images per class,
and run it on video.

A single frame often cannot separate the two classes: a walker caught with feet together looks like
someone standing. This project measures that limit on images, then uses motion across frames on video.

> Work in progress. This README will be completed with results, figures and a demo.

## Data
- **Train / validation:** 100 standing + 100 walking person images from the
  [KTH Actions dataset](https://www.csc.kth.se/cvap/actions/) (non-commercial use; Schuldt, Laptev and
  Caputo, ICPR 2004). Walking comes from KTH "walking"; standing from "handwaving" and "handclapping".
  Frames are kept only if YOLO26-pose finds a full-body person with confident leg keypoints.
  The 5 cross-validation folds are split **by person**, so no one appears in both train and test.
- **Out-of-domain test:** 90 images from 7 Wikimedia Commons clips (colour, new people, new viewpoints),
  never used for training. Licences and authors are listed in `data/processed/stock_test/metadata.csv`.

See [`data/processed/README.md`](data/processed/README.md) for details.

## Setup
```bash
python -m venv .venv
# install PyTorch for your CUDA version first, e.g.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

## Reproduce
```bash
python scripts/download_data.py   # optional: raw videos (~640 MB); processed data is already in the repo
python scripts/build_dataset.py   # rebuild data/processed from the raw videos
python scripts/train_eval.py      # train and compare models
```

## Layout
```
evora/            library code (pose, features, models)
scripts/          download, dataset build, training and evaluation
data/processed/   the dataset used for training and testing
reports/          figures and results
```
