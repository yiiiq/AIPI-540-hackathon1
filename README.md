# Robust Steel Surface Defect Classification

A lightweight hackathon prototype for classifying steel surface defects from the NEU Surface Defect Dataset (NEU-DET) with transfer learning and robustness-focused data augmentation.

The project trains two pretrained ResNet18 classifiers:

- **Baseline:** resize, center crop, normalize.
- **Robust:** factory-style augmentations for blur, lighting changes, noise, perspective, crop variation, and rotation.

It then compares both models on clean test images and corrupted test images: blurry, darkened, noisy, and rotated.

## Classes

- crazing
- inclusion
- patches
- pitted surface
- rolled-in scale
- scratches

## Project Layout

```text
data/
  raw/                  # put NEU-DET here
  processed/            # generated split CSVs
models/                 # saved checkpoints
notebooks/              # lightweight experiment notes
outputs/
  figures/              # plots, confusion matrices, examples, Grad-CAM
  metrics/              # JSON and CSV metrics
src/
  config.py
  dataset.py
  augmentations.py
  model.py
  train.py
  evaluate.py
  robustness.py
  visualize.py
  gradcam.py
  utils.py
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

Download NEU-DET from either:

- [Kaggle NEU Surface Defect Database](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database)
- [Roboflow NEU Surface Defect Dataset](https://universe.roboflow.com/pavithraa-sekar/neu-surface-defect-dataset)

Place the extracted dataset under:

```text
data/raw/
```

The loader supports common classification-style layouts such as:

```text
data/raw/
  crazing/
  inclusion/
  patches/
  pitted_surface/
  rolled-in_scale/
  scratches/
```

It also handles the common NEU-DET image folder:

```text
data/raw/NEU-DET/train/images/
  crazing_1.jpg
  inclusion_1.jpg
  ...
```

If your class folder names contain spaces or hyphens, the code normalizes them automatically.

## Run

Create train/validation/test splits:

```bash
python -m src.dataset --data-root data/raw --out data/processed/splits.csv
```

Train the baseline model:

```bash
python -m src.train --pipeline baseline --splits data/processed/splits.csv --epochs 8
```

Train the robust model:

```bash
python -m src.train --pipeline robust --splits data/processed/splits.csv --epochs 8
```

Evaluate both models on clean test data:

```bash
python -m src.evaluate \
  --splits data/processed/splits.csv \
  --baseline models/baseline_best.pt \
  --robust models/robust_best.pt
```

Run robustness tests:

```bash
python -m src.robustness \
  --splits data/processed/splits.csv \
  --baseline models/baseline_best.pt \
  --robust models/robust_best.pt
```

Generate Grad-CAM examples for the robust model:

```bash
python -m src.gradcam \
  --splits data/processed/splits.csv \
  --checkpoint models/robust_best.pt \
  --num-images 8
```

## Outputs

Training creates:

- `models/baseline_best.pt`
- `models/robust_best.pt`
- `outputs/metrics/baseline_history.csv`
- `outputs/metrics/robust_history.csv`
- `outputs/figures/baseline_curves.png`
- `outputs/figures/robust_curves.png`

Evaluation creates:

- `outputs/metrics/evaluation_summary.json`
- `outputs/metrics/baseline_per_class_accuracy.csv`
- `outputs/metrics/robust_per_class_accuracy.csv`
- `outputs/figures/baseline_confusion_matrix.png`
- `outputs/figures/robust_confusion_matrix.png`
- `outputs/figures/prediction_examples.png`

Robustness testing creates:

- `outputs/metrics/robustness_summary.csv`
- `outputs/figures/robustness_accuracy.png`
- `outputs/figures/corrupted_prediction_examples.png`

Grad-CAM creates:

- `outputs/figures/gradcam_examples.png`

## Why Augmentations Help

Factory images rarely match clean benchmark conditions. Motion from conveyors can blur defects, illumination can shift across inspection stations, camera noise can increase in low light, and parts may be slightly rotated or warped in view. The robust pipeline simulates those conditions during training, encouraging the model to learn defect texture and shape cues instead of depending too heavily on one lighting level, orientation, or crop.

The expected hackathon outcome is that baseline and robust models are similar on clean validation images, while the robust model loses less accuracy on corrupted test images.

## Hackathon Tips

- Start with `--epochs 3` to verify the full pipeline.
- Use `--limit-per-class 80` in `src.dataset` for a quick smoke test.
- Use GPU automatically when available. Otherwise the code runs on CPU.
- Accuracy is useful, but the robustness plots are the main story.
