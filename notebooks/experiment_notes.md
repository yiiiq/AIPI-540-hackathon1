# Experiment Notes

Use this as a lightweight notebook substitute during the hackathon.

## Suggested Run Order

1. Create splits with `python -m src.dataset --data-root data/raw`.
2. Train baseline with `python -m src.train --pipeline baseline --epochs 3`.
3. Train robust model with `python -m src.train --pipeline robust --epochs 3`.
4. Evaluate with `python -m src.evaluate`.
5. Run corruptions with `python -m src.robustness`.
6. Generate Grad-CAM with `python -m src.gradcam`.

## Result Table

| Model | Clean Accuracy | Blur | Dark | Noise | Rotate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | | | | | |
| Robust | | | | | |

## Short Presentation Angle

The robust model is trained with synthetic factory conditions, so the validation story should focus on how much accuracy is retained after corruptions rather than only clean-set accuracy.
