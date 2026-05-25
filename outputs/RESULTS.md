# Results Summary

Fill this in after running:

```bash
python -m src.evaluate
python -m src.robustness
```

## Clean Test Accuracy

| Model | Accuracy |
| --- | ---: |
| Baseline ResNet18 | |
| Robust ResNet18 | |

## Robustness Accuracy

| Model | Clean | Blur | Dark | Noise | Rotate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline ResNet18 | | | | | |
| Robust ResNet18 | | | | | |

## Key Visuals

- Training curves: `outputs/figures/baseline_curves.png`, `outputs/figures/robust_curves.png`
- Confusion matrices: `outputs/figures/baseline_confusion_matrix.png`, `outputs/figures/robust_confusion_matrix.png`
- Prediction examples: `outputs/figures/prediction_examples.png`
- Corrupted examples with confidence scores: `outputs/figures/corrupted_prediction_examples.png`
- Grad-CAM: `outputs/figures/gradcam_examples.png`

## Interpretation

The robust model should retain more accuracy under blur, darkening, noise, and rotation because its training distribution includes realistic image degradations. This helps the classifier rely on defect morphology and local texture rather than brittle cues such as exact brightness, orientation, or sharpness.
