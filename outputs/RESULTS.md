# Results Summary

Run date: 2026-05-25

Training used pretrained ResNet18 for 5 epochs on 1,260 train images, with 270 validation images and 270 test images. The run used Apple MPS acceleration.

## Clean Test Accuracy

| Model | Accuracy |
| --- | ---: |
| Baseline ResNet18 | 99.63% |
| Robust ResNet18 | 99.26% |

## Robustness Accuracy

| Model | Clean | Blur | Dark | Noise | Rotate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline ResNet18 | 99.63% | 54.81% | 93.33% | 16.67% | 88.15% |
| Robust ResNet18 | 99.26% | 88.15% | 98.52% | 57.04% | 99.63% |

## Validation Training Summary

| Model | Best Validation Accuracy | Final Train Accuracy | Final Validation Loss |
| --- | ---: | ---: | ---: |
| Baseline ResNet18 | 100.00% | 99.92% | 0.0043 |
| Robust ResNet18 | 100.00% | 96.75% | 0.0092 |

## Key Visuals

- Training curves: outputs/figures/baseline_curves.png, outputs/figures/robust_curves.png
- Confusion matrices: outputs/figures/baseline_confusion_matrix.png, outputs/figures/robust_confusion_matrix.png
- Prediction examples: outputs/figures/prediction_examples.png
- Corrupted examples with confidence scores: outputs/figures/corrupted_prediction_examples.png
- Grad-CAM: outputs/figures/gradcam_examples.png

## Interpretation

The robust model kept nearly the same clean accuracy as the baseline while retaining much more accuracy under degraded factory-like conditions. The biggest gaps appeared on blur, noise, and rotation, where the robust model improved by 33.33, 40.37, and 11.48 percentage points respectively.

This matches the goal of the augmentation pipeline: expose the model to lighting shifts, blur, camera noise, perspective changes, crop variation, and rotation during training so it learns defect morphology and local texture rather than brittle cues such as exact brightness, orientation, or sharpness.
