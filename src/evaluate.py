import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .augmentations import get_eval_transform
from .config import CLASS_NAMES, FIGURE_DIR, METRIC_DIR
from .dataset import NEUDefectDataset, load_split_frame
from .model import build_resnet18
from .utils import ensure_dirs, get_device, load_checkpoint, save_json
from .visualize import per_class_accuracy, plot_confusion, save_prediction_grid


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    y_true, y_pred, confidences, paths = [], [], [], []
    for images, labels, batch_paths in tqdm(loader, leave=False):
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        y_true.extend(labels.tolist())
        y_pred.extend(pred.cpu().tolist())
        confidences.extend(conf.cpu().tolist())
        paths.extend(batch_paths)
    return y_true, y_pred, confidences, paths


def load_model(checkpoint_path: Path, device):
    model = build_resnet18(num_classes=len(CLASS_NAMES), freeze_backbone=False)
    checkpoint = load_checkpoint(checkpoint_path, device)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model


def evaluate_model(name: str, checkpoint: Path, loader, device) -> dict:
    model = load_model(checkpoint, device)
    y_true, y_pred, confidences, paths = predict(model, loader, device)
    accuracy = sum(int(a == b) for a, b in zip(y_true, y_pred)) / max(1, len(y_true))
    plot_confusion(y_true, y_pred, f"{name.title()} Confusion Matrix", FIGURE_DIR / f"{name}_confusion_matrix.png")
    per_class = per_class_accuracy(y_true, y_pred)
    per_class.to_csv(METRIC_DIR / f"{name}_per_class_accuracy.csv", index=False)
    return {
        "accuracy": accuracy,
        "y_true": y_true,
        "y_pred": y_pred,
        "confidences": confidences,
        "paths": paths,
    }


def main(args) -> None:
    ensure_dirs()
    device = get_device()
    print(f"Using device: {device}")
    test_df = load_split_frame(args.splits, "test")
    test_ds = NEUDefectDataset(test_df, transform=get_eval_transform(args.image_size))
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    baseline = evaluate_model("baseline", args.baseline, loader, device)
    robust = evaluate_model("robust", args.robust, loader, device)

    examples = []
    for i, path in enumerate(baseline["paths"]):
        examples.append(
            {
                "path": path,
                "true": CLASS_NAMES[baseline["y_true"][i]],
                "baseline": CLASS_NAMES[baseline["y_pred"][i]],
                "baseline_conf": baseline["confidences"][i],
                "robust": CLASS_NAMES[robust["y_pred"][i]],
                "robust_conf": robust["confidences"][i],
            }
        )
    save_prediction_grid(examples, FIGURE_DIR / "prediction_examples.png", "Baseline vs Robust Predictions")

    save_json(
        {
            "baseline_accuracy": baseline["accuracy"],
            "robust_accuracy": robust["accuracy"],
            "num_test_images": len(test_ds),
        },
        METRIC_DIR / "evaluation_summary.json",
    )
    print(f"Baseline accuracy: {baseline['accuracy']:.3f}")
    print(f"Robust accuracy: {robust['accuracy']:.3f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate baseline and robust checkpoints.")
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits.csv"))
    parser.add_argument("--baseline", type=Path, default=Path("models/baseline_best.pt"))
    parser.add_argument("--robust", type=Path, default=Path("models/robust_best.pt"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
