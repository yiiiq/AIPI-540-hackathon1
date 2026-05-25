import argparse
import os
from pathlib import Path

from .config import PROJECT_ROOT

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from .augmentations import get_eval_transform
from .config import CLASS_NAMES, FIGURE_DIR, IMAGENET_MEAN, IMAGENET_STD, METRIC_DIR
from .dataset import load_split_frame
from .evaluate import load_model
from .utils import ensure_dirs, get_device
from .visualize import plot_robustness


class CorruptedNEUDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, corruption: str, image_size: int = 224) -> None:
        self.frame = frame.reset_index(drop=True)
        self.corruption = corruption
        self.class_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}
        self.to_tensor = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
            ]
        )
        self.normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.frame)

    def _corrupt(self, image: Image.Image) -> Image.Image:
        if self.corruption == "clean":
            return image
        if self.corruption == "blur":
            return image.filter(ImageFilter.GaussianBlur(radius=2.2))
        if self.corruption == "dark":
            return ImageEnhance.Brightness(image).enhance(0.45)
        if self.corruption == "rotate":
            return image.rotate(18, resample=Image.Resampling.BILINEAR, fillcolor=0)
        if self.corruption == "noise":
            return image
        raise ValueError(f"Unknown corruption: {self.corruption}")

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image = Image.open(row["path"]).convert("RGB")
        image = self._corrupt(image)
        tensor = self.to_tensor(image)
        if self.corruption == "noise":
            tensor = torch.clamp(tensor + torch.randn_like(tensor) * 0.12, 0.0, 1.0)
        tensor = self.normalize(tensor)
        label = self.class_to_idx[row["label"]]
        return tensor, label, row["path"]


@torch.no_grad()
def accuracy_for_loader(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    rows = []
    for images, labels, paths in tqdm(loader, leave=False):
        images = images.to(device)
        labels = labels.to(device)
        probs = torch.softmax(model(images), dim=1)
        conf, pred = probs.max(dim=1)
        correct += int((pred == labels).sum().item())
        total += labels.size(0)
        for path, y, p, c in zip(paths, labels.cpu().tolist(), pred.cpu().tolist(), conf.cpu().tolist()):
            rows.append({"path": path, "true": y, "pred": p, "confidence": c})
    return correct / max(1, total), rows


def save_corrupted_examples(frame: pd.DataFrame, baseline_rows: dict, robust_rows: dict, out_path: Path) -> None:
    corruptions = ["clean", "blur", "dark", "noise", "rotate"]
    n = min(3, len(frame))
    fig, axes = plt.subplots(len(corruptions), n, figsize=(4.6 * n, 3.6 * len(corruptions)))
    if n == 1:
        axes = axes.reshape(len(corruptions), 1)

    for col in range(n):
        row = frame.iloc[col]
        source = Image.open(row["path"]).convert("RGB")
        for r, corruption in enumerate(corruptions):
            image = source
            if corruption == "blur":
                image = image.filter(ImageFilter.GaussianBlur(radius=2.2))
            elif corruption == "dark":
                image = ImageEnhance.Brightness(image).enhance(0.45)
            elif corruption == "rotate":
                image = image.rotate(18, resample=Image.Resampling.BILINEAR, fillcolor=0)
            elif corruption == "noise":
                tensor = transforms.ToTensor()(image)
                tensor = torch.clamp(tensor + torch.randn_like(tensor) * 0.12, 0.0, 1.0)
                image = transforms.ToPILImage()(tensor)

            b = baseline_rows[corruption][col]
            rb = robust_rows[corruption][col]
            axes[r, col].imshow(image)
            axes[r, col].set_title(
                f"{corruption}\n"
                f"B: {CLASS_NAMES[b['pred']]} {b['confidence']:.2f}\n"
                f"R: {CLASS_NAMES[rb['pred']]} {rb['confidence']:.2f}",
                fontsize=8,
            )
            axes[r, col].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main(args) -> None:
    ensure_dirs()
    device = get_device()
    print(f"Using device: {device}")
    test_df = load_split_frame(args.splits, "test")
    baseline = load_model(args.baseline, device)
    robust = load_model(args.robust, device)

    summary = []
    baseline_rows = {}
    robust_rows = {}
    for corruption in ["clean", "blur", "dark", "noise", "rotate"]:
        dataset = CorruptedNEUDataset(test_df, corruption=corruption, image_size=args.image_size)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
        b_acc, b_rows = accuracy_for_loader(baseline, loader, device)
        r_acc, r_rows = accuracy_for_loader(robust, loader, device)
        baseline_rows[corruption] = b_rows
        robust_rows[corruption] = r_rows
        summary.append({"model": "baseline", "corruption": corruption, "accuracy": b_acc})
        summary.append({"model": "robust", "corruption": corruption, "accuracy": r_acc})
        print(f"{corruption:>6} baseline={b_acc:.3f} robust={r_acc:.3f}")

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(METRIC_DIR / "robustness_summary.csv", index=False)
    plot_robustness(summary_df, FIGURE_DIR / "robustness_accuracy.png")
    save_corrupted_examples(test_df, baseline_rows, robust_rows, FIGURE_DIR / "corrupted_prediction_examples.png")


def parse_args():
    parser = argparse.ArgumentParser(description="Compare model accuracy under factory-like corruptions.")
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits.csv"))
    parser.add_argument("--baseline", type=Path, default=Path("models/baseline_best.pt"))
    parser.add_argument("--robust", type=Path, default=Path("models/robust_best.pt"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
