import os
from pathlib import Path

from .config import PROJECT_ROOT

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image, ImageDraw
from sklearn.metrics import confusion_matrix

from .config import CLASS_NAMES, FIGURE_DIR, IMAGENET_MEAN, IMAGENET_STD


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(3, 1, 1)
    return torch.clamp(tensor * std + mean, 0, 1)


def plot_training_curves(history: pd.DataFrame, pipeline: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="Train")
    axes[0].plot(history["epoch"], history["val_loss"], label="Validation")
    axes[0].set_title(f"{pipeline.title()} Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(history["epoch"], history["val_acc"], color="tab:green")
    axes[1].set_title(f"{pipeline.title()} Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{pipeline}_curves.png", dpi=180)
    plt.close(fig)


def plot_confusion(y_true: list[int], y_pred: list[int], title: str, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def per_class_accuracy(y_true: list[int], y_pred: list[int]) -> pd.DataFrame:
    rows = []
    for idx, class_name in enumerate(CLASS_NAMES):
        mask = np.array(y_true) == idx
        total = int(mask.sum())
        correct = int((np.array(y_pred)[mask] == idx).sum()) if total else 0
        rows.append({"class": class_name, "correct": correct, "total": total, "accuracy": correct / max(1, total)})
    return pd.DataFrame(rows)


def save_prediction_grid(examples: list[dict], out_path: Path, title: str, max_items: int = 12) -> None:
    examples = examples[:max_items]
    if not examples:
        return

    cols = min(4, len(examples))
    rows = int(np.ceil(len(examples) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.1 * cols, 4.3 * rows))
    axes = np.array(axes).reshape(-1)

    for ax, item in zip(axes, examples):
        image = Image.open(item["path"]).convert("RGB")
        ax.imshow(image, cmap="gray")
        ax.set_title(
            f"True: {item['true']}\n"
            f"B: {item['baseline']} ({item['baseline_conf']:.2f})\n"
            f"R: {item['robust']} ({item['robust_conf']:.2f})",
            fontsize=9,
        )
        ax.axis("off")

    for ax in axes[len(examples):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_robustness(summary: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=summary, x="corruption", y="accuracy", hue="model", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Robustness Accuracy Under Corruptions")
    ax.set_xlabel("Corruption")
    ax.set_ylabel("Accuracy")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def annotate_confidence_strip(image: Image.Image, lines: list[str]) -> Image.Image:
    image = image.convert("RGB")
    strip_height = 54
    canvas = Image.new("RGB", (image.width, image.height + strip_height), "white")
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        draw.text((8, image.height + 7 + i * 18), line, fill=(20, 20, 20))
    return canvas
