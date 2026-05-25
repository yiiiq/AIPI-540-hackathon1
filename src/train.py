import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .augmentations import get_eval_transform, get_train_transform
from .config import CLASS_NAMES, METRIC_DIR, MODEL_DIR
from .dataset import NEUDefectDataset, load_split_frame
from .model import build_resnet18
from .utils import AverageMeter, ensure_dirs, get_device, seed_everything
from .visualize import plot_training_curves


def run_epoch(model, loader, criterion, device, optimizer=None) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    loss_meter = AverageMeter()
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for images, labels, _ in tqdm(loader, leave=False):
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            loss_meter.update(float(loss.item()), batch_size)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += batch_size

    return loss_meter.avg, correct / max(1, total)


def train(args) -> None:
    ensure_dirs()
    seed_everything(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    train_df = load_split_frame(args.splits, "train")
    val_df = load_split_frame(args.splits, "val")
    train_ds = NEUDefectDataset(train_df, transform=get_train_transform(args.pipeline, args.image_size))
    val_ds = NEUDefectDataset(val_df, transform=get_eval_transform(args.image_size))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    model = build_resnet18(num_classes=len(CLASS_NAMES), freeze_backbone=not args.unfreeze_all).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    scheduler = StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)

    best_acc = -1.0
    history = []
    ckpt_path = MODEL_DIR / f"{args.pipeline}_best.pt"

    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(row)
        print(f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} val_loss={val_loss:.4f} val_acc={val_acc:.3f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "pipeline": args.pipeline,
                    "classes": CLASS_NAMES,
                    "image_size": args.image_size,
                    "val_acc": val_acc,
                    "epoch": epoch,
                },
                ckpt_path,
            )
            print(f"Saved best checkpoint: {ckpt_path}")

    history_df = pd.DataFrame(history)
    history_path = METRIC_DIR / f"{args.pipeline}_history.csv"
    history_df.to_csv(history_path, index=False)
    plot_training_curves(history_df, args.pipeline)
    print(f"Training complete. Best val_acc={best_acc:.3f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train baseline or robust ResNet18 on NEU-DET.")
    parser.add_argument("--pipeline", choices=["baseline", "robust"], required=True)
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits.csv"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--step-size", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=0.35)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unfreeze-all", action="store_true", help="Fine-tune the whole backbone instead of layer4+fc only.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
