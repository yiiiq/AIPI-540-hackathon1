import argparse
import re
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from .config import CLASS_ALIASES, CLASS_NAMES, IMAGE_EXTENSIONS


def normalize_label(text: str) -> str | None:
    key = text.lower().strip()
    key = re.sub(r"[_-]+", " ", key)
    key = re.sub(r"\s+", " ", key)
    compact = key.replace(" ", "")
    candidates = [key, compact, text.lower().strip()]
    for candidate in candidates:
        if candidate in CLASS_ALIASES:
            return CLASS_ALIASES[candidate]
    return None


def label_from_path(path: Path, data_root: Path) -> str | None:
    rel_parts = path.relative_to(data_root).parts
    for part in reversed(rel_parts[:-1]):
        label = normalize_label(part)
        if label is not None:
            return label

    stem = path.stem.lower()
    for class_name in CLASS_NAMES:
        variants = {
            class_name,
            class_name.replace("_", " "),
            class_name.replace("-", " "),
            class_name.replace("_", "-"),
        }
        if any(stem.startswith(v.replace(" ", "_")) or stem.startswith(v.replace(" ", "-")) or stem.startswith(v) for v in variants):
            return class_name
    return None


def discover_images(data_root: Path) -> pd.DataFrame:
    records = []
    for path in data_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            label = label_from_path(path, data_root)
            if label is not None:
                records.append({"path": str(path.resolve()), "label": label})

    df = pd.DataFrame(records)
    if df.empty:
        raise FileNotFoundError(
            f"No NEU-DET images with recognizable labels found under {data_root}. "
            "Place class folders or NEU-style class-prefixed image files in data/raw."
        )
    df = df[df["label"].isin(CLASS_NAMES)].drop_duplicates("path")
    return df.sort_values(["label", "path"]).reset_index(drop=True)


def create_splits(
    data_root: Path,
    out_path: Path,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
    limit_per_class: int | None = None,
) -> pd.DataFrame:
    df = discover_images(data_root)
    if limit_per_class:
        df = df.groupby("label", group_keys=False).head(limit_per_class).reset_index(drop=True)

    train_val, test = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["label"],
    )
    relative_val = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        random_state=seed,
        stratify=train_val["label"],
    )

    train = train.assign(split="train")
    val = val.assign(split="val")
    test = test.assign(split="test")
    splits = pd.concat([train, val, test], ignore_index=True).sort_values(["split", "label", "path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(out_path, index=False)
    return splits


class NEUDefectDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform=None) -> None:
        self.frame = frame.reset_index(drop=True)
        self.transform = transform
        self.class_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image = Image.open(row["path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = self.class_to_idx[row["label"]]
        return image, label, row["path"]


def load_split_frame(splits_path: str | Path, split: str) -> pd.DataFrame:
    df = pd.read_csv(splits_path)
    return df[df["split"] == split].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create stratified NEU-DET train/val/test splits.")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/splits.csv"))
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-per-class", type=int, default=None)
    args = parser.parse_args()

    splits = create_splits(
        data_root=args.data_root,
        out_path=args.out,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
        limit_per_class=args.limit_per_class,
    )
    print(f"Wrote {len(splits)} rows to {args.out}")
    print(pd.crosstab(splits["label"], splits["split"]))


if __name__ == "__main__":
    main()
