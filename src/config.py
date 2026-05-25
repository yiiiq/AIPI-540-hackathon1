from pathlib import Path

CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

CLASS_ALIASES = {
    "crazing": "crazing",
    "inclusion": "inclusion",
    "inclusions": "inclusion",
    "patches": "patches",
    "patch": "patches",
    "pitted_surface": "pitted_surface",
    "pitted surface": "pitted_surface",
    "pitted-surface": "pitted_surface",
    "pitted": "pitted_surface",
    "rolled-in_scale": "rolled-in_scale",
    "rolled in scale": "rolled-in_scale",
    "rolled-in scale": "rolled-in_scale",
    "rolled_in_scale": "rolled-in_scale",
    "rolledinscale": "rolled-in_scale",
    "rs": "rolled-in_scale",
    "scratches": "scratches",
    "scratch": "scratches",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
METRIC_DIR = OUTPUT_DIR / "metrics"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
