import argparse
import os
from pathlib import Path

from .config import PROJECT_ROOT

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .augmentations import get_eval_transform
from .config import CLASS_NAMES, FIGURE_DIR, IMAGENET_MEAN, IMAGENET_STD
from .dataset import load_split_frame
from .evaluate import load_model
from .utils import ensure_dirs, get_device


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.fwd_handle = target_layer.register_forward_hook(self._forward_hook)
        self.bwd_handle = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _module, _inputs, output) -> None:
        self.activations = output.detach()

    def _backward_hook(self, _module, _grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def __call__(self, image_tensor: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int, float]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image_tensor)
        probs = torch.softmax(logits, dim=1)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        score = logits[:, class_idx].sum()
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=image_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx, float(probs[0, class_idx].item())

    def close(self) -> None:
        self.fwd_handle.remove()
        self.bwd_handle.remove()


def denormalize_np(tensor: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    image = torch.clamp(tensor.cpu() * std + mean, 0, 1)
    return image.permute(1, 2, 0).numpy()


def main(args) -> None:
    ensure_dirs()
    device = get_device()
    model = load_model(args.checkpoint, device)
    cam_runner = GradCAM(model, model.layer4[-1])
    transform = get_eval_transform(args.image_size)
    frame = load_split_frame(args.splits, "test").head(args.num_images)

    fig, axes = plt.subplots(len(frame), 2, figsize=(7.5, 3.2 * len(frame)))
    if len(frame) == 1:
        axes = np.array([axes])

    for row_idx, (_, row) in enumerate(frame.iterrows()):
        image = Image.open(row["path"]).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)
        cam, pred_idx, conf = cam_runner(tensor)
        base = denormalize_np(tensor.squeeze(0))

        axes[row_idx, 0].imshow(base)
        axes[row_idx, 0].set_title(f"True: {row['label']}")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(base)
        axes[row_idx, 1].imshow(cam, cmap="jet", alpha=0.42)
        axes[row_idx, 1].set_title(f"Grad-CAM: {CLASS_NAMES[pred_idx]} ({conf:.2f})")
        axes[row_idx, 1].axis("off")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "gradcam_examples.png", dpi=180)
    plt.close(fig)
    cam_runner.close()
    print(f"Saved {FIGURE_DIR / 'gradcam_examples.png'}")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Grad-CAM examples for a trained checkpoint.")
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits.csv"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/robust_best.pt"))
    parser.add_argument("--num-images", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
