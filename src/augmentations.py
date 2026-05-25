import torch
from torchvision import transforms

from .config import IMAGENET_MEAN, IMAGENET_STD


class AddGaussianNoise:
    def __init__(self, std: float = 0.05) -> None:
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(tensor) * self.std
        return torch.clamp(tensor + noise, 0.0, 1.0)


def get_train_transform(pipeline: str, image_size: int = 224) -> transforms.Compose:
    if pipeline == "baseline":
        return transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    if pipeline == "robust":
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.72, 1.0), ratio=(0.9, 1.1)),
                transforms.RandomRotation(25),
                transforms.RandomPerspective(distortion_scale=0.22, p=0.35),
                transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.12, hue=0.03),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 1.6))], p=0.35),
                transforms.ToTensor(),
                transforms.RandomApply([AddGaussianNoise(std=0.045)], p=0.45),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    raise ValueError(f"Unknown pipeline: {pipeline}")


def get_eval_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def get_plain_tensor_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
        ]
    )
