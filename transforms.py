"""Image transforms for multimodal keratitis training and evaluation."""

from __future__ import annotations

from torchvision import transforms


def build_transforms(train: bool, image_size: int, modality: str = "D"):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if train:
        aug = []
        if modality == "S":
            aug.extend(
                [
                    transforms.RandomResizedCrop(image_size, scale=(0.9, 1.0)),
                    transforms.RandomAffine(degrees=7, translate=(0.02, 0.02), scale=(0.98, 1.02)),
                    transforms.RandomHorizontalFlip(),
                ]
            )
        else:
            aug.extend(
                [
                    transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
                    transforms.RandomRotation(7),
                    transforms.RandomHorizontalFlip(),
                ]
            )
        if modality == "F":
            aug.append(transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02))
        else:
            aug.append(transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.03))
        return transforms.Compose(
            aug
            + [
                transforms.ToTensor(),
                normalize,
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )
