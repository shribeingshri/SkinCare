"""
augmentation.py — Medically-Safe Data Augmentation
====================================================
Defines training and validation/inference transform pipelines.
Validation and inference transforms are strictly identical so preprocessing
matches between evaluation and production serving.
"""

from torchvision import transforms
import config


def get_train_transform() -> transforms.Compose:
    """
    Returns the augmented transform pipeline for the training split.
    Augmentations preserve clinically meaningful color and lesion morphology.
    """
    return transforms.Compose([
        transforms.Resize(int(config.IMAGE_SIZE * 1.14)),
        transforms.RandomResizedCrop(
            config.IMAGE_SIZE,
            scale=config.AUG_SCALE_RANGE,
            ratio=(0.90, 1.10),
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=config.AUG_ROTATION_DEGREES),
        transforms.RandomAffine(degrees=0, shear=config.AUG_AFFINE_SHEAR),
        transforms.RandomPerspective(
            distortion_scale=config.AUG_PERSPECTIVE_DIST,
            p=0.25,
        ),
        transforms.ColorJitter(
            brightness=config.AUG_BRIGHTNESS_FACTOR,
            contrast=config.AUG_CONTRAST_FACTOR,
            saturation=config.AUG_SATURATION_FACTOR,
            hue=config.AUG_HUE_FACTOR,
        ),
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=config.AUG_BLUR_KERNEL, sigma=config.AUG_BLUR_SIGMA)],
            p=0.20,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


def get_val_transform() -> transforms.Compose:
    """
    Returns the deterministic transform pipeline for validation and test splits.
    """
    return transforms.Compose([
        transforms.Resize(int(config.IMAGE_SIZE * 1.14)),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


def get_inference_transform() -> transforms.Compose:
    """
    Returns the transform pipeline for single-image inference.
    Identical to get_val_transform() for training/inference parity.
    """
    return get_val_transform()
