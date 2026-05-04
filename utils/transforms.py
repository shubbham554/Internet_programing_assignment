"""
Data augmentation and preprocessing transforms.
"""

import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision import transforms


def get_default_transforms(image_size=224, mean=None, std=None):
    """
    Get default torchvision transforms for preprocessing.
    
    Args:
        image_size: Target image size
        mean: Normalization mean
        std: Normalization std
    
    Returns:
        dict with train, val, test transforms
    """
    if mean is None:
        mean = [0.485, 0.456, 0.406]
    if std is None:
        std = [0.229, 0.224, 0.225]
    
    train_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    
    val_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    
    test_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    
    return {
        'train': train_transforms,
        'val': val_transforms,
        'test': test_transforms,
    }


def get_albumentations_transforms(image_size=224, mean=None, std=None):
    """
    Get advanced albumentations transforms for data augmentation.
    
    Args:
        image_size: Target image size
        mean: Normalization mean
        std: Normalization std
    
    Returns:
        dict with train, val, test transforms
    """
    if mean is None:
        mean = [0.485, 0.456, 0.406]
    if std is None:
        std = [0.229, 0.224, 0.225]
    
    train_transform = A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.GaussNoise(p=0.3),
        A.GaussBlur(p=0.3),
        A.RandomBrightnessContrast(p=0.3),
        A.Perspective(p=0.3),
        A.Cutout(num_holes=8, max_h_size=16, max_w_size=16, p=0.3),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))
    
    val_transform = A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))
    
    test_transform = A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))
    
    return {
        'train': train_transform,
        'val': val_transform,
        'test': test_transform,
    }


def preprocess_image(image, image_size=224, mean=None, std=None):
    """
    Preprocess a single image.
    
    Args:
        image: Input image (BGR format from OpenCV)
        image_size: Target size
        mean: Normalization mean
        std: Normalization std
    
    Returns:
        Preprocessed numpy array
    """
    if mean is None:
        mean = np.array([0.485, 0.456, 0.406])
    if std is None:
        std = np.array([0.229, 0.224, 0.225])
    
    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Resize
    image = cv2.resize(image, (image_size, image_size))
    
    # Normalize to [0, 1]
    image = image.astype(np.float32) / 255.0
    
    # Standardize
    image = (image - mean) / std
    
    # Convert to CHW format
    image = np.transpose(image, (2, 0, 1))
    
    return image.astype(np.float32)


def normalize_image(image, mean=None, std=None):
    """
    Normalize image using mean and std.
    
    Args:
        image: Input image in range [0, 1]
        mean: Normalization mean
        std: Normalization std
    
    Returns:
        Normalized image
    """
    if mean is None:
        mean = np.array([0.485, 0.456, 0.406])
    if std is None:
        std = np.array([0.229, 0.224, 0.225])
    
    return (image - mean[:, None, None]) / std[:, None, None]


def denormalize_image(image, mean=None, std=None):
    """
    Denormalize image back to [0, 1] range.
    
    Args:
        image: Normalized image
        mean: Normalization mean
        std: Normalization std
    
    Returns:
        Denormalized image in [0, 1] range
    """
    if mean is None:
        mean = np.array([0.485, 0.456, 0.406])
    if std is None:
        std = np.array([0.229, 0.224, 0.225])
    
    if isinstance(image, np.ndarray):
        image = image * std[:, None, None] + mean[:, None, None]
    else:
        # Assuming torch tensor
        image = image * torch.tensor(std)[:, None, None] + torch.tensor(mean)[:, None, None]
    
    return np.clip(image, 0, 1)
