"""PyTorch dataset and dataloader for histopathology images."""
import csv
from pathlib import Path
from typing import Optional, Callable, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2


class HistopathologyDataset(Dataset):
    """PyTorch Dataset for histopathology images."""
    
    def __init__(
        self,
        manifest_path: str,
        image_dir: str,
        transform: Optional[Callable] = None,
        augment: Optional[A.Compose] = None,
    ):
        """
        Args:
            manifest_path: Path to CSV with columns [filename, label]
            image_dir: Directory containing PNG images
            transform: torchvision transforms (e.g., normalization)
            augment: albumentations augmentation pipeline
        """
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.augment = augment
        self.samples = []
        
        # Load manifest
        with open(manifest_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.samples.append({
                    'filename': row['filename'],
                    'label': int(row['label']),
                })
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        
        # Load image
        image_path = self.image_dir / sample['filename']
        image = Image.open(image_path).convert('RGB')
        
        # Apply augmentation (albumentations) - includes tensor conversion
        if self.augment:
            image = np.array(image)
            image = self.augment(image=image)['image']
        else:
            # Only apply torchvision transforms if no augmentation
            # (augmentation already handles tensor conversion)
            if self.transform:
                image = self.transform(image)
        
        label = torch.tensor(sample['label'], dtype=torch.long)
        
        return image, label


def get_augmentation_pipeline(
    image_size: int = 224,
    horizontal_flip: float = 0.5,
    vertical_flip: float = 0.5,
    rotation: int = 20,
) -> A.Compose:
    """Get augmentation pipeline for training."""
    return A.Compose([
        A.Resize(height=image_size, width=image_size),
        A.HorizontalFlip(p=horizontal_flip),
        A.VerticalFlip(p=vertical_flip),
        A.Rotate(limit=rotation, p=0.5, border_mode=0),
        A.RandomBrightnessContrast(p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_transforms(image_size: int = 224) -> dict:
    """Get train and validation transforms."""
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(20),
        transforms.ToTensor(),
        normalize,
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize,
    ])
    
    return {'train': train_transform, 'val': val_transform}


def get_dataloaders(
    data_dir: str,
    train_split: str = 'train',
    val_split: str = 'validation',
    batch_size: int = 32,
    num_workers: int = 4,
    augment: bool = True,
    image_size: int = 224,
) -> dict:
    """Create train and validation dataloaders."""
    
    transforms_dict = get_transforms(image_size)
    
    # Training augmentation
    train_augment = None
    if augment:
        train_augment = get_augmentation_pipeline(
            image_size=image_size,
            horizontal_flip=0.5,
            vertical_flip=0.5,
            rotation=20,
        )
    
    # Create datasets
    train_manifest = Path(data_dir) / train_split / 'manifest.csv'
    train_image_dir = Path(data_dir) / train_split
    
    val_manifest = Path(data_dir) / val_split / 'manifest.csv'
    val_image_dir = Path(data_dir) / val_split
    
    train_dataset = HistopathologyDataset(
        manifest_path=str(train_manifest),
        image_dir=str(train_image_dir),
        transform=transforms_dict['train'],
        augment=train_augment,
    )
    
    val_dataset = HistopathologyDataset(
        manifest_path=str(val_manifest),
        image_dir=str(val_image_dir),
        transform=transforms_dict['val'],
        augment=None,
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return {
        'train': train_loader,
        'val': val_loader,
    }
