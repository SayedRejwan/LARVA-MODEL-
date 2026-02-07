"""
Dataset loader for Antigravity fusion system
Handles ID (in-distribution) and OOD (out-of-distribution) data
"""

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path


class DatasetConfig:
    """Configuration for dataset paths and parameters"""
    
    BASE_DIR = Path(r"F:\Larva New model\mosquito_base_dataset")
    
    TRAIN_DIR = BASE_DIR / "train"
    TEST_DIR = BASE_DIR / "test"
    EVAL_DIR = BASE_DIR / "eval"
    
    # Image parameters
    IMG_SIZE = 224  # Standard for EfficientNet-B6 and ResNet-18
    BATCH_SIZE = 32
    NUM_WORKERS = 4
    
    # Class names (will be auto-detected)
    CLASSES = None


def get_transforms(augment=True):
    """
    Get data transforms for training and evaluation
    
    Args:
        augment: Whether to apply data augmentation (for training)
    
    Returns:
        torchvision.transforms.Compose object
    """
    if augment:
        return transforms.Compose([
            transforms.Resize((DatasetConfig.IMG_SIZE, DatasetConfig.IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    else:
        return transforms.Compose([
            transforms.Resize((DatasetConfig.IMG_SIZE, DatasetConfig.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])


def get_dataloaders(batch_size=None):
    """
    Create DataLoaders for train, test, and eval splits
    
    Returns:
        dict: Dictionary containing 'train', 'test', 'eval' DataLoaders
    """
    if batch_size is None:
        batch_size = DatasetConfig.BATCH_SIZE
    
    # Training data with augmentation
    train_dataset = datasets.ImageFolder(
        root=str(DatasetConfig.TRAIN_DIR),
        transform=get_transforms(augment=True)
    )
    
    # Test data without augmentation
    test_dataset = datasets.ImageFolder(
        root=str(DatasetConfig.TEST_DIR),
        transform=get_transforms(augment=False)
    )
    
    # Eval data without augmentation
    eval_dataset = datasets.ImageFolder(
        root=str(DatasetConfig.EVAL_DIR),
        transform=get_transforms(augment=False)
    )
    
    # Store class names globally
    DatasetConfig.CLASSES = train_dataset.classes
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=DatasetConfig.NUM_WORKERS,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=DatasetConfig.NUM_WORKERS,
        pin_memory=True
    )
    
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=DatasetConfig.NUM_WORKERS,
        pin_memory=True
    )
    
    return {
        'train': train_loader,
        'test': test_loader,
        'eval': eval_loader
    }


def get_ood_loader(ood_path, batch_size=None):
    """
    Create DataLoader for OOD (Out-of-Distribution) data
    
    Args:
        ood_path: Path to OOD dataset
        batch_size: Batch size for DataLoader
    
    Returns:
        DataLoader for OOD data
    """
    if batch_size is None:
        batch_size = DatasetConfig.BATCH_SIZE
    
    ood_dataset = datasets.ImageFolder(
        root=str(ood_path),
        transform=get_transforms(augment=False)
    )
    
    ood_loader = DataLoader(
        ood_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=DatasetConfig.NUM_WORKERS,
        pin_memory=True
    )
    
    return ood_loader


def get_dataset_info():
    """
    Get information about the dataset
    
    Returns:
        dict: Dataset statistics
    """
    loaders = get_dataloaders()
    
    train_size = len(loaders['train'].dataset)
    test_size = len(loaders['test'].dataset)
    eval_size = len(loaders['eval'].dataset)
    num_classes = len(DatasetConfig.CLASSES)
    
    return {
        'train_size': train_size,
        'test_size': test_size,
        'eval_size': eval_size,
        'total_size': train_size + test_size + eval_size,
        'num_classes': num_classes,
        'classes': DatasetConfig.CLASSES,
        'img_size': DatasetConfig.IMG_SIZE,
        'batch_size': DatasetConfig.BATCH_SIZE
    }


if __name__ == "__main__":
    # Test dataset loading
    print("="*80)
    print("ANTIGRAVITY DATASET MODULE TEST")
    print("="*80)
    
    info = get_dataset_info()
    
    print(f"\n📊 Dataset Information:")
    print(f"  Train: {info['train_size']:,} images")
    print(f"  Test:  {info['test_size']:,} images")
    print(f"  Eval:  {info['eval_size']:,} images")
    print(f"  Total: {info['total_size']:,} images")
    print(f"\n  Classes ({info['num_classes']}):")
    for i, cls in enumerate(info['classes']):
        print(f"    {i}: {cls}")
    print(f"\n  Image size: {info['img_size']}x{info['img_size']}")
    print(f"  Batch size: {info['batch_size']}")
    
    print("\n✅ Dataset module ready!")
