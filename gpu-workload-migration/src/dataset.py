import os
from pathlib import Path

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
BATCH_SIZE = 256

# Default Domino Dataset Location
DEFAULT_DATASET_PATH = "/mnt/data/GPU_Migration_Images"

# Allow overriding using environment variable
DATA_DIR = Path(
    os.getenv("DATASET_PATH", DEFAULT_DATASET_PATH)
)

print(f"\nDataset Location     : {DATA_DIR}")

# ------------------------------------------------------------
# Image Transformations
# ------------------------------------------------------------
transform = transforms.Compose([
    transforms.ToTensor()
])


def get_dataloaders():

    train_dataset = datasets.CIFAR10(
        root=str(DATA_DIR),
        train=True,
        download=False,
        transform=transform
    )

    test_dataset = datasets.CIFAR10(
        root=str(DATA_DIR),
        train=False,
        download=False,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, test_loader