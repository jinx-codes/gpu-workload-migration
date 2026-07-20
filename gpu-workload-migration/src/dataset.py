from pathlib import Path

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

BATCH_SIZE = 64

# Get the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directory
DATA_DIR = PROJECT_ROOT / "data"

# Create the directory if it doesn't exist
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Image transformations
transform = transforms.Compose([
    transforms.ToTensor()
])


def get_dataloaders():
    train_dataset = datasets.CIFAR10(
        root=str(DATA_DIR),
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.CIFAR10(
        root=str(DATA_DIR),
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, test_loader