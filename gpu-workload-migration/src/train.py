import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from dataset import get_dataloaders
from model import SimpleCNN

# ------------------------------------------------------------------
# Project Directories
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# Device Configuration (Legacy CPU Project)
# ------------------------------------------------------------------
device = torch.device("cpu")

# ------------------------------------------------------------------
# Load Dataset
# ------------------------------------------------------------------
train_loader, test_loader = get_dataloaders()

# ------------------------------------------------------------------
# Build Model
# ------------------------------------------------------------------
model = SimpleCNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 5

# ------------------------------------------------------------------
# Model Information
# ------------------------------------------------------------------
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)

# ------------------------------------------------------------------
# Print Training Configuration
# ------------------------------------------------------------------
print("=" * 60)
print("           Legacy CPU Training")
print("=" * 60)
print(f"{'Dataset':<20}: CIFAR-10")
print(f"{'Train Images':<20}: {len(train_loader.dataset):,}")
print(f"{'Test Images':<20}: {len(test_loader.dataset):,}")
print(f"{'Classes':<20}: 10")
print(f"{'Image Size':<20}: 32 x 32 x 3")
print(f"{'Model':<20}: SimpleCNN")
print(f"{'Total Parameters':<20}: {total_params:,}")
print(f"{'Trainable Params':<20}: {trainable_params:,}")
print(f"{'Device':<20}: {device}")
print(f"{'Epochs':<20}: {epochs}")
print(f"{'Batch Size':<20}: {train_loader.batch_size}")
print("=" * 60)

# ------------------------------------------------------------------
# Training
# ------------------------------------------------------------------
start = time.time()

for epoch in range(epochs):

    model.train()

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Loss: {avg_loss:.4f}"
    )

end = time.time()

training_time = end - start

print("=" * 60)
print(f"{'Training Time':<20}: {training_time:.2f} seconds")
print("=" * 60)

# ------------------------------------------------------------------
# Save Model
# ------------------------------------------------------------------
model_path = OUTPUT_DIR / "cnn_cpu.pth"

torch.save(model.state_dict(), model_path)

print(f"Model saved to: {model_path}")
print("=" * 60)