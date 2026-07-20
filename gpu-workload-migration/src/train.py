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
# Device Configuration
# ------------------------------------------------------------------
# Legacy project always runs on CPU.
# This will change during GPU migration.
device = torch.device("cpu")

print("=" * 60)
print("Legacy CPU Training")
print("=" * 60)
print(f"Using Device : {device}")

# ------------------------------------------------------------------
# Load Dataset
# ------------------------------------------------------------------
train_loader, test_loader = get_dataloaders()

# ------------------------------------------------------------------
# Build Model
# ------------------------------------------------------------------
model = SimpleCNN().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 5

print(f"Epochs      : {epochs}")
print(f"Batch Size  : {train_loader.batch_size}")

print("=" * 60)

# ------------------------------------------------------------------
# Start Training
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
        f"Epoch {epoch + 1}/{epochs} | Loss: {avg_loss:.4f}"
    )

end = time.time()

print("=" * 60)
print(f"Training Time : {end - start:.2f} seconds")
print("=" * 60)

# ------------------------------------------------------------------
# Save Model
# ------------------------------------------------------------------
model_path = OUTPUT_DIR / "cnn_cpu.pth"

torch.save(model.state_dict(), model_path)

print(f"Model saved to: {model_path}")