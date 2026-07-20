import subprocess
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from dataset import get_dataloaders
from model import SimpleCNN

# ------------------------------------------------------------
# Enable cuDNN Benchmark
# ------------------------------------------------------------
torch.backends.cudnn.benchmark = True

# ------------------------------------------------------------
# Project Directories
# ------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Device Configuration
# ------------------------------------------------------------
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ------------------------------------------------------------
# GPU Environment Information
# ------------------------------------------------------------
print("\n" + "=" * 70)
print("GPU WORKLOAD MIGRATION")
print("=" * 70)
print("Legacy Platform      : GPS / Davnic (CPU)")
print("Target Platform      : Domino GPU Hardware Tier")
print(f"Selected Device      : {device}")

if torch.cuda.is_available():

    props = torch.cuda.get_device_properties(0)

    print(f"GPU Name             : {props.name}")
    print(f"GPU Count            : {torch.cuda.device_count()}")
    print(f"GPU Memory           : {props.total_memory / (1024 ** 3):.2f} GB")
    print(f"CUDA Version         : {torch.version.cuda}")
    print(f"cuDNN Enabled        : {torch.backends.cudnn.enabled}")
    print(f"cuDNN Version        : {torch.backends.cudnn.version()}")
    print(f"Compute Capability   : {props.major}.{props.minor}")
    print(f"Current GPU          : {torch.cuda.current_device()}")

print("=" * 70)

# ------------------------------------------------------------
# Dataset
# ------------------------------------------------------------
train_loader, test_loader = get_dataloaders()

# ------------------------------------------------------------
# Model
# ------------------------------------------------------------
# ------------------------------------------------------------
# Model & Multi-GPU Configuration
# ------------------------------------------------------------
model = SimpleCNN()

gpu_count = torch.cuda.device_count()
multi_gpu = False
training_strategy = "CPU"

if torch.cuda.is_available():

    if gpu_count > 1:

        print("\n" + "=" * 70)
        print("MULTI GPU CONFIGURATION")
        print("=" * 70)
        print(f"GPUs Available       : {gpu_count}")
        print("Training Strategy    : DataParallel")
        print("Status               : Multi-GPU Training Enabled")

        model = nn.DataParallel(model)
        multi_gpu = True
        training_strategy = "DataParallel"

    else:

        print("\n" + "=" * 70)
        print("MULTI GPU CONFIGURATION")
        print("=" * 70)
        print(f"GPUs Available       : {gpu_count}")
        print("Training Strategy    : Single GPU")
        print("Status               : DataParallel Ready")

        training_strategy = "Single GPU"

else:

    print("\n" + "=" * 70)
    print("MULTI GPU CONFIGURATION")
    print("=" * 70)
    print("Training Strategy    : CPU")

model = model.to(device)

print(f"\nModel Device         : {next(model.parameters()).device}")
print(f"Training Strategy    : {training_strategy}")
print(f"Multi GPU Enabled    : {multi_gpu}")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 5

# ------------------------------------------------------------
# Model Information
# ------------------------------------------------------------
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)

# ------------------------------------------------------------
# Training Configuration
# ------------------------------------------------------------
print("\n" + "=" * 70)
print("GPU TRAINING CONFIGURATION")
print("=" * 70)

print(f"{'Dataset':<25}: CIFAR-10")
print(f"{'Train Images':<25}: {len(train_loader.dataset):,}")
print(f"{'Test Images':<25}: {len(test_loader.dataset):,}")
print(f"{'Classes':<25}: 10")
print(f"{'Image Size':<25}: 32 x 32 x 3")
print(f"{'Model':<25}: SimpleCNN")
print(f"{'Total Parameters':<25}: {total_params:,}")
print(f"{'Trainable Parameters':<25}: {trainable_params:,}")
print(f"{'Training Device':<25}: {device}")
print(f"{'GPUs Available':<25}: {gpu_count}")
print(f"{'Training Strategy':<25}: {training_strategy}")
print(f"{'Epochs':<25}: {epochs}")
print(f"{'Batch Size':<25}: {train_loader.batch_size}")

print("=" * 70)

# ------------------------------------------------------------
# Training
# ------------------------------------------------------------
start = time.time()

for epoch in range(epochs):

    model.train()

    running_loss = 0.0

    for batch_idx, (images, labels) in enumerate(train_loader):

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if epoch == 0 and batch_idx == 0:
            print("\nTraining Verification")
            print("-" * 70)
            print(f"Images Device       : {images.device}")
            print(f"Labels Device       : {labels.device}")

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)

    print(f"Epoch [{epoch + 1}/{epochs}]  Loss : {avg_loss:.4f}")

end = time.time()

training_time = end - start

# ------------------------------------------------------------
# GPU Memory Summary
# ------------------------------------------------------------
if torch.cuda.is_available():

    print("\n" + "=" * 70)
    print("GPU MEMORY SUMMARY")
    print("=" * 70)

    allocated = torch.cuda.memory_allocated() / 1024 ** 2
    reserved = torch.cuda.memory_reserved() / 1024 ** 2
    peak_allocated = torch.cuda.max_memory_allocated() / 1024 ** 2
    peak_reserved = torch.cuda.max_memory_reserved() / 1024 ** 2

    print(f"Allocated Memory         : {allocated:.2f} MB")
    print(f"Reserved Memory          : {reserved:.2f} MB")
    print(f"Peak Allocated Memory    : {peak_allocated:.2f} MB")
    print(f"Peak Reserved Memory     : {peak_reserved:.2f} MB")

# ------------------------------------------------------------
# GPU Snapshot
# ------------------------------------------------------------
if torch.cuda.is_available():

    print("\nGPU Snapshot")
    print("-" * 70)

    try:

        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        print("Name, GPU Util %, Memory Used (MB), Total Memory (MB), Temp (C), Power (W)")
        print(result.stdout.strip())

    except Exception:
        print("Unable to execute nvidia-smi")

# ------------------------------------------------------------
# Save Model
# ------------------------------------------------------------
model_path = OUTPUT_DIR / "cnn_gpu_migrated.pth"

torch.save(model.state_dict(), model_path)

# ------------------------------------------------------------
# Migration Summary
# ------------------------------------------------------------
print("\n" + "=" * 70)
print("GPU MIGRATION SUMMARY")
print("=" * 70)

print(f"{'Training Device':<25}: {device}")
print(f"{'Training Strategy':<25}: {training_strategy}")
print(f"{'Training Time':<25}: {training_time:.2f} seconds")
print(f"{'Batch Size':<25}: {train_loader.batch_size}")
print(f"{'GPUs Available':<25}: {gpu_count}")
print(f"{'Multi GPU Enabled':<25}: {multi_gpu}")
print(f"{'Model Saved':<25}: {model_path}")

print("=" * 70)