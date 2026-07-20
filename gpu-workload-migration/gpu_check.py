import platform
import torch

print("=" * 70)
print("GPU WORKLOAD MIGRATION - ENVIRONMENT VERIFICATION")
print("=" * 70)

print(f"Operating System : {platform.platform()}")
print(f"Python Version   : {platform.python_version()}")
print(f"PyTorch Version  : {torch.__version__}")

print("\nCUDA Information")
print("-" * 70)
print(f"CUDA Available   : {torch.cuda.is_available()}")

if torch.cuda.is_available():

    print(f"CUDA Version     : {torch.version.cuda}")
    print(f"cuDNN Enabled    : {torch.backends.cudnn.enabled}")
    print(f"cuDNN Version    : {torch.backends.cudnn.version()}")

    print("\nGPU Information")
    print("-" * 70)

    gpu_count = torch.cuda.device_count()
    print(f"GPU Count        : {gpu_count}")

    for i in range(gpu_count):
        props = torch.cuda.get_device_properties(i)

        print(f"\nGPU {i}")
        print(f"Name             : {props.name}")
        print(f"Memory           : {props.total_memory / (1024**3):.2f} GB")
        print(f"Multiprocessors  : {props.multi_processor_count}")

else:
    print("No GPU detected.")

print("=" * 70)