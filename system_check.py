
import sys
import platform
import time

import torch
import torchvision
import cv2
import numpy as np
import psutil
import ultralytics


def main():

    print("=" * 65)
    print("       INSPECTIQ AI PRO - SYSTEM DIAGNOSTICS")
    print("=" * 65)

    print("\n[SYSTEM INFORMATION]")

    print("Operating System:", platform.system())
    print("Python:", sys.version.split()[0])
    print("CPU:", platform.processor())
    print("CPU Cores:", psutil.cpu_count(logical=True))

    ram = psutil.virtual_memory()

    print(f"Total RAM: {ram.total / 1024**3:.2f} GB")
    print(f"Available RAM: {ram.available / 1024**3:.2f} GB")

    print("\n[AI LIBRARIES]")

    print("PyTorch:", torch.__version__)
    print("Torchvision:", torchvision.__version__)
    print("OpenCV:", cv2.__version__)
    print("NumPy:", np.__version__)
    print("Ultralytics:", ultralytics.__version__)

    print("\n[GPU INFORMATION]")

    cuda_available = torch.cuda.is_available()

    print("CUDA Available:", cuda_available)
    print("CUDA Runtime:", torch.version.cuda)

    device = torch.device(
        "cuda:0" if cuda_available else "cpu"
    )

    if cuda_available:

        properties = torch.cuda.get_device_properties(0)

        print("GPU:", properties.name)

        print(
            f"GPU Memory: "
            f"{properties.total_memory / 1024**3:.2f} GB"
        )

        print(
            "Compute Capability:",
            torch.cuda.get_device_capability(0)
        )

    else:

        print("WARNING: GPU acceleration unavailable.")
        print("Using CPU for diagnostic testing.")

    print("\n[AI COMPUTATION TEST]")

    try:

        with torch.inference_mode():

            a = torch.randn(1024, 1024, device=device)
            b = torch.randn(1024, 1024, device=device)

            # Warm-up
            for _ in range(3):
                result = torch.matmul(a, b)

            if cuda_available:
                torch.cuda.synchronize()

            start = time.perf_counter()

            for _ in range(10):
                result = torch.matmul(a, b)

            if cuda_available:
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - start

            valid = torch.isfinite(result).all().item()

            if not valid:
                raise RuntimeError("Invalid computation result")

            print("Device:", device)
            print("Matrix computation: PASSED")
            print("Result Shape:", tuple(result.shape))

            print(
                f"Average Computation Time: "
                f"{elapsed * 1000 / 10:.2f} ms"
            )

        print("\n" + "=" * 65)

        if cuda_available:
            print("STATUS: GPU AI ENVIRONMENT READY")
        else:
            print("STATUS: CPU READY - GPU CHECK REQUIRED")

        print("=" * 65)

    except Exception as error:

        print("Computation test failed:", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
