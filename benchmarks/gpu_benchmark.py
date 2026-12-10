
import json
import time
import gc

from pathlib import Path
from datetime import datetime

import torch
import psutil
import numpy as np

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports" / "benchmarks"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def benchmark():

    print("=" * 65)
    print("INSPECTIQ AI PRO - GPU BENCHMARK")
    print("=" * 65)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    device = "cuda:0"

    ram = psutil.virtual_memory()

    print("\nGPU:", torch.cuda.get_device_name(0))

    print(
        f"Available RAM: "
        f"{ram.available / 1024**3:.2f} GB"
    )

    if ram.available < 1.25 * 1024**3:

        print("\nWARNING: Available RAM is too low.")
        print("Close unnecessary applications and retry.")
        return

    model_path = MODEL_DIR / "yolo11n.pt"

    if not model_path.exists():

        print("\nDownloading pretrained YOLO11n...")

        model = YOLO("yolo11n.pt")

        import shutil

        downloaded = Path(model.ckpt_path)

        if downloaded.resolve() != model_path.resolve():

            shutil.copy2(downloaded, model_path)

        del model

    model = YOLO(str(model_path))
    model.to(device)

    results = []

    for size in [320]:

        print(f"\nTesting resolution: {size}x{size}")

        image = np.random.randint(
            0,
            256,
            (size, size, 3),
            dtype=np.uint8
        )

        try:

            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            # Warm-up

            for _ in range(1):

                model.predict(
                    image,
                    imgsz=size,
                    device=0,
                    verbose=False,
                    half=False
                )

            torch.cuda.synchronize()

            timings = []

            for _ in range(5):

                torch.cuda.synchronize()

                start = time.perf_counter()

                model.predict(
                    image,
                    imgsz=size,
                    device=0,
                    verbose=False,
                    half=False
                )

                torch.cuda.synchronize()

                elapsed = time.perf_counter() - start

                timings.append(elapsed * 1000)

            average_ms = float(np.mean(timings))
            p95_ms = float(np.percentile(timings, 95))

            fps = 1000 / average_ms

            memory_mb = (
                torch.cuda.max_memory_allocated()
                / 1024**2
            )

            result = {
                "resolution": size,
                "average_latency_ms": round(average_ms, 2),
                "p95_latency_ms": round(p95_ms, 2),
                "estimated_fps": round(fps, 2),
                "peak_gpu_memory_mb": round(memory_mb, 2),
                "status": "PASSED"
            }

            results.append(result)

            print(f"Average latency: {average_ms:.2f} ms")
            print(f"P95 latency: {p95_ms:.2f} ms")
            print(f"Estimated FPS: {fps:.2f}")
            print(f"Peak allocated VRAM: {memory_mb:.2f} MB")
            print("Status: PASSED")

        except RuntimeError as error:

            results.append({
                "resolution": size,
                "status": "FAILED",
                "error": str(error)
            })

            print("Benchmark failed:", error)

        finally:

            gc.collect()
            torch.cuda.empty_cache()

    report = {
        "project": "InspectIQ AI Pro",
        "timestamp": datetime.now().isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "model": "YOLO11n",
        "precision": "FP32",
        "results": results
    }

    report_path = REPORT_DIR / "gpu_benchmark.json"

    with open(report_path, "w", encoding="utf-8") as file:

        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print("GPU BENCHMARK COMPLETED")
    print("Report:", report_path)
    print("=" * 65)


if __name__ == "__main__":
    benchmark()
