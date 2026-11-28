"""Run DepthPro2-S on a batch of photos."""

import argparse
import time
from pathlib import Path

import numpy as np
from pandora_depthpro2_s import DepthPro2

_DEFAULT_SAMPLES = [
    Path("examples/assets/cattle.jpg"),
    Path("examples/assets/street.jpg"),
    Path("examples/assets/cactus.jpg"),
    Path("examples/assets/goat.jpg"),
    Path("examples/assets/bicycle.jpg"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "images",
        nargs="*",
        type=Path,
        help="One or more photo paths (defaults to the five bundled sample photos)",
    )
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--f-px",
        nargs="*",
        type=float,
        help="Optional focal lengths in pixels matching the input photo order",
    )
    args = parser.parse_args()

    images = args.images or _DEFAULT_SAMPLES
    f_px = args.f_px if args.f_px else None

    with DepthPro2.from_pretrained(args.model_dir) as model:
        t0 = time.perf_counter()
        results = model.infer(images, f_px=f_px)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    total_infer_ms = results[0]["batch_inference_ms"]
    print(f"Batch size: {len(results)}")
    print(f"Model inference time: {total_infer_ms:.1f} ms ({total_infer_ms / len(results):.1f} ms/image)")
    print(f"End-to-end time: {elapsed_ms:.1f} ms ({elapsed_ms / len(results):.1f} ms/image)")
    for idx, (path, result) in enumerate(zip(images, results), start=1):
        inverse = result["inverse_depth"]
        height, width = inverse.shape
        focal = result["focallength_px"]
        infer_ms = result["inference_ms"]
        if focal is None:
            print(f"[{idx}] {path.name}: {width} × {height}, infer={infer_ms:.1f} ms, relative depth")
        else:
            depth = result["depth"]
            finite = depth[np.isfinite(depth)]
            median = f"{np.median(finite):.3f} m" if finite.size else "no finite depth"
            print(f"[{idx}] {path.name}: {width} × {height}, infer={infer_ms:.1f} ms, f={focal:.2f} px, median={median}")


if __name__ == "__main__":
    main()
