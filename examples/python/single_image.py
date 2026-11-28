"""Run DepthPro2-S on one photo."""

import argparse
from pathlib import Path

import numpy as np
from pandora_depthpro2_s import DepthPro2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=Path("examples/assets/cattle.jpg"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--f-px", type=float, help="Focal length in pixels of the upright photo")
    parser.add_argument("--output", type=Path, help="Optional path for the resulting .npz arrays")
    args = parser.parse_args()

    with DepthPro2.from_pretrained(args.model_dir) as model:
        result = model.infer(args.image, f_px=args.f_px)

    inverse = result["inverse_depth"]
    height, width = inverse.shape
    print(f"Image size: {width} × {height}")
    print(f"Model inference time: {result['inference_ms']:.1f} ms")
    print(f"Finite inverse depth: {np.isfinite(inverse).mean():.2%}")
    focal = result["focallength_px"]
    if focal is None:
        print("Focal length unavailable. Returned relative depth.")
    else:
        depth = result["depth"]
        finite = depth[np.isfinite(depth)]
        print(f"Focal length: {focal:.2f} px")
        if finite.size:
            print(f"Median finite depth: {np.median(finite):.3f} m")
        else:
            print("No finite depth estimates.")

    if args.output is not None:
        with args.output.open("wb") as output:
            np.savez_compressed(output, **{key: value for key, value in result.items() if value is not None})


if __name__ == "__main__":
    main()
