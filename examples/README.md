# Examples

## Overview

| Example | What it shows |
| --- | --- |
| [python/single_image.py](python/single_image.py) | Estimate depth from one photo and optionally save the arrays |
| [python/batch_images.py](python/batch_images.py) | Estimate depth for a batch of photos using native NPU batch execution |

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

By default, `single_image.py` runs on `examples/assets/cattle.jpg` and `batch_images.py` runs on all five bundled sample photos in `examples/assets/` (`cattle.jpg`, `street.jpg`, `cactus.jpg`, `goat.jpg`, `bicycle.jpg`). Pass photo paths as arguments to run on your own images.

## Python examples

### single_image.py

Estimate relative depth, plus distance in meters if the photo contains a valid 35 mm-equivalent focal length.

```bash
python examples/python/single_image.py
```

Output for the bundled sample photo:

```text
Image size: 2048 × 1536
Model inference time: 104.7 ms
Finite inverse depth: 100.00%
Focal length: 33548.27 px
Median finite depth: 18.870 m
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--model-dir` | `models` | Local directory containing the model manifest and device target |
| `--f-px` | Read valid EXIF when present | Explicit focal length in pixels at the upright photo size |
| `--output` | Print the summary only | Save available arrays and focal length as an NPZ file |

### batch_images.py

Estimate depth for 1–16 photos in a single `model.infer([...])` call, grouping photos by static aspect-ratio graph on the NPU and reporting native model inference time (QNN `graphExecute` only) alongside end-to-end latency.

```bash
python examples/python/batch_images.py
```

Output for the default five-photo sample batch:

```text
Batch size: 5
Model inference time: 497.5 ms (99.5 ms/image)
End-to-end time: 813.0 ms (162.6 ms/image)
[1] cattle.jpg: 2048 × 1536, infer=103.6 ms, f=33548.27 px, median=18.870 m
[2] street.jpg: 2048 × 1536, infer=103.6 ms, relative depth
[3] cactus.jpg: 2048 × 1536, infer=103.6 ms, f=2130.05 px, median=0.795 m
[4] goat.jpg: 2048 × 1276, infer=83.3 ms, relative depth
[5] bicycle.jpg: 2048 × 1536, infer=103.6 ms, f=1420.03 px, median=2.209 m
```

| Option | Default | Meaning |
| --- | --- | --- |
| `images` | Five bundled photos in `examples/assets/` | One to 16 photo paths to process in a batch |
| `--model-dir` | `models` | Local directory containing the model manifest and device target |
| `--f-px` | Read valid EXIF per photo when present | Optional focal lengths in pixels matching the input photo order |
