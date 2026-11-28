# Python API

`pandora_depthpro2_s` · Run DepthPro2-S on a Qualcomm NPU to estimate depth from a single photo or a batch of photos.

## Quick start

Run from the Demo root with the bundled sample photo (or pass your own photo path).

```python
from pandora_depthpro2_s import DepthPro2

with DepthPro2.from_pretrained("models") as model:
    result = model.infer("examples/assets/cattle.jpg")
    print(result["inverse_depth"].shape, result["focallength_px"])
```

## API overview

| Name | Signature | Returns | Purpose |
| --- | --- | --- | --- |
| `DepthPro2.from_pretrained` | `(model_dir, *, runtime=None)` | `DepthPro2` | Load the matching model from a local directory |
| `DepthPro2.MAX_BATCH_SIZE` | `int` (`16`) | `16` | Maximum number of images accepted in one batch `infer` call |
| `infer` | `(image, *, f_px=None)` | `dict` or `list[dict]` | Estimate depth for one image or a list of 1–16 images |
| `close` | `()` | `None` | Release the model. Safe to call twice |

## Parameters

### `from_pretrained`

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `model_dir` | Filesystem path | Required | Directory containing the model manifest and device target |
| `runtime` | `Runtime` or `None` | `None` | Use the [default Runtime settings](RUNTIME_API.md#defaults) when omitted |

### `infer`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `image` | Single image (path, Pillow RGB image, or NumPy array) or `list` of 1–16 images | Required | 1 image, or list of 1–`MAX_BATCH_SIZE` (16) images | For a decoded array, pass upright RGB pixels as `uint8` with shape `(H, W, 3)`. A path uses the photo's EXIF orientation. Passing a `list` runs native batch inference and returns a `list` of result dicts in the same order. |
| `f_px` | Real number, `None`, or `list[Real \| None]` | `None` | Finite and greater than zero, in pixels | Focal length at the upright input size. For a batch, pass `None` or a `list` of the same length as `image` (each entry may be a positive real number or `None`). When an entry is `None`, the SDK uses valid 35 mm-equivalent EXIF from a photo path if present. |

## Results and cleanup

### `dict`

| Field | Type | Meaning |
| --- | --- | --- |
| `inverse_depth` | `numpy.ndarray`, `float32` | Focal-normalized inverse depth, shaped `(H, W)` at the upright input size |
| `depth` | `numpy.ndarray`, `float32`, or `None` | Estimated optical-axis depth in meters, shaped `(H, W)`. Unknown focal length yields `None`. Zero inverse depth yields infinite depth. |
| `focallength_px` | `float` or `None` | Focal length used at the upright input size |
| `inference_ms` | `float` | Native model execution time in milliseconds, measuring QNN `graphExecute` only (excluding image decoding, resizing, normalization, and post-processing). For a batch, this is the per-image share (`group_inference_ms / group_size`). |
| `group_inference_ms` | `float` (batch only) | Native QNN `graphExecute` time in milliseconds for the static graph group that executed this image |
| `batch_inference_ms` | `float` (batch only) | Total native QNN `graphExecute` time in milliseconds summed across all graph groups in the batch call |

The SDK selects the static graph closest to each upright photo's aspect ratio, resizes the RGB pixels to the graph input, and maps inverse depth back to the input grid. For a batch, images that map to the same static graph execute together in a single QNN HTP native batch call (batch multiplier without graph recompilation), and results are returned in the original input order. Metric conversion uses `f_px / (width * inverse_depth)` with the upright input width. When the SDK uses EXIF, it multiplies the 35 mm-equivalent focal length by the input diagonal in pixels and divides by the diagonal of a 36 × 24 mm frame.

**Batch limits and memory:**

- Maximum batch size: `16` images per `infer([...])` call (`DepthPro2.MAX_BATCH_SIZE`).
- NPU I/O tensor buffers scale linearly with the per-graph batch size: up to ~3.2 MB per image (`448 × 448` float32 RGB input plus inverse-depth output; ~26 MB for a batch of 8, ~51 MB for a batch of 16).
- Caller-visible source-resolution RGB inputs and `float32` outputs (`inverse_depth` and optional `depth`) are allocated in host memory for every image in the batch.

### Errors

| Exception | When |
| --- | --- |
| `TypeError` | An argument has an unsupported type (for example, a scalar `f_px` paired with a list of images) |
| `ValueError` | Empty image list, batch size above 16, `f_px` list length mismatch, invalid image shape, unsupported image mode, or nonpositive or nonfinite explicit focal length |
| `OSError` | An image or model resource cannot be read or loaded |
| `RuntimeError` | Backend or runtime execution fails, or the model is closed or belongs to another process |

### Lifecycle

Use a context manager or call `close()` when finished. Calls on one model are serialized. The arrays own their data and remain usable after further inference or closing the model.

## Advanced

See the [examples](../examples/README.md) and [Runtime options](RUNTIME_API.md).
