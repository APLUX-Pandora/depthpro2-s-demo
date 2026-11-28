# C ABI

`sdk/include/pandora_depthpro2_s.h` · `sdk/lib/libpandora_depthpro2_s.so` · Run DepthPro2-S on a Qualcomm NPU to estimate depth from a single photo or a batch of photos.

## Build and link

First install the Runtime wheel as described in [SDK installation](../sdk/README.md#install). It provides the shared Runtime library.

From the Demo root, compile against the shipped header and library; the library carries its QNN runtime:

```bash
runtime_dir=$(python -c "import pathlib,pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).parent)")
cc -std=c99 -I sdk/include your_app.c -L sdk/lib -L"$runtime_dir" -Wl,--no-as-needed -l:libpandora_runtime.so.5 -Wl,--as-needed -Wl,-rpath,"$runtime_dir" -lpandora_depthpro2_s -Wl,-rpath,'$ORIGIN/sdk/lib' -o your_app
```

## Lifecycle

```text
pdp2_open → pdp2_infer / pdp2_infer_batch → pdp2_close
```

Open and inference are synchronous. If opening fails, the empty output handle can be used for a new attempt after addressing the error. Close consumes the model handle even if backend cleanup reports an error.

## Functions

| Function | Purpose | Returns |
| --- | --- | --- |
| `pdp2_version` | Query the SDK version | Library-owned string |
| `pdp2_last_error` | Read the last error on this thread | Library-owned string, valid until the next SDK operation on this thread |
| `pdp2_open` | Load from a directory using an optional Runtime | Status |
| `pdp2_input_size` | Optionally query which graph dimensions the SDK will select | Status |
| `pdp2_infer` | Infer one image from contiguous RGB bytes at source resolution into caller-owned float arrays | Status |
| `pdp2_infer_batch` | Infer 1–`PDP2_MAX_BATCH_SIZE` (`16`) `pdp2_batch_item_t` images with native QNN HTP batch execution grouped by static graph | Status |
| `pdp2_last_timing` | Read native QNN `graphExecute` timing (`pdp2_timing_t`, in ms) from the most recent successful inference on this handle | Status |
| `pdp2_close` | Close the model and clear its handle | Status |

**Batch limits and memory:**

- `PDP2_MAX_BATCH_SIZE` is `16`. Passing `count == 0` or `count > PDP2_MAX_BATCH_SIZE` returns `PDP2_INVALID_ARGUMENT`.
- Items selecting the same static aspect-ratio graph execute together in one QNN HTP `graphExecute` call using QNN's batch multiplier; outputs are written back to each item's caller-owned buffers in the original order.
- Internal NPU I/O tensor buffers require up to ~3.2 MB per image in a graph group (~26 MB for 8 images, ~51 MB for 16 images), in addition to caller-owned source-resolution RGB and float output buffers.
- `pdp2_last_timing` reports QNN `graphExecute` execution time only (milliseconds), excluding image decoding, resizing, normalization, and metric-depth post-processing. `total_inference_ms` is the sum across all executed graph groups; for each item `i`, `group_inference_ms[i]` is the execution time of its graph group and `item_inference_ms[i]` is `group_inference_ms[i]` divided by that group's size.

## Error codes

| Code | Meaning | What the caller should do |
| --- | --- | --- |
| `PDP2_OK` | Success | Use the outputs |
| `PDP2_INVALID_ARGUMENT` | Invalid argument, batch count, or buffer size | Check parameters and capacities |
| `PDP2_MODEL_ERROR` | Model manifest, resource or authorization error | Check the model package and device activation |
| `PDP2_BACKEND_ERROR` | QNN rejected an operation | Read the error and check the device configuration |
| `PDP2_STATE_ERROR` | Wrong process or invalid Runtime state | Create the model in the calling process |
| `PDP2_INTERNAL_ERROR` | Internal failure | Read the error before retrying |

## Threads and ownership

The caller serializes all calls on a model, including close. Use model handles only in the process that opened them. The caller owns all input and output arrays and keeps them alive until inference returns. Output buffers across items in the same batch must not overlap. Read the arrays after a successful call. Passing a null Runtime uses the default settings.

## Example

Open the model with a null output handle. Pass the upright source width and height and `3 * width * height` contiguous RGB bytes in HWC order to `pdp2_infer`, or fill an array of `pdp2_batch_item_t` structs and call `pdp2_infer_batch`. The SDK selects a graph per image, applies Lanczos resizing as needed, and groups matching graphs for native batch execution. For an unknown focal length, pass zero and a null metric depth buffer. Supply one float per original pixel in each inverse-depth output. Call `pdp2_close` in the cleanup path.
