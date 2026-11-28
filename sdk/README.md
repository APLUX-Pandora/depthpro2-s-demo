# DepthPro2-S SDK

Run DepthPro2-S on a Qualcomm NPU to estimate depth from a single photo.

## What's included

| Path | Content |
| --- | --- |
| `pandora_depthpro2_s/` | Python package (`from pandora_depthpro2_s import DepthPro2`) |
| `include/` | C header |
| `lib/` | Prebuilt native library with its QNN runtime |
| `SHA256SUMS` | Checksums of the shipped files |

## Install

In your application's activated Python 3.10–3.12 environment, from the Demo root:

```bash
python -m pip install sdk/wheels/pandora_runtime-*.whl
python -m pip install ./sdk
```

The device must pass `sudo lms check`. The SDK does not install LMS or drivers and does not download models; see [Get the model](../README.md#2-get-the-model).

## Usage

Run from the Demo root with the bundled sample photo (or pass your own photo path).

```python
from pandora_depthpro2_s import DepthPro2

with DepthPro2.from_pretrained("models") as model:
    result = model.infer("examples/assets/cattle.jpg")
    print(result["inverse_depth"].shape, result["focallength_px"])
```

## Documentation

- [Python API](PYTHON_API.md)
- [C ABI](../docs/C_ABI.md)
- [Examples](../examples/README.md)
- [Licensing](../LICENSING.md)
