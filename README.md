# DepthPro2-S

Run DepthPro2-S on a Qualcomm NPU to estimate depth from a single photo or a batch of photos. Based on [Apple DepthPro2-S](https://huggingface.co/apple/DepthPro2-S).

**Demo recording**

https://github.com/user-attachments/assets/f1ca2069-61e7-4288-b931-606f9d780ee5

On-device walkthrough on QCS8550 (10 seconds). Runs monocular depth estimation across all five built-in sample photos (Cattle, Street, Cactus, Goat, and Bicycle).

## 1. Install

### Prepare the device

Use a compatible Linux device with Aidlux LMS and the required drivers, DSP firmware and BSP/FastRPC support. The SDK includes its QNN runtime libraries; no separate QNN installation or path configuration is required.

Check the activation:

```bash
sudo lms check
```

Continue only when it returns true.

### Install the Demo and SDK

Use Python 3.10–3.12. Create and activate the Demo environment, then install:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This installs the SDK, the Web Demo and the Hugging Face CLI. To use only the SDK in your own application, see the [SDK installation](sdk/README.md#install).

## 2. Get the model

Download the shared files and one device target. The commands below use QCS8550; for another device, use the folder in the [targets table](docs/MODEL_SETUP.md#targets).

For a private model, run `hf auth login` first.

```bash
hf download APLUX-Pandora/DepthPro2-S --local-dir models --exclude "targets/*" --exclude "media/*" --exclude README.md --exclude .gitattributes
hf download APLUX-Pandora/DepthPro2-S --local-dir models --include "targets/qcs8550_qnn248/*"
```

## 3. Run the Web Demo

```bash
bash demo/run.sh --port 7860
```

Open `http://<device-ip>:7860/`, pick one of the built-in samples or upload a photo, and click **Estimate depth**. Stop it with `Ctrl+C`. See the [Web Demo guide](demo/README.md).

## 4. Python Usage

In the same environment, from the Demo root, run with the bundled sample photo (or pass your own photo path):

```python
from pandora_depthpro2_s import DepthPro2

with DepthPro2.from_pretrained("models") as model:
    result = model.infer("examples/assets/cattle.jpg")
    print(result["inverse_depth"].shape, result["focallength_px"])
```

Pass a list of 1–16 photos to `model.infer(...)` for native NPU batch inference. More in the [Python API](sdk/PYTHON_API.md) and [examples](examples/README.md).

## Documentation

- [Model setup](docs/MODEL_SETUP.md)
- [Python API](sdk/PYTHON_API.md)
- [Runtime options](sdk/RUNTIME_API.md)
- [C ABI](docs/C_ABI.md)
- [Examples](examples/README.md)

## License

See [LICENSING.md](LICENSING.md), [NOTICE](NOTICE) and [LICENSES](LICENSES/).
