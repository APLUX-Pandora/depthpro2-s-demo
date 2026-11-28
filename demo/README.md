# Web Demo

After [installation](../README.md#1-install) and [model setup](../docs/MODEL_SETUP.md), run from the Demo root:

```bash
bash demo/run.sh --port 7860
```

Open `http://<device-ip>:7860/`. Upload one JPEG, PNG, or WebP photo (or click any of the five built-in sample thumbnails to load it into the input), then click **Estimate depth**. The page displays the source photo alongside its depth map with a Near/Far legend, median distance when a valid 35 mm-equivalent EXIF focal length is present, model inference time (QNN execution only), and end-to-end latency.

Built-in samples populate the input without running automatically. The maximum request size is 16 MB and the maximum image size is 16 megapixels. For multi-image batch inference, see the [Python API](../sdk/PYTHON_API.md) and [batch example](../examples/README.md#batch_imagespy).

Use `--model-dir` for a different model directory or `--host 127.0.0.1` to listen on the device only. Press `Ctrl+C` to stop.
