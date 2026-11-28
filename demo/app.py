import argparse
import time
from base64 import b64encode
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from pandora_depthpro2_s import DepthPro2
from PIL import Image, ImageOps

_IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")
_SAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples" / "assets"
_SAMPLES = (
    ("cattle.jpg", "Cattle"),
    ("street.jpg", "Street"),
    ("cactus.jpg", "Cactus"),
    ("goat.jpg", "Goat"),
    ("bicycle.jpg", "Bicycle"),
)
_SAMPLE_FILES = {filename: _SAMPLES_DIR / filename for filename, _ in _SAMPLES}
_MAX_PIXELS = 16_000_000
_PALETTE = np.array([
    [25, 36, 86], [44, 82, 150], [35, 146, 161], [106, 199, 159], [255, 224, 121],
])


def _png_url(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def _decode_preview_rgb(path):
    with Image.open(path, formats=_IMAGE_FORMATS) as uploaded:
        if uploaded.width * uploaded.height > _MAX_PIXELS:
            raise ValueError("Choose photos under 16 megapixels.")
        if getattr(uploaded, "n_frames", 1) != 1:
            raise ValueError("Choose still photos only.")
        photo = ImageOps.exif_transpose(uploaded)
        if photo.mode.startswith("I;16"):
            photo = Image.fromarray((np.asarray(photo) >> 8).astype(np.uint8))
        elif photo.mode in ("I", "F"):
            raise ValueError(f"Unsupported photo mode {photo.mode}.")
        return photo.convert("RGB")


def _depth_preview(values, metric):
    finite = np.isfinite(values)
    normalized = np.zeros(values.shape, dtype=np.float32)
    low = high = None
    if finite.any():
        valid = values[finite]
        low, high = np.percentile(valid, (2, 98))
        if high > low:
            scaled = np.clip((valid - low) / (high - low), 0, 1)
        else:
            scaled = np.full(valid.shape, 0.5, dtype=np.float32)
        normalized[finite] = 1 - scaled if metric else scaled
    stops = np.linspace(0.0, 1.0, len(_PALETTE))
    rgb = np.stack([np.interp(normalized, stops, channel) for channel in _PALETTE.T], axis=-1)
    preview = Image.fromarray(rgb.astype(np.uint8))
    return preview, (float(low) if low is not None else None), (float(high) if high is not None else None)


def _format_prediction(photo, prediction, max_edge=960):
    metric = prediction["depth"] is not None
    values = prediction["depth"] if metric else prediction["inverse_depth"]
    height, width = values.shape
    photo.info.clear()
    photo.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    preview_size = photo.size
    if (width, height) != preview_size:
        preview_values = np.asarray(Image.fromarray(values).resize(preview_size, Image.Resampling.NEAREST))
    else:
        preview_values = values
    overlay, low, high = _depth_preview(preview_values, metric)
    finite_depth = values[np.isfinite(values)] if metric else None
    median = float(np.median(finite_depth)) if metric and finite_depth.size else None
    return {
        "metric": metric,
        "width": int(width),
        "height": int(height),
        "focallength_px": prediction["focallength_px"],
        "median": median,
        "near": low if metric else None,
        "far": high if metric else None,
        "photo_url": _png_url(photo),
        "depth_url": _png_url(overlay),
    }


def create_app(model):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify({"error": "Upload exceeds the 16 MB request limit."}), 413

    @app.route("/examples/<filename>")
    def sample_photo(filename):
        path = _SAMPLE_FILES.get(filename)
        if path is None or not path.is_file():
            return jsonify({"error": "Sample photo not found."}), 404
        return send_file(path, mimetype="image/jpeg")

    @app.route("/", methods=["GET"])
    def index():
        return render_template("index.html", samples=_SAMPLES)

    @app.route("/api/infer", methods=["POST"])
    def api_infer():
        files = request.files.getlist("photo")
        if len(files) != 1 or not files[0].filename:
            return jsonify({"error": "Choose one photo to estimate its depth."}), 400

        with TemporaryDirectory(prefix="depthpro2-upload-") as temp:
            path = Path(temp) / "photo"
            files[0].save(path)
            try:
                t0 = time.perf_counter()
                photo = _decode_preview_rgb(path)
                prediction = model.infer(path)
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400
            except (OSError, Image.DecompressionBombError):
                return jsonify({"error": "Could not read this JPEG, PNG, or WebP photo."}), 400
            except RuntimeError:
                app.logger.exception("Depth inference failed")
                return jsonify({"error": "Depth estimation failed. Please try again."}), 503

        payload = _format_prediction(photo, prediction, max_edge=960)
        payload["inference_ms"] = prediction["inference_ms"]
        payload["total_ms"] = (time.perf_counter() - t0) * 1000.0
        return jsonify(payload)

    return app


def main():
    parser = argparse.ArgumentParser(description="DepthPro2-S Web Demo")
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    with DepthPro2.from_pretrained(args.model_dir) as model:
        create_app(model).run(host=args.host, port=args.port, use_reloader=False)


if __name__ == "__main__":
    main()
