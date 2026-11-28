import math
import os
from numbers import Real

import numpy as np
from PIL import Image, ImageOps

_EXIF_IFD = 34665
_FOCAL_LENGTH_35MM = 41989


def _provided_focal(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("f_px must be a finite positive real number or None")
    try:
        focal = float(value)
    except OverflowError as exc:
        raise ValueError("f_px must be finite and positive") from exc
    if not math.isfinite(focal) or focal <= 0:
        raise ValueError("f_px must be finite and positive")
    return focal


def _exif_focal(image):
    try:
        tags = image.getexif()
        value = tags.get_ifd(_EXIF_IFD).get(_FOCAL_LENGTH_35MM)
        if value is None:
            value = tags.get(_FOCAL_LENGTH_35MM)
        return _provided_focal(value)
    except (OSError, OverflowError, SyntaxError, TypeError, ValueError):
        return None


def _load_rgb(image, f_px):
    if f_px is not None:
        f_px = _provided_focal(f_px)
    if isinstance(image, (str, os.PathLike)):
        with Image.open(image) as photo:
            if getattr(photo, "n_frames", 1) != 1:
                raise ValueError("Expected a single photo")
            equivalent = _exif_focal(photo) if f_px is None else None
            rgb = ImageOps.exif_transpose(photo)
            if rgb.mode.startswith("I;16"):
                rgb = Image.fromarray((np.asarray(rgb) >> 8).astype(np.uint8))
            elif rgb.mode in ("I", "F"):
                raise ValueError(f"Unsupported photo mode {rgb.mode}")
            rgb = rgb.convert("RGB")
        if equivalent is not None:
            estimate = equivalent * (math.hypot(*rgb.size) / math.hypot(36, 24))
            if math.isfinite(estimate) and estimate > 0:
                f_px = estimate
        return rgb, f_px
    if isinstance(image, Image.Image):
        if image.mode != "RGB" or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Expected one decoded RGB image")
        return image, f_px
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("Expected an H×W×3 uint8 RGB array")
        if not all(image.shape[:2]):
            raise ValueError("Expected a nonempty RGB image")
        return Image.fromarray(image), f_px
    raise TypeError("image must be a photo path, an RGB Pillow image, or a uint8 RGB array")
