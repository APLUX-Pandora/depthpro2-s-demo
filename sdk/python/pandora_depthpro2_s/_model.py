import ctypes as C
import os
import threading
import weakref
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._image import _load_rgb
from ._runtime import Runtime

_Handle = C.c_void_p
_U32 = C.c_uint32
_FloatPtr = C.POINTER(C.c_float)
_MAX_BATCH_SIZE = 16


class _BatchItem(C.Structure):
    _fields_ = [
        ("rgb", C.POINTER(C.c_uint8)),
        ("rgb_bytes", C.c_size_t),
        ("width", _U32),
        ("height", _U32),
        ("f_px", C.c_double),
        ("inverse_depth", _FloatPtr),
        ("depth", _FloatPtr),
        ("output_elements", C.c_size_t),
    ]


class _Timing(C.Structure):
    _fields_ = [
        ("total_inference_ms", C.c_double),
        ("item_count", C.c_size_t),
        ("item_inference_ms", C.c_double * _MAX_BATCH_SIZE),
        ("group_inference_ms", C.c_double * _MAX_BATCH_SIZE),
    ]


@lru_cache(maxsize=1)
def _library():
    lib = C.CDLL(str(Path(__file__).with_name("lib") / "libpandora_depthpro2_s.so"))
    lib.pdp2_last_error.argtypes = []
    lib.pdp2_last_error.restype = C.c_char_p
    lib.pdp2_open.argtypes = [C.c_char_p, _Handle, C.POINTER(_Handle)]
    lib.pdp2_infer.argtypes = [
        _Handle, C.POINTER(C.c_uint8), C.c_size_t, _U32, _U32, C.c_double,
        _FloatPtr, _FloatPtr, C.c_size_t,
    ]
    lib.pdp2_infer_batch.argtypes = [_Handle, C.POINTER(_BatchItem), C.c_size_t]
    lib.pdp2_last_timing.argtypes = [_Handle, C.POINTER(_Timing)]
    lib.pdp2_close.argtypes = [C.POINTER(_Handle)]
    return lib


def _check(lib, status):
    if status:
        detail = lib.pdp2_last_error().decode("utf-8", errors="replace")
        error = {-1: ValueError, -2: OSError, -3: RuntimeError, -4: RuntimeError}.get(status, RuntimeError)
        raise error(detail)


def _close(lib, handle, pid):
    if os.getpid() == pid:
        _check(lib, lib.pdp2_close(C.byref(handle)))


class DepthPro2:
    """A loaded DepthPro2-S depth estimation model. Use from_pretrained() to open it."""

    MAX_BATCH_SIZE = _MAX_BATCH_SIZE

    def __init__(self):
        raise TypeError("Use DepthPro2.from_pretrained(model_dir)")

    @classmethod
    def from_pretrained(cls, model_dir, *, runtime=None):
        """Load local model resources and apply the optional Pandora Runtime."""
        if runtime is not None and not isinstance(runtime, Runtime):
            raise TypeError("runtime must be a Runtime or None")
        model_path = os.fsencode(model_dir)
        if not model_path or b"\0" in model_path:
            raise ValueError("model_dir must be a nonempty filesystem path")
        lib = _library()
        model = cls.__new__(cls)
        model._pid = os.getpid()
        model._lock = threading.Lock()
        model._handle = _Handle()
        model._lib = lib
        model._finalizer = weakref.finalize(model, _close, lib, model._handle, model._pid)
        if runtime is None:
            _check(lib, lib.pdp2_open(model_path, None, C.byref(model._handle)))
        else:
            with runtime.borrow_handle() as handle:
                _check(lib, lib.pdp2_open(model_path, handle, C.byref(model._handle)))
        return model

    def _check_process(self):
        if os.getpid() != self._pid:
            raise RuntimeError("Model belongs to another process; reload after fork")

    def _infer_single(self, image, f_px):
        rgb, focal = _load_rgb(image, f_px)
        width, height = rgb.size
        if not (0 < width < 2**32 and 0 < height < 2**32):
            raise ValueError("Invalid image dimensions")
        lib = self._lib
        pixels = np.ascontiguousarray(rgb, dtype=np.uint8)
        inverse = np.empty((height, width), dtype=np.float32)
        depth = np.empty_like(inverse) if focal is not None else None
        _check(lib, lib.pdp2_infer(
            self._handle, pixels.ctypes.data_as(C.POINTER(C.c_uint8)), pixels.nbytes,
            width, height, focal or 0.0,
            inverse.ctypes.data_as(_FloatPtr), None if depth is None else depth.ctypes.data_as(_FloatPtr),
            inverse.size,
        ))
        timing = _Timing()
        _check(lib, lib.pdp2_last_timing(self._handle, C.byref(timing)))
        return {
            "inverse_depth": inverse,
            "depth": depth,
            "focallength_px": focal,
            "inference_ms": float(timing.total_inference_ms),
        }

    def _infer_batch(self, images, f_px):
        count = len(images)
        if count == 0:
            raise ValueError("image list must not be empty")
        if count > _MAX_BATCH_SIZE:
            raise ValueError(f"Batch size {count} exceeds maximum {_MAX_BATCH_SIZE}")
        if f_px is None:
            focals_in = [None] * count
        elif isinstance(f_px, list):
            if len(f_px) != count:
                raise ValueError("f_px list length must match image list length")
            focals_in = f_px
        else:
            raise TypeError("f_px must be None or a list matching image when inferring a batch")

        pixels_list = []
        inverse_list = []
        depth_list = []
        focals_out = []
        items = (_BatchItem * count)()
        for idx, (img, fp) in enumerate(zip(images, focals_in)):
            rgb, focal = _load_rgb(img, fp)
            width, height = rgb.size
            if not (0 < width < 2**32 and 0 < height < 2**32):
                raise ValueError("Invalid image dimensions")
            pixels = np.ascontiguousarray(rgb, dtype=np.uint8)
            inverse = np.empty((height, width), dtype=np.float32)
            depth = np.empty_like(inverse) if focal is not None else None
            pixels_list.append(pixels)
            inverse_list.append(inverse)
            depth_list.append(depth)
            focals_out.append(focal)
            items[idx] = _BatchItem(
                rgb=pixels.ctypes.data_as(C.POINTER(C.c_uint8)),
                rgb_bytes=pixels.nbytes,
                width=width,
                height=height,
                f_px=focal or 0.0,
                inverse_depth=inverse.ctypes.data_as(_FloatPtr),
                depth=None if depth is None else depth.ctypes.data_as(_FloatPtr),
                output_elements=inverse.size,
            )

        _check(self._lib, self._lib.pdp2_infer_batch(self._handle, items, count))
        timing = _Timing()
        _check(self._lib, self._lib.pdp2_last_timing(self._handle, C.byref(timing)))
        total_ms = float(timing.total_inference_ms)
        return [
            {
                "inverse_depth": inv,
                "depth": dep,
                "focallength_px": foc,
                "inference_ms": float(timing.item_inference_ms[idx]),
                "group_inference_ms": float(timing.group_inference_ms[idx]),
                "batch_inference_ms": total_ms,
            }
            for idx, (inv, dep, foc) in enumerate(zip(inverse_list, depth_list, focals_out))
        ]

    def infer(self, image, *, f_px=None):
        """Return upright inverse depth and, with a focal length, depth in meters.

        Pass a single image for a result dict, or a list of 1..16 images for a
        list of result dicts in the same order.
        """
        self._check_process()
        with self._lock:
            if not self._handle.value:
                raise RuntimeError("Model is closed")
            if isinstance(image, list):
                return self._infer_batch(image, f_px)
            return self._infer_single(image, f_px)

    def close(self):
        """Release the model. Repeated calls are safe."""
        self._check_process()
        with self._lock:
            self._finalizer()

    def __enter__(self):
        self._check_process()
        with self._lock:
            if not self._handle.value:
                raise RuntimeError("Model is closed")
        return self

    def __exit__(self, *exc):
        self.close()
