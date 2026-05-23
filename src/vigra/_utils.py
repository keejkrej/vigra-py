"""Shared helpers for array validation and output handling."""

from __future__ import annotations

from typing import Any

import numpy as np

_FLOAT_DTYPES = (np.float16, np.float32, np.float64)
_INT_LABEL_DTYPES = (np.uint8, np.uint16, np.uint32, np.uint64, np.int32, np.int64)


def as_numpy(array: Any) -> np.ndarray:
    if isinstance(array, np.ndarray):
        return array
    raise ValueError(f"Expected numpy.ndarray, got {type(array)!r}")


def require_float(array: np.ndarray, name: str = "array") -> np.ndarray:
    array = as_numpy(array)
    if array.dtype.type not in _FLOAT_DTYPES:
        raise ValueError(f"{name} must have a floating-point dtype")
    return array


def require_label_array(array: np.ndarray, name: str = "array") -> np.ndarray:
    array = as_numpy(array)
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{name} must have a numeric dtype")
    return array


def require_integer_label(array: np.ndarray, name: str = "array") -> np.ndarray:
    array = as_numpy(array)
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must have an integer dtype")
    return array


def require_binary(array: np.ndarray, name: str = "array") -> np.ndarray:
    array = require_integer_label(array, name)
    return array


def spatial_shape(array: np.ndarray, channel_axis: int | None = None) -> tuple[int, ...]:
    if channel_axis is None:
        return array.shape
    axes = list(range(array.ndim))
    del axes[channel_axis]
    return tuple(array.shape[i] for i in axes)


def with_out(
    shape: tuple[int, ...],
    dtype: np.dtype,
    out: np.ndarray | None,
) -> np.ndarray:
    if out is None:
        return np.empty(shape, dtype=dtype)
    if out.shape != shape:
        raise ValueError("Output array has wrong shape")
    if out.dtype != dtype:
        raise ValueError("Output array has wrong dtype")
    return out


def tagged_result(array: np.ndarray, template: Any) -> np.ndarray:
    if hasattr(template, "axistags"):
        from vigra.arraytypes import VigraArray

        result = array.view(VigraArray)
        result.axistags = template.axistags.copy()
        return result
    return array
