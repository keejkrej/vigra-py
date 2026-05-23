"""Color space and lookup-table utilities."""

from __future__ import annotations

import numpy as np

from vigra._utils import as_numpy
from vigra._validate import vigra_function


@vigra_function
def applyColortable(labels, colortable, out=None):
    labels = as_numpy(labels)
    colortable = as_numpy(colortable)
    if labels.ndim != 2:
        raise ValueError("applyColortable(): labels must be 2D")
    if colortable.ndim != 2 or colortable.shape[1] not in (3, 4):
        raise ValueError("applyColortable(): colortable must be Nx3 or Nx4")
    if colortable.dtype.type is not np.uint8:
        raise ValueError("applyColortable(): colortable must have integer dtype")
    max_label = int(labels.max())
    if colortable.shape[0] <= max_label:
        raise ValueError("applyColortable(): colortable too small for labels")
    rgb = colortable[labels]
    if out is not None:
        out[...] = rgb
        return out
    return rgb


def linearRangeMapping(array, newRange=(0.0, 255.0), out=None):
    array = as_numpy(array)
    if array.ndim > 3:
        raise ValueError("linearRangeMapping(): unsupported dimensionality")
    data = array.astype(np.float64)
    vmin = float(data.min())
    vmax = float(data.max())
    if vmax <= vmin:
        mapped = np.full_like(data, newRange[0], dtype=np.float64)
    else:
        mapped = (data - vmin) / (vmax - vmin)
        mapped = mapped * (newRange[1] - newRange[0]) + newRange[0]
    if out is None:
        return mapped.astype(array.dtype, copy=False)
    out[...] = mapped.astype(out.dtype, copy=False)
    return out
