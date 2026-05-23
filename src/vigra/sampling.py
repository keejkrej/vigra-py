"""Resampling and interpolation."""

from __future__ import annotations

import numpy as np
from skimage.transform import resize as sk_resize

from vigra._utils import as_numpy, tagged_result


class RotationDirection:
    CLOCKWISE = "clockwise"
    COUNTER_CLOCKWISE = "counter_clockwise"
    UPSIDE_DOWN = "upside_down"


def resize(array, shape, order: int = 1, out=None):
    array = as_numpy(array)
    if hasattr(array, "axistags") and array.axistags.hasChannelAxis():
        channel_axis = array.channelIndex
        spatial_shape = tuple(shape[i] for i in range(len(shape)))
        result = sk_resize(
            array,
            spatial_shape + (array.shape[channel_axis],),
            order=order,
            preserve_range=True,
            anti_aliasing=order > 0,
        )
    else:
        result = sk_resize(array, shape, order=order, preserve_range=True, anti_aliasing=order > 0)
    if out is not None:
        out[...] = result
        return tagged_result(out, array)
    return tagged_result(result.astype(array.dtype, copy=False), array)
