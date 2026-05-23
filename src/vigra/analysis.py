"""Image analysis, labeling, and segmentation."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage as ndi
from skimage import segmentation as seg

from vigra._labelimage import label_image_union_find, label_image_with_background
from vigra._utils import as_numpy, require_integer_label, require_label_array
from vigra._validate import vigra_function


def _image_neighborhood(neighborhood: str | int | None) -> int:
    if neighborhood is None or neighborhood == "direct":
        return 4
    if neighborhood == "indirect":
        return 8
    if isinstance(neighborhood, int):
        return neighborhood
    raise ValueError(f"Unsupported neighborhood '{neighborhood}'")


class SRGType:
    CompleteGrow = "CompleteGrow"
    KeepContours = "KeepContours"
    StopAtThreshold = "StopAtThreshold"


def _connectivity(ndim: int, neighborhood: str | int | None) -> int:
    if neighborhood is None or neighborhood == "direct":
        return 1 if ndim == 2 else 1
    if neighborhood == "indirect":
        return 2 if ndim == 2 else 3
    if isinstance(neighborhood, int):
        return neighborhood
    raise ValueError(f"Unsupported neighborhood '{neighborhood}'")


def _label_components(array: np.ndarray, connectivity: int, background: int | None = None) -> np.ndarray:
    structure = ndi.generate_binary_structure(array.ndim, connectivity)
    offsets = [tuple(coord - (dim - 1) // 2 for dim, coord in zip(structure.shape, idx)) for idx in np.argwhere(structure)]
    result = np.zeros(array.shape, dtype=np.uint32)
    next_label = 1
    for index in np.ndindex(array.shape):
        if result[index] != 0:
            continue
        value = array[index]
        if background is not None and value == background:
            continue
        stack = [index]
        while stack:
            idx = stack.pop()
            if result[idx] != 0:
                continue
            if array[idx] != value:
                continue
            result[idx] = next_label
            for offset in offsets:
                neighbor = tuple(i + o for i, o in zip(idx, offset))
                if all(0 <= n < s for n, s in zip(neighbor, array.shape)):
                    if result[neighbor] == 0 and array[neighbor] == value:
                        stack.append(neighbor)
        next_label += 1
    return result


def labelImage(array, neighborhood: str | int | None = None, out=None):
    array = require_integer_label(as_numpy(array))
    if array.ndim != 2:
        raise ValueError("labelImage(): input must be 2D")
    result = label_image_union_find(array, _image_neighborhood(neighborhood))
    if out is not None:
        out[...] = result
        return out
    return result


def labelImageWithBackground(array, neighborhood: str | int | None = None, background_value: int = 0, out=None):
    array = require_integer_label(as_numpy(array))
    if array.ndim != 2:
        raise ValueError("labelImageWithBackground(): input must be 2D")
    result = label_image_with_background(
        array, _image_neighborhood(neighborhood), background_value=background_value
    )
    if out is not None:
        out[...] = result
        return out
    return result


def labelVolume(array, neighborhood: str | int | None = None, out=None):
    array = require_integer_label(as_numpy(array))
    if array.ndim != 3:
        raise ValueError("labelVolume(): input must be 3D")
    result = _label_components(array, _connectivity(3, neighborhood))
    if out is not None:
        out[...] = result
        return out
    return result


def labelVolumeWithBackground(array, neighborhood: str | int | None = None, out=None):
    array = require_integer_label(as_numpy(array))
    if array.ndim != 3:
        raise ValueError("labelVolumeWithBackground(): input must be 3D")
    result = _label_components(array, _connectivity(3, neighborhood), background=0)
    if out is not None:
        out[...] = result
        return out
    return result


def labelMultiArray(array, neighborhood: str | int | None = None, out=None):
    array = require_label_array(as_numpy(array))
    result = _label_components(array, _connectivity(array.ndim, neighborhood))
    if out is not None:
        out[...] = result
        return out
    return result


def labelMultiArrayWithBackground(
    array,
    neighborhood: str | int | None = None,
    background_value: int = 0,
    out=None,
):
    array = require_label_array(as_numpy(array))
    result = _label_components(
        array,
        _connectivity(array.ndim, neighborhood),
        background=background_value,
    )
    if out is not None:
        out[...] = result
        return out
    return result


def unique(array, sort: bool = False):
    array = require_integer_label(as_numpy(array))
    values = np.unique(array)
    if sort:
        values.sort()
    return values


def applyMapping(
    src,
    mapping: dict,
    allow_incomplete_mapping: bool = False,
    out=None,
):
    src = as_numpy(src)
    mapping = {int(k): v for k, v in mapping.items()}
    flat = src.ravel()
    if out is None:
        result = np.empty_like(src)
        out_flat = result.ravel()
    else:
        result = out
        out_flat = result.ravel()
    for i, value in enumerate(flat):
        key = int(value)
        if key in mapping:
            out_flat[i] = mapping[key]
        elif allow_incomplete_mapping:
            out_flat[i] = value
        else:
            raise KeyError(key)
    return result


def relabelConsecutive(labels, start_label: int = 1, keep_zeros: bool = True, out=None):
    labels = require_integer_label(as_numpy(labels))
    if out is None:
        result = labels.copy()
    else:
        result = out
        result[...] = labels
    unique_vals = np.unique(result)
    mapping: dict[int, int] = {}
    next_label = int(start_label)
    for value in unique_vals:
        if keep_zeros and value == 0:
            mapping[int(value)] = 0
        else:
            mapping[int(value)] = next_label
            next_label += 1
    relabeled = applyMapping(result, mapping, allow_incomplete_mapping=True, out=result)
    maxlabel = int(relabeled.max())
    return relabeled, maxlabel, mapping


def extendedLocalMinima(array, sigma: float = 1.0, threshold: float | None = None, out=None):
    array = as_numpy(array)
    if threshold is None:
        threshold = 8
    smoothed = ndi.gaussian_filter(array.astype(np.float32), sigma=sigma)
    local_min = smoothed == ndi.minimum_filter(smoothed, size=3, mode="nearest")
    if out is None:
        result = local_min.astype(np.uint8)
    else:
        out[...] = local_min.astype(out.dtype)
        result = out
    return result


def extendedLocalMinima3D(array, sigma: float = 1.0, threshold: float | None = None, out=None):
    array = as_numpy(array)
    if not isinstance(sigma, (int, float)):
        raise ValueError("extendedLocalMinima3D(): sigma must be numeric")
    return extendedLocalMinima(array, sigma=float(sigma), threshold=threshold, out=out)


def watersheds(
    array,
    seeds=None,
    method: str | None = None,
    neighborhood: int | None = None,
    out=None,
):
    array = as_numpy(array)
    if array.ndim > 3:
        raise ValueError("watersheds(): unsupported dimensionality")
    if seeds is not None:
        seeds = as_numpy(seeds)
        if seeds.dtype.kind == "f":
            raise ValueError("watersheds(): seeds must be integer typed")
        if seeds.shape != array.shape[: seeds.ndim]:
            raise ValueError("watersheds(): seeds shape mismatch")
    markers = None if seeds is None else seeds.astype(np.int32)
    result = seg.watershed(array, markers=markers, out=out)
    if out is None:
        return result.astype(np.uint32), None
    return out, None


def watershedsNew(
    array,
    seeds=None,
    method: str | None = None,
    neighborhood: int | None = None,
    out=None,
):
    return watersheds(array, seeds=seeds, method=method, neighborhood=neighborhood, out=out)


def slicSuperpixels(array, intensity: float, spatial: float, out=None):
    array = as_numpy(array)
    if array.ndim != 2:
        raise ValueError("slicSuperpixels(): input must be 2D")
    segments = seg.slic(
        array.astype(np.float64),
        compactness=spatial,
        start_label=1,
        channel_axis=None,
    )
    if out is not None:
        out[...] = segments
        return out
    return segments.astype(np.uint32)


def regionImageToCrackEdgeImage(labels, out=None):
    labels = as_numpy(labels)
    edges = np.zeros(labels.shape, dtype=labels.dtype)
    for axis in range(labels.ndim):
        sl0 = [slice(None)] * labels.ndim
        sl1 = [slice(None)] * labels.ndim
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        diff = labels[tuple(sl0)] != labels[tuple(sl1)]
        edges[tuple(sl0)] |= diff
        edges[tuple(sl1)] |= diff
    if out is not None:
        out[...] = edges
        return out
    return edges


def sizeFilterSegInplace(labels, max_label: int, min_size: int, checkAtBorder: bool = False):
    labels = as_numpy(labels)
    counts = np.bincount(labels.ravel().astype(np.int64))
    for label_id in range(1, int(max_label) + 1):
        if label_id < len(counts) and counts[label_id] < min_size:
            labels[labels == label_id] = 0
    return labels


def localMinima3D(array, neighborhood: int = 26, allowAtBorder: bool = False, out=None):
    array = as_numpy(array)
    size = 3 if neighborhood <= 6 else 3
    local_min = array == ndi.minimum_filter(array, size=size)
    if out is not None:
        out[...] = local_min.astype(out.dtype)
        return out
    return local_min.astype(np.uint8)
