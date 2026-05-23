"""Spatial filtering, morphology, and distance transforms."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage as ndi
from skimage import morphology as morph

from vigra._utils import as_numpy, require_binary, require_float, tagged_result
from vigra._validate import vigra_function


class Kernel1D:
    def __init__(self):
        self.left = 0
        self.right = 0
        self.array = np.array([], dtype=np.float64)

    def initExplicitly(self, left: int, right: int, values: np.ndarray):
        self.left = int(left)
        self.right = int(right)
        self.array = np.asarray(values, dtype=np.float64)


class Kernel2D:
    def __init__(self):
        self.left = (0, 0)
        self.right = (0, 0)
        self.array = np.zeros((0, 0), dtype=np.float64)

    def initExplicitly(self, left, right, values: np.ndarray):
        self.left = tuple(int(v) for v in left)
        self.right = tuple(int(v) for v in right)
        self.array = np.asarray(values, dtype=np.float64)


def explictKernel(left: int, right: int, values: np.ndarray) -> Kernel1D:
    kernel = Kernel1D()
    kernel.initExplicitly(left, right, values)
    return kernel


def _full_kernel_1d(kernel: Kernel1D) -> np.ndarray:
    size = kernel.right - kernel.left + 1
    full = np.zeros(size, dtype=np.float64)
    full[:] = kernel.array
    return full


def _full_kernel_2d(kernel: Kernel2D) -> np.ndarray:
    shape = (
        kernel.right[0] - kernel.left[0] + 1,
        kernel.right[1] - kernel.left[1] + 1,
    )
    full = np.zeros(shape, dtype=np.float64)
    full[:, :] = kernel.array
    return full


def convolveOneDimension(array, axis: int, kernel: Kernel1D, out=None):
    array = require_float(as_numpy(array))
    if not isinstance(kernel, Kernel1D):
        raise ValueError("kernel must be a Kernel1D")
    ndim = array.ndim
    if axis < 0:
        axis += ndim
    if axis < 0 or axis >= ndim:
        raise ValueError("axis out of range")
    k = _full_kernel_1d(kernel)
    result = ndi.convolve1d(array, k, axis=axis, mode="constant", cval=0.0, output=out)
    return tagged_result(result, array)


def convolve(array, kernel, out=None):
    array = require_float(as_numpy(array))
    if isinstance(kernel, Kernel2D):
        k = _full_kernel_2d(kernel)
        result = ndi.convolve(array, k, mode="constant", cval=0.0, output=out)
        return tagged_result(result, array)
    if isinstance(kernel, Kernel1D):
        result = ndi.convolve1d(array, _full_kernel_1d(kernel), axis=0, mode="constant", cval=0.0)
        result = ndi.convolve1d(result, _full_kernel_1d(kernel), axis=1, mode="constant", cval=0.0)
        return tagged_result(result, array)
    if isinstance(kernel, tuple):
        result = array.copy() if out is None else out
        if out is None:
            result = array.copy()
        else:
            result = out
        for axis, k in enumerate(kernel):
            if not isinstance(k, Kernel1D):
                raise ValueError("tuple kernels must contain Kernel1D objects")
            ndi.convolve1d(result, _full_kernel_1d(k), axis=axis, mode="constant", cval=0.0, output=result)
        return tagged_result(result, array)
    raise ValueError("unsupported kernel type")


def gaussianSmoothing(array, sigma: float, out=None):
    array = require_float(as_numpy(array))
    result = ndi.gaussian_filter(array, sigma=sigma, output=out)
    return tagged_result(result, array)


def laplacianOfGaussian(array, sigma: float = 1.0, out=None):
    array = require_float(as_numpy(array))
    result = -ndi.gaussian_laplace(array, sigma=sigma, output=out)
    return tagged_result(result, array)


def _gaussian_derivative_1d(sigma: float, order: int, size: int | None = None) -> np.ndarray:
    if size is None:
        radius = int(max(1, round(4.0 * sigma)))
        size = 2 * radius + 1
    x = np.arange(size) - (size - 1) / 2.0
    g = np.exp(-0.5 * (x / sigma) ** 2)
    g /= g.sum()
    if order == 0:
        return g
    if order == 1:
        dg = -x / (sigma**2) * g
        return dg
    if order == 2:
        d2g = ((x**2) / (sigma**4) - 1.0 / (sigma**2)) * g
        return d2g
    raise ValueError("unsupported derivative order")


def gaussianDerivativeKernel(sigma: float, order: int, window_size: float = 0.0):
    radius = int(max(1, round((4.0 if window_size == 0.0 else window_size) * sigma)))
    values = _gaussian_derivative_1d(sigma, order, 2 * radius + 1)
    return explictKernel(-radius, radius, values)


def gaussianDivergence(array, sigma: float = 1.0, out=None):
    array = require_float(as_numpy(array))
    if array.ndim < 2 or array.shape[-1] != 2:
        raise ValueError("gaussianDivergence(): last dimension must have length 2")
    spatial = array.shape[:-1]
    if len(spatial) > 2:
        raise ValueError("gaussianDivergence(): unsupported dimensionality")
    k1 = _gaussian_derivative_1d(sigma, 1)
    result = np.zeros(spatial, dtype=np.float64)
    for axis in range(min(len(spatial), 2)):
        comp = array[..., axis]
        result += ndi.convolve1d(comp, k1, axis=axis, mode="constant", cval=0.0)
    if out is not None:
        out[...] = result
        return out
    return result.astype(array.dtype, copy=False)


def _dist_parabola(line: np.ndarray, sigma: float) -> np.ndarray:
    w = len(line)
    if w == 0:
        return line.astype(np.float64, copy=True)
    sigma2 = sigma * sigma
    sigma22 = 2.0 * sigma2
    stack = [{"apex": float(line[0]), "left": 0.0, "center": 0.0, "right": float(w)}]
    current = 1.0
    for i in range(1, w):
        value = float(line[i])
        while True:
            entry = stack[-1]
            diff = current - entry["center"]
            intersection = current + (value - entry["apex"] - sigma2 * diff * diff) / (sigma22 * diff)
            if intersection < entry["left"]:
                stack.pop()
                if stack:
                    continue
                intersection = 0.0
            elif intersection < entry["right"]:
                entry["right"] = intersection
            break
        stack.append({"apex": value, "left": intersection, "center": current, "right": float(w)})
        current += 1.0

    out = np.empty(w, dtype=np.float64)
    entry_index = 0
    for pos in range(w):
        while pos >= stack[entry_index]["right"]:
            entry_index += 1
        entry = stack[entry_index]
        out[pos] = sigma2 * (pos - entry["center"]) ** 2 + entry["apex"]
    return out


def _parabolic_erode_nd(array: np.ndarray, sigma: float) -> np.ndarray:
    result = array.astype(np.float64, copy=True)
    for axis in range(array.ndim):
        result = np.apply_along_axis(_dist_parabola, axis, result, sigma)
    return result


def _parabolic_dilate_nd(array: np.ndarray, sigma: float) -> np.ndarray:
    max_val = float(np.iinfo(array.dtype).max) if np.issubdtype(array.dtype, np.integer) else float(array.max())
    inverted = max_val - array.astype(np.float64)
    eroded = _parabolic_erode_nd(inverted, sigma)
    return max_val - eroded


def _structuring_element(radius: int, ndim: int) -> np.ndarray:
    size = 2 * radius + 1
    center = radius
    grids = np.ogrid[[slice(0, size) for _ in range(ndim)]]
    dist = sum((g - center) ** 2 for g in grids)
    return dist <= radius**2


def multiBinaryErosion(array, radius: int, out=None):
    array = require_binary(as_numpy(array))
    footprint = _structuring_element(int(radius), array.ndim)
    result = morph.binary_erosion(array.astype(bool), footprint=footprint, out=out)
    return result.astype(array.dtype, copy=False)


def multiBinaryDilation(array, radius: int, out=None):
    array = require_binary(as_numpy(array))
    footprint = _structuring_element(int(radius), array.ndim)
    result = morph.binary_dilation(array.astype(bool), footprint=footprint, out=out)
    return result.astype(array.dtype, copy=False)


def multiBinaryOpening(array, radius: int, out=None):
    return multiBinaryDilation(multiBinaryErosion(array, radius), radius, out=out)


def multiBinaryClosing(array, radius: int, out=None):
    return multiBinaryErosion(multiBinaryDilation(array, radius), radius, out=out)


def multiGrayscaleErosion(array, sigma: float, out=None):
    array = as_numpy(array)
    if not np.issubdtype(array.dtype, np.unsignedinteger):
        raise ValueError("multiGrayscaleErosion(): integer dtype required")
    result = _parabolic_erode_nd(array, float(sigma))
    result = np.round(result).astype(array.dtype)
    if out is not None:
        out[...] = result
        return out
    return result


def multiGrayscaleDilation(array, sigma: float, out=None):
    array = as_numpy(array)
    if not np.issubdtype(array.dtype, np.unsignedinteger):
        raise ValueError("multiGrayscaleDilation(): integer dtype required")
    result = _parabolic_dilate_nd(array, float(sigma))
    result = np.round(result).astype(array.dtype)
    if out is not None:
        out[...] = result
        return out
    return result


def multiGrayscaleOpening(array, sigma: float, out=None):
    array = as_numpy(array)
    if not np.issubdtype(array.dtype, np.unsignedinteger):
        raise ValueError("multiGrayscaleOpening(): integer dtype required")
    tmp = multiGrayscaleErosion(array, sigma)
    return multiGrayscaleDilation(tmp, sigma, out=out)


def multiGrayscaleClosing(array, sigma: float, out=None):
    array = as_numpy(array)
    if not np.issubdtype(array.dtype, np.unsignedinteger):
        raise ValueError("multiGrayscaleClosing(): integer dtype required")
    tmp = multiGrayscaleDilation(array, sigma)
    return multiGrayscaleErosion(tmp, sigma, out=out)


def distanceTransform(array, background: bool = True, pixel_pitch=None, out=None):
    array = as_numpy(array)
    if array.ndim > 3:
        raise ValueError("distanceTransform(): unsupported dimensionality")
    mask = array.astype(bool)
    if background:
        mask = ~mask
    sampling = None
    if pixel_pitch is not None:
        sampling = tuple(float(v) for v in pixel_pitch)
    result = ndi.distance_transform_edt(mask, sampling=sampling)
    if out is not None:
        out[...] = result
        return out.astype(np.float32, copy=False)
    return result.astype(np.float32)


def vectorDistanceTransform(array, background: bool = True, pixel_pitch=None, out=None):
    array = as_numpy(array)
    if array.ndim > 3:
        raise ValueError("vectorDistanceTransform(): unsupported dimensionality")
    mask = array.astype(bool)
    if background:
        mask = ~mask
    sampling = None
    if pixel_pitch is not None:
        sampling = tuple(float(v) for v in pixel_pitch)
    _, indices = ndi.distance_transform_edt(mask, sampling=sampling, return_indices=True)
    grid = np.indices(array.shape, dtype=np.float32)
    vectors = (indices - grid).astype(np.float32)
    vectors = np.moveaxis(vectors, 0, -1)
    if out is not None:
        out[...] = vectors
        return out
    return vectors


def _boundary_mask(labels: np.ndarray, array_border_is_active: bool = True) -> np.ndarray:
    labels = labels.astype(np.float32, copy=False)
    boundary = np.zeros(labels.shape, dtype=bool)
    for axis in range(labels.ndim):
        slc0 = [slice(None)] * labels.ndim
        slc1 = [slice(None)] * labels.ndim
        slc0[axis] = slice(0, -1)
        slc1[axis] = slice(1, None)
        boundary[tuple(slc0)] |= labels[tuple(slc0)] != labels[tuple(slc1)]
        boundary[tuple(slc1)] |= labels[tuple(slc0)] != labels[tuple(slc1)]
    if array_border_is_active:
        for axis in range(labels.ndim):
            idx = [slice(None)] * labels.ndim
            idx[axis] = 0
            boundary[tuple(idx)] = True
            idx[axis] = -1
            boundary[tuple(idx)] = True
    return boundary


def boundaryDistanceTransform(
    array,
    array_border_is_active: bool = True,
    boundary: str = "interpixelboundary",
    out=None,
):
    array = require_float(as_numpy(array))
    if array.ndim > 3:
        raise ValueError("boundaryDistanceTransform(): unsupported dimensionality")
    mask = _boundary_mask(array, array_border_is_active=array_border_is_active)
    result = ndi.distance_transform_edt(~mask).astype(np.float32)
    if out is not None:
        out[...] = result
        return out
    return result


def boundaryVectorDistanceTransform(
    array,
    array_border_is_active: bool = True,
    boundary: str = "interpixelboundary",
    out=None,
):
    array = require_float(as_numpy(array))
    if array.ndim > 3:
        raise ValueError("boundaryVectorDistanceTransform(): unsupported dimensionality")
    mask = _boundary_mask(array, array_border_is_active=array_border_is_active)
    _, indices = ndi.distance_transform_edt(~mask, return_indices=True)
    grid = np.indices(array.shape, dtype=np.float32)
    vectors = (indices - grid).astype(np.float32)
    vectors = np.moveaxis(vectors, 0, -1)
    if out is not None:
        out[...] = vectors
        return out
    return vectors


def _eccentricity_on_labels(labels: np.ndarray):
    labels = labels.astype(np.float32, copy=False)
    result = np.zeros(labels.shape, dtype=np.float32)
    centers: dict[float, tuple[int, ...]] = {}
    unique = np.unique(labels)
    for label in unique:
        mask = labels == label
        if not mask.any():
            continue
        boundary_dist = boundaryDistanceTransform(labels * mask + (1 - mask) * (label + 1000))
        boundary_dist[~mask] = 0
        if boundary_dist.max() <= 0:
            center = tuple(int(v) for v in np.round(np.array(np.nonzero(mask)).mean(axis=1)))
        else:
            center_idx = np.unravel_index(np.argmax(boundary_dist), labels.shape)
            center = tuple(int(v) for v in center_idx)
        centers[float(label)] = center
        coords = np.column_stack(np.nonzero(mask)).astype(np.float32)
        center_vec = np.array(center, dtype=np.float32)
        dist = np.linalg.norm(coords - center_vec, axis=1)
        flat = mask.ravel()
        result.ravel()[flat] = dist
    return result, centers


def eccentricityTransform(array, out=None):
    array = require_float(as_numpy(array))
    if array.ndim > 3:
        raise ValueError("eccentricityTransform(): unsupported dimensionality")
    result, _ = _eccentricity_on_labels(array)
    if out is not None:
        out[...] = result
        return out
    return result


def eccentricityCenters(array):
    array = require_float(as_numpy(array))
    if array.ndim > 3:
        raise ValueError("eccentricityCenters(): unsupported dimensionality")
    _, centers = _eccentricity_on_labels(array)
    return [centers[k] for k in sorted(centers)]


def eccentricityTransformWithCenters(array, out=None):
    array = require_float(as_numpy(array))
    result, centers = _eccentricity_on_labels(array)
    if out is not None:
        out[...] = result
        result = out
    center_list = [centers[k] for k in sorted(centers)]
    return result, center_list


def gaussianGradient(array, sigma: float = 1.0, out=None):
    array = require_float(as_numpy(array))
    if array.ndim > 3:
        raise ValueError("gaussianGradient(): unsupported dimensionality")
    gradients = np.stack(
        [ndi.gaussian_filter1d(array, sigma=sigma, order=1, axis=ax) for ax in range(array.ndim)],
        axis=-1,
    )
    if out is not None:
        out[...] = gradients
        return out
    return gradients


def gaussianGradientMagnitude(array, sigma: float = 1.0, out=None):
    grad = gaussianGradient(array, sigma=sigma)
    mag = np.linalg.norm(grad, axis=-1)
    if out is not None:
        out[...] = mag
        return out
    return mag


def hessianOfGaussian(array, sigma: float = 1.0, out=None):
    array = require_float(as_numpy(array))
    if array.ndim > 3:
        raise ValueError("hessianOfGaussian(): unsupported dimensionality")
    ndim = array.ndim
    hessian = np.zeros(array.shape + (ndim, ndim), dtype=np.float64)
    for i in range(ndim):
        for j in range(ndim):
            order = [0] * ndim
            order[i] += 1
            order[j] += 1
            hessian[..., i, j] = ndi.gaussian_filter(array, sigma=sigma, order=order)
    if out is not None:
        out[...] = hessian
        return out
    return hessian


def structureTensor(
    array,
    innerScale: float,
    outerScale: float,
    sigma_d: float = 0.0,
    step_size: float = 1.0,
    window_size: float = 0.0,
    roi=None,
    out=None,
):
    array = require_float(as_numpy(array))
    if array.ndim > 3:
        raise ValueError("structureTensor(): unsupported dimensionality")
    grad = gaussianGradient(array, sigma=innerScale)
    tensor = np.zeros(array.shape + (array.ndim, array.ndim), dtype=np.float64)
    for i in range(array.ndim):
        for j in range(array.ndim):
            tensor[..., i, j] = ndi.gaussian_filter(grad[..., i] * grad[..., j], sigma=outerScale)
    if out is not None:
        out[...] = tensor
        return out
    return tensor


def vectorToTensor(array, out=None):
    array = require_float(as_numpy(array))
    if array.ndim < 2 or array.shape[-1] < 2:
        raise ValueError("vectorToTensor(): invalid shape")
    vectors = array[..., np.newaxis]
    tensor = vectors @ np.swapaxes(vectors, -1, -2)
    if out is not None:
        out[...] = tensor
        return out
    return tensor.astype(array.dtype, copy=False)


def tensorTrace(tensor, out=None):
    tensor = require_float(as_numpy(tensor))
    if tensor.ndim < 3 or tensor.shape[-2] != tensor.shape[-1]:
        raise ValueError("tensorTrace(): invalid tensor shape")
    trace = np.trace(tensor, axis1=-2, axis2=-1)
    if out is not None:
        out[...] = trace
        return out
    return trace


def tensorDeterminant(tensor, out=None):
    tensor = require_float(as_numpy(tensor))
    det = np.linalg.det(tensor)
    if out is not None:
        out[...] = det
        return out
    return det


def tensorEigenvalues(tensor, out=None):
    tensor = require_float(as_numpy(tensor))
    values = np.linalg.eigvalsh(tensor)
    if out is not None:
        out[...] = values
        return out
    return values


def discDilation(array, radius: int, out=None):
    array = as_numpy(array)
    footprint = morph.disk(int(radius))
    result = morph.binary_dilation(array.astype(bool), footprint=footprint, out=out)
    return result.astype(array.dtype, copy=False)


for _name in (
    "convolveOneDimension",
    "convolve",
    "gaussianSmoothing",
    "gaussianDivergence",
    "multiBinaryErosion",
    "multiBinaryDilation",
    "multiBinaryOpening",
    "multiBinaryClosing",
    "multiGrayscaleErosion",
    "multiGrayscaleDilation",
    "multiGrayscaleOpening",
    "multiGrayscaleClosing",
):
    globals()[_name] = vigra_function(globals()[_name])
