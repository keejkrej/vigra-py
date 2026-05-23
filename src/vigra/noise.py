"""Noise estimation and normalization."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from vigra._utils import as_numpy, require_float, tagged_result, with_out


def _to_scalar_image(image: np.ndarray) -> np.ndarray:
    image = require_float(as_numpy(image))
    if image.ndim == 2:
        return image
    if image.ndim == 3:
        if image.shape[-1] <= 4:
            return np.mean(image, axis=-1)
        return np.mean(image, axis=0)
    raise ValueError("noise functions support 2D or 2D-with-channels arrays")


def _local_mean_variance(
    image: np.ndarray,
    window_radius: int,
    use_gradient: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if use_gradient:
        gy, gx = np.gradient(image)
        source = np.hypot(gx, gy)
    else:
        source = image
    size = 2 * window_radius + 1
    mean = ndi.uniform_filter(source, size=size)
    mean_sq = ndi.uniform_filter(source * source, size=size)
    variance = np.maximum(mean_sq - mean * mean, 0.0)
    return mean, variance


def noiseVarianceEstimation(
    image,
    useGradient: bool = True,
    windowRadius: int = 6,
    clusterCount: int = 10,
    averagingQuantile: float = 0.8,
    noiseEstimationQuantile: float = 1.5,
    noiseVarianceInitialGuess: float = 10.0,
    out=None,
):
    del clusterCount, averagingQuantile, noiseEstimationQuantile, noiseVarianceInitialGuess, out
    image = _to_scalar_image(image)
    mean, variance = _local_mean_variance(image, windowRadius, useGradient)
    mask = variance > 0
    pairs = np.column_stack([mean[mask].ravel(), variance[mask].ravel()])
    if pairs.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    order = np.argsort(pairs[:, 0])
    return pairs[order]


def noiseVarianceClustering(
    image,
    useGradient: bool = True,
    windowRadius: int = 6,
    clusterCount: int = 10,
    averagingQuantile: float = 0.8,
    noiseEstimationQuantile: float = 1.5,
    noiseVarianceInitialGuess: float = 10.0,
    out=None,
):
    del averagingQuantile, noiseEstimationQuantile, noiseVarianceInitialGuess, out
    pairs = noiseVarianceEstimation(image, useGradient, windowRadius, clusterCount)
    if pairs.size == 0:
        return pairs
    cluster_count = max(int(clusterCount), 1)
    intensities = pairs[:, 0]
    quantiles = np.linspace(0.0, 1.0, cluster_count + 1)
    thresholds = np.quantile(intensities, quantiles)
    centers = []
    for start, end in zip(thresholds[:-1], thresholds[1:]):
        mask = (intensities >= start) & (intensities <= end if end == thresholds[-1] else intensities < end)
        if not np.any(mask):
            continue
        cluster = pairs[mask]
        centers.append([cluster[:, 0].mean(), cluster[:, 1].mean()])
    if not centers:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(centers, dtype=np.float64)


def nonparametricNoiseNormalization(
    image,
    useGradient: bool = True,
    windowRadius: int = 6,
    clusterCount: int = 10,
    averagingQuantile: float = 0.8,
    noiseEstimationQuantile: float = 1.5,
    noiseVarianceInitialGuess: float = 10.0,
    out=None,
):
    template = as_numpy(image)
    clusters = noiseVarianceClustering(
        _to_scalar_image(template),
        useGradient,
        windowRadius,
        clusterCount,
        averagingQuantile,
        noiseEstimationQuantile,
        noiseVarianceInitialGuess,
    )
    if template.ndim == 2:
        result = _normalize_piecewise(require_float(template), clusters)
    else:
        result = np.stack(
            [_normalize_piecewise(require_float(template[..., channel]), clusters) for channel in range(template.shape[-1])],
            axis=-1,
        )
    if out is not None:
        out[...] = result
        return tagged_result(out, template)
    return tagged_result(result.astype(template.dtype, copy=False), template)


def _normalize_piecewise(image: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    if clusters.size == 0:
        return image.copy()
    means = clusters[:, 0]
    variances = clusters[:, 1]
    inv_std = np.interp(image, means, 1.0 / np.sqrt(np.maximum(variances, 1e-6)))
    centered = image - np.interp(image, means, means)
    return centered * inv_std


def _fit_polynomial_noise(image: np.ndarray, degree: int, **kwargs) -> np.ndarray:
    clusters = noiseVarianceClustering(image, **kwargs)
    if clusters.size == 0:
        coeffs = np.zeros(degree + 1, dtype=np.float64)
        coeffs[0] = 1.0
        return coeffs
    x = clusters[:, 0]
    y = clusters[:, 1]
    return np.polyfit(x, y, degree)


def quadraticNoiseNormalizationEstimated(image, useGradient=True, windowRadius=6, clusterCount=10, averagingQuantile=0.8, noiseEstimationQuantile=1.5, noiseVarianceInitialGuess=10.0, out=None):
    template = as_numpy(image)
    scalar = _to_scalar_image(image)
    coeffs = _fit_polynomial_noise(
        scalar,
        2,
        useGradient=useGradient,
        windowRadius=windowRadius,
        clusterCount=clusterCount,
        averagingQuantile=averagingQuantile,
        noiseEstimationQuantile=noiseEstimationQuantile,
        noiseVarianceInitialGuess=noiseVarianceInitialGuess,
    )
    return quadraticNoiseNormalization(template, float(coeffs[2]), float(coeffs[1]), float(coeffs[0]), out=out)


def linearNoiseNormalizationEstimated(image, useGradient=True, windowRadius=6, clusterCount=10, averagingQuantile=0.8, noiseEstimationQuantile=1.5, noiseVarianceInitialGuess=10.0, out=None):
    template = as_numpy(image)
    scalar = _to_scalar_image(image)
    coeffs = _fit_polynomial_noise(
        scalar,
        1,
        useGradient=useGradient,
        windowRadius=windowRadius,
        clusterCount=clusterCount,
        averagingQuantile=averagingQuantile,
        noiseEstimationQuantile=noiseEstimationQuantile,
        noiseVarianceInitialGuess=noiseVarianceInitialGuess,
    )
    return linearNoiseNormalization(template, float(coeffs[1]), float(coeffs[0]), out=out)


def quadraticNoiseNormalization(image, a0: float, a1: float, a2: float, out=None):
    image = require_float(as_numpy(image))
    variance = np.maximum(a2 * image * image + a1 * image + a0, 1e-6)
    result = image / np.sqrt(variance)
    if out is not None:
        out[...] = result
        return tagged_result(out, image)
    return tagged_result(result, image)


def linearNoiseNormalization(image, a0: float, a1: float, out=None):
    image = require_float(as_numpy(image))
    variance = np.maximum(a1 * image + a0, 1e-6)
    result = image / np.sqrt(variance)
    if out is not None:
        out[...] = result
        return tagged_result(out, image)
    return tagged_result(result, image)
