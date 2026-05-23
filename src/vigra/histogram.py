"""Gaussian-smoothed histograms and rank-order filters."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from vigra._utils import as_numpy, require_float, with_out


def _as_channel_last(image: np.ndarray) -> tuple[np.ndarray, int]:
    if image.ndim == 2:
        return image[..., np.newaxis], 1
    if image.ndim == 3 and image.shape[-1] <= 16:
        return image, image.shape[-1]
    if image.ndim == 3:
        return np.moveaxis(image, 0, -1), image.shape[0]
    raise ValueError("unsupported image dimensionality")


def _spatial_sigma(sigma: float, ndim: int) -> float | tuple[float, ...]:
    if ndim == 2:
        return float(sigma)
    return tuple(float(sigma) for _ in range(ndim))


def gaussianHistogram_(
    image,
    minVals,
    maxVals,
    bins: int = 30,
    sigma: float = 3.0,
    sigmaBin: float = 2.0,
    out=None,
):
    image = require_float(as_numpy(image))
    spatial, channels = _as_channel_last(image)
    min_vals = np.asarray(minVals, dtype=np.float32).reshape(channels)
    max_vals = np.asarray(maxVals, dtype=np.float32).reshape(channels)
    ndim = spatial.ndim - 1
    spatial_shape = spatial.shape[:-1]
    result = np.zeros(spatial_shape + (bins, channels), dtype=np.float32)
    bin_centers = np.linspace(0.0, 1.0, bins, dtype=np.float32)
    spatial_sigma = _spatial_sigma(sigma, ndim)

    for channel in range(channels):
        values = spatial[..., channel]
        span = max(float(max_vals[channel] - min_vals[channel]), 1e-6)
        normalized = np.clip((values - min_vals[channel]) / span, 0.0, 1.0)
        for bin_index, center in enumerate(bin_centers):
            weights = np.exp(-0.5 * ((normalized - center) / max(sigmaBin, 1e-6)) ** 2)
            result[..., bin_index, channel] = ndi.gaussian_filter(
                weights.astype(np.float32), sigma=spatial_sigma
            )

    if out is not None:
        out[...] = result
        return out
    return result


def gaussianCoHistogram(
    imageA,
    imageB,
    minVals,
    maxVals,
    bins,
    sigma,
    out=None,
):
    image_a = require_float(as_numpy(imageA))
    image_b = require_float(as_numpy(imageB))
    if image_a.shape != image_b.shape:
        raise ValueError("gaussianCoHistogram(): image shapes must match")
    min_vals = np.asarray(minVals, dtype=np.float32).reshape(2)
    max_vals = np.asarray(maxVals, dtype=np.float32).reshape(2)
    bin_counts = np.asarray(bins, dtype=int).reshape(2)
    sigma_vals = np.asarray(sigma, dtype=np.float32).reshape(3)
    spatial_sigma = float(sigma_vals[0])
    sigma_bins = sigma_vals[1:]

    ndim = image_a.ndim
    result = np.zeros(image_a.shape + tuple(bin_counts), dtype=np.float32)
    centers_a = np.linspace(0.0, 1.0, bin_counts[0], dtype=np.float32)
    centers_b = np.linspace(0.0, 1.0, bin_counts[1], dtype=np.float32)
    span_a = max(float(max_vals[0] - min_vals[0]), 1e-6)
    span_b = max(float(max_vals[1] - min_vals[1]), 1e-6)
    norm_a = np.clip((image_a - min_vals[0]) / span_a, 0.0, 1.0)
    norm_b = np.clip((image_b - min_vals[1]) / span_b, 0.0, 1.0)

    for ia, center_a in enumerate(centers_a):
        weight_a = np.exp(-0.5 * ((norm_a - center_a) / max(sigma_bins[0], 1e-6)) ** 2)
        for ib, center_b in enumerate(centers_b):
            weight_b = np.exp(-0.5 * ((norm_b - center_b) / max(sigma_bins[1], 1e-6)) ** 2)
            combined = weight_a * weight_b
            result[..., ia, ib] = ndi.gaussian_filter(
                combined.astype(np.float32), sigma=_spatial_sigma(spatial_sigma, ndim)
            )

    if out is not None:
        out[...] = result
        return out
    return result


def _gaussianRankOrder(
    image,
    minVal: float,
    maxVal: float,
    bins: int,
    sigmas,
    ranks,
    out=None,
):
    image = require_float(as_numpy(image))
    sigmas = np.asarray(sigmas, dtype=np.float32).ravel()
    ranks = np.asarray(ranks, dtype=np.float32).ravel()
    if sigmas.size != ranks.size:
        raise ValueError("_gaussianRankOrder(): sigmas and ranks must have the same length")
    histogram = gaussianHistogram_(
        image,
        minVal,
        maxVal,
        bins=bins,
        sigma=float(sigmas[0]) if sigmas.size else 3.0,
        sigmaBin=2.0,
    )
    if histogram.ndim == 4:
        hist = histogram[..., 0]
    else:
        hist = histogram
    cumulative = np.cumsum(hist, axis=-1)
    totals = cumulative[..., -1:]
    totals = np.where(totals <= 0, 1.0, totals)
    cumulative /= totals
    rank_indices = np.clip(
        (ranks.reshape(-1) * (bins - 1)).astype(int), 0, bins - 1
    )
    result = np.stack([np.take_along_axis(cumulative, idx[np.newaxis], axis=-1)[..., 0] for idx in rank_indices], axis=-1)
    if out is not None:
        out[...] = result
        return out
    return result.astype(np.float32, copy=False)
