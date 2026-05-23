"""Blockwise convolution and multi-blocking helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from vigra import filters
from vigra._utils import as_numpy, require_float, tagged_result, with_out


@dataclass
class BlockwiseConvolutionOptions2D:
    stdDev: float = 1.0
    innerScale: float = 1.0
    outerScale: float = 1.0
    blockShape: tuple[int, int] = (256, 256)
    numThreads: int = 1


@dataclass
class BlockwiseConvolutionOptions3D:
    stdDev: float = 1.0
    innerScale: float = 1.0
    outerScale: float = 1.0
    blockShape: tuple[int, int, int] = (64, 64, 64)
    numThreads: int = 1


BlockwiseConvolutionOptions4D = BlockwiseConvolutionOptions3D
BlockwiseConvolutionOptions5D = BlockwiseConvolutionOptions3D


class BlockingBlock:
    def __init__(self, begin: tuple[int, ...], end: tuple[int, ...]):
        self._begin = tuple(int(v) for v in begin)
        self._end = tuple(int(v) for v in end)

    @property
    def begin(self) -> tuple[int, ...]:
        return self._begin

    @property
    def end(self) -> tuple[int, ...]:
        return self._end

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(e - b for b, e in zip(self._begin, self._end))


class Blocking2D:
    def __init__(self, shape: tuple[int, int], block_shape: tuple[int, int]):
        self.shape = tuple(int(v) for v in shape)
        self.block_shape = tuple(max(1, int(v)) for v in block_shape)
        self._blocks = self._compute_blocks()

    def _compute_blocks(self) -> list[BlockingBlock]:
        height, width = self.shape
        block_h, block_w = self.block_shape
        blocks: list[BlockingBlock] = []
        for y in range(0, height, block_h):
            for x in range(0, width, block_w):
                blocks.append(BlockingBlock((y, x), (min(y + block_h, height), min(x + block_w, width))))
        return blocks

    def __len__(self) -> int:
        return len(self._blocks)

    def __getitem__(self, index: int) -> BlockingBlock:
        return self._blocks[int(index)]

    def intersectingBlocks(self, begin, end, out=None):
        begin = tuple(int(v) for v in begin)
        end = tuple(int(v) for v in end)
        indices = []
        for index, block in enumerate(self._blocks):
            overlaps = all(block.begin[dim] < end[dim] and block.end[dim] > begin[dim] for dim in range(2))
            if overlaps:
                indices.append(index)
        result = np.asarray(indices, dtype=np.uint32)
        if out is not None:
            out[...] = result
            return out
        return result


class Blocking3D(Blocking2D):
    def __init__(self, shape: tuple[int, int, int], block_shape: tuple[int, int, int]):
        self.shape = tuple(int(v) for v in shape)
        self.block_shape = tuple(max(1, int(v)) for v in block_shape)
        self._blocks = self._compute_blocks()

    def _compute_blocks(self) -> list[BlockingBlock]:
        depth, height, width = self.shape
        block_d, block_h, block_w = self.block_shape
        blocks: list[BlockingBlock] = []
        for z in range(0, depth, block_d):
            for y in range(0, height, block_h):
                for x in range(0, width, block_w):
                    blocks.append(
                        BlockingBlock(
                            (z, y, x),
                            (
                                min(z + block_d, depth),
                                min(y + block_h, height),
                                min(x + block_w, width),
                            ),
                        )
                    )
        return blocks

    def intersectingBlocks(self, begin, end, out=None):
        begin = tuple(int(v) for v in begin)
        end = tuple(int(v) for v in end)
        indices = []
        for index, block in enumerate(self._blocks):
            overlaps = all(block.begin[dim] < end[dim] and block.end[dim] > begin[dim] for dim in range(3))
            if overlaps:
                indices.append(index)
        result = np.asarray(indices, dtype=np.uint32)
        if out is not None:
            out[...] = result
            return out
        return result


def _blockwise_filter(source, options, out, worker: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    source = require_float(as_numpy(source))
    ndim = source.ndim
    if ndim == 2:
        blocking = Blocking2D(source.shape, getattr(options, "blockShape", (256, 256)))
    elif ndim == 3:
        blocking = Blocking3D(source.shape, getattr(options, "blockShape", (64, 64, 64)))
    else:
        raise ValueError("blockwise filters support 2D and 3D arrays")
    result = with_out(source.shape, np.float32, out)
    radius = int(max(3, round(4.0 * float(getattr(options, "stdDev", 1.0)))))
    for block in blocking._blocks:
        slices = tuple(slice(b, e) for b, e in zip(block.begin, block.end))
        padded_slices = tuple(slice(max(0, b - radius), min(source.shape[dim], e + radius)) for dim, (b, e) in enumerate(zip(block.begin, block.end)))
        patch = source[padded_slices]
        filtered = worker(patch)
        inner_slices = tuple(slice(b - padded_slices[dim].start, e - padded_slices[dim].start) for dim, (b, e) in enumerate(zip(block.begin, block.end)))
        result[slices] = filtered[inner_slices]
    return tagged_result(result, source)


def _gaussianSmooth(source, options, out=None):
    sigma = float(getattr(options, "stdDev", 1.0))
    return _blockwise_filter(source, options, out, lambda patch: filters.gaussianSmoothing(patch, sigma))


def _gaussianGradientMagnitude(source, options, out=None):
    sigma = float(getattr(options, "stdDev", 1.0))
    return _blockwise_filter(source, options, out, lambda patch: filters.gaussianGradientMagnitude(patch, sigma))


def _gaussianGradient(source, options, out=None):
    sigma = float(getattr(options, "stdDev", 1.0))
    return _blockwise_filter(source, options, out, lambda patch: filters.gaussianGradient(patch, sigma))


def _hessian_eigenvalues(source: np.ndarray, sigma: float) -> np.ndarray:
    hessian = filters.hessianOfGaussian(source, sigma)
    if hessian.ndim == 2:
        h = hessian
        trace = h[..., 0, 0] + h[..., 1, 1]
        det = h[..., 0, 0] * h[..., 1, 1] - h[..., 0, 1] * h[..., 1, 0]
        root = np.sqrt(np.maximum(0.25 * trace * trace - det, 0.0))
        return np.stack([0.5 * trace - root, 0.5 * trace + root], axis=-1)
    values = np.linalg.eigvalsh(hessian)
    return np.sort(values, axis=-1)


def _hessianOfGaussianEigenvalues(source, options, out=None):
    sigma = float(getattr(options, "stdDev", 1.0))
    return _blockwise_filter(source, options, out, lambda patch: _hessian_eigenvalues(patch, sigma))


def _hessianOfGaussianFirstEigenvalue(source, options, out=None):
    eigen = _hessianOfGaussianEigenvalues(source, options)
    result = eigen[..., 0]
    if out is not None:
        out[...] = result
        return out
    return result


def _hessianOfGaussianLastEigenvalue(source, options, out=None):
    eigen = _hessianOfGaussianEigenvalues(source, options)
    result = eigen[..., -1]
    if out is not None:
        out[...] = result
        return out
    return result
