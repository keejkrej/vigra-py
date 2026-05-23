"""Fourier transforms (numpy/scipy backed)."""

from __future__ import annotations

import numpy as np
from numpy.fft import fftn, ifftn, rfftn, irfftn

from vigra._utils import as_numpy


def fft(array, axes=None):
    return fftn(as_numpy(array), axes=axes)


def ifft(array, axes=None):
    return ifftn(as_numpy(array), axes=axes)


def rfft(array, axes=None):
    return rfftn(as_numpy(array), axes=axes)


def irfft(array, axes=None):
    return irfftn(as_numpy(array), axes=axes)
