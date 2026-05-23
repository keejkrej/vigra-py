"""Pure-Python VIGRA-compatible computer vision library."""

from vigra.__version__ import version
from vigra.arraytypes import (
    AxisInfo,
    AxisTags,
    RGBImage,
    ScalarImage,
    ScalarVolume,
    VigraArray,
    makeAxistags,
    newaxis,
    taggedView,
)
from vigra import (
    analysis,
    blockwise,
    colors,
    filters,
    fourier,
    geometry,
    graphs,
    histogram,
    impex,
    learning,
    noise,
    optimization,
    sampling,
    utilities,
)
from vigra.filters import convolve, gaussianSmoothing
from vigra.impex import readHDF5, readImage, readVolume, writeHDF5
from vigra.sampling import resize

__all__ = [
    "version",
    "VigraArray",
    "ScalarImage",
    "ScalarVolume",
    "RGBImage",
    "AxisTags",
    "AxisInfo",
    "taggedView",
    "makeAxistags",
    "newaxis",
    "analysis",
    "colors",
    "filters",
    "fourier",
    "geometry",
    "graphs",
    "histogram",
    "impex",
    "learning",
    "noise",
    "optimization",
    "sampling",
    "utilities",
    "blockwise",
    "convolve",
    "gaussianSmoothing",
    "resize",
    "readImage",
    "readVolume",
    "readHDF5",
    "writeHDF5",
]
