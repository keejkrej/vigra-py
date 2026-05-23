"""Tagged array types used throughout vigra."""

from __future__ import annotations

import copy

import numpy as np

from vigra.axistags import AxisInfo, AxisTags


def makeAxistags(spec, order=None, noChannels=None):
    if isinstance(spec, int):
        return VigraArray.defaultAxistags(spec, order=order, noChannels=noChannels)
    if isinstance(spec, AxisTags):
        res = spec.copy()
    elif isinstance(spec, str):
        res = AxisTags(*spec)
    else:
        tags = [k if isinstance(k, AxisInfo) else getattr(AxisInfo, k) for k in spec]
        res = AxisTags(*tags)
    if order:
        res.transpose(res.permutationToOrder(order))
    if noChannels:
        res.dropChannelAxis()
    return res


def taggedView(array, axistags="", force=False, order=None, noChannels=False):
    if axistags and order:
        raise RuntimeError("vigra.taggedView(): you cannot specify 'axistags' and 'order' at the same time.")
    if hasattr(array, "axistags") and not force:
        if not axistags:
            array = array.transposeToOrder(order or VigraArray.defaultOrder)
            if noChannels:
                array = array.dropChannelAxis()
        else:
            array = array.withAxes(axistags)
    else:
        if not axistags:
            axistags = VigraArray.defaultAxistags(array.ndim, order or "C", noChannels)
        else:
            axistags = makeAxistags(axistags)
        if array.ndim != len(axistags):
            raise RuntimeError("vigra.taggedView(): array.ndim must match len(axistags).")
        array = array.view(VigraArray)
        array.axistags = axistags
    return array


class VigraArray(np.ndarray):
    defaultOrder = "V"

    @classmethod
    def defaultAxistags(cls, ndim: int, order: str | None = None, noChannels: bool = False):
        order = order or cls.defaultOrder
        if ndim == 1:
            tags = AxisTags("x")
        elif ndim == 2:
            tags = AxisTags("x", "y")
        elif ndim == 3:
            tags = AxisTags("x", "y", "c")
        elif ndim == 4:
            tags = AxisTags("x", "y", "z", "c")
        elif ndim == 5:
            tags = AxisTags("x", "y", "z", "t", "c")
        else:
            tags = AxisTags(*(f"a{i}" for i in range(ndim)))
        if order != "C":
            tags.transpose(tags.permutationToOrder(order))
        if noChannels and tags.hasChannelAxis():
            tags.dropChannelAxis()
        return tags

    def __array_finalize__(self, obj):
        if obj is None:
            return
        if hasattr(obj, "axistags"):
            self.axistags = obj.axistags.copy()

    @property
    def channels(self) -> int:
        if self.axistags.hasChannelAxis():
            return int(self.shape[self.channelIndex])
        return 1

    @property
    def channelIndex(self) -> int:
        return self.axistags.channelIndex()

    @property
    def spatialDimensions(self) -> int:
        return self.ndim - (1 if self.axistags.hasChannelAxis() else 0)

    def dropChannelAxis(self):
        if not self.axistags.hasChannelAxis():
            return self
        axis = self.channelIndex
        res = np.take(self, 0, axis=axis)
        res = res.view(VigraArray)
        res.axistags = self.axistags.copy()
        del res.axistags[axis]
        return res

    def transposeToOrder(self, order: str | None = None):
        order = order or self.defaultOrder
        perm = self.axistags.permutationToOrder(order)
        res = self.transpose(perm).view(VigraArray)
        res.axistags = self.axistags.copy()
        res.axistags.transpose(perm)
        return res

    def transposeToNumpyOrder(self):
        return self.transposeToOrder("C")

    def withAxes(self, spec):
        tags = makeAxistags(spec)
        if len(tags) != self.ndim:
            raise RuntimeError("withAxes(): incompatible axistags")
        res = self.view(VigraArray)
        res.axistags = tags
        return res

    def _copy_axistags(self):
        return self.axistags.copy()


class ScalarImage(VigraArray):
    pass


class ScalarVolume(VigraArray):
    pass


class RGBImage(VigraArray):
    pass


def newaxis(axisinfo=AxisInfo()):
    if isinstance(axisinfo, str):
        return getattr(AxisInfo, axisinfo)
    return axisinfo
