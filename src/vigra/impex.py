"""Image and volume I/O."""

from __future__ import annotations

import json

import h5py
import imageio.v3 as iio
import numpy as np

from vigra.arraytypes import VigraArray, makeAxistags


def readImage(filename: str, order: str | None = None):
    data = iio.imread(filename)
    if data.ndim == 2:
        view = data.view(VigraArray)
        view.axistags = makeAxistags("xy")
    else:
        view = data.view(VigraArray)
        view.axistags = makeAxistags("xyc")
    if order:
        view = view.transposeToOrder(order)
    return view


def readVolume(filename: str, order: str | None = None):
    data = iio.imread(filename)
    view = data.view(VigraArray)
    if data.ndim == 3:
        view.axistags = makeAxistags("xyz")
    elif data.ndim == 4:
        view.axistags = makeAxistags("xyzc")
    if order:
        view = view.transposeToOrder(order)
    return view


def readHDF5(filename_or_group, path_in_file: str, order: str | None = None):
    if isinstance(filename_or_group, h5py.Group):
        group = filename_or_group
        file_handle = None
    else:
        file_handle = h5py.File(filename_or_group, "r")
        group = file_handle["/"]
    try:
        dataset = group[path_in_file]
        if not isinstance(dataset, h5py.Dataset):
            raise OSError("readHDF5(): path is not a dataset")
        data = dataset[...]
        axistags = dataset.attrs.get("axistags")
        if axistags is not None:
            data = data.view(VigraArray)
            data.axistags = makeAxistags(json.loads(axistags)["axes"] if isinstance(axistags, str) else axistags)
            data = data.transposeToOrder(order or VigraArray.defaultOrder)
        elif order == "F":
            data = data.T
        return data
    finally:
        if file_handle is not None:
            file_handle.close()


def writeHDF5(data, filename_or_group, path_in_file: str, compression=None, chunks=None):
    if isinstance(filename_or_group, h5py.Group):
        group = filename_or_group
        file_handle = None
    else:
        file_handle = h5py.File(filename_or_group, "a")
        group = file_handle["/"]
    try:
        parts = [part for part in path_in_file.split("/") if part]
        for part in parts[:-1]:
            if part not in group:
                group = group.create_group(part)
            else:
                node = group[part]
                if not isinstance(node, h5py.Group):
                    raise OSError("writeHDF5(): invalid path")
                group = node
        name = parts[-1]
        if name in group and isinstance(group[name], h5py.Dataset):
            del group[name]
        to_write = data.transposeToNumpyOrder() if hasattr(data, "transposeToNumpyOrder") else data
        dataset = group.create_dataset(
            name,
            data=to_write,
            compression=compression,
            chunks=chunks,
        )
        if hasattr(data, "axistags"):
            dataset.attrs["axistags"] = data.axistags.toJSON()
    finally:
        if file_handle is not None:
            file_handle.close()
