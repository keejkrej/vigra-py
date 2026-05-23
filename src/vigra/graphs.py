"""Grid graphs, region adjacency graphs, and graph-based segmentation."""

from __future__ import annotations

from enum import Enum
from typing import Any

import networkx as nx
import numpy as np
from scipy import ndimage as ndi
from skimage import segmentation as seg

from vigra._utils import as_numpy, require_float, tagged_result


class Invalid:
    pass


INVALID = Invalid()


class MetricType(Enum):
    chiSquared = "chiSquared"
    hellinger = "hellinger"
    squaredNorm = "squaredNorm"
    norm = "norm"
    manhattan = "manhattan"
    symetricKl = "symetricKl"
    bhattacharya = "bhattacharya"


def _metric_distance(a: np.ndarray, b: np.ndarray, metric: str) -> float:
    diff = a - b
    if metric == "l1" or metric == "manhattan":
        return float(np.sum(np.abs(diff)))
    if metric in {"l2", "norm", "squaredNorm"}:
        value = float(np.sum(diff * diff))
        return np.sqrt(value) if metric == "norm" else value
    return float(np.linalg.norm(diff.ravel()))


class _GridGraphBase:
    def __init__(self, shape: tuple[int, ...], direct_neighborhood: bool = True):
        self._shape = tuple(int(v) for v in shape)
        self._direct = bool(direct_neighborhood)
        self._ndim = len(self._shape)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def nodeNum(self) -> int:
        value = 1
        for dim in self._shape:
            value *= dim
        return value

    @property
    def directNeighborhood(self) -> bool:
        return self._direct

    def intrinsicNodeMapShape(self) -> tuple[int, ...]:
        return self._shape

    def edge_propmap_shape(self) -> tuple[int, ...]:
        return self._shape + (self._ndim,)

    def nodeSize(self) -> np.ndarray:
        return np.ones(self._shape, dtype=np.float32)

    def edgeLengths(self) -> np.ndarray:
        return np.ones(self.edge_propmap_shape(), dtype=np.float32)

    def _node_index(self, coord: tuple[int, ...]) -> int:
        stride = 1
        index = 0
        for dim in reversed(range(self._ndim)):
            index += coord[dim] * stride
            stride *= self._shape[dim]
        return index

    def _node_coord(self, index: int) -> tuple[int, ...]:
        coord = [0] * self._ndim
        remaining = index
        for dim in reversed(range(self._ndim)):
            coord[dim] = remaining % self._shape[dim]
            remaining //= self._shape[dim]
        return tuple(coord)

    def _neighbor_offsets(self) -> list[tuple[int, ...]]:
        offsets: list[tuple[int, ...]] = []
        ranges = [(-1, 0, 1) for _ in self._shape]
        for offset in np.ndindex(tuple(len(r) for r in ranges)):
            if all(value == 0 for value in offset):
                continue
            if self._direct:
                if sum(abs(value) for value in offset) != 1:
                    continue
            else:
                if any(abs(value) > 1 for value in offset):
                    continue
            offsets.append(tuple(int(v) for v in offset))
        return offsets

    def _iter_edges(self):
        for index in np.ndindex(self._shape):
            coord = tuple(int(v) for v in index)
            for offset in self._neighbor_offsets():
                neighbor = tuple(coord[dim] + offset[dim] for dim in range(self._ndim))
                if any(neighbor[dim] < 0 or neighbor[dim] >= self._shape[dim] for dim in range(self._ndim)):
                    continue
                if neighbor <= coord:
                    continue
                yield coord, neighbor

    def _edge_key(self, a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return (a, b) if a <= b else (b, a)

    def _edge_index(self, a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        for dim in range(self._ndim):
            if b[dim] > a[dim]:
                key = [0] * self._ndim
                key[dim] = 1
                return tuple(a[dim_index] if dim_index != dim else a[dim_index] for dim_index in range(self._ndim)) + (dim,)
        return a + (0,)


class GridGraphUndirected2d(_GridGraphBase):
    pass


class GridGraphUndirected3d(_GridGraphBase):
    pass


def gridGraph(shape, directNeighborhood: bool = True):
    shape = tuple(int(v) for v in np.squeeze(shape))
    if len(shape) == 2:
        return GridGraphUndirected2d(shape, directNeighborhood)
    if len(shape) == 3:
        return GridGraphUndirected3d(shape, directNeighborhood)
    raise RuntimeError("GridGraph is only implemented for 2d and 3d grids")


def isGridGraph(obj) -> bool:
    return isinstance(obj, (GridGraphUndirected2d, GridGraphUndirected3d))


def isGridGraph2d(obj) -> bool:
    return isinstance(obj, GridGraphUndirected2d)


def intrinsicGraphMapShape(graph, item: str) -> tuple[int, ...]:
    if item == "node":
        return graph.intrinsicNodeMapShape()
    if item in {"edge", "arc"}:
        return graph.edge_propmap_shape()
    raise RuntimeError(f"{item} is not valid, must be 'edge', 'node' or 'arc'")


def graphMap(graph, item: str, dtype=np.float32, channels: int = 1, addChannelDim: bool = False):
    shape = intrinsicGraphMapShape(graph, item)
    if channels == 1 and not addChannelDim:
        return np.zeros(shape, dtype=dtype)
    return np.zeros(shape + (channels,), dtype=dtype)


def getNodeSizes(graph):
    try:
        return graph.nodeSize()
    except AttributeError:
        size = graphMap(graph, "node", dtype=np.float32)
        size[:] = 1
        return size


def getEdgeLengths(graph):
    try:
        return graph.edgeLengths()
    except AttributeError:
        size = graphMap(graph, "edge", dtype=np.float32)
        size[:] = 1
        return size


def edgeFeaturesFromInterpolatedImage(graph, image, out=None):
    image = require_float(as_numpy(image))
    expected = tuple(2 * dim - 1 for dim in graph.shape)
    if tuple(image.shape[: graph._ndim]) != expected:
        raise ValueError("interpolated shape must be shape*2 -1")
    edge_map = graphMap(graph, "edge", dtype=np.float32) if out is None else out
    for coord_a, coord_b in graph._iter_edges():
        center = tuple(coord_a[dim] + coord_b[dim] for dim in range(graph._ndim))
        direction = next(dim for dim in range(graph._ndim) if coord_b[dim] != coord_a[dim])
        edge_map[coord_a + (direction,)] = image[center]
    return edge_map


def edgeFeaturesFromImage(graph, image, out=None):
    image = require_float(as_numpy(image))
    if tuple(image.shape[: graph._ndim]) == graph.shape:
        edge_map = graphMap(graph, "edge", dtype=np.float32) if out is None else out
        for coord_a, coord_b in graph._iter_edges():
            direction = next(dim for dim in range(graph._ndim) if coord_b[dim] != coord_a[dim])
            edge_map[coord_a + (direction,)] = 0.5 * (image[coord_a] + image[coord_b])
        return edge_map
    return edgeFeaturesFromInterpolatedImage(graph, image, out=out)


class _UnionFind:
    def __init__(self, size: int):
        self.parent = np.arange(size, dtype=np.int64)
        self.size = np.ones(size, dtype=np.int64)

    def find(self, index: int) -> int:
        root = index
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[index] != index:
            parent = self.parent[index]
            self.parent[index] = root
            index = parent
        return root

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if self.size[root_left] < self.size[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        self.size[root_left] += self.size[root_right]


def _edge_weight(edge_map: np.ndarray, coord_a: tuple[int, ...], coord_b: tuple[int, ...]) -> float:
    direction = next(dim for dim in range(len(coord_a)) if coord_b[dim] != coord_a[dim])
    return float(edge_map[coord_a + (direction,)])


def _felzenszwalb_segmentation(graph, edge_weights, node_sizes, k: float, node_num_stop: int) -> np.ndarray:
    del node_sizes
    current_k = float(k)
    labels = None
    for _ in range(24):
        labels = np.arange(graph.nodeNum, dtype=np.int64).reshape(graph.shape)
        uf = _UnionFind(graph.nodeNum)
        threshold = np.full(graph.nodeNum, np.inf, dtype=np.float64)
        edges = []
        for coord_a, coord_b in graph._iter_edges():
            weight = _edge_weight(edge_weights, coord_a, coord_b)
            edges.append((weight, graph._node_index(coord_a), graph._node_index(coord_b)))
        edges.sort(key=lambda item: item[0])

        for weight, left, right in edges:
            root_left = uf.find(left)
            root_right = uf.find(right)
            if root_left == root_right:
                continue
            if weight <= min(threshold[root_left], threshold[root_right]):
                uf.union(root_left, root_right)
                merged = uf.find(root_left)
                threshold[merged] = weight + current_k / uf.size[merged]

        mapping: dict[int, int] = {}
        next_label = 1
        flat = labels.reshape(-1)
        for index in range(graph.nodeNum):
            root = uf.find(index)
            if root not in mapping:
                mapping[root] = next_label
                next_label += 1
            flat[index] = mapping[root]

        if node_num_stop <= 0 or len(mapping) <= node_num_stop:
            break
        current_k *= 1.5

    assert labels is not None
    return labels.astype(np.uint32)


def felzenszwalbSegmentation(graph, edgeWeights, nodeSizes=None, k: float = 1.0, nodeNumStop=None, out=None):
    sizes = getNodeSizes(graph) if nodeSizes is None else nodeSizes
    stop = -1 if nodeNumStop is None else int(nodeNumStop)
    result = _felzenszwalb_segmentation(graph, edgeWeights, sizes, float(k), stop)
    if out is not None:
        out[...] = result
        return out
    return result


def nodeWeightedWatershedsSeeds(graph, nodeWeights, out=None):
    node_weights = require_float(as_numpy(nodeWeights))
    inverted = -node_weights
    footprint = ndi.generate_binary_structure(node_weights.ndim, 1 if graph.directNeighborhood else 2)
    local_min = inverted == ndi.minimum_filter(inverted, footprint=footprint, mode="nearest")
    seeds = np.zeros(graph.shape, dtype=np.uint32)
    seed_ids = np.arange(1, int(local_min.sum()) + 1, dtype=np.uint32)
    seeds[local_min] = seed_ids
    if out is not None:
        out[...] = seeds
        return out
    return seeds


def nodeWeightedWatersheds(graph, nodeWeights, seeds=None, method: str = "regionGrowing", out=None):
    if method != "regionGrowing":
        raise RuntimeError("currently only 'regionGrowing' is supported")
    node_weights = require_float(as_numpy(nodeWeights))
    if seeds is None:
        seeds = nodeWeightedWatershedsSeeds(graph, nodeWeights)
    markers = seeds.astype(np.int32)
    if markers.max() == 0:
        markers[0] = 1
    labels = seg.watershed(node_weights, markers=markers, mask=np.ones(graph.shape, dtype=bool))
    result = labels.astype(np.uint32)
    if out is not None:
        out[...] = result
        return out
    return result


def edgeWeightedWatersheds(graph, edgeWeights, seeds, backgroundLabel=None, backgroundBias=None, out=None):
    if backgroundLabel is not None or backgroundBias is not None:
        if backgroundLabel is None or backgroundBias is None:
            raise RuntimeError(
                "if backgroundLabel or backgroundBias is not None, the other must also be not None"
            )
    node_weights = graphMap(graph, "node", dtype=np.float32)
    for coord_a, coord_b in graph._iter_edges():
        weight = _edge_weight(edgeWeights, coord_a, coord_b)
        node_weights[coord_a] += weight
        node_weights[coord_b] += weight
    return nodeWeightedWatersheds(graph, node_weights, seeds=seeds, out=out)


class RegionAdjacencyGraph:
    def __init__(self, graph, labels, ignoreLabel=None, reserveEdges: int = 0, maxLabel=None, isDense=None):
        del reserveEdges, maxLabel, isDense
        self.baseGraph = graph
        self.labels = np.asarray(labels)
        self.ignoreLabel = ignoreLabel
        self.affiliatedEdges = self._build_affiliated_edges()
        self.numNodes = int(len(np.unique(self.labels[self.labels != (ignoreLabel or -1)])))

    def _build_affiliated_edges(self) -> dict[tuple[int, int], list[tuple[tuple[int, ...], tuple[int, ...]]]]:
        affiliated: dict[tuple[int, int], list[tuple[tuple[int, ...], tuple[int, ...]]]] = {}
        for coord_a, coord_b in self.baseGraph._iter_edges():
            label_a = int(self.labels[coord_a])
            label_b = int(self.labels[coord_b])
            if self.ignoreLabel is not None and (label_a == self.ignoreLabel or label_b == self.ignoreLabel):
                continue
            if label_a == label_b:
                continue
            key = (min(label_a, label_b), max(label_a, label_b))
            affiliated.setdefault(key, []).append((coord_a, coord_b))
        return affiliated


class GridRegionAdjacencyGraph(RegionAdjacencyGraph):
    pass


def regionAdjacencyGraph(graph, labels, ignoreLabel=None, reserveEdges: int = 0, maxLabel=None, isDense=None):
    if isinstance(graph, GridRegionAdjacencyGraph) or isGridGraph(graph):
        return GridRegionAdjacencyGraph(
            graph=graph,
            labels=labels,
            ignoreLabel=ignoreLabel,
            reserveEdges=reserveEdges,
            maxLabel=maxLabel,
            isDense=isDense,
        )
    return RegionAdjacencyGraph(
        graph=graph,
        labels=labels,
        ignoreLabel=ignoreLabel,
        reserveEdges=reserveEdges,
        maxLabel=maxLabel,
        isDense=isDense,
    )


def gridRegionAdjacencyGraph(labels, ignoreLabel=None, reserveEdges: int = 0, maxLabel=None, isDense=None):
    grid = gridGraph(np.squeeze(labels).shape)
    rag = regionAdjacencyGraph(
        graph=grid,
        labels=labels,
        ignoreLabel=ignoreLabel,
        reserveEdges=reserveEdges,
        maxLabel=maxLabel,
        isDense=isDense,
    )
    return grid, rag


def agglomerativeClustering(
    graph,
    edgeWeights=None,
    edgeLengths=None,
    nodeFeatures=None,
    nodeSizes=None,
    nodeLabels=None,
    nodeNumStop=None,
    beta: float = 0.5,
    metric: str = "l1",
    wardness: float = 1.0,
    out=None,
):
    del nodeLabels, wardness
    if edgeWeights is None and nodeFeatures is None:
        raise AssertionError("edgeWeights or nodeFeatures must be provided")
    if nodeNumStop is None:
        nodeNumStop = max(graph.nodeNum // 2, min(graph.nodeNum, 2))
    if edgeLengths is None:
        edgeLengths = getEdgeLengths(graph)
    if nodeSizes is None:
        nodeSizes = getNodeSizes(graph)
    del edgeLengths, nodeSizes

    labels = np.arange(1, graph.nodeNum + 1, dtype=np.uint32).reshape(graph.shape)
    if edgeWeights is None:
        edge_weights = graphMap(graph, "edge", dtype=np.float32)
        edge_weights[:] = 0.0
    else:
        edge_weights = edgeWeights

    if nodeFeatures is not None:
        features = require_float(as_numpy(nodeFeatures))
        feature_edges = graphMap(graph, "edge", dtype=np.float32)
        for coord_a, coord_b in graph._iter_edges():
            direction = next(dim for dim in range(graph._ndim) if coord_b[dim] != coord_a[dim])
            distance = _metric_distance(features[coord_a], features[coord_b], metric)
            feature_edges[coord_a + (direction,)] = distance
        edge_weights = (1.0 - beta) * edge_weights + beta * feature_edges

    return felzenszwalbSegmentation(
        graph=graph,
        edgeWeights=edge_weights,
        k=1.0,
        nodeNumStop=int(nodeNumStop),
        out=out,
    )
