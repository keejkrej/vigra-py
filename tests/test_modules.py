"""Tests for previously stubbed vigra modules."""

from __future__ import annotations

import numpy as np
import pytest

import vigra
from vigra.learning import RandomForest
from vigra.utilities import ChangeablePriorityQueueFloat32Min


def test_optimization_least_squares():
    A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    b = np.array([[1.0], [2.0], [3.0]])
    x = vigra.optimization.leastSquares(A, b)
    assert x.shape == (2, 1)


def test_utilities_priority_queue():
    pq = ChangeablePriorityQueueFloat32Min(8)
    pq.push(1, 3.0)
    pq.push(2, 1.0)
    assert pq.top() == 2
    assert pq.pop() == 2
    assert pq.pop() == 1


def test_histogram_gaussian():
    image = np.random.rand(16, 16).astype(np.float32)
    hist = vigra.histogram.gaussianHistogram_(image, 0.0, 1.0, bins=8)
    assert hist.shape == (16, 16, 8, 1)


def test_noise_functions_run():
    image = np.random.rand(32, 32).astype(np.float32)
    vigra.noise.noiseVarianceEstimation(image)
    vigra.noise.noiseVarianceClustering(image)
    vigra.noise.nonparametricNoiseNormalization(image)
    vigra.noise.linearNoiseNormalization(image, 1.0, 0.1)


def test_learning_pca_and_random_forest():
    features = np.random.rand(4, 20).astype(np.float64)
    projection, projected = vigra.learning.principalComponents(features, 2)
    assert projection.shape == (2, 4)
    assert projected.shape == (2, 20)

    rf = RandomForest(5)
    labels = (features[0] > np.median(features[0])).astype(np.int32)
    oob = rf.learnRF(features, labels)
    assert np.isfinite(oob)
    preds = rf.predictLabels(features)
    assert preds.shape == (20,)


def test_blockwise_gaussian():
    image = np.random.rand(64, 64).astype(np.float32)
    options = vigra.blockwise.BlockwiseConvolutionOptions2D(stdDev=1.5, blockShape=(32, 32))
    result = vigra.blockwise._gaussianSmooth(image, options)
    assert result.shape == image.shape


def test_graphs_felzenszwalb():
    data = np.random.rand(32, 32).astype(np.float32)
    graph = vigra.graphs.gridGraph(data.shape)
    edge_weights = vigra.graphs.edgeFeaturesFromImage(graph, data)
    labels = vigra.graphs.felzenszwalbSegmentation(
        graph=graph, edgeWeights=edge_weights, k=1.0, nodeNumStop=8
    )
    assert labels.shape == data.shape
    rag = vigra.graphs.regionAdjacencyGraph(graph, labels)
    assert rag.numNodes >= 1


def test_graphs_watersheds():
    data = np.random.rand(24, 24).astype(np.float32)
    graph = vigra.graphs.gridGraph(data.shape)
    seeds = vigra.graphs.nodeWeightedWatershedsSeeds(graph, data)
    labels = vigra.graphs.nodeWeightedWatersheds(graph, data, seeds=seeds)
    assert labels.shape == data.shape
