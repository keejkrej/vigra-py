"""Unsupervised learning and random forests."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA, NMF
from sklearn.ensemble import RandomForestClassifier

from vigra._utils import as_numpy, require_float


def principalComponents(features, nComponents: int):
    features = require_float(as_numpy(features))
    if getattr(features, "axistags", None) is not None:
        raise ValueError(
            "principalComponents(): feature matrix must not have axistags "
            "(use 'array.view(numpy.ndarray)' to remove them)."
        )
    n_components = int(nComponents)
    pca = PCA(n_components=n_components, svd_solver="full")
    projected = pca.fit_transform(features.T).T
    projection = pca.components_
    return projection.astype(features.dtype, copy=False), projected.astype(features.dtype, copy=False)


def pLSA(
    features,
    nComponents: int,
    nIterations: int = 50,
    minGain: float = 1e-4,
    normalize: bool = True,
):
    del minGain
    features = require_float(as_numpy(features))
    if getattr(features, "axistags", None) is not None:
        raise ValueError(
            "pLSA(): feature matrix must not have axistags "
            "(use 'array.view(numpy.ndarray)' to remove them)."
        )
    model = NMF(
        n_components=int(nComponents),
        max_iter=int(nIterations),
        init="random",
        random_state=0,
    )
    coefficients = model.fit_transform(features.T).T
    projection = model.components_
    if normalize:
        norms = np.linalg.norm(projection, axis=1, keepdims=True)
        projection = projection / np.maximum(norms, 1e-12)
    return projection.astype(features.dtype, copy=False), coefficients.astype(features.dtype, copy=False)


class RandomForest:
    def __init__(
        self,
        treeCount: int = 255,
        mtry: int = -1,
        min_split_node_size: int = 1,
        training_set_size: int = 0,
        training_set_proportions: float = 1.0,
        sample_with_replacement: bool = True,
        sample_classes_individually: bool = False,
        prepare_online_learning: bool = False,
        labels: list | None = None,
    ):
        del training_set_size, sample_classes_individually, prepare_online_learning
        self.tree_count = int(treeCount)
        self.mtry = int(mtry)
        self.min_split_node_size = int(min_split_node_size)
        self.training_set_proportions = float(training_set_proportions)
        self.sample_with_replacement = bool(sample_with_replacement)
        self.labels = list(labels or [])
        self._model: RandomForestClassifier | None = None
        self._feature_count = 0

    def _build_estimator(self, n_features: int) -> RandomForestClassifier:
        mtry = self.mtry if self.mtry > 0 else max(1, int(np.sqrt(n_features)))
        max_samples = self.training_set_proportions if 0.0 < self.training_set_proportions <= 1.0 else None
        return RandomForestClassifier(
            n_estimators=self.tree_count,
            max_features=mtry,
            min_samples_split=max(2, self.min_split_node_size + 1),
            bootstrap=self.sample_with_replacement,
            max_samples=max_samples,
            oob_score=self.sample_with_replacement,
            n_jobs=-1,
            random_state=0,
        )

    def learnRF(self, trainData, trainLabels, randomSeed: int = 0, maxDepth: int = -1, minSize: int = 0):
        del minSize
        train_data = require_float(as_numpy(trainData))
        labels = np.asarray(trainLabels).reshape(-1)
        self._feature_count = train_data.shape[0]
        estimator = self._build_estimator(self._feature_count)
        if maxDepth > 0:
            estimator.max_depth = int(maxDepth)
        estimator.random_state = int(randomSeed)
        if self.labels:
            estimator.classes_ = np.asarray(self.labels)
        samples = train_data.T
        self._model = estimator.fit(samples, labels)
        oob = getattr(estimator, "oob_score_", np.nan)
        return float(oob)

    def predictLabels(self, testData, nanLabel: Any = None, out=None):
        del nanLabel
        model = self._require_model()
        test_data = require_float(as_numpy(testData))
        labels = model.predict(test_data.T)
        if out is not None:
            out[...] = labels
            return out
        return labels

    def predictProbabilities(self, testData, out=None):
        model = self._require_model()
        test_data = require_float(as_numpy(testData))
        probabilities = model.predict_proba(test_data.T)
        if out is not None:
            out[...] = probabilities
            return out
        return probabilities

    def featureCount(self) -> int:
        return self._feature_count

    def labelCount(self) -> int:
        model = self._require_model()
        return int(model.classes_.size)

    def treeCount(self) -> int:
        return self.tree_count

    def _require_model(self) -> RandomForestClassifier:
        if self._model is None:
            raise RuntimeError("RandomForest has not been trained yet")
        return self._model
