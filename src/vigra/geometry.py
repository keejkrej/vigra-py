"""Geometric algorithms."""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

from vigra._utils import as_numpy, require_float, tagged_result
from vigra._validate import vigra_function


@vigra_function
def convexHull(points):
    points = as_numpy(points)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("convexHull(): points must be Nx2")
    points = require_float(points, "points")
    hull = ConvexHull(points)
    boundary = points[hull.vertices]
    closed = np.vstack([boundary, boundary[:1]])
    return tagged_result(closed.astype(np.float32), points)
