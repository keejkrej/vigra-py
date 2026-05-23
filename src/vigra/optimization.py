"""Linear regression and regularized least-squares solvers."""

from __future__ import annotations

import numpy as np
from scipy import optimize as opt
from sklearn import linear_model

from vigra._utils import as_numpy, require_float


def leastSquares(A, b):
    A = require_float(as_numpy(A))
    b = require_float(as_numpy(b))
    if A.ndim != 2 or b.ndim != 2 or b.shape[1] != 1:
        raise ValueError("leastSquares(): A must be 2D and b must have shape (n, 1)")
    solution, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return solution


def nonnegativeLeastSquares(A, b):
    A = require_float(as_numpy(A))
    b = require_float(as_numpy(b))
    if A.ndim != 2 or b.ndim != 2 or b.shape[1] != 1:
        raise ValueError("nonnegativeLeastSquares(): A must be 2D and b must have shape (n, 1)")
    solution, _ = opt.nnls(A, b.ravel())
    return solution.reshape(-1, 1)


def ridgeRegression(A, b, lambda_: float):
    A = require_float(as_numpy(A))
    b = require_float(as_numpy(b))
    if A.ndim != 2 or b.ndim != 2 or b.shape[1] != 1:
        raise ValueError("ridgeRegression(): A must be 2D and b must have shape (n, 1)")
    ata = A.T @ A
    ata.flat[:: ata.shape[0] + 1] += float(lambda_)
    return np.linalg.solve(ata, A.T @ b)


def lassoRegression(
    A,
    b,
    nonNegative: bool = False,
    lsq: bool = True,
    lasso: bool = False,
    maxSolutionCount: int = 0,
):
    A = require_float(as_numpy(A))
    b = require_float(as_numpy(b))
    if not lsq and not lasso:
        raise ValueError(
            "lassoRegression(): At least one of 'lsqSolutions' and 'lassoSolutions' must be True."
        )
    if A.ndim != 2 or b.ndim != 2 or b.shape[1] != 1:
        raise ValueError("lassoRegression(): A must be 2D and b must have shape (n, 1)")

    y = b.ravel()
    model = linear_model.LassoLars(
        fit_intercept=False,
        positive=nonNegative,
        max_iter=maxSolutionCount if maxSolutionCount > 0 else 500,
    )
    model.fit(A, y)

    active_sets: list[list[int]] = []
    lsq_solutions: list[np.ndarray] = []
    lasso_solutions: list[np.ndarray] = []

    n_features = A.shape[1]
    for active, coef in zip(model.active_, model.coef_path_.T):
        active_list = [int(i) for i in np.asarray(active, dtype=int).tolist()]
        active_sets.append(active_list)
        if lasso:
            solution = np.zeros((n_features, 1), dtype=np.float64)
            for index, feature in enumerate(active_list):
                solution[feature, 0] = coef[index]
            lasso_solutions.append(solution)
        if lsq:
            sub_a = A[:, active_list]
            sub_solution, _, _, _ = np.linalg.lstsq(sub_a, b, rcond=None)
            solution = np.zeros((n_features, 1), dtype=np.float64)
            for index, feature in enumerate(active_list):
                solution[feature, 0] = sub_solution[index, 0]
            lsq_solutions.append(solution)

    num = len(active_sets)
    return (
        num,
        active_sets,
        lsq_solutions if lsq else None,
        lasso_solutions if lasso else None,
    )
