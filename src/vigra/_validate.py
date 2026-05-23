"""Argument validation helpers matching VIGRA's Python binding behavior."""

from __future__ import annotations

import inspect
from functools import wraps
from typing import Callable, TypeVar

F = TypeVar("F", bound=Callable)


def vigra_function(func: F) -> F:
    """Raise ValueError when required positional arguments are missing."""

    signature = inspect.signature(func)
    required = [
        name
        for name, param in signature.parameters.items()
        if param.default is inspect.Parameter.empty
        and param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            bound = signature.bind_partial(*args, **kwargs)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc
        missing = [name for name in required if name not in bound.arguments]
        if missing:
            raise ValueError(f"{func.__name__}(): missing required argument(s): {', '.join(missing)}")
        try:
            return func(*args, **kwargs)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc

    return wrapper  # type: ignore[return-value]
