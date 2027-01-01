# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Profiler scopes for JAX computations."""

from collections.abc import Callable
from inspect import ismethod
from typing import TypeVar, overload

import jax

_F = TypeVar("_F", bound=Callable)


@overload
def named_call(f: _F, name: str | None = None) -> _F: ...


@overload
def named_call(*, name: str | None = None) -> Callable[[_F], _F]: ...


def named_call(f=None, name: str | None = None):
    """Label a JAX trace with the qualified function name or the module name for __call__.

    Use as `@named_call` or supply a profiler label with `@named_call(name="...")`.
    """
    if f is None:
        return lambda fn: named_call(fn, name)

    if name is None:
        name = f.__qualname__
        if f.__name__ == "__call__":
            name = type(f.__self__).__name__ if ismethod(f) else name.rsplit(".", 1)[0]

    return jax.named_call(f, name=name)
