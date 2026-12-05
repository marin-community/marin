# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Immutable prefix views over shared conversation deltas."""

from array import array
from collections.abc import Callable, Iterable, Iterator, MutableSequence, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import overload

TOKEN_TYPECODE = "q"


class PrefixView[T](Sequence[T]):
    """A fixed range of append-only storage; extending or forking preserves old views."""

    __slots__ = ("_start", "_stop", "_values")

    def __init__(self, values: Sequence[T], start: int, stop: int):
        assert 0 <= start <= stop <= len(values)
        self._values, self._start, self._stop = values, start, stop

    @property
    def values(self) -> Sequence[T]:
        return self._values

    @property
    def start(self) -> int:
        return self._start

    @property
    def stop(self) -> int:
        return self._stop

    def __len__(self) -> int:
        return self.stop - self.start

    def __iter__(self) -> Iterator[T]:
        if isinstance(self.values, _ContextBuffer):
            return self.values.iter_range(self.start, self.stop)
        return (self.values[index] for index in range(self.start, self.stop))

    @overload
    def __getitem__(self, index: int) -> T: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[T]: ...

    def __getitem__(self, index: int | slice) -> T | Sequence[T]:
        if isinstance(index, slice):
            start, stop, stride = index.indices(len(self))
            if stride == 1:
                return PrefixView(self.values, self.start + start, self.start + max(start, stop))
            return tuple(self.values[self.start + offset] for offset in range(start, stop, stride))
        offset = index if index >= 0 else len(self) + index
        if not 0 <= offset < len(self):
            raise IndexError(index)
        return self.values[self.start + offset]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Sequence):
            return NotImplemented
        return len(self) == len(other) and all(a == b for a, b in zip(self, other, strict=True))

    def __add__(self, other: Sequence[T]) -> Sequence[T]:
        if isinstance(other, PrefixView) and self.values is other.values and self.stop == other.start:
            return PrefixView(self.values, self.start, other.stop)
        return (*self, *other)

    def __radd__(self, other: Sequence[T]) -> Sequence[T]:
        return (*other, *self)

    def __deepcopy__(self, memo: dict[int, object]) -> tuple[T, ...]:
        # Dataclass evidence serialization materializes only the logical range, never its backing context.
        return deepcopy(tuple(self), memo)


@dataclass
class _ContextBuffer[T](Sequence[T]):
    prefix: PrefixView[T] | None
    delta: MutableSequence[T]

    def __len__(self) -> int:
        return (0 if self.prefix is None else len(self.prefix)) + len(self.delta)

    def __iter__(self) -> Iterator[T]:
        return self.iter_range(0, len(self))

    def iter_range(self, start: int, stop: int) -> Iterator[T]:
        pending: list[tuple[Sequence[T], int, int]] = [(self, start, stop)]
        while pending:
            values, first, last = pending.pop()
            if isinstance(values, _ContextBuffer):
                boundary = 0 if values.prefix is None else len(values.prefix)
                if last > boundary:
                    pending.append((values.delta, max(first, boundary) - boundary, last - boundary))
                if values.prefix is not None and first < boundary:
                    prefix = values.prefix
                    pending.append((prefix.values, prefix.start + first, prefix.start + min(last, boundary)))
            else:
                for index in range(first, last):
                    yield values[index]

    @overload
    def __getitem__(self, index: int) -> T: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[T]: ...

    def __getitem__(self, index: int | slice) -> T | Sequence[T]:
        if isinstance(index, slice):
            return PrefixView(self, 0, len(self))[index]
        offset = index if index >= 0 else len(self) + index
        if not 0 <= offset < len(self):
            raise IndexError(index)
        boundary = 0 if self.prefix is None else len(self.prefix)
        if self.prefix is not None and offset < boundary:
            return self.prefix[offset]
        return self.delta[offset - boundary]


def _packed_tokens(values: Iterable[int]) -> MutableSequence[int]:
    return array(TOKEN_TYPECODE, values)


class SharedPrefix[T]:
    """Reuse unchanged prefixes across replies and conversation resets; store only new suffixes."""

    def __init__(self, storage: Callable[[Iterable[T]], MutableSequence[T]]):
        self.storage = storage
        self.context = _ContextBuffer(None, storage(()))

    def retain(self, values: Sequence[T]) -> PrefixView[T]:
        if isinstance(values, PrefixView) and isinstance(values.values, _ContextBuffer) and values.start == 0:
            if values.stop == len(values.values):
                self.context = values.values
                return values
            self.context = _ContextBuffer(values, self.storage(()))
            return PrefixView(self.context, 0, len(values))
        common = 0
        for previous, incoming in zip(self.context, values, strict=False):
            if previous != incoming:
                break
            common += 1
        if common == len(self.context):
            self.context.delta.extend(values[common:])
        else:
            prefix = PrefixView(self.context, 0, common) if common else None
            self.context = _ContextBuffer(prefix, self.storage(values[common:]))
        return PrefixView(self.context, 0, len(values))

    def extend(self, prefix: PrefixView[T], delta: Sequence[T]) -> PrefixView[T]:
        current = self.retain(prefix)
        self.context.delta.extend(delta)
        return PrefixView(current.values, 0, len(current) + len(delta))


class SharedTokens:
    """Packed token deltas with immutable per-turn prompt and response ranges."""

    def __init__(self) -> None:
        self.shared = SharedPrefix(_packed_tokens)

    def retain(self, tokens: Sequence[int]) -> PrefixView[int]:
        return self.shared.retain(tokens)

    def append(self, prompt: Sequence[int], response: Sequence[int]) -> tuple[PrefixView[int], PrefixView[int]]:
        if (
            isinstance(prompt, PrefixView)
            and isinstance(response, PrefixView)
            and prompt.values is response.values
            and prompt.start == 0
            and prompt.stop == response.start
        ):
            combined = self.shared.retain(PrefixView(prompt.values, 0, response.stop))
            return PrefixView(combined.values, 0, len(prompt)), PrefixView(combined.values, len(prompt), len(combined))
        before = self.shared.retain(prompt)
        combined = self.shared.extend(before, response)
        return before, PrefixView(combined.values, len(before), len(combined))

    def pin(self, tokens: Sequence[int]) -> Sequence[int]:
        return self.shared.retain(tokens)
