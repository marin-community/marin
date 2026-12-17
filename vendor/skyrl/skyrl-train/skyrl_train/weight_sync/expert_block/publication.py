"""Keep generation paused until an in-place expert-block update is safe to serve."""

import asyncio
from contextlib import contextmanager
from enum import Enum, auto

from skyrl_train.utils.logging_utils import log_exception_as_text


async def gather_rank_transfers(method: str, *calls):
    """Log each RPC failure while other ranks may still be blocked in a collective."""

    async def transfer(index, call):
        try:
            return await call
        except Exception as exc:
            log_exception_as_text(f"Expert-block {method} failed on participant {index}", exc)
            raise

    return await gather_transfers(*(transfer(i, call) for i, call in enumerate(calls)))


async def gather_transfers(*calls):
    """Drain sibling transfers before allowing a repair.

    If a blocked collective outlasts the sync deadline, cancellation leaves
    generation paused until restart because remote writes may still be in flight.
    """
    results = await asyncio.gather(*calls, return_exceptions=True)
    failures = [result for result in results if isinstance(result, BaseException)]
    if failures:
        # Never hide a cancellation behind an earlier rank's ordinary error.
        raise next((exc for exc in failures if isinstance(exc, asyncio.CancelledError)), failures[0])
    return results


class _State(Enum):
    READY = auto()
    ACTIVE = auto()
    NEEDS_REPLAY = auto()
    NEEDS_INSTALL = auto()
    CANCELLED = auto()


class ExpertBlockPublication:
    """Own publication state on the client, across group teardown and recreation."""

    def __init__(self, *, verify: bool):
        self._verify = verify
        self._state = _State.READY
        self._version: int | None = None

    def require_idle(self) -> None:
        """Exclude concurrent transfers and group destruction until every worker has returned."""
        if self._state in (_State.ACTIVE, _State.CANCELLED):
            raise RuntimeError("Expert-block transfers may still be in flight")

    @contextmanager
    def _transfer(self, success: _State):
        self.require_idle()
        self._state = _State.ACTIVE
        try:
            yield
        except asyncio.CancelledError:
            # Cancelling a Ray awaitable does not fence its remote worker.
            self._state = _State.CANCELLED
            raise
        except BaseException:
            self._state = _State.NEEDS_INSTALL
            raise
        self._state = success

    @contextmanager
    def install(self, version: int):
        # A failed update always requires full replay, even on a run which
        # normally skips verification.
        replay = self._verify or self._state != _State.READY
        with self._transfer(_State.NEEDS_REPLAY if replay else _State.READY):
            yield
            self._version = version

    @contextmanager
    def verify(self, version: int):
        if self._state == _State.NEEDS_INSTALL:
            raise RuntimeError("Failed expert-block publication requires a full reinstall before replay")
        # The benchmark also verifies the initial export before the first install.
        if self._state == _State.NEEDS_REPLAY and version != self._version:
            raise RuntimeError(f"Expected replay of installed version {self._version}, got {version}")
        with self._transfer(_State.READY):
            yield

    @contextmanager
    def resuming(self):
        """Block new transfers until all schedulers have finished resuming."""
        if self._state != _State.READY:
            raise RuntimeError("Cannot resume generation with an incomplete expert-block publication")
        self._state = _State.ACTIVE
        try:
            yield
        finally:
            self._state = _State.READY
