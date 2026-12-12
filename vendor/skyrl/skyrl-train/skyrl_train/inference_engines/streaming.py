"""Transfer SSE chunks through ordinary actor calls with bounded buffering."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass
from uuid import uuid4

STREAM_BATCH_CHUNKS = 64


@dataclass(frozen=True)
class StreamBatch:
    chunks: tuple[str, ...]
    finished: bool


@dataclass
class _Stream:
    queue: asyncio.Queue[str]
    producer: asyncio.Task[None]


async def _produce(source: AsyncGenerator[str, None], queue: asyncio.Queue[str]) -> None:
    async with aclosing(source):
        async for chunk in source:
            await queue.put(chunk)


class InferenceStreams:
    """Keep producers on the engine loop while callers read bounded batches."""

    def __init__(self) -> None:
        self._streams: dict[str, _Stream] = {}

    def start(self, source: AsyncGenerator[str, None]) -> str:
        stream_id = uuid4().hex
        queue: asyncio.Queue[str] = asyncio.Queue(maxsize=STREAM_BATCH_CHUNKS)
        self._streams[stream_id] = _Stream(queue, asyncio.create_task(_produce(source, queue)))
        return stream_id

    async def read(self, stream_id: str) -> StreamBatch:
        """Wait for chunks; propagate a producer failure after its final chunk."""
        stream = self._streams[stream_id]
        chunks = []
        if stream.queue.empty() and not stream.producer.done():
            pending = asyncio.create_task(stream.queue.get())
            try:
                await asyncio.wait((pending, stream.producer), return_when=asyncio.FIRST_COMPLETED)
                if pending.done():
                    chunks.append(pending.result())
            finally:
                if not pending.done():
                    pending.cancel()
                    try:
                        await pending
                    except asyncio.CancelledError:
                        pass
        while not stream.queue.empty() and len(chunks) < STREAM_BATCH_CHUNKS:
            chunks.append(stream.queue.get_nowait())
        finished = stream.producer.done() and stream.queue.empty()
        if finished:
            if not chunks:
                # Propagate producer errors after delivering preceding chunks.
                stream.producer.result()
            elif stream.producer.cancelled() or stream.producer.exception() is not None:
                finished = False
        return StreamBatch(tuple(chunks), finished)

    async def close(self, stream_id: str) -> None:
        stream = self._streams.pop(stream_id, None)
        if stream is None:
            return
        stream.producer.cancel()
        try:
            await stream.producer
        except asyncio.CancelledError:
            pass

    async def close_all(self) -> None:
        """Close every producer before propagating cleanup failures."""
        results = await asyncio.gather(*(self.close(stream_id) for stream_id in tuple(self._streams)), return_exceptions=True)
        errors = [result for result in results if isinstance(result, Exception)]
        if errors:
            raise ExceptionGroup("Inference stream cleanup failed", errors)
