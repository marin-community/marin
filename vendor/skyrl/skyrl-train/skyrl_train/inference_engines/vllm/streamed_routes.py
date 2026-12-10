"""Carry prediction-position routes from engine steps to exact-token chat chunks."""

import json
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from skyrl_train.inference_engines.vllm.route_capture import response_routes
from skyrl_train.inference_engines.base import RESPONSE_ROUTES_KEY
from skyrl_train.trajectory_runners.routed_experts import encode_routed_experts


@dataclass
class _RequestRoutes:
    pending: deque[np.ndarray] = field(default_factory=deque)
    error: ValueError | None = None


class StreamedExpertRoutes:
    """Retain only active streams' response routes until their SSE chunks consume them."""

    def __init__(self):
        self.requests: dict[str, _RequestRoutes] = {}

    @contextmanager
    def capture(self, request_id: str):
        if request_id in self.requests:
            raise ValueError(f"Router capture already owns request {request_id}")
        self.requests[request_id] = _RequestRoutes()
        try:
            yield
        finally:
            del self.requests[request_id]

    def observe(self, request_id: str, captured: np.ndarray | None, token_count: int) -> None:
        state = self.requests.get(request_id)
        if state is None or not token_count:
            return
        # Surface a capture failure at this request's stream, rather than throwing
        # from vLLM's shared output-processor loop and disrupting other requests.
        try:
            rows = response_routes(captured, token_count)
            if rows is None:
                raise ValueError("Streamed model tokens are missing captured routed experts")
        except ValueError as error:
            state.error = error
            return
        state.pending.append(rows)

    def take(self, request_id: str, count: int) -> np.ndarray:
        state = self.requests[request_id]
        if state.error is not None:
            raise state.error
        pieces = []
        remaining = count
        while remaining and state.pending:
            rows = state.pending.popleft()
            used = min(remaining, len(rows))
            pieces.append(rows[:used])
            if used < len(rows):
                state.pending.appendleft(rows[used:])
            remaining -= used
        if remaining:
            raise ValueError(f"Stream {request_id} returned {count} tokens without their captured routed experts")
        return np.concatenate(pieces, axis=0)

    def attach(self, chunk: str) -> str:
        if not chunk.startswith("data: ") or chunk[6:].strip() == "[DONE]":
            return chunk
        data = json.loads(chunk[6:])
        for choice in data.get("choices", []):
            ids = choice.get("token_ids") or []
            if not ids:
                continue
            if choice["index"] != 0:
                raise ValueError("Streamed router replay requires one completion per request")
            choice[RESPONSE_ROUTES_KEY] = encode_routed_experts(self.take(data["id"], len(ids)))
        return f"data: {json.dumps(data)}\n\n"
