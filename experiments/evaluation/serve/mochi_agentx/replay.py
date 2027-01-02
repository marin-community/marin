# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay the frozen AgentX turn budgets and measure time to the last reply."""

import asyncio
import gzip
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field

import httpx
from rigging.filesystem.storage_path import StoragePath

logger = logging.getLogger(__name__)
_MAX_ATTEMPTS = 3
_ERROR_DETAIL_LIMIT = 400
_RETRYABLE_STATUS = frozenset({408, 429, 502, 503, 504})
_RETRYABLE_TRANSPORT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadError)


@dataclass(frozen=True)
class Turn:
    ids: list[int]
    output_tokens: int
    delay_ms: float


@dataclass(frozen=True)
class Session:
    name: str
    turns: list[Turn]


@dataclass(frozen=True)
class Cohort:
    sha256: str
    sessions: list[Session]

    @classmethod
    def load(cls, path: StoragePath, expected_sha256: str) -> "Cohort":
        """Read the frozen cohort and verify its uncompressed content hash."""
        with path.open("rb") as source:
            data = gzip.decompress(source.read())
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"Mochi cohort digest {digest} differs from {expected_sha256}")
        sessions = [
            Session(row["id"], [Turn(turn["ids"], turn["output_tokens"], turn["delay_ms"]) for turn in row["turns"]])
            for row in json.loads(data)["sessions"]
        ]
        return cls(digest, sessions)


@dataclass(frozen=True)
class RequestResult:
    session: str
    turn: int
    replica: int
    rank: int
    sent_seconds: float
    completed_seconds: float
    ttft_seconds: float | None
    input_tokens: int
    output_tokens: int
    retried: list[str]


@dataclass(frozen=True)
class FailedRequest:
    session: str
    turn: int
    error: str
    retried: list[str]


@dataclass
class ReplayResult:
    cohort_sha256: str
    sessions: list[str]
    expected_turns: int
    expected_output_tokens: int
    requests: list[RequestResult] = field(default_factory=list)
    failed_requests: list[FailedRequest] = field(default_factory=list)

    @property
    def makespan_seconds(self) -> float:
        return max((request.completed_seconds for request in self.requests), default=0.0)

    def validate(self) -> None:
        """Require exact turn and output-token totals with no failed requests."""
        completed_tokens = sum(request.output_tokens for request in self.requests)
        if self.failed_requests or len(self.requests) != self.expected_turns:
            raise RuntimeError(f"Mochi replay completed {len(self.requests)}/{self.expected_turns} turns")
        if completed_tokens != self.expected_output_tokens:
            raise RuntimeError(f"Mochi replay completed {completed_tokens}/{self.expected_output_tokens} output tokens")


class RequestFailure(Exception):
    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable
        self.retried: list[str] = []


async def _completion(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    body: bytes,
    turn: Turn,
) -> float | None:
    """Return the monotonic timestamp of the first text chunk, if any."""
    first_token = None
    usage = None
    done = False
    try:
        async with client.stream("POST", url, headers=headers, content=body) as response:
            if response.is_error:
                detail = (await response.aread()).decode(errors="replace")[:_ERROR_DETAIL_LIMIT]
                raise RequestFailure(
                    f"HTTP {response.status_code}: {detail}", retryable=response.status_code in _RETRYABLE_STATUS
                )
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    done = True
                    break
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError as exc:
                    raise RequestFailure("Invalid completion event JSON") from exc
                if "error" in event:
                    raise RequestFailure(str(event["error"])[:_ERROR_DETAIL_LIMIT])
                if event.get("usage"):
                    usage = event["usage"]
                if first_token is None and any(choice.get("text") for choice in event.get("choices", ())):
                    first_token = time.monotonic()
    except httpx.TransportError as exc:
        retryable = first_token is None and isinstance(exc, _RETRYABLE_TRANSPORT)
        raise RequestFailure(f"{type(exc).__name__}: {exc}", retryable=retryable) from exc

    if not done or usage is None:
        raise RequestFailure("Incomplete completion stream")
    actual = (usage["prompt_tokens"], usage["completion_tokens"])
    expected = (len(turn.ids), turn.output_tokens)
    if actual != expected:
        raise RequestFailure(f"Token counts {actual} differ from the requested {expected}")
    return first_token


async def _completion_with_retries(
    client: httpx.AsyncClient, url: str, headers: dict[str, str], body: bytes, turn: Turn
) -> tuple[float | None, list[str]]:
    errors = []
    while True:
        try:
            return await _completion(client, url, headers, body, turn), errors
        except RequestFailure as exc:
            if not exc.retryable or len(errors) + 1 == _MAX_ATTEMPTS:
                exc.retried = errors
                raise
            errors.append(str(exc))
            await asyncio.sleep(0.25 * (2 ** (len(errors) - 1)))


async def replay(
    cohort: Cohort, endpoints: list[str], ranks_per_replica: int, model: str, client: httpx.AsyncClient
) -> ReplayResult:
    """Run sessions in source order and return partial results when requests fail.

    Call ``ReplayResult.validate()`` before using the measured makespan.
    """
    result = ReplayResult(
        cohort.sha256,
        [session.name for session in cohort.sessions],
        sum(len(session.turns) for session in cohort.sessions),
        sum(turn.output_tokens for session in cohort.sessions for turn in session.turns),
    )
    # Serialize fixed prompts before starting the rollout timer.
    prepared_sessions = [
        (
            session,
            [
                json.dumps(
                    {
                        "model": model,
                        "prompt": turn.ids,
                        "max_tokens": turn.output_tokens,
                        "min_tokens": turn.output_tokens,
                        "temperature": 0.7,
                        "top_p": 1.0,
                        "seed": 42,
                        "ignore_eos": True,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                    separators=(",", ":"),
                ).encode()
                for turn in session.turns
            ],
        )
        for session in cohort.sessions
    ]
    started = time.monotonic()

    async def run_session(session: Session, prepared: list[bytes], replica: int, rank: int) -> None:
        url = f"{endpoints[replica]}/v1/completions"
        headers = {"X-Session-ID": session.name, "X-Data-Parallel-Rank": str(rank), "Content-Type": "application/json"}
        for step, (turn, body) in enumerate(zip(session.turns, prepared, strict=True)):
            if turn.delay_ms:
                await asyncio.sleep(turn.delay_ms / 1000)
            request_headers = headers | {"X-Request-ID": f"mochi-{session.name}-{step}"}
            sent = time.monotonic()
            try:
                first_token, errors = await _completion_with_retries(client, url, request_headers, body, turn)
            except RequestFailure as exc:
                result.failed_requests.append(FailedRequest(session.name, step, str(exc), exc.retried))
                logger.error("Mochi request %s/%d failed: %s", session.name, step, exc)
                return
            result.requests.append(
                RequestResult(
                    session.name,
                    step,
                    replica,
                    rank,
                    sent - started,
                    time.monotonic() - started,
                    first_token - sent if first_token is not None else None,
                    len(turn.ids),
                    turn.output_tokens,
                    errors,
                )
            )
            if len(result.requests) % 40 == 0:
                logger.info("Mochi completed %d/%d turns", len(result.requests), result.expected_turns)

    async with asyncio.TaskGroup() as group:
        for ordinal, (session, prepared) in enumerate(prepared_sessions):
            rank, replica = divmod(ordinal, len(endpoints))
            group.create_task(run_session(session, prepared, replica, rank % ranks_per_replica))
    return result
