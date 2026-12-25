# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from typing import Any

import httpx
from rigging.timing import ExponentialBackoff, Timer

from marin.inference.http_proxy import forwardable_response_headers
from marin.inference.types import (
    WORKER_HEARTBEAT_SECONDS,
    InferenceRequest,
    InferenceRequestProvider,
    InferenceResponse,
    LeasedInferenceRequest,
    LeasedInferenceResponse,
    RunningModel,
    StreamChunk,
    StreamEnd,
    StreamError,
    StreamStart,
    format_request_ids,
)

logger = logging.getLogger(__name__)

# A brokered worker whose engine KV cache is this full stops pulling new requests, so the broker's
# queue steers the next request to a worker with spare cache instead of stacking it behind a full one.
KV_CACHE_GATE = 0.95
KV_CACHE_RESUME = 0.85
KV_CACHE_PROBE_SECONDS = 5.0
_KV_CACHE_METRIC = re.compile(r"^vllm:kv_cache_usage_perc(?:\{[^}]*\})?\s+([\d.eE+\-]+)\s*$", re.M)


class KvCacheGate:
    """Admission gate that closes a worker's fetch loop while its engine KV cache is nearly full.

    The gate is probed at most once per ``interval`` so it stays off the fetch path; a probe that fails
    or reports no gauge opens the gate, because a diagnostic problem must never starve the fleet.
    """

    def __init__(
        self,
        probe: Callable[[], str],
        *,
        gate: float = KV_CACHE_GATE,
        resume: float = KV_CACHE_RESUME,
        interval: float = KV_CACHE_PROBE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not 0 < resume < gate <= 1:
            raise ValueError("KV gate needs 0 < resume < gate <= 1")
        self._probe = probe
        self._gate = gate
        self._resume = resume
        self._interval = interval
        self._clock = clock
        self._sampled_at = float("-inf")
        self._closed = False

    def admits(self) -> bool:
        """Whether the worker may fetch another request now."""
        now = self._clock()
        if now - self._sampled_at < self._interval:
            return not self._closed
        self._sampled_at = now
        try:
            metrics = self._probe()
        except (httpx.HTTPError, OSError, ValueError):
            self._closed = False
            return True
        values = [float(value) for value in _KV_CACHE_METRIC.findall(metrics)]
        if not values:
            self._closed = False
            return True
        usage = max(values)
        if usage >= self._gate:
            self._closed = True
        elif usage <= self._resume:
            self._closed = False
        return not self._closed


def _engine_metrics(upstream: RunningModel) -> str:
    """The worker's own engine metrics, for the KV-cache admission gate."""
    response = httpx.get(upstream.endpoint.server_url("metrics"), timeout=KV_CACHE_PROBE_SECONDS)
    response.raise_for_status()
    return response.text


class InferenceWorker:
    """Poll brokered requests and forward them to an OpenAI-compatible endpoint."""

    def __init__(
        self,
        *,
        broker: InferenceRequestProvider,
        upstream: RunningModel,
        request_timeout_seconds: float,
        worker_id: str,
    ) -> None:
        self._broker = broker
        self._upstream = upstream
        self._request_timeout_seconds = request_timeout_seconds
        self._worker_id = worker_id

    def run_forever(
        self,
        *,
        max_in_flight: int,
        stop_event: threading.Event | None = None,
        backoff: ExponentialBackoff | None = None,
    ) -> None:
        if max_in_flight < 1:
            raise ValueError("max_in_flight must be at least 1")
        if stop_event is None:
            stop_event = threading.Event()
        backoff = ExponentialBackoff() if backoff is None else backoff.copy()
        in_flight: set[Future[LeasedInferenceResponse | None]] = set()
        heartbeat = Timer()
        heartbeat_at = -WORKER_HEARTBEAT_SECONDS
        kv_gate = KvCacheGate(lambda: _engine_metrics(self._upstream))
        logger.info(
            "InferenceWorker starting upstream=%s model=%s max_in_flight=%d timeout_seconds=%.1f",
            self._upstream.endpoint.base_url,
            self._upstream.endpoint.model,
            max_in_flight,
            self._request_timeout_seconds,
        )
        try:
            with (
                httpx.Client(timeout=self._request_timeout_seconds) as client,
                ThreadPoolExecutor(max_workers=max_in_flight, thread_name_prefix="inference-worker-request") as pool,
            ):
                while not stop_event.is_set():
                    if heartbeat.elapsed_seconds() - heartbeat_at >= WORKER_HEARTBEAT_SECONDS:
                        self._broker.heartbeat(self._worker_id)
                        heartbeat_at = heartbeat.elapsed_seconds()
                    available_slots = max_in_flight - len(in_flight)
                    admitted = available_slots > 0 and kv_gate.admits()
                    if admitted:
                        # `max_in_flight` counts individual HTTP requests; vLLM does its own continuous batching.
                        leased_requests = self._broker.fetch_requests(max_items=available_slots)
                        for leased_request in leased_requests:
                            in_flight.add(pool.submit(self._forward_one, client, leased_request))
                        if leased_requests:
                            logger.info(
                                "InferenceWorker fetched requests count=%d in_flight=%d/%d request_ids=%s",
                                len(leased_requests),
                                len(in_flight),
                                max_in_flight,
                                format_request_ids(
                                    [leased_request.request.request_id for leased_request in leased_requests]
                                ),
                            )
                            backoff.reset()

                    if not in_flight:
                        # A gated worker revisits its KV cache sooner than an idle one revisits the broker.
                        wake = KV_CACHE_PROBE_SECONDS if available_slots and not admitted else WORKER_HEARTBEAT_SECONDS
                        stop_event.wait(min(wake, backoff.next_interval()))
                        continue

                    done, _ = wait(
                        in_flight,
                        timeout=min(WORKER_HEARTBEAT_SECONDS, backoff.next_interval()),
                        return_when=FIRST_COMPLETED,
                    )
                    in_flight.difference_update(done)
                    if done:
                        responses = [response for future in done if (response := future.result()) is not None]
                        self._broker.submit_responses(responses)
                        logger.info(
                            "InferenceWorker submitted responses count=%d in_flight=%d/%d statuses=%s request_ids=%s",
                            len(responses),
                            len(in_flight),
                            max_in_flight,
                            dict(Counter(response.response.status_code for response in responses)),
                            format_request_ids([response.response.request_id for response in responses]),
                        )
                        backoff.reset()
        finally:
            logger.info("InferenceWorker stopping in_flight=%d", len(in_flight))

    def _forward_one(
        self, client: httpx.Client, leased_request: LeasedInferenceRequest
    ) -> LeasedInferenceResponse | None:
        request = leased_request.request
        if request.path.startswith("/v1/"):
            url = self._upstream.endpoint.url(request.path.removeprefix("/v1/"))
        else:
            url = self._upstream.endpoint.server_url(request.path)
        if request.streaming:
            self._stream(client, leased_request, url)
            return None
        try:
            response = self._send(client, request, url)
            inference_response = _response_from_upstream(request, response)
        except Exception as exc:
            inference_response = _response_from_exception(request, exc, timeout_seconds=self._request_timeout_seconds)
        return LeasedInferenceResponse(lease_id=leased_request.lease_id, response=inference_response)

    def _stream(self, client: httpx.Client, leased: LeasedInferenceRequest, url: str) -> None:
        request = leased.request
        sequence = 0
        try:
            if request.query_string:
                url = f"{url}?{request.query_string}"
            with client.stream(request.method, url, content=request.payload, headers=dict(request.headers)) as response:
                start = StreamStart(
                    request.request_id,
                    leased.lease_id,
                    sequence,
                    response.status_code,
                    tuple(forwardable_response_headers(response.headers).items()),
                )
                if not self._broker.submit_stream_event(start):
                    return
                sequence += 1
                for payload in response.iter_raw():
                    if not self._broker.submit_stream_event(
                        StreamChunk(request.request_id, leased.lease_id, sequence, payload)
                    ):
                        return
                    sequence += 1
                self._broker.submit_stream_event(StreamEnd(request.request_id, leased.lease_id, sequence))
        except Exception as error:
            if sequence == 0:
                self._broker.submit_responses(
                    [
                        LeasedInferenceResponse(
                            leased.lease_id,
                            _response_from_exception(request, error, timeout_seconds=self._request_timeout_seconds),
                        )
                    ]
                )
            else:
                self._broker.submit_stream_event(StreamError(request.request_id, leased.lease_id, sequence, str(error)))

    def _send(self, client: httpx.Client, request: InferenceRequest, url: str) -> httpx.Response:
        method = request.method.upper()
        if method not in {"GET", "POST", "OPTIONS"}:
            return httpx.Response(
                status_code=405,
                json={"error": f"unsupported brokered request method {request.method!r}"},
                request=httpx.Request(method, url),
            )
        if request.query_string:
            url = f"{url}?{request.query_string}"
        return client.request(
            method,
            url,
            content=request.payload,
            headers=dict(request.headers),
        )


@contextmanager
def run_inference_worker(
    worker: InferenceWorker,
    *,
    max_in_flight: int,
    backoff: ExponentialBackoff | None = None,
) -> Iterator[None]:
    stop_event = threading.Event()
    thread = threading.Thread(
        target=lambda: worker.run_forever(stop_event=stop_event, max_in_flight=max_in_flight, backoff=backoff),
        name="inference-worker",
    )
    logger.info("Starting InferenceWorker thread max_in_flight=%d", max_in_flight)
    thread.start()
    try:
        yield
    finally:
        logger.info("Stopping InferenceWorker thread")
        stop_event.set()
        thread.join()


def _response_from_upstream(request: InferenceRequest, response: httpx.Response) -> InferenceResponse:
    return InferenceResponse(
        request_id=request.request_id,
        status_code=response.status_code,
        payload=response.content,
        headers=tuple(
            (key, value)
            for key, value in forwardable_response_headers(response.headers).items()
            if key.lower() != "content-encoding"
        ),
    )


def _response_from_exception(
    request: InferenceRequest,
    exc: Exception,
    *,
    timeout_seconds: float,
) -> InferenceResponse:
    if isinstance(exc, httpx.TimeoutException):
        return _inference_error_response(
            request,
            504,
            "timed out forwarding request to upstream endpoint",
            detail=f"timeout_seconds={timeout_seconds:.1f}",
        )
    if isinstance(exc, httpx.HTTPError):
        return _inference_error_response(
            request, 502, "failed forwarding request to upstream endpoint", detail=repr(exc)
        )
    return _inference_error_response(
        request,
        502,
        "unexpected worker failure while forwarding request to upstream endpoint",
        detail=repr(exc),
        exc_info=True,
    )


def _inference_error_response(
    request: InferenceRequest,
    status_code: int,
    message: str,
    *,
    detail: str | None = None,
    exc_info: bool = False,
) -> InferenceResponse:
    logger.warning(
        "InferenceWorker returning error response request_id=%s method=%s path=%s status_code=%d error=%s detail=%s",
        request.request_id,
        request.method,
        request.path,
        status_code,
        message,
        detail or "-",
        exc_info=exc_info,
    )
    error: dict[str, Any] = {"message": message}
    payload: dict[str, Any] = {"error": error}
    return InferenceResponse(
        request_id=request.request_id,
        status_code=status_code,
        payload=json.dumps(payload).encode(),
        headers=(("content-type", "application/json"),),
    )
