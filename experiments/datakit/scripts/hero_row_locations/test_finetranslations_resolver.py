# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import httpx
import pytest
from huggingface_hub.utils import HfHubHTTPError

from experiments.datakit.scripts.hero_row_locations.finetranslations_resolver import ScheduledResolver


def test_common_resolver_phase_falls_between_finetranslations_slots():
    finetranslations = [ScheduledResolver(rank, 96).slot for rank in range(96)]
    common = [ScheduledResolver(rank, 48, phase_seconds=0.3125).slot for rank in range(48)]
    assert all(finetranslations[2 * rank] < slot < finetranslations[2 * rank + 1] for rank, slot in enumerate(common))


def test_resolver_waits_for_server_window_before_retry_and_staggers_rank_slots():
    now = 100.0
    calls = []

    def clock():
        return now

    def wait(seconds):
        nonlocal now
        now += seconds

    def resolve():
        calls.append(now)
        if len(calls) == 1:
            response = httpx.Response(
                429,
                headers={"RateLimit": '"resolvers";r=0;t=211', "Retry-After": "33"},
                request=httpx.Request("HEAD", "https://example.invalid/resolve/file"),
            )
            raise HfHubHTTPError("resolver cooling down", response=response)
        return "https://example.invalid/signed"

    resolver = ScheduledResolver(1, 8, clock=clock, wait=wait)
    assert resolver.resolve(resolve, 7) == "https://example.invalid/signed"
    assert calls == [127.5, 367.5]
    assert resolver.requests == 2 and resolver.throttles == 1


def test_resolver_propagates_auth_denial_and_bounds_repeated_throttles():
    now = 100.0

    def clock():
        return now

    def wait(seconds):
        nonlocal now
        now += seconds

    def reject(status):
        response = httpx.Response(
            status,
            headers={"Retry-After": "60"},
            request=httpx.Request("HEAD", "https://example.invalid/resolve/file"),
        )
        raise HfHubHTTPError("resolver rejected", response=response)

    resolver = ScheduledResolver(0, 8, clock=clock, wait=wait)
    with pytest.raises(HfHubHTTPError, match="resolver rejected"):
        resolver.resolve(lambda: reject(403), 7)
    assert resolver.requests == 1

    with pytest.raises(RuntimeError, match="cooldown budget exhausted for file 7"):
        resolver.resolve(lambda: reject(429), 7)
    assert resolver.requests == 4 and resolver.throttles == 3
