# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Schedule FineTranslations provider lookups before opening any signed body."""

import logging
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from math import ceil
from time import sleep, time

from huggingface_hub.utils import HfHubHTTPError

from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import require

LOG = logging.getLogger(__name__)
RESOLVER_PERIOD = 60
MAX_ATTEMPTS = 3
MAX_RETRY_AFTER = 300
RESET = re.compile(r'(?:^|,)\s*"resolvers"\s*;[^,]*\bt\s*=\s*(\d+)')


def resolver_delay(headers, now: float) -> float:
    """Honor either documented resolver reset header or the HTTP Retry-After value."""
    delays = []
    header = headers.get("Retry-After", "").strip()
    if header.isdecimal():
        delays.append(float(header))
    elif header:
        try:
            parsed = parsedate_to_datetime(header)
        except (TypeError, ValueError):
            parsed = None
        if parsed is not None and parsed.tzinfo is not None:
            delays.append((parsed - datetime.fromtimestamp(now, UTC)).total_seconds())
    reset = RESET.search(headers.get("RateLimit", ""))
    if reset:
        delays.append(float(reset[1]))
    delay = max([1.0, *delays]) if delays else MAX_RETRY_AFTER
    require(delay <= MAX_RETRY_AFTER, "Provider-requested resolver cooldown exceeds the planned retry window")
    return delay


class ScheduledResolver:
    """Limit each rank to its own slot in a shared minute-long request schedule."""

    def __init__(self, rank: int, count: int, *, phase_seconds: float = 0.0, clock=time, wait=sleep):
        require(0 <= rank < count <= 96, "FineTranslations resolver rank is outside its shared schedule")
        slot_spacing = RESOLVER_PERIOD / count
        require(0 <= phase_seconds < slot_spacing, "Provider resolver phase is outside its rank slot")
        self.slot = slot_spacing * rank + phase_seconds
        self.clock = clock
        self.wait = wait
        self.next_slot = 0.0
        self.requests = 0
        self.throttles = 0
        self.wait_seconds = 0.0

    def resolve(self, resolve_location, file_index: int) -> str:
        """Retry only an HTTP 429 before any original file body has started."""
        earliest = self.next_slot
        for attempt in range(MAX_ATTEMPTS):
            now = self.clock()
            cycle = ceil((max(now, earliest) - self.slot) / RESOLVER_PERIOD)
            scheduled = cycle * RESOLVER_PERIOD + self.slot
            delay = max(0.0, scheduled - now)
            if delay:
                self.wait(delay)
                self.wait_seconds += delay
            self.next_slot = scheduled + RESOLVER_PERIOD
            self.requests += 1
            try:
                return resolve_location()
            except HfHubHTTPError as error:
                if error.response.status_code != 429:
                    raise
                self.throttles += 1
                if attempt == MAX_ATTEMPTS - 1:
                    raise RuntimeError(
                        f"FineTranslations resolver cooldown budget exhausted for file {file_index}"
                    ) from None
                now = self.clock()
                cooldown = resolver_delay(error.response.headers, now)
                earliest = max(self.next_slot, now + cooldown)
                LOG.warning("FineTranslations original file %d resolver requested %.1fs cooldown", file_index, cooldown)
        raise AssertionError("Unreachable resolver retry exit")
