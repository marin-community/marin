# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Record fail-closed Daytona starts where the regional feeder can read them."""

import hashlib
import json
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from logging.handlers import QueueHandler, QueueListener
from queue import SimpleQueue

from botocore.exceptions import BotoCoreError, ClientError
from rigging.filesystem.storage_path import StoragePath

logger = logging.getLogger(__name__)
DISCARD_RUNNER = re.compile(r"Discarding offline Daytona sandbox=(\S+) runner_id=(\S+)")
BUCKET_MS = 30 * 60 * 1000


@dataclass(frozen=True)
class OfflineDiscard:
    timestamp_ms: int
    job_id: str
    sandbox_id: str
    runner_id: str

    def write(self, root: StoragePath) -> None:
        """Publish one idempotent receipt for a discarded sandbox."""
        digest = hashlib.sha256(self.sandbox_id.encode()).hexdigest()
        path = root / str(self.timestamp_ms // BUCKET_MS) / f"{digest}.json"
        path.parent.mkdirs()
        path.write_text(json.dumps(asdict(self)) + "\n")


def read_discards(root: StoragePath, start_ms: int, end_ms: int) -> Iterator[OfflineDiscard]:
    """Read only the regional prefixes overlapping the requested time window."""
    for bucket in range(start_ms // BUCKET_MS, (end_ms - 1) // BUCKET_MS + 1):
        try:
            paths = (root / str(bucket)).ls()
        except FileNotFoundError:
            continue
        for path in paths:
            event = OfflineDiscard(**json.loads(path.read_text()))
            if start_ms <= event.timestamp_ms < end_ms:
                yield event


class _ReceiptWriter(logging.Handler):
    def __init__(self, root: StoragePath, job_id: str):
        super().__init__(level=logging.WARNING)
        self.root = root
        self.job_id = job_id

    def emit(self, record: logging.LogRecord) -> None:
        match = DISCARD_RUNNER.match(record.getMessage())
        if match is None:
            return
        try:
            OfflineDiscard(int(record.created * 1000), self.job_id, match[1], match[2]).write(self.root)
        except (OSError, BotoCoreError, ClientError) as error:
            logger.warning("Could not write offline Daytona discard receipt (%s)", type(error).__name__)


@contextmanager
def record_discards(root: StoragePath, job_id: str) -> Iterator[None]:
    """Export Shellbox discard warnings without blocking the sandbox startup loop."""
    source = logging.getLogger("shellbox.backends.daytona.machine")
    pending = SimpleQueue()
    handler = QueueHandler(pending)
    handler.setLevel(logging.WARNING)
    listener = QueueListener(pending, _ReceiptWriter(root, job_id))
    listener.start()
    source.addHandler(handler)
    try:
        yield
    finally:
        source.removeHandler(handler)
        listener.stop()
