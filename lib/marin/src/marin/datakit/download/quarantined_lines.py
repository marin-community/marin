# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Source rows a conversion quarantines at an exact line in a pinned revision.

A pinned export occasionally holds one truncated line that is not JSON, and the source's
conversion skips that line instead of failing the whole pass. Registration measures the
same download, so it applies the same rule. A line number only means something for the
bytes of the revision it was found in, so the repository, revision and file path are
part of the key.
"""

from collections.abc import Iterator, Mapping
from types import MappingProxyType

import msgspec
from zephyr import counters
from zephyr.readers import open_file

QUARANTINED_JSONL_LINES: Mapping[tuple[str, str, str], frozenset[int]] = MappingProxyType(
    {
        # Truncated mid-object at byte 10378, so no field of the row survives.
        (
            "nvidia/Nemotron-SFT-Agentic-v2",
            "49e79a3be5ab8cf7511a12958b95cfd6408cd8db",
            "data/tool_calling.jsonl",
        ): frozenset({1095}),
    }
)
"""Line numbers each pinned download holds that cannot be decoded, keyed by revision and path."""

QUARANTINE_COUNTER = "datakit/quarantined_source_line"


def quarantined_jsonl_lines(repository: str, revision: str, path: str) -> frozenset[int]:
    """The lines of one pinned download file that the source's conversion skips."""
    return QUARANTINED_JSONL_LINES.get((repository, revision, path), frozenset())


def load_jsonl_rows(source: str, skipped_lines: frozenset[int] = frozenset()) -> Iterator[dict]:
    """Load a JSONL file, skipping only the quarantined lines of its pinned revision."""
    decoder = msgspec.json.Decoder()
    with open_file(source, "rt") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line_number in skipped_lines:
                counters.pipeline.update_counter(QUARANTINE_COUNTER, 1)
                continue
            line = line.strip()
            if not line:
                continue
            record = decoder.decode(line)
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} in {source} must be a JSON object")
            counters.pipeline.update_counter(counters.RECORDS_IN, 1)
            yield record
