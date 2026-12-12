# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate a run's archive and read individual attempts at a pinned commit."""

import re
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass

from finestore.commit import read_snapshot_at, validate_archive
from finestore.layout import FORMAT_VERSION, FineStoreLayout, FormatVersionError, HeadMetadata
from finestore.reader import ReadView
from finestore.rl.rollouts import (
    ROLLOUT_ATTEMPTS_TABLE,
    ROLLOUT_CONVERSATIONS_TABLE,
    RolloutAttempt,
    RolloutConversation,
    RolloutRecord,
)
from rigging.filesystem import factory
from rigging.filesystem.storage_path import StoragePath

_MAX_PARENT_READS = 16
_LARGE_SHARD_BYTES = 32 * 1024 * 1024
_CLOUD_BUCKET = re.compile(r"[a-z0-9][a-z0-9._-]+")


@dataclass(frozen=True)
class RolloutCounts:
    generated_tokens: int
    longest_response_tokens: int
    tool_calls: int


def archive_path(value: object) -> StoragePath | None:
    """Parse a GCS or S3 archive root, returning None for unsupported paths."""
    if not isinstance(value, str):
        return None
    if any(char.isspace() or ord(char) < 32 or char in "%?#\\" for char in value) or "::" in value:
        return None
    path = StoragePath(value)
    if (
        path.scheme not in ("gs", "s3")
        or not _CLOUD_BUCKET.fullmatch(path.bucket)
        or not path.segments
        or {".", ".."}.intersection(path.segments)
    ):
        return None
    return path


def _require_archive_member(root: StoragePath, uri: str) -> None:
    path = archive_path(uri)
    if path is None or path == root or str(path) != uri or not path.is_relative_to(root):
        raise ValueError("FineStore reference must be inside the selected archive.")


def open_archive(
    root: StoragePath, *, commit_id: str | None = None, previous: ReadView | None = None
) -> ReadView | None:
    """Pin a snapshot and check that its files belong to the selected archive."""
    layout = FineStoreLayout(str(root))
    head = None
    if commit_id is None:
        try:
            # One GET avoids racing a publication between stat and read.
            fs, path = factory.url_to_fs(layout.head_path)
            head = HeadMetadata.model_validate_json(fs.cat_file(path))
        except FileNotFoundError:
            validate_archive(layout)
            return None
        if head.format_version != FORMAT_VERSION:
            raise FormatVersionError(layout.root, found=head.format_version)
        commit_id = head.commit_id
    manifest_path = layout.manifest_path(commit_id)
    if head is not None and head.manifest_path != manifest_path:
        raise ValueError("FineStore HEAD must reference the manifest for its commit.")
    _require_archive_member(root, manifest_path)
    if previous is not None and previous.root == str(root) and previous.token and previous.token.commit_id == commit_id:
        return previous
    snapshot = read_snapshot_at(layout, commit_id)
    if snapshot.manifest.commit_id != commit_id or (head is not None and snapshot.manifest.sequence != head.sequence):
        raise ValueError("FineStore manifest does not match the selected commit.")
    for table in snapshot.manifest.tables.values():
        _require_archive_member(root, table.metadata_path)
        for shard in table.shards:
            _require_archive_member(root, shard.path)
    return ReadView(layout.root, snapshot)


def before_compaction(view: ReadView, table: str, through: int) -> ReadView | None:
    """Find smaller input shards when compaction mixed a few new rows into a large file."""
    if through < 0 or view.token is None:
        return None
    mixed = [
        shard.commit_sequence
        for shard in view.list_shards(table)
        if shard.size_bytes > _LARGE_SHARD_BYTES
        and shard.min_row_commit is not None
        and shard.min_row_commit <= through < shard.row_commit_upper_bound
    ]
    if not mixed:
        return None
    target = min(mixed) - 1
    if view.token.sequence - target > _MAX_PARENT_READS:
        return None
    layout = FineStoreLayout(view.root)
    root = StoragePath(view.root)
    commit = view.token.commit_id
    try:
        for _ in range(view.token.sequence - target):
            _require_archive_member(root, layout.manifest_path(commit))
            parent = read_snapshot_at(layout, commit).manifest.parent_commit_id
            if not parent:
                return None
            commit = parent
        return open_archive(root, commit_id=commit)
    except FileNotFoundError:
        # A bucket lifecycle rule may have expired the old manifest.
        return None


def read_rollout(view: ReadView, *, attempt_id: str, rollout_id: str) -> RolloutRecord | None:
    """Read one rollout from the given snapshot."""
    attempt = view.point(ROLLOUT_ATTEMPTS_TABLE, attempt_id=attempt_id, rollout_id=rollout_id)
    if attempt is None:
        return None
    where = [("attempt_id", "==", attempt_id), ("rollout_id", "==", rollout_id)]
    with closing(view.iter_rows(ROLLOUT_CONVERSATIONS_TABLE, where=where)) as rows:
        return RolloutRecord(
            RolloutAttempt.model_validate(attempt),
            tuple(RolloutConversation.model_validate(row) for row in rows),
        )


def rollout_counts(conversations: Sequence[RolloutConversation]) -> RolloutCounts:
    """Derive detail counters from the assembled conversations."""
    tokens = longest = calls = 0
    for conversation in conversations:
        for entry in conversation.messages:
            if entry.generation is not None:
                length = len(entry.generation.response_token_ids)
                tokens += length
                longest = max(longest, length)
            if entry.message is not None and entry.message.tool_calls:
                calls += len(entry.message.tool_calls)
    return RolloutCounts(tokens, longest, calls)
