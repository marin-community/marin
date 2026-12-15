# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Estimate an older rolling buffer from attempt metadata and trainer decisions."""

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import pyarrow.compute as pc
import pyarrow.parquet as pq
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE
from rigging.filesystem import factory
from rigging.filesystem.cluster_config import data_buckets

from . import archive, rollouts

PAGE_SIZE = 2048
STARTUP_MS = 2 * 60 * 60 * 1000
OVERLAP_MS = 120_000
SETTINGS_LIMIT = 256
HISTORY_LIMIT = 100_000
_MAX_PANEL_ROWS = 2_000_000
_MAX_ATTEMPT_BYTES = 128 * 1024 * 1024
_COLUMNS = (
    "phase",
    "native_uid",
    "group_id",
    "input_row",
    "policy_step",
    "repetition_index",
    "retry_index",
    "finished_at_ms",
)
_PANEL = re.compile(r"/marin/rl-data/task-selection/([a-zA-Z0-9_-]+)/[0-9]+(?:\.[0-9]+)*/train\.parquet")


@dataclass(frozen=True)
class Settings:
    quotas: dict[str, int]
    samples: int
    limit: int


def settings(lines: list[str]) -> Settings | None:
    """Accept a single rolling recipe only when its quotas account for the entire batch."""
    if len(lines) >= SETTINGS_LIMIT or lines.count("    batch_policy: rolling") != 1:
        return None
    header = "    groups_per_family:"
    if lines.count(header) != 1:
        return None
    quotas = {}
    for line in lines[lines.index(header) + 1 :]:
        if not line.startswith("      "):
            break
        family, count = line.strip().split(": ")
        quotas[family] = int(count)
    values = {}
    for line in lines:
        if line.startswith(("  train_batch_size:", "  n_samples_per_prompt:", "    max_staleness_steps:")):
            key, value = line.strip().split(": ")
            if key in values:
                return None
            values[key] = int(value)
    if not quotas or min(quotas.values()) <= 0 or sum(quotas.values()) != values.get("train_batch_size"):
        return None
    if not values.get("n_samples_per_prompt") or "max_staleness_steps" not in values:
        return None
    return Settings(quotas, values["n_samples_per_prompt"], values["max_staleness_steps"])


def panel_families(uri: str) -> list[str]:
    """Project only family labels from a versioned training panel in a Marin bucket."""
    path = archive.archive_path(uri)
    if path is None or path.bucket not in data_buckets() or not _PANEL.fullmatch("/" + "/".join(path.segments)):
        return []
    fs, key = factory.url_to_fs(uri)
    with fs.open(key, "rb", cache_type="none") as source, pq.ParquetFile(source) as panel:
        if panel.metadata.num_rows > _MAX_PANEL_ROWS or "family" not in panel.schema.names:
            return []
        return panel.read(columns=["family"], use_threads=False)["family"].to_pylist()


@dataclass(frozen=True)
class Group:
    uid: str
    policy: int
    family: str
    finished: int


def completed(rows: list[dict], labels: list[str], config: Settings) -> tuple[list[Group], int]:
    """Count each repetition once, at its final retry. Exclude partial groups."""
    groups: dict[str, dict[int, dict]] = defaultdict(dict)
    for row in rows:
        samples = groups[row["group_id"]]
        index = row["repetition_index"]
        if index not in samples or row["retry_index"] > samples[index]["retry_index"]:
            samples[index] = row
    result = []
    for samples in groups.values():
        if len(samples) != config.samples or min(samples) != 0 or max(samples) != config.samples - 1:
            continue
        keys = {(r["native_uid"], r["policy_step"], r["input_row"]["index"]) for r in samples.values()}
        if len(keys) != 1:
            continue
        uid, policy, index = keys.pop()
        if policy is None or not 0 <= index < len(labels) or labels[index] not in config.quotas:
            continue
        result.append(Group(uid, policy, labels[index], max(r["finished_at_ms"] for r in samples.values())))
    return sorted(result, key=lambda g: g.finished), len(groups) - len(result)


def replay(groups: list[Group], config: Settings, records: list[dict]) -> dict[str, Any]:
    """Prefer the trainer's batch IDs. Estimate missing assignments in family completion order."""
    waits = {}
    decisions = {}
    for row in records:
        attributes = json.loads(row["attributes_json"])
        body = json.loads(row["body_json"])
        if row["name"] == "async_phase_window":
            step = int(attributes["step"])
            if step in waits:
                return {"unavailable": "The run has repeated training steps."}
            waits[step] = [body["started_unix_ms"], body["finished_unix_ms"]]
        else:
            key = body["uid"], body["rollout_policy_step"]
            # A repeated uid at the same policy has no unambiguous archive join.
            decisions[key] = (attributes["disposition"], body["batch_id"]) if key not in decisions else None
    if not waits or sorted(waits) != list(range(1, len(waits) + 1)):
        return {"unavailable": "A continuous history of trainer waits from step 1 is unavailable."}

    counts = Counter()
    events = []
    stale = []
    estimated = 0
    missing = 0
    occurrences = Counter((g.uid, g.policy) for g in groups)
    pending = []
    for group in groups:
        key = group.uid, group.policy
        if occurrences[key] != 1:
            missing += 1
            continue
        if key not in decisions:
            pending.append(group)
            continue
        decision = decisions[key]
        if decision is None:
            missing += 1
            continue
        outcome, batch = decision
        if outcome == "stale":
            stale.append(group.finished)
        if outcome == "consumed":
            counts[group.family, batch] += 1
            events.append((group.finished, group.family, group.policy, batch))

    # Reserve recorded assignments before filling gaps in completion order.
    next_batch = dict.fromkeys(config.quotas, 1)
    for group in pending:
        family = group.family
        batch = max(next_batch[family], group.policy)
        while counts[family, batch] >= config.quotas[family] or (batch in waits and group.finished > waits[batch][1]):
            batch += 1
        next_batch[family] = batch
        if batch - group.policy > config.limit:
            missing += 1
            continue
        estimated += 1
        counts[family, batch] += 1
        events.append((group.finished, family, group.policy, batch))

    if not events:
        return {"unavailable": "No complete groups match the training panel and quotas."}
    return {
        "quotas": config.quotas,
        "limit": config.limit,
        "waits": waits,
        "events": sorted(events),
        "estimated": estimated,
        "missing": missing,
        "stale": stale,
    }


class ArchiveReplay(rollouts.ArchiveTables):
    """Keep attempt metadata and the small trainer log tail across archive commits."""

    def __init__(
        self,
        view: ReadView,
        attempt: str,
        config: Settings,
        records: list[dict],
        through: int,
        previous: "ArchiveReplay | None",
    ):
        self.revision = uuid4().hex
        self.view = view
        assert view.token is not None
        self.commit_id = view.token.commit_id
        self.config = config
        self.through = through
        self.records = {(row["timestamp_ms"], row["seq"]): row for row in records}
        if previous:
            self.records = {**previous.records, **self.records}
        self.result = {"unavailable": "The archive has no matching training panel."}
        self.tables = {ROLLOUT_ATTEMPTS_TABLE: None}
        self.labels = []
        self.uri = None
        table = ROLLOUT_ATTEMPTS_TABLE
        if sum(s.size_bytes for s in view.list_shards(table)) > _MAX_ATTEMPT_BYTES or len(self.records) >= HISTORY_LIMIT:
            self.result = {"unavailable": "This run exceeds the archive replay limit."}
            return
        attempts = rollouts.summary_rows(view, table, _COLUMNS, lambda rows: rows, previous)
        self.tables[table] = attempts
        if attempts is None:
            return
        training = pc.and_(pc.equal(attempts["phase"], "train"), pc.equal(attempts["attempt_id"], attempt))
        rows = attempts.filter(training).to_pylist()
        if not rows or any(not row["input_row"] for row in rows):
            return
        uris = {r["input_row"]["uri"] for r in rows}
        if len(uris) != 1:
            return
        self.uri = uris.pop()
        self.labels = previous.labels if previous and previous.uri == self.uri else panel_families(self.uri)
        if not self.labels:
            return
        groups, partial = completed(rows, self.labels, config)
        self.result = replay(groups, config, list(self.records.values()))
        self.result["partial"] = partial
