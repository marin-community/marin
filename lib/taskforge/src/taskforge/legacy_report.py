# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read-only summary reader for legacy format 8-16 ``journal.json`` roots, isolated from ``models.py``."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from rigging.filesystem.factory import open_url
from rigging.filesystem.storage_path import prefix_join

from taskforge.effects.issues import UnsupportedFormat

LEGACY_FORMATS = frozenset(range(8, 17))
_GAPS = {"env.run": "RunCommand", "env.write": "WriteFile", "inference.request": "InferenceRequest"}
_STAGES = frozenset({"author", "validate", "review", "solve_review", "confirm"})
_USAGE_KEYS = ("prompt_tokens", "cached_tokens", "completion_tokens")


@dataclass(frozen=True, slots=True)
class LegacySummary:
    terminal: str
    accepted_time: float | None
    reasons: tuple[str, ...]
    tokens: dict[str, Counter[str]]
    durations: dict[str, list[float]]


def _fetch(directory: str, subdir: str, name: str) -> bytes:
    path = prefix_join(directory, f"{subdir}/{name}")
    with open_url(path, "rb") as source:
        data = source.read()
    if hashlib.sha256(data).hexdigest() != name.split(".")[0]:
        raise ValueError(f"{path} failed content hash verification")
    return data


def _add_usage(usage: object, bucket: Counter[str]) -> None:
    if isinstance(usage, dict):
        for key in _USAGE_KEYS:
            bucket[key] += int(usage.get(key, 0) or 0)


def read_legacy_root(directory: str, cutoff: float) -> LegacySummary | None:
    """Summarize one legacy ``journal.json`` root (formats 8-16); return ``None`` if older than ``cutoff``."""
    with open_url(prefix_join(directory, "journal.json"), "rb") as source:
        head = json.loads(source.read())
    if (fmt := head.get("format")) not in LEGACY_FORMATS:
        raise UnsupportedFormat(f"{directory}/journal.json has legacy format {fmt!r}")
    status = head.get("status") or {}
    terminal = str(status.get("terminal") or "running")
    rows = [
        json.loads(line)
        for name in head.get("chunks", ())
        for line in _fetch(directory, "chunks", name).splitlines()
        if line
    ]
    latest = float(rows[-1]["wall_time"]) if rows else -math.inf
    if max(latest, -math.inf if status.get("terminal") else float(head.get("published_at", -math.inf))) < cutoff:
        return None
    reasons: tuple[str, ...] = ()
    if terminal in ("held", "abandoned") and (wp_name := head.get("workpiece")):
        decisions = json.loads(_fetch(directory, "workpieces", wp_name)).get("decisions") or ()
        if decisions and isinstance(decisions[-1], dict):
            reasons = tuple(str(r) for r in decisions[-1].get("reasons", ()))
    tokens: dict[str, Counter[str]] = defaultdict(Counter)
    durations: dict[str, list[float]] = defaultdict(list)
    scopes: dict[str, list[float]] = defaultdict(list)
    accepted_time, previous = None, float(rows[0]["wall_time"]) if rows else 0.0
    for row in rows:
        stamp, ev = float(row["wall_time"]), row.get("event") or {}
        etype, payload = str(ev.get("type", "")), ev.get("payload") or {}
        if etype.endswith(("stage.completed", ".StageCompleted")) and payload.get("terminal") == "accepted":
            accepted_time = stamp
        elif etype.endswith(("scope.entered", ".ScopeEntered")):
            name = str(payload.get("name", ""))
            if name == "workpiece":
                scopes.clear()
            scopes[name].append(stamp)
        elif etype.endswith(("scope.exited", ".ScopeExited")) and scopes[name := str(payload.get("name", ""))]:
            start = scopes[name].pop()
            if name in _STAGES and stamp >= cutoff:
                durations[f"stage={name}"].append(max(0.0, stamp - start))
        elif etype.endswith(("effect.resolved", ".Resolved")) and not payload.get("replayed") and stamp >= cutoff:
            req = payload.get("request") or {}
            req = req.get("__forge_event__", req) if isinstance(req, dict) else {}
            if label := _GAPS.get(str(req.get("type", "")) if isinstance(req, dict) else ""):
                durations[f"event_gap={label}"].append(max(0.0, stamp - previous))
            payer, val = str(row.get("billed") or "unattributed"), payload.get("value")
            if isinstance(val, dict):
                if "usage" in val:
                    _add_usage(val["usage"], tokens[payer])
                else:
                    rollout = val.get("rollout", val)
                    for conv in rollout.get("conversations", ()) if isinstance(rollout, dict) else ():
                        for step in conv.get("steps", ()) if isinstance(conv, dict) else ():
                            turn = step.get("turn") if isinstance(step, dict) else None
                            if isinstance(turn, dict):
                                meta = turn.get("metadata")
                                _add_usage(
                                    (
                                        meta.get("usage")
                                        if isinstance(meta, dict) and "usage" in meta
                                        else turn.get("usage")
                                    ),
                                    tokens[payer],
                                )
        previous = stamp
    return LegacySummary(terminal, accepted_time, reasons, dict(tokens), dict(durations))
