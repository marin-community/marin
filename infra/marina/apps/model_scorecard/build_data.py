# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve scorecard.yaml into scorecard.json by reading each cited run's record from EvalDash.

Run from the repository root with a cached Marin login:

    uv run python infra/marina/apps/model_scorecard/build_data.py
"""

import dataclasses
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests
import yaml
from evalrecords.eval_measurements import measurement_from_record
from evalrecords.records import CW_RECORDS_PREFIX, EvalRunRecord, RunStatus
from marina.client import DEFAULT_MARINA_URL, marina_request, marina_token_provider
from rigging.filesystem.step_status import STATUS_SUCCESS

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "scorecard.yaml"
OUTPUT = ROOT / "scorecard.json"

EVALDASH_RUN_URL = f"{DEFAULT_MARINA_URL}/evaldash/runs/{{run_id}}"
EVALDASH_RUN_API = "/evaldash/api/runs/{run_id}"
FILER_URL = "https://filer.marina.oa.dev/#{encoded_uri}"
HF_URL = "https://huggingface.co/{repo}/tree/{revision}"
ABLATIONS_DIR = "ablations"
SCORE_DECIMALS = 2

FetchRecord = Callable[[str], EvalRunRecord]


class Label(StrEnum):
    OFFICIAL = "official"
    UNOFFICIAL = "unofficial"
    CANDIDATE = "candidate"


class LinkKind(StrEnum):
    EVALDASH = "evaldash"
    STORAGE = "storage"


@dataclass(frozen=True)
class Link:
    kind: LinkKind
    url: str


@dataclass(frozen=True)
class ScoredCell:
    score: float
    label: Label
    link: Link
    run_id: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class MissingCell:
    missing: str
    """Why the cell has no score; empty when the manifest gives no reason."""


Cell = ScoredCell | MissingCell


def run_link(run_id: str) -> Link:
    return Link(LinkKind.EVALDASH, EVALDASH_RUN_URL.format(run_id=run_id))


def source_link(uri: str) -> Link:
    """Link a source URI to its EvalDash run when it lives in a run directory, else to Filer."""
    prefix = f"{CW_RECORDS_PREFIX}/"
    if uri.startswith(prefix):
        run_id = uri.removeprefix(prefix).split("/", 1)[0]
        if run_id and run_id != ABLATIONS_DIR:
            return run_link(run_id)
    return Link(LinkKind.STORAGE, FILER_URL.format(encoded_uri=quote(uri, safe="")))


def headline_score(record: EvalRunRecord) -> float:
    """The published benchmark measurement on a 0-100 scale."""
    if record.status != RunStatus.SUCCEEDED:
        raise ValueError(f"Run {record.run_id} has status {record.status.value!r}")
    if record.step_status not in (None, STATUS_SUCCESS):
        raise ValueError(f"Run {record.run_id} has step status {record.step_status!r}")
    measurement = measurement_from_record(record)
    if measurement is None:
        raise ValueError(f"Run {record.run_id} has no published measurement")
    return round(100 * measurement.value, SCORE_DECIMALS)


def resolve_cell(
    eval_name: str, spec: Mapping[str, Any] | None, model: Mapping[str, Any], fetch_record: FetchRecord
) -> Cell:
    if spec is None:
        return MissingCell("")
    if "missing" in spec:
        return MissingCell(spec["missing"])
    label = Label(spec["label"])
    note = spec.get("note")
    if "run_id" in spec:
        record = fetch_record(spec["run_id"])
        if record.evaluation.name != eval_name:
            raise ValueError(f"Run {record.run_id} evaluates {record.evaluation.name!r}, not {eval_name!r}")
        revision = record.model.config.revision if record.model.config is not None else None
        if (record.model.location, revision) != (model["location"], model.get("revision")):
            raise ValueError(
                f"Run {record.run_id} evaluates {record.model.location!r}@{revision!r}, "
                f"not {model['location']!r}@{model.get('revision')!r}"
            )
        return ScoredCell(headline_score(record), label, run_link(record.run_id), record.run_id, note)
    if "source" in spec:
        score = float(spec["score"])
        if not 0 <= score <= 100:
            raise ValueError(f"{eval_name} source score {score} is outside 0-100")
        return ScoredCell(round(score, SCORE_DECIMALS), label, source_link(spec["source"]), note=note)
    raise ValueError(f"{eval_name} cell needs run_id, source, or missing: {dict(spec)}")


def cell_json(cell: Cell) -> dict[str, Any]:
    return dataclasses.asdict(cell, dict_factory=lambda items: {key: value for key, value in items if value is not None})


def model_url(model: Mapping[str, Any]) -> str | None:
    """The Hugging Face revision page for a Hub model; None for a model stored elsewhere."""
    if "://" in model["location"]:
        return None
    return HF_URL.format(repo=model["location"], revision=model["revision"])


def build_scorecard(manifest: Mapping[str, Any], fetch_record: FetchRecord) -> dict[str, Any]:
    groups = [{"name": group["name"], "evals": list(group["evals"])} for group in manifest["groups"]]
    evals = [name for group in groups for name in group["evals"]]
    if len(set(evals)) != len(evals):
        raise ValueError("scorecard.yaml lists an eval twice")
    names = [model["name"] for model in manifest["models"]]
    if len(set(names)) != len(names):
        raise ValueError("scorecard.yaml lists a model twice")
    models = []
    for model in manifest["models"]:
        cells = model.get("cells", {})
        unknown = set(cells) - set(evals)
        if unknown:
            raise ValueError(f"{model['name']} has cells for unlisted evals: {sorted(unknown)}")
        url = model_url(model)
        models.append(
            {
                "name": model["name"],
                "location": model["location"],
                **({"url": url} if url is not None else {}),
                "cells": {name: cell_json(resolve_cell(name, cells.get(name), model, fetch_record)) for name in evals},
            }
        )
    return {"notice": manifest.get("notice", ""), "groups": groups, "models": models}


def evaldash_record_fetcher() -> FetchRecord:
    """Read each run as EvalDash publishes it: the stored record with ingested metrics and step status."""
    session = requests.Session()
    token_provider = marina_token_provider()

    def fetch(run_id: str) -> EvalRunRecord:
        path = EVALDASH_RUN_API.format(run_id=quote(run_id, safe=""))
        detail = marina_request(DEFAULT_MARINA_URL, "GET", path, session=session, token_provider=token_provider)
        return EvalRunRecord.model_validate(detail)

    return fetch


def main() -> None:
    manifest = yaml.safe_load(MANIFEST.read_text())
    scorecard = build_scorecard(manifest, evaldash_record_fetcher())
    OUTPUT.write_text(json.dumps(scorecard, indent=2) + "\n")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
