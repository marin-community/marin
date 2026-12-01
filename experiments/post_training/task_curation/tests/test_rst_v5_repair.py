# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The served-pin RST v5 repair converter reproduces the published v5 release rows."""

import base64
import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.models import Source, TaskSpec

from experiments.post_training.task_curation.datasets.rst_v5_repair import convert, image_map
from experiments.post_training.task_curation.ingest_stages.ruled_exclusions import load_ruled_exclusions

SERVED_REPO = "open-athena/atlas-oracle-1e0af0ebe59e0eb380bf-20261117of1"
SERVED_REVISION = "3fe05149a182c3d9ab141ccc7ef2b8fb27b44d00"
V5_REPO = "open-athena/atlas-oracle-1e0af0ebe59e0eb380bf-repaired-20261127-v5"
V5_REVISION = "5725fa0fb83226234e34fd0ee5265d9891eedb65"
RULED_ROW_IDS = frozenset(
    {
        "rst-validated-0e00a6e483fc283adc79051ba3842301812ebd91833c0d77ede0bc2b92ff2fb2",
        "rst-validated-2cd7d4f2f031d83fc3c29838353a06bac97657233c53ae603234b9f6fc4404fd",
    }
)
"""The two ruled port-3000 rows (tasks.parquet:18/:89); they convert as served
pass-throughs (no v5 image exists for them) and drop at the publication plan."""


class FakeRow:
    """The staged-row shape the converter consumes: id, positional locator, parquet columns."""

    def __init__(self, record: dict, index: int):
        self.id = record["id"]
        self.source = Source(
            dataset=SERVED_REPO,
            revision=SERVED_REVISION,
            row=f"tasks.parquet:{index}",
            importer_revision="test",
        )
        self.data = record


def _rows(repo: str, revision: str) -> list[dict]:
    path = Path(hf_hub_download(repo, "tasks.parquet", repo_type="dataset", revision=revision))
    return pq.read_table(path).to_pylist()


@pytest.fixture(scope="module")
def populations() -> dict[str, dict[str, dict]]:
    """The served and v5 rows keyed by task id, downloaded once."""
    served = {json.loads(record["task_spec"])["id"]: record for record in _rows(SERVED_REPO, SERVED_REVISION)}
    v5 = {json.loads(record["task_spec"])["id"]: record for record in _rows(V5_REPO, V5_REVISION)}
    return {"served": served, "v5": v5}


@pytest.fixture(scope="module")
def served_locators() -> dict[str, int]:
    """The served rows' positional parquet locators — what Source.row carries."""
    return {
        json.loads(record["task_spec"])["id"]: index for index, record in enumerate(_rows(SERVED_REPO, SERVED_REVISION))
    }


def fake_row(populations: dict, served_locators: dict, task_id: str) -> FakeRow:
    return FakeRow(populations["served"][task_id], served_locators[task_id])


def test_the_image_map_covers_every_non_ruled_served_row(populations) -> None:
    """Every served row outside the ruled pair carries a v5 digest; the ruled rows never do."""
    images = image_map()
    served_ids = set(populations["served"])
    assert served_ids - set(images) == RULED_ROW_IDS
    assert set(images) == set(populations["v5"])
    for reference in images.values():
        assert "@sha256:" in reference


def test_the_ruled_rows_stay_ruled() -> None:
    """The checked-in ruled-exclusion document still names the two port-3000 rows for this source."""
    exclusions = load_ruled_exclusions("RST:laion/rts-1k-rootless-apptainer")
    assert {entry.task_id for entry in exclusions} == {"tasks.parquet:18", "tasks.parquet:89"}


@pytest.mark.parametrize("task_id", sorted(RULED_ROW_IDS))
def test_a_ruled_row_converts_as_its_served_bytes(populations, served_locators, task_id) -> None:
    """A ruled row passes through with its served environments; the plan drops it later."""
    normalized = convert(fake_row(populations, served_locators, task_id), None)
    produced = json.loads(normalized.task.model_dump_json())
    expected = json.loads(populations["served"][task_id]["task_spec"])
    assert _strip_identity(produced) == _strip_identity(expected), task_id
    assert produced["environment_requirements"]["docker_build"] is not None
    assert produced["environment_requirements"]["docker_image"] is None
    assert produced["source"]["row"] == f"tasks.parquet:{served_locators[task_id]}"
    assert produced["source"]["row"] in {"tasks.parquet:18", "tasks.parquet:89"}


def test_a_non_ruled_row_without_an_image_refuses(populations, served_locators, monkeypatch) -> None:
    """A row the ruled document does not name must not pass through unpinned."""
    task_id = "rst-validated-004948799384dd00837e6f3ce83a674917f10652c465abff3bf8004e50e6ae64"
    incomplete = {key: value for key, value in image_map().items() if key != task_id}
    monkeypatch.setattr("experiments.post_training.task_curation.datasets.rst_v5_repair.image_map", lambda: incomplete)
    with pytest.raises(ValueError, match="the ruled document does not name"):
        convert(fake_row(populations, served_locators, task_id), None)


def _strip_identity(spec: dict) -> dict:
    """Drop the fields the repair retargets: the derived id and source provenance."""
    return {key: value for key, value in spec.items() if key not in ("id", "source")}


def _env_pinned(spec: TaskSpec, digest: str) -> bool:
    actor = spec.environment_requirements
    grader = spec.grader.environment
    return (
        actor.docker_build is None
        and actor.docker_image == digest
        and grader is not None
        and grader.docker_build is None
        and grader.docker_image == digest
    )


HEREDOC_LABEL = "heredoc_repair_version"


HEREDOC_LABEL = "heredoc_repair_version"


def _sample_ids(populations: dict, count: int) -> list[str]:
    """Deterministic sample rows: plain rows first, then the heredoc-repaired ones."""
    plain = sorted(
        task_id
        for task_id, record in populations["v5"].items()
        if HEREDOC_LABEL not in (json.loads(record["task_spec"]).get("labels") or {})
    )
    repaired = sorted(
        task_id
        for task_id, record in populations["v5"].items()
        if HEREDOC_LABEL in (json.loads(record["task_spec"]).get("labels") or {})
    )
    return plain[:count] + repaired[:count]


def test_conversion_reproduces_the_published_v5_rows(populations, served_locators) -> None:
    """The converter's rows equal the published v5 rows outside the retargeted identity fields."""
    mismatches = []
    for task_id in _sample_ids(populations, 4):
        served = populations["served"][task_id]
        v5 = populations["v5"][task_id]
        normalized = convert(fake_row(populations, served_locators, task_id), None)
        produced = json.loads(normalized.task.model_dump_json())
        expected = json.loads(v5["task_spec"])
        if _strip_identity(produced) != _strip_identity(expected):
            mismatches.append(task_id)
            continue
        if normalized.task.id != served["id"]:
            mismatches.append(f"{task_id}:id")
            continue
        if not _env_pinned(normalized.task, image_map()[task_id]):
            mismatches.append(f"{task_id}:env")
    assert not mismatches, mismatches


def test_the_heredoc_lineage_regenerates_from_served_bytes(populations, served_locators) -> None:
    """The 50 repaired rows' lineage receipts reproduce byte-for-byte from the served rows."""
    repaired = 0
    for task_id, record in populations["v5"].items():
        expected = json.loads(record["task_spec"])
        if HEREDOC_LABEL not in (expected.get("labels") or {}):
            continue
        normalized = convert(fake_row(populations, served_locators, task_id), None)
        produced = json.loads(normalized.task.model_dump_json())
        expected_oracle = {
            resource["path"]: resource
            for resource in expected["resources"]["oracle"]
            if resource["path"] == "taskcompendium/shell-heredoc-repair.json"
        }
        produced_oracle = {
            resource["path"]: resource
            for resource in produced["resources"]["oracle"]
            if resource["path"] == "taskcompendium/shell-heredoc-repair.json"
        }
        assert expected_oracle, f"the v5 row carries no lineage to compare: {task_id}"
        assert produced_oracle, f"the conversion lost the lineage receipt: {task_id}"
        expected_bytes = base64.b64decode(
            expected_oracle["taskcompendium/shell-heredoc-repair.json"]["source"]["content_base64"]
        )
        produced_bytes = base64.b64decode(
            produced_oracle["taskcompendium/shell-heredoc-repair.json"]["source"]["content_base64"]
        )
        assert json.loads(produced_bytes) == json.loads(expected_bytes), task_id
        repaired += 1
    assert repaired == 50, f"expected the 50 heredoc-repaired rows, found {repaired}"
