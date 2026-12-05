# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Every way into atlas-repair refuses a non-Excluded source, resume included."""

import hashlib
import json
from pathlib import Path

import pytest

from experiments.post_training.task_curation.atlas_db_models import SourceRegistryRow
from experiments.post_training.task_curation.atlas_db_store import configured_atlas_store
from experiments.post_training.task_curation.ingest_stages import __main__ as driver
from experiments.post_training.task_curation.ingest_stages.ingest_config import load_ingest_config
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef

CONFIG = Path(__file__).parents[1] / "ingest_stages/configs/laion-nemotron-gym-litmus-bench-v2-taskspec-repair.json"


def _stale_starting_document(tmp_path: Path, policy) -> ArtifactRef:
    """Keep a stale Excluded snapshot beside the current Available DB state."""
    served = {
        policy.source_id: {
            "id": policy.source_id,
            "status": "Available",
            "dataset_id": policy.upstream.repository,
            "dataset_revision": policy.upstream.revision,
            "exclusion_claims": [],
        }
    }
    with configured_atlas_store() as store:
        store.upsert_source(SourceRegistryRow.from_declaration(served[policy.source_id]))
    served[policy.source_id]["status"] = "Excluded"
    document = tmp_path / "starting-declarations.json"
    document.write_text(json.dumps(served))
    return ArtifactRef(uri=str(document), sha256=hashlib.sha256(document.read_bytes()).hexdigest())


def test_resume_refuses_an_available_source_before_freezing(tmp_path, monkeypatch, ingest_registry_database):
    """The resume path runs the eligibility guard against the CURRENT served
    declarations before freezing the execution to its sealed artifacts.

    The rspec resume ran repair stages on an Available source: its sealed
    starting snapshot predated the source's admission, and the resume skipped
    the fresh path's state check. The guard now fires on the resume path too —
    before frozen_execution touches the sealed artifacts.
    """
    policy = load_ingest_config(CONFIG)
    references = {"starting-declarations": _stale_starting_document(tmp_path, policy)}

    monkeypatch.setattr(driver, "metadata_inputs", lambda *args, **kwargs: references)

    def _must_not_freeze(*args, **kwargs):
        raise AssertionError("the resume froze the execution before the eligibility guard fired")

    monkeypatch.setattr(driver, "frozen_execution", _must_not_freeze)

    args = driver.build_parser().parse_args(["repair", "run", "--config", str(CONFIG), "--execution-revision", "a" * 40])
    with pytest.raises(ValueError, match="requires an Excluded Atlas source"):
        driver.execute(args)


def test_fresh_entry_keeps_the_state_check(tmp_path, monkeypatch, ingest_registry_database):
    """The fresh path's guard is the same check: an Available source refuses there too."""
    policy = load_ingest_config(CONFIG)
    references = {"starting-declarations": _stale_starting_document(tmp_path, policy)}

    monkeypatch.setattr(driver, "metadata_inputs", lambda *args, **kwargs: references)

    args = driver.build_parser().parse_args(["repair", "run", "--config", str(CONFIG)])
    with pytest.raises(ValueError, match="requires an Excluded Atlas source"):
        driver.execute(args)
