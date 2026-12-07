# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The bake-verify driver rebuilds one retained row's grader context in-region.

It exists so a build-job sizing fix is verified by a single small build before a full
repair run resubmits (ruling 2026-11-29): the driver reads the config's pinned retained
release's first row, converts it through the landed binding, and bakes the grader
environment through the sized Iris image builder.
"""

import json

import pyarrow as pa
import pyarrow.parquet as pq
from taskcompendium.pipeline.models import RawRow

from experiments.post_training.task_curation.datasets.tasktrove import mix_pytest_repair
from experiments.post_training.task_curation.ingest_stages import bake_verify
from experiments.post_training.task_curation.tests.test_mix_pytest_repair import (
    CONTEXT,
    ROW_PATH,
    ROW_REVISION,
    converted,
    retained_row,
)


def test_bake_first_grader_bakes_the_first_retained_row(tmp_path, monkeypatch):
    """The driver reads the pinned release's first row, converts it, and bakes the
    grader environment through the sized builder; nothing else of the population is
    touched."""
    config = tmp_path / "verify.json"
    config.write_text(
        json.dumps(
            {
                "source_id": "TaskTrove:laion__mix_h11_single_skill_only-v2",
                "upstream": {
                    "repository": (
                        "open-athena/task-trove-laion-mix-h11-single-skill-only-v2-f5dfdde8-retained-20261116-v1"
                    ),
                    "revision": ROW_REVISION,
                    "path": "tasks.parquet",
                },
                "intended_use": ["train"],
                "converter_module": "experiments.post_training.task_curation.datasets.tasktrove.mix_pytest_repair",
                "cluster": "cw-us-east-02a",
                "mode": "repair",
            }
        )
    )
    row = retained_row()
    monkeypatch.setattr(bake_verify, "first_row", lambda _config: row)
    seen = {}

    def fake_bake(task, *, grader, controller_url, credential, pull_config):
        seen["grader"] = grader
        seen["controller_url"] = controller_url
        seen["credential"] = credential
        baked_environment = task.grader.environment.model_copy(
            update={"docker_image": "ghcr.io/marin-community/rollout-images@sha256:" + "e" * 64, "setup_commands": ()}
        )
        baked = task.model_copy(update={"grader": task.grader.model_copy(update={"environment": baked_environment})})
        return baked, {"role": "grader", "identity": "i" * 64, "image": baked_environment.docker_image}

    monkeypatch.setattr(bake_verify, "bake_environment", fake_bake)
    monkeypatch.setattr(
        bake_verify, "require_secret", lambda _name: '{"registry": "ghcr.io", "user": "u", "password": "p"}'
    )

    class FakeInfo:
        controller_address = "http://controller.example"

    monkeypatch.setattr(bake_verify, "get_job_info", lambda: FakeInfo())
    report = bake_verify.bake_first_grader(str(config))

    assert seen["grader"] is True and seen["controller_url"] == "http://controller.example"
    assert report["task_id"] == converted(mix_pytest_repair.convert(row, CONTEXT)).id
    assert report["role"] == "grader" and report["image"].startswith("ghcr.io/marin-community/rollout-images@sha256:")
    assert report["baked_setup_commands"] == 0


def test_first_row_reads_the_pinned_release(tmp_path, monkeypatch):
    """The driver's row comes from the config's pinned repository and revision, and
    carries the source identity the converter's cohort mapping needs."""
    parquet = tmp_path / "tasks.parquet"
    row = retained_row()
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "source_id": "TaskTrove:laion__mix_h11_single_skill_only-v2",
                "upstream": {
                    "repository": (
                        "open-athena/task-trove-laion-mix-h11-single-skill-only-v2-f5dfdde8-retained-20261116-v1"
                    ),
                    "revision": ROW_REVISION,
                    "path": "tasks.parquet",
                },
                "intended_use": ["train"],
                "converter_module": "experiments.post_training.task_curation.datasets.tasktrove.mix_pytest_repair",
                "cluster": "cw-us-east-02a",
                "mode": "repair",
            }
        )
    )
    payload = {key: value for key, value in row.data.items() if key != "runtime"}
    pq.write_table(pa.Table.from_pylist([{"id": row.id, **payload}]), parquet)
    calls = {}

    def fake_download(**kwargs):
        calls.update(kwargs)
        return parquet

    monkeypatch.setattr(bake_verify, "hf_hub_download", fake_download)
    result = bake_verify.first_row(str(config))
    assert isinstance(result, RawRow)
    assert result.source.row == ROW_PATH
    assert calls["repo_id"].endswith("retained-20261116-v1") and calls["revision"] == ROW_REVISION
