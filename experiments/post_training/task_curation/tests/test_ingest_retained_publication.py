# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publication, retained census and cached recovery share typed receipt boundaries."""

import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from huggingface_hub.hf_api import RepoFile
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.sources import conversion_context, conversion_shards, staged_file_rows

from experiments.post_training.task_curation import license_publication, remediation_publish, retained_release
from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_registration import original_recipe
from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter
from experiments.post_training.task_curation.ingest_stages.ingest_config import load_ingest_config
from experiments.post_training.task_curation.ingest_stages.licensing import LicenseAssessment
from experiments.post_training.task_curation.ingest_stages.publication import publish_retained
from experiments.post_training.task_curation.lexical_artifacts import LexicalMeasurements, SourceTextPopulation
from experiments.post_training.task_curation.license_resolution import license_evidence
from experiments.post_training.task_curation.pipeline import source_recipe
from experiments.post_training.task_curation.release_stages.manifest import read_ref
from lib.taskcompendium.tests.decontamination_fixtures import decontamination_evidence


@pytest.mark.parametrize(("component", "index"), [("hs3-multi", 0), ("safety-en", 1)])
def test_rebuilt_nemotron_recipe_selects_its_blend_component(tmp_path: Path, component: str, index: int):
    configs = Path(__file__).parents[1] / "ingest_stages" / "configs"
    config = load_ingest_config(configs / f"nemotron-ultra-mopd-{component}-grader-repair.json")
    binding = load_converter(config.converter_module)
    recipe = source_recipe(original_recipe(config, binding, "fixture"), {}, None)
    path = tmp_path / config.upstream.path
    path.write_text('{"dataset":"hs3_multi"}\n{"dataset":"safety_en"}\n')

    (shard,) = conversion_shards(str(tmp_path), recipe.source)
    rows = staged_file_rows(str(tmp_path), shard, recipe.source, conversion_context(recipe))
    assert [row["locator"] for row in rows] == [f"{config.upstream.path}:{index}"]


def test_publish_retained_binds_fresh_and_cached_census_to_the_published_pin(measured_job, tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    upstream = measured_job.execution.policy.upstream
    license_bytes = b"SPDX-License-Identifier: MIT\n"
    upstream_directory = hub / upstream.repository
    upstream_directory.mkdir(parents=True)
    (upstream_directory / "LICENSE").write_bytes(license_bytes)

    class LocalHub:
        def create_repo(self, *, repo_id, repo_type, private, exist_ok):
            (hub / repo_id).mkdir(parents=True, exist_ok=exist_ok)

        def repo_info(self, *args, **kwargs):
            return SimpleNamespace(private=True, sha=kwargs.get("revision", "c" * 40))

        def list_repo_tree(self, repo_id, *, repo_type, recursive, revision=None):
            return [
                RepoFile(path=path.name, size=path.stat().st_size, oid="b" * 40) for path in (hub / repo_id).iterdir()
            ]

        def upload_folder(self, *, repo_id, folder_path, **kwargs):
            shutil.copytree(folder_path, hub / repo_id, dirs_exist_ok=True)
            return SimpleNamespace(oid="d" * 40)

    def download(repo_id, filename, *, repo_type, revision):
        return str(hub / repo_id / filename)

    for module in (license_publication, remediation_publish):
        monkeypatch.setattr(module, "HfApi", LocalHub)
        monkeypatch.setattr(module, "hf_hub_download", download)
    monkeypatch.setattr(retained_release, "hf_hub_download", download)
    assessment = LicenseAssessment.model_validate(read_ref(measured_job.inputs.artifacts["license/assessment"]))
    assert assessment.receipt is not None
    assessment = assessment.model_copy(
        update={
            "receipt": assessment.receipt.model_copy(
                update={
                    "evidence": [
                        license_evidence(
                            f"https://huggingface.co/datasets/{upstream.repository}/resolve/{upstream.revision}/LICENSE",
                            license_bytes,
                            "license_file",
                        )
                    ]
                }
            )
        }
    )
    # Registry reads are backed by the local ingest receipt; all publication and
    # census work below runs unchanged against the filesystem-backed Hub boundary.
    monkeypatch.setattr(
        license_publication,
        "read_license_receipts",
        lambda _: {measured_job.execution.policy.source_id: assessment.receipt},
    )
    population = SourceTextPopulation.model_validate(read_ref(measured_job.inputs.artifacts["dedup/population"]))
    lexical = tmp_path / "lexical"
    lexical.mkdir()
    pq.write_table(pa.table({"id": pa.array([], type=pa.string())}), lexical / "drops.parquet")
    measurement = decontamination_evidence(population.dataset_id, population.dataset_revision, population.task_count)
    measurement = measurement.model_copy(
        update={
            "receipt": None,
            "converter_revision": population.converter_revision,
            "text_renderer_version": population.text_renderer_version,
            "contaminated_tasks": 0,
            "contaminated_fraction": 0.0,
            "evidence_url": str(lexical / "measurement.json"),
        }
    )
    report = LexicalMeasurements(
        path=str(lexical),
        population_set="fixture",
        source_ids=[population.source_id],
        measurements={population.source_id: measurement.model_dump(mode="json")},
        drop_manifests={population.source_id: str(lexical / "drops.parquet")},
    )
    artifacts = {
        **measured_job.inputs.artifacts,
        "license/assessment": seal_manifest(assessment.model_dump(mode="json"), str(tmp_path / "publish-license.json")),
        "lexical/report": seal_manifest(report.model_dump(mode="json"), str(lexical / "report.json")),
    }
    job = replace(measured_job, inputs=measured_job.inputs.model_copy(update={"artifacts": artifacts}))
    root = str(tmp_path / "retained")
    fresh = publish_retained(job, root)
    receipt = fresh.retained
    assert receipt.actor.input.dataset_id == receipt.publication.repo
    assert receipt.actor.input.dataset_revision == receipt.publication.revision
    assert receipt.actor.input == receipt.grading.input
    assert receipt.actor.input.measured_tasks == receipt.publication.verified_retained_tasks == 1
    assert fresh.population.task_specs_sha256 == population.task_specs_sha256
    persisted = json.loads((Path(root) / "retained-census.json").read_text())
    assert persisted["actor"]["input"]["dataset_revision"] == "d" * 40
    assert publish_retained(job, root) == fresh
    tasks = StoragePath(receipt.publication.specs_output_dir) / "part-000000.parquet"
    assert pq.read_table(str(tasks)).num_rows == 1
