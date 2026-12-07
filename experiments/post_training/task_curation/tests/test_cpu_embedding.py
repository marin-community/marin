# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CPU cache continuations conserve keys, reuse prior work and resume partition checkpoints."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.store import DataStore
from taskcompendium.identity import canonical_sha256
from taskcompendium.pipeline.curriculum.embedding import embedding_cache_partition, embedding_cache_path, text_record

from experiments.post_training.task_curation.release_stages import __main__ as entrypoint
from experiments.post_training.task_curation.release_stages import cpu_embedding as cpu
from experiments.post_training.task_curation.release_stages import embedding_execution as execution
from experiments.post_training.task_curation.release_stages import reverification_jobs as jobs
from experiments.post_training.task_curation.release_stages.manifest import read_ref, seal_json
from experiments.post_training.task_curation.tests import test_embedding_execution as embedding_fixtures

frozen_inputs = embedding_fixtures.frozen_inputs


def test_partition_checkpoints_reuse_prior_vectors_and_gate_final_selection(tmp_path, frozen_inputs, monkeypatch):
    inputs, original, binding = frozen_inputs
    inventory = execution.run_inventory(original, repo_root=tmp_path)
    plan = cpu.CpuEmbeddingPlan(
        inputs=original,
        inventory=inventory,
        producer_revision="d" * 40,
        producer_tree_sha="e" * 40,
        cache_key_code={},
        cluster="fixture",
        artifact_root=str(tmp_path / "cpu"),
    )
    reference = seal_json(str(tmp_path / "cpu-plan.json"), plan.model_dump(mode="json"))
    monkeypatch.setattr(cpu, "worker_inputs", lambda *a: cpu.CpuWorkerInputs(plan, inputs))
    monkeypatch.setattr(cpu, "EMBEDDING_CACHE_SHARDS", 2)
    monkeypatch.setattr(cpu, "SHARDS", 2)
    monkeypatch.setattr(cpu, "version", lambda name: "2.11.0+cpu")
    monkeypatch.setattr(cpu, "ProcessPoolExecutor", lambda **kw: ThreadPoolExecutor(max_workers=2))
    called = []

    class Provider:
        def embed(self, texts):
            called.extend(texts)
            values = np.zeros((len(texts), inputs.spec.dimensions), dtype=np.float32)
            values[:, 0] = 1
            return values

    monkeypatch.setattr(cpu, "load_harrier", lambda config: Provider())
    prepared_ref = cpu.prepare_partitions(reference, repo_root=tmp_path)
    prepared = cpu.verified_prepared(plan, reference, prepared_ref)
    assert prepared.unique_texts == 2051
    assert len(prepared.partitions) == 2
    first = cpu.run_shard(reference, 0, repo_root=tmp_path)
    after_first = list(called)
    assert cpu.run_shard(reference, 0, repo_root=tmp_path) == first
    assert called == after_first  # A valid completed partition does not invoke inference again.
    with pytest.raises(FileNotFoundError):
        cpu.complete(reference, repo_root=tmp_path)
    assert not (Path(inputs.artifact_root) / execution.SELECTION_REFERENCE).exists()
    cpu.run_shard(reference, 1, repo_root=tmp_path)
    completed = cpu.complete(reference, repo_root=tmp_path)
    assert len(called) == 3  # The other 2048 exact vectors came from the old cache.
    assert read_ref(completed)["unique_texts"] == 2051
    selected = execution.execution_binding(binding)
    assert selected["cpu_completion"] == completed.model_dump(mode="json")
    assert selected["gpu_runtime"] is None
    # A checkpoint never excuses missing or corrupt cache bytes on a later resume.
    partition = prepared.partitions[0]
    rows = cpu.partition_rows(partition, inputs.spec)
    target = embedding_cache_path(str(Path(inputs.cache_root) / "vectors"), partition.partition)
    with DataStore.open(target) as store:
        with store.transaction() as transaction:
            transaction.write_object(rows[0]["embedding_key"], b"bad-vector")
    with pytest.raises(ValueError):
        cpu.run_shard(reference, 0, repo_root=tmp_path)


def test_partition_input_hash_and_key_ownership_are_checked(tmp_path, frozen_inputs):
    inputs, _, _ = frozen_inputs
    key = "0" * 64
    path = tmp_path / "bad.parquet"
    path.write_bytes(b"not-the-sealed-file")
    partition = cpu.CpuPartition(
        partition=0,
        rows=1,
        keys_sha256=key,
        records={"uri": str(path), "sha256": hashlib.sha256(b"other-bytes").hexdigest()},
    )
    with pytest.raises(ValueError, match="input digest"):
        cpu.partition_rows(partition, inputs.spec)
    record = text_record("A complete test question.", inputs.spec)
    pq.write_table(pa.Table.from_pylist([record]), path)
    wrong_partition = 1 - embedding_cache_partition(record["embedding_key"])
    partition = cpu.CpuPartition(
        partition=wrong_partition,
        rows=1,
        keys_sha256=canonical_sha256([record["embedding_key"]]),
        records={"uri": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
    )
    with pytest.raises(ValueError, match="ownership"):
        cpu.partition_rows(partition, inputs.spec)


def test_public_cli_submits_cpu_only_workers_at_the_registered_bounds(tmp_path, frozen_inputs, monkeypatch):
    inputs, original, _ = frozen_inputs
    inventory = execution.run_inventory(original, repo_root=tmp_path)
    plan = cpu.CpuEmbeddingPlan(
        inputs=original,
        inventory=inventory,
        producer_revision="d" * 40,
        producer_tree_sha="e" * 40,
        cache_key_code={},
        cluster="fixture",
        artifact_root=str(tmp_path / "cpu"),
    )
    reference = seal_json(str(tmp_path / "cpu-plan.json"), plan.model_dump(mode="json"))
    local = tmp_path / "cpu-plan.ref.json"
    local.write_text(reference.model_dump_json())
    submitted = []
    monkeypatch.setattr(jobs, "require_clean_landed_checkout", lambda: plan.producer_revision)
    monkeypatch.setattr(
        jobs,
        "submit_workers",
        lambda plan, specifications: submitted.extend(specifications) or [s.name for s in specifications],
    )
    monkeypatch.setattr(entrypoint, "materialize_job_credentials", lambda: None)
    assert (
        entrypoint.main(
            [
                "--version",
                inputs.release_id,
                "--plan",
                inputs.plan.uri,
                "embedding-cpu",
                "--action",
                "submit-shards",
                "--inputs",
                str(local),
                "--cluster",
                "fixture",
                "--job-prefix",
                "registered",
            ]
        )
        == 0
    )
    assert len(submitted) == 16
    assert len({s.name for s in submitted}) == 16
    assert all(
        s.resources.cpu == 64 and s.resources.memory == "256GiB" and s.resources.device is None for s in submitted
    )
    assert all(s.extras == ("cpu",) and s.max_retries_preemption == 3 for s in submitted)
