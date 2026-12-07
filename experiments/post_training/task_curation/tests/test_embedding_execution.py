# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Real cache inventories and immutable runtime selection without live compute."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import marin.execution.lazy as lazy
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.store import DataStore
from marin.execution.artifact import ArtifactRecord, result_type_name, write_record
from marin.execution.fingerprint import canonical_json
from marin.execution.lazy import ArtifactStep
from taskcompendium.pipeline.curriculum import embedding

from experiments.post_training.task_curation import curriculum_backfill
from experiments.post_training.task_curation.curriculum_backfill import harrier_embedding_spec
from experiments.post_training.task_curation.embedding import SemanticArtifact
from experiments.post_training.task_curation.release_stages import embedding_execution as execution
from experiments.post_training.task_curation.release_stages.graph import _embed_dispatch
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref, seal_json
from experiments.post_training.task_curriculum.models import CurriculumCatalog


@pytest.fixture
def frozen_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(embedding, "EMBEDDING_CACHE_SHARDS", 2)
    monkeypatch.setattr(execution, "EMBEDDING_CACHE_SHARDS", 2)
    spec = harrier_embedding_spec()
    source = "Fixture:source"
    records = [
        {"content_hash": str(i), "status": "ready", "description": f"Count apples {i}.", "reason": ""}
        for i in range(execution.PARITY_SAMPLE_SIZE + 3)
    ]
    records.append({"content_hash": "insufficient", "status": "insufficient_context", "description": "", "reason": ""})
    descriptions = tmp_path / "descriptions"
    descriptions.mkdir()
    pq.write_table(pa.Table.from_pylist(records), descriptions / "tasks.parquet")

    def semantic_record(root, paths, config=None):
        artifact = SemanticArtifact(path=str(root), paths=[str(path) for path in paths])
        write_record(
            ArtifactRecord(
                output_path=str(root),
                result_type=result_type_name(SemanticArtifact),
                result=artifact.result_payload(),
                config=config,
            )
        )
        path = root / ".artifact.json"
        return ArtifactRef(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    description_ref = semantic_record(
        descriptions,
        [descriptions / "tasks.parquet"],
        {"inputs_root": str(tmp_path / "inputs"), "output_root": str(descriptions)},
    )
    population = tmp_path / "inputs"
    population.mkdir()
    input_rows = [{"content_hash": row["content_hash"], "source_id": source} for row in records]
    input_rows.append(input_rows[0])  # Multiple tasks can have the same public content.
    pq.write_table(pa.Table.from_pylist(input_rows), population / "tasks.parquet")
    semantic_record(population, [population / "tasks.parquet"])
    anchors_root = tmp_path / "anchors"
    anchors_root.mkdir()
    catalog = CurriculumCatalog.model_validate(
        {
            "catalog_version": "fixture-1",
            "curricula": [
                {
                    "routing_facet": "subject_domain",
                    "curriculum": {
                        "version": "1",
                        "subject_id": "D01",
                        "subject_name": "Mathematics",
                        "sections": [
                            {
                                "kind": "group",
                                "id": "math",
                                "parent_id": None,
                                "name": "Arithmetic",
                                "scope": "Work with numbers",
                                "includes": ["count"],
                                "excludes": ["algebra"],
                            },
                            {
                                "kind": "capability",
                                "id": "math.count",
                                "parent_id": "math",
                                "name": "Count",
                                "outcome": "Count numbers",
                                "includes": ["count"],
                                "excludes": ["unrelated work"],
                                "prerequisites": [],
                                "sample_tasks": [],
                            },
                        ],
                    },
                }
            ],
        }
    )
    anchors = catalog.embedding_anchors()
    seal_json(str(anchors_root / "curriculum.json"), catalog.model_dump(mode="json"))
    seal_json(str(anchors_root / "nodes.json"), [node.model_dump(mode="json") for node in catalog.atlas_nodes()])
    monkeypatch.setattr(
        curriculum_backfill,
        "TASK_CURRICULUM",
        ArtifactStep.adopt("fixture-curriculum", "2026.11.29", source=str(anchors_root), kind=SemanticArtifact),
    )
    vector = np.zeros(spec.dimensions, dtype=np.float32)
    vector[0] = 1
    pq.write_table(pa.Table.from_pylist([a.model_dump(mode="json") for a in anchors]), anchors_root / "anchors.parquet")
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"embedding_key": embedding.text_record(a.text, spec)["embedding_key"], "embedding": vector.tolist()}
                for a in anchors
            ]
        ),
        anchors_root / "vectors.parquet",
    )
    seal_json(str(anchors_root / "embedding_spec.json"), spec.model_dump(mode="json"))
    (anchors_root / "anchor_paths.json").write_text(json.dumps([str(anchors_root / "anchors.parquet")]))
    seal_json(str(anchors_root / "manifest.json"), {"paths": [str(anchors_root / "vectors.parquet")]})
    semantic_record(anchors_root, [anchors_root / "vectors.parquet"])
    prior_cache = tmp_path / "old-release-cache"
    for part in range(2):
        with DataStore.open(embedding.embedding_cache_path(str(prior_cache / "vectors"), part)) as store:
            with store.transaction() as transaction:
                for row in records[: execution.PARITY_SAMPLE_SIZE]:
                    key = embedding.text_record(row["description"], spec)["embedding_key"]
                    if embedding.embedding_cache_partition(key) == part:
                        transaction.write_object(key, vector.astype("<f4").tobytes())
    old_release = seal_json(str(tmp_path / "old-release.json"), {"embedding_spec": spec.model_dump(mode="json")})
    prior = seal_json(
        str(tmp_path / "prior-plan.json"),
        {"release_id": "prior", "catalog_target_load_id": "old-load", "embed_cache_root": str(prior_cache)},
    )
    root = tmp_path / "release"
    plan = seal_json(
        str(tmp_path / "plan.json"),
        {
            "release_id": "fixture",
            "source_revision": "a" * 40,
            "region_prefix": str(tmp_path) + "/",
            "release_root": str(root),
            "embed_cache_root": str(tmp_path / "new-release-cache"),
            "gpu_runtime": None,
            "prior": {"release_id": "prior", "load_id": "old-load"},
            "pins": {"prior_release": old_release.model_dump(mode="json"), "parity_receipt": None},
        },
    )
    corpus = seal_json(
        str(tmp_path / "corpus.json"),
        {
            "inventory": [{"id": source, "task_count": len(input_rows)}],
            "prepared_inputs": str(population),
            "prepared_descriptions": str(descriptions),
            "prepared_curriculum_embeddings": str(anchors_root),
        },
    )
    binding = execution.ExecutionBindingInputs(
        "fixture", plan, corpus, str(root / "embedding-execution"), str(tmp_path) + "/", 1, len(input_rows)
    )
    inputs = execution.prepare_inputs(binding, prior, revision="b" * 40, tree_sha="c" * 40, cluster="fixture")
    assert inputs.descriptions == description_ref
    reference = seal_json(str(tmp_path / "execution-inputs.json"), inputs.model_dump(mode="json"))
    monkeypatch.setattr(
        execution, "_worker", lambda inputs, repo_root, producer_revision: execution.verify_inputs(inputs)
    )
    return inputs, reference, binding


def parity_driver(reference, inputs, repo_root):
    code = {}
    for relative in execution.CACHE_KEY_CODE:
        path = repo_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((Path(execution.__file__).resolve().parents[4] / relative).read_bytes())
        code[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    driver = execution.ParityDriver(
        inputs=reference,
        inventory=execution.verified_inventory(inputs).reference,
        producer_revision="d" * 40,
        producer_tree_sha="e" * 40,
        cache_key_code=code,
        numerics=execution.CUDA_NUMERICS,
    )
    return seal_json(str(repo_root / "driver.json"), driver.model_dump(mode="json"))


def test_inventory_counts_exact_reuse_and_binds_a_complete_cpu_panel(tmp_path, frozen_inputs):
    inputs, reference, binding = frozen_inputs
    original = Path(inputs.plan.uri).read_bytes()
    receipt = execution.run_inventory(reference, repo_root=tmp_path)
    inventory = execution.EmbeddingCacheInventory.model_validate(read_ref(receipt))
    assert inventory.scanned_tasks == 2053
    assert inventory.scanned_descriptions == 2052
    assert inventory.ready_tasks == 2051
    assert inventory.unique_texts == 2051
    assert inventory.cache_hits == 2048 and inventory.cache_misses == 3
    assert inventory.hits_by_root[str(Path(inputs.cache_read_roots[-1]) / "vectors")] == 2048
    assert Path(inputs.plan.uri).read_bytes() == original
    bundle = read_ref(inventory.parity_bundle)
    assert bundle["sample_size"] == 2048
    assert bundle["min_vector_cosine"] == 0.999 and bundle["min_area_agreement"] == 0.995
    sample = ArtifactRef.model_validate(bundle["files"]["tasks.parquet"])
    table = pq.read_table(sample.uri).to_pylist()
    assert all(row["embedding_key"] == embedding.embedding_key(row["text"], inputs.spec) for row in table)
    execution.select_cpu(reference)
    selected = execution.execution_binding(binding)
    assert selected["gpu_runtime"] is None and selected["parity_receipt"] is None
    assert selected["cache_read_roots"] == list(inputs.cache_read_roots)
    with pytest.raises(ValueError, match="another frozen plan"):
        execution.execution_binding(replace(binding, plan=inputs.prior_plan), dry_run=True)


def test_policy_recut_requires_completed_cpu_selection_from_the_exact_data_execution(tmp_path, frozen_inputs):
    inputs, reference, binding = frozen_inputs
    continued = replace(
        binding,
        output_root=str(tmp_path / "new-publication"),
        selection_root=inputs.artifact_root,
        require_cpu_completion=True,
    )
    with pytest.raises(ValueError, match="complete CPU selection proof"):
        execution.execution_binding(continued, dry_run=True)
    execution.run_inventory(reference, repo_root=tmp_path)
    execution.select_cpu(reference)
    with pytest.raises(ValueError, match="full exact-key CPU completion"):
        execution.execution_binding(continued, dry_run=True)
    with pytest.raises(ValueError, match="another frozen plan"):
        execution.execution_binding(replace(continued, plan=inputs.prior_plan), dry_run=True)


def test_failed_strict_parity_cannot_select_an_accelerator(tmp_path, frozen_inputs, monkeypatch):
    inputs, reference, _ = frozen_inputs
    execution.run_inventory(reference, repo_root=tmp_path)

    def reject(*args):
        raise ValueError("Harrier cross-device parity failed")

    monkeypatch.setattr(execution, "validate_bundle", reject)
    with pytest.raises(ValueError, match="parity failed"):
        execution.run_parity(reference, parity_driver(reference, inputs, tmp_path), repo_root=tmp_path)
    assert not (Path(inputs.artifact_root) / execution.SELECTION_REFERENCE).exists()


def test_native_accelerator_dispatch_is_bounded_and_uses_cuda_dependencies():
    config = {
        "release_id": "fixture",
        "source_revision": "a" * 40,
        "corpus": {"uri": "corpus", "sha256": "b" * 64},
        "artifact_root": "output",
        "cache_root": "shared",
        "expected_source_count": 1,
        "expected_task_count": 100,
        "gpu_runtime": "H100",
        "parity_receipt": {"uri": "parity", "sha256": "c" * 64},
    }
    dispatch = _embed_dispatch(config)
    assert dispatch.resources.cpu == 16 and dispatch.resources.ram == "128g"
    assert dispatch.resources.device.variant == "H100"
    assert dispatch.dependency_groups is None
    config["parity_receipt"] = None
    with pytest.raises(ValueError, match="parity receipt"):
        _embed_dispatch(config)


def test_published_producer_binds_its_exact_legacy_cache_and_model(tmp_path):
    spec = harrier_embedding_spec()
    vector_root = tmp_path / "published-vectors"
    root = tmp_path / "historical-cache" / "vectors"
    config = json.loads(canonical_json({"spec": spec, "cache_root": str(root)}))
    record = ArtifactRecord(output_path=str(vector_root), config=config)
    write_record(record)
    release = {"lineage": {"task_vectors_root": str(vector_root)}}
    source = execution.published_cache_source(release, spec, str(tmp_path) + "/")
    assert source is not None and source.cache_root == str(root)
    assert source.spec == spec and len(source.records) == 1
    config = json.loads(
        canonical_json({"spec": spec.model_copy(update={"revision": "foreign"}), "cache_root": str(root)})
    )
    write_record(record.model_copy(update={"config": config}))
    with pytest.raises(ValueError, match="another model"):
        execution.published_cache_source(release, spec, str(tmp_path) + "/")
    with pytest.raises(ValueError, match="outside the registered region"):
        execution.published_cache_source(
            {"lineage": {"task_vectors_root": "s3://foreign/vector"}}, spec, "s3://registered/atlas/"
        )


def test_regional_validation_reads_pinned_producers_without_constructing_a_runtime(frozen_inputs, tmp_path, monkeypatch):
    inputs, _, _ = frozen_inputs
    corpus = read_ref(inputs.corpus)
    corpus.pop("prepared_descriptions")
    reference = seal_json(str(tmp_path / "ordinary-corpus.json"), corpus)
    inputs = inputs.model_copy(update={"corpus": reference})

    def construct_runtime(*args, **kwargs):
        raise AssertionError("A regional receipt validator must not construct a graph runtime")

    monkeypatch.setattr(execution, "run_stage", construct_runtime)
    monkeypatch.setattr(lazy, "marin_prefix", construct_runtime)
    assert execution.verify_inputs(inputs) == corpus


def test_parity_continuation_reuses_the_exact_panel_but_rejects_changed_key_code(frozen_inputs, tmp_path):
    inputs, reference, _ = frozen_inputs
    execution.run_inventory(reference, repo_root=tmp_path)
    driver_ref = parity_driver(reference, inputs, tmp_path)
    driver = execution.verify_parity_driver(driver_ref, reference, tmp_path)
    assert driver.inputs == reference and driver.producer_revision != inputs.producer_revision
    before = read_ref(execution.verified_inventory(inputs).inventory.parity_bundle)
    (tmp_path / execution.CACHE_KEY_CODE[0]).write_text("# changed rendering\n")
    with pytest.raises(ValueError, match="cache-key, rendering or routing"):
        execution.verify_parity_driver(driver_ref, reference, tmp_path)
    assert read_ref(execution.verified_inventory(inputs).inventory.parity_bundle) == before


@pytest.mark.parametrize("field", ["inputs", "inventory"])
def test_parity_continuation_rejects_foreign_panel_bindings(frozen_inputs, tmp_path, field):
    inputs, reference, _ = frozen_inputs
    execution.run_inventory(reference, repo_root=tmp_path)
    driver = read_ref(parity_driver(reference, inputs, tmp_path))
    driver[field] = inputs.prior_plan.model_dump(mode="json")
    foreign = seal_json(str(tmp_path / "foreign-driver.json"), driver)
    with pytest.raises(ValueError, match="frozen inventory or panel"):
        execution.verify_parity_driver(foreign, reference, tmp_path)


@pytest.mark.parametrize("wrong_bundle", [False, True])
def test_successful_policy_receipt_selects_only_its_frozen_panel_and_driver(
    frozen_inputs, tmp_path, monkeypatch, wrong_bundle
):
    inputs, reference, binding = frozen_inputs
    execution.run_inventory(reference, repo_root=tmp_path)
    driver_ref = parity_driver(reference, inputs, tmp_path)

    def qualified_cuda(bundle_uri, receipt_uri):
        seal_json(
            receipt_uri,
            {
                "accepted": True,
                "bundle_sha256": "f" * 64 if wrong_bundle else hashlib.sha256(Path(bundle_uri).read_bytes()).hexdigest(),
                "embedding_spec_sha256": execution.canonical_sha256(inputs.spec.model_dump(mode="json")),
                "thresholds": {"min_vector_cosine": 0.999, "min_area_agreement": 0.995},
                "numerics": asdict(execution.CUDA_NUMERICS),
                "torch": "qualified-torch",
                "cuda": "qualified-cuda",
                "gpu": "H100",
                "measurement": {
                    "rows": 2048,
                    "min_cosine": 1.0,
                    "p01_cosine": 1.0,
                    "mean_cosine": 1.0,
                    "area_agreement": 1.0,
                    "facet_agreement": {"subject_domain": 1.0},
                },
            },
        )

    monkeypatch.setattr(execution, "validate_bundle", qualified_cuda)
    if wrong_bundle:
        with pytest.raises(ValueError, match="frozen inventory bundle"):
            execution.run_parity(reference, driver_ref, repo_root=tmp_path)
        assert not (Path(inputs.artifact_root) / execution.SELECTION_REFERENCE).exists()
        return
    selection_ref = execution.run_parity(reference, driver_ref, repo_root=tmp_path)
    selection = execution.EmbeddingSelection.model_validate(read_ref(selection_ref))
    assert selection.inputs == reference and selection.parity_driver == driver_ref
    assert selection.parity_receipt is not None
    actual = execution.execution_binding(binding)
    assert actual["gpu_runtime"] == "H100" and actual["parity_receipt"] == selection.parity_receipt.model_dump(
        mode="json"
    )
