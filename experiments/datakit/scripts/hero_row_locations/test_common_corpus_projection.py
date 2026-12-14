# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check Common Corpus eligibility, original row order, and verifiable resume."""

import gc
import io
import weakref
from contextlib import contextmanager

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.datakit.scripts.hero_row_locations import (
    common_corpus_capacity,
    common_corpus_projection,
    finetranslations_resolver,
    original_rows,
    source_provider_projection,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_code.project import BoundedRemoteFile
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import sha256, stable_json


def test_projection_preserves_physical_offsets_after_filtering(tmp_path, monkeypatch):
    data = pa.table(
        {
            "identifier": ["a", "b", "c", "d", "e"],
            "text": ["first", "other type", "other language", "", "last"],
            "language": ["English", "English", "Spanish", "English", "English"],
            "open_type": ["Open Science", "Other", "Open Culture", "Open Science", "Open Culture"],
        }
    )
    path = tmp_path / "original.parquet"
    pq.write_table(data, path, row_group_size=2)
    encoded = path.read_bytes()
    file = {
        "index": 42,
        "rows": 5,
        "row_group_rows": [2, 2, 1],
        "provider_size": len(encoded),
        "payload_read_cap": 1 << 20,
        "retry_read_cap": 0,
    }

    @contextmanager
    def open_fixture(scope, file, *, read_cap, signed_location, retry_body_bytes, cache_block_size):
        assert signed_location == "local signed fixture"
        yield (
            BoundedRemoteFile(io.BytesIO(encoded), len(encoded), read_cap, cache_block_size=cache_block_size),
            {"provider_range_response_body_bytes": 0},
        )

    monkeypatch.setattr(common_corpus_capacity, "verified_cdn_location", lambda scope, file: "local signed fixture")
    monkeypatch.setattr(common_corpus_capacity, "open_original", open_fixture)
    coordinates, report = common_corpus_capacity.project_original({}, file)
    assert coordinates["file_index"].to_pylist() == [42, 42]
    assert coordinates["file_row"].to_pylist() == [0, 4]
    assert [group["eligible_rows"] for group in report["eligibility"]] == [1, 1, 1]
    assert report["physical_rows"] == 5 and report["projected_rows"] == 2
    clock = [0.0]

    def wait(delay):
        clock[0] += delay

    resolver = finetranslations_resolver.ScheduledResolver(
        0, 48, phase_seconds=0.3125, clock=lambda: clock[0], wait=wait
    )
    paced, paced_report = common_corpus_capacity.project_original(
        {}, file, resolver=resolver, cache_block_size=common_corpus_capacity.RETAINED_BLOCK_BYTES
    )
    assert paced.equals(coordinates)
    assert paced_report["ordered_coordinate_sha256"] == report["ordered_coordinate_sha256"]
    assert paced_report["eligibility"] == report["eligibility"]
    assert paced_report["transfer"] == report["transfer"]


def test_scan_resumes_from_verified_coordinates_without_reopening_original(tmp_path, monkeypatch):
    file = {"index": 0, "payload_read_cap": 100, "retry_read_cap": 8}
    plan = {"files": [file], "waves": [[0]], "scope": {}, "minimum_seconds_between_file_starts": 0}
    coordinates = pa.Table.from_arrays([[bytes(16)], [0], [2]], schema=original_rows.PROVIDER_SCHEMA)
    proof = {
        "physical_rows": 3,
        "projected_rows": 1,
        "ordered_coordinate_sha256": "0" * 64,
        "transfer": {
            "provider_range_response_body_bytes": 89,
            "provider_range_transient_errors": 0,
            "provider_range_throttles": 0,
        },
    }
    visited = []

    def project(scope, original, *, resolver, cache_block_size):
        visited.append(original["index"])
        return coordinates, proof

    monkeypatch.setattr(common_corpus_projection, "project_original", project)
    root = str(tmp_path / "projection")
    common_corpus_projection.scan_wave(plan, "test-plan", root, [0], 0, 1, tmp_path)
    common_corpus_projection.scan_wave(plan, "test-plan", root, [0], 0, 1, tmp_path)
    assert visited == [0]
    ref = common_corpus_projection.load_file_receipt(plan, "test-plan", root, 0)["coordinates"]
    assert original_rows.read_table(ref, original_rows.PROVIDER_SCHEMA, original_rows.MAX_FILE_WITNESSES).equals(
        coordinates
    )
    filesystem, key = common_corpus_projection.filesystem_for(ref["path"])
    with filesystem.open(key, "wb") as stream:
        stream.write(b"invalid Parquet payload")
    with pytest.raises(ValueError, match="digest differs"):
        common_corpus_projection.scan_wave(plan, "test-plan", root, [0], 0, 1, tmp_path)
    assert visited == [0]


def test_retained_blocks_bound_partial_retry_and_duplicate_range_bytes():
    original = bytes(range(128))
    retry_budget = 8

    class InterruptedOriginal(io.BytesIO):
        def __init__(self):
            super().__init__(original)
            self.response_bytes = 0

        def read(self, size=-1):
            if self.response_bytes == 0:
                self.response_bytes += min(size - 1, 20)
            if self.response_bytes + size > len(original) + retry_budget:
                raise ValueError("Original response exceeds file budget")
            self.response_bytes += size
            return super().read(size)

    unbuffered = InterruptedOriginal()
    with pytest.raises(ValueError, match="file budget"):
        BoundedRemoteFile(unbuffered, len(original), len(original)).read(len(original))

    retained = InterruptedOriginal()
    with BoundedRemoteFile(retained, len(original), len(original) * 2, cache_block_size=4) as reader:
        assert reader.read(len(original)) == original
        reader.seek(12)
        assert reader.read(50) == original[12:62]
        reader.seek(-10, io.SEEK_END)
        assert reader.read(20) == original[-10:]
    assert retained.response_bytes == len(original) + 3


def test_retained_blocks_are_released_when_each_original_closes():
    class ResponseBlock(bytearray):
        pass

    class OriginalWithTrackedResponses(io.BytesIO):
        def read(self, size=-1):
            response = ResponseBlock(super().read(size))
            responses.append(weakref.ref(response))
            return response

    original = bytes(range(128))
    responses = []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(12):
            with OriginalWithTrackedResponses(original) as stream:
                with BoundedRemoteFile(stream, len(original), len(original), cache_block_size=16) as reader:
                    assert reader.read(len(original)) == original
                    assert any(response() is not None for response in responses)
            assert all(response() is None for response in responses)
    finally:
        if gc_was_enabled:
            gc.enable()


def test_disjoint_assignment_preserves_original_response_ceiling():
    plan = {"files": [{"payload_read_cap": 10, "retry_read_cap": 2}, {"payload_read_cap": 25, "retry_read_cap": 4}]}
    assignment = {
        "schema": common_corpus_projection.ASSIGNMENT_SCHEMA,
        "plan_sha256": "pinned",
        "indices": [1],
        "ranks": 1,
        "maximum_range_response_bytes": 29,
    }
    assert common_corpus_projection.disjoint_file_assignment(plan, "pinned", assignment, 1) == [1]
    assignment["maximum_range_response_bytes"] += 1
    with pytest.raises(ValueError, match="approved byte scope"):
        common_corpus_projection.disjoint_file_assignment(plan, "pinned", assignment, 1)


def test_wave_cohorts_exhaust_tail_without_repeating_pilot():
    plan = {"waves": [[0, 2, 4], [1, 3, 5, 6, 7, 8, 9, 10]]}
    pilot = common_corpus_projection.wave_assignment(plan, 0, 1, 0, 1)
    next_wave = common_corpus_projection.wave_assignment(plan, 1, 3, 0, 1)
    remaining = common_corpus_projection.wave_assignment(plan, 1, 3, 1, 3)
    assert next_wave == [1, 6, 9]
    assert set(pilot).isdisjoint(next_wave)
    assert set(next_wave).isdisjoint(remaining)
    assert sorted(next_wave + remaining) == plan["waves"][1]


def test_early_carrier_is_the_same_at_full_original_file_seal(tmp_path, monkeypatch):
    revision = "1" * 40
    files = []
    for index, rows in enumerate((2, None)):
        path = f"common_corpus_1/subset_1_{index + 1}.parquet"
        files.append(
            {
                "index": index,
                "rows": rows,
                "uri": f"hf://datasets/PleIAs/common_corpus@{revision}/{path}",
                "repository_path": path,
                "provider_git_blob": "2" * 40,
                "provider_sha256": "3" * 64,
                "provider_size": 64,
                "payload_read_cap": 80,
                "retry_read_cap": 8,
            }
        )
    plan = {
        "scope": {"dataset": "PleIAs/common_corpus", "provider_revision": revision},
        "recipe": {},
        "normalized_main_output_dir": "normalized/frozen/main",
        "expected_provider_rows": 5,
        "normalized_rows": 1,
        "maximum_range_response_bytes": 176,
        "files": files,
    }
    digest = "4" * 64
    early = common_corpus_projection.compact_carrier(plan, digest)
    early_bytes = stable_json(early)
    early_path = tmp_path / "early_carrier.json"
    early_path.write_bytes(early_bytes)
    assert source_provider_projection.load_carrier(str(early_path), sha256(early_bytes), None) == early

    def fake_complete_file(plan, digest, root, index):
        return {
            "file": files[index],
            "physical_rows": (2, 3)[index],
            "projected_rows": 1,
            "read_bytes": 64,
            "coordinates": {},
        }

    monkeypatch.setattr(common_corpus_projection, "load_file_receipt", fake_complete_file)
    artifact = common_corpus_projection.seal_original_files(plan, digest, str(tmp_path / "complete"), tmp_path)
    sealed = common_corpus_projection.pinned_json(artifact["path"], artifact["sha256"])
    assert sealed["carrier"]["sha256"] == sha256(early_bytes)
    assert [item["raw_rows"] for item in sealed["files"]] == [2, 3]
    assert [item["rows"] for item in early["provider_files"]] == [2, None]


def test_packing_retains_duplicate_origins_and_actual_source(tmp_path):
    identifier = b"\x80" + bytes(15)
    input_rows = pa.Table.from_arrays([[identifier, identifier], [0, 0], [1, 3]], schema=original_rows.PROVIDER_SCHEMA)
    output = str(tmp_path / "originals")
    ref = original_rows.write_table(input_rows, tmp_path, "rows.parquet", output, original_rows.MAX_FILE_WITNESSES)
    scan = {
        "source": "dolma4pdfs",
        "provider_identity": "prior-original-files",
        "physical_rows": 5,
        "projected_rows": 2,
        "provider_bytes_read": 100,
        "carrier": {"sha256": "carrier-hash"},
        "files": [{"index": 0, "raw_rows": 5, "projected_rows": 2, "read_bytes": 100, "coordinates": ref}],
    }
    prior = {"path": "known-scan", "sha256": "scan-hash", "size": 10}
    common_corpus_projection.pack_projection(scan, prior, output, 0, 1, tmp_path)
    seal_pin = common_corpus_projection.seal_packed_projection(scan, prior, output, 1)
    assert seal_pin["carrier"] == scan["carrier"]
    seal = common_corpus_projection.pinned_json(seal_pin["path"], seal_pin["sha256"])
    assert seal["binding"]["source"] == "dolma4pdfs"
    [task_pin] = seal["tasks"]
    task = common_corpus_projection.pinned_json(task_pin["path"], task_pin["sha256"])
    assert original_rows.read_table(
        task["parts"]["128"], original_rows.PROVIDER_SCHEMA, original_rows.MAX_FILE_WITNESSES
    ).equals(input_rows)
