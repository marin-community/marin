# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from marin.datakit.sft_sources import all_sft_sources

from experiments.sft_new_mix.sources import (
    COMPETITIVE_PROGRAMMING_EXCLUSION_FILES,
    LEAN_SOURCE,
    LEAN_UPGRADE_FILE,
    candidate_sft_sources_v1,
)

_CPP_SOURCE = "nemotron_sft_v3/competitive_programming_v2/competitive_coding_cpp"


def test_accepted_science_preserves_duplicate_rows_and_serialized_text(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "artifacts"))
    all_sft_sources.cache_clear()
    original = all_sft_sources()
    candidate = candidate_sft_sources_v1()
    changed = {key for key in original if candidate[key] is not original[key]}
    assert changed == {LEAN_SOURCE} | {
        f"nemotron_sft_v3/science_v2/{part}" for part in ("rqa", "so", "syn_mcq", "vendor")
    } | {f"nemotron_sft_v3/competitive_programming_v2/{part}" for part in COMPETITIVE_PROGRAMMING_EXCLUSION_FILES}
    assert candidate.keys() == original.keys()
    assert all(
        candidate[key].rough_token_count_b == original[key].rough_token_count_b for key in original if key != LEAN_SOURCE
    )
    source = candidate["nemotron_sft_v3/science_v2/rqa"]
    text = (
        "<|start_header_id|>user<|end_header_id|>Keep this spacing:"
        + " " * 512
        + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
        '<|start_think|>Check it.<|end_think|><tool_call>{"name":"evaluate_code",'
        '"arguments":{"source_code":"print(2+2)"}}</tool_call><|eot_id|>'
    )
    directory = Path(source.normalize_steps[0].output_path) / "data/rqa"
    directory.mkdir(parents=True)
    with gzip.open(directory / "part-00000.jsonl.gz", "wt") as stream:
        for identity in ("original-a", "original-b"):
            stream.write(json.dumps({"id": identity, "text": text}) + "\n")
    with set_current_client(LocalClient()):
        source.normalized.fn(source.normalized.output_path)
    rows = pq.read_table(f"{source.normalized.output_path}/outputs/main").to_pylist()
    assert sorted((row["source_id"], row["text"]) for row in rows) == [
        ("original-a", text),
        ("original-b", text),
    ]
    all_sft_sources.cache_clear()


def test_audited_lean_source_keeps_the_rows_that_pass_on_lean_v4_34_1(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "artifacts"))
    all_sft_sources.cache_clear()
    original = all_sft_sources()[LEAN_SOURCE]
    download, upgrade, processed, _ = candidate_sft_sources_v1()[LEAN_SOURCE].chat_steps
    assert processed.deps == [download, upgrade]
    assert processed.output_path != original.chat_steps[1].output_path

    source = Path(download.output_path) / "data" / "lean.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text(
        "".join(
            json.dumps(
                {
                    "uuid": uuid,
                    "messages": [
                        {"role": "user", "content": "Prove that 1 + 1 = 2 in Lean 4."},
                        {"role": "assistant", "content": "```lean4\ntheorem two : 1 + 1 = 2 := by\n  norm_num\n```"},
                    ],
                }
            )
            + "\n"
            for uuid in ("failed-attempt", "passes-as-is")
        )
    )
    upgrade_file = Path(upgrade.output_path) / LEAN_UPGRADE_FILE
    upgrade_file.parent.mkdir(parents=True)
    with gzip.open(upgrade_file, "wt") as stream:
        stream.write(json.dumps({"uuid": "passes-as-is", "name": "two", "verified_by": "as_is", "lean": ""}) + "\n")
    with set_current_client(LocalClient()):
        processed.fn(processed.output_path)
    rows = [row for path in Path(processed.output_path).glob("*.parquet") for row in pq.read_table(path).to_pylist()]
    assert [row["source_id"] for row in rows] == ["passes-as-is"]
    all_sft_sources.cache_clear()


def test_audited_cpp_source_drops_the_rows_on_any_list(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "artifacts"))
    all_sft_sources.cache_clear()
    original = all_sft_sources()[_CPP_SOURCE]
    download, exclusions, processed, _ = candidate_sft_sources_v1()[_CPP_SOURCE].chat_steps
    assert processed.deps == [download, exclusions]
    assert processed.name == original.chat_steps[1].name
    assert processed.output_path != original.chat_steps[1].output_path

    answers = {
        "does-not-compile": "```cpp\nint main() { return total; }\n```",
        "fails-official-tests": "```cpp\nint main() { return 1; }\n```",
        "valid-row": "```cpp\nint main() { return 0; }\n```",
    }
    source = Path(download.output_path) / "data" / "competitive_programming_cpp_00.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text(
        "".join(
            json.dumps(
                {
                    "uuid": uuid,
                    "messages": [
                        {"role": "user", "content": "Exit with status 0."},
                        {"role": "assistant", "content": answer},
                    ],
                }
            )
            + "\n"
            for uuid, answer in answers.items()
        )
    )
    exclusion_files = COMPETITIVE_PROGRAMMING_EXCLUSION_FILES["competitive_coding_cpp"]
    for exclusion_file, uuid in zip(exclusion_files, ["does-not-compile", "fails-official-tests"], strict=True):
        exclusion_list = Path(exclusions.output_path) / exclusion_file
        exclusion_list.parent.mkdir(parents=True)
        pq.write_table(pa.table({"uuid": [uuid]}), exclusion_list)
    with set_current_client(LocalClient()):
        processed.fn(processed.output_path)
    rows = [row for path in Path(processed.output_path).glob("*.parquet") for row in pq.read_table(path).to_pylist()]
    assert [row["source_id"] for row in rows] == ["valid-row"]
    all_sft_sources.cache_clear()
