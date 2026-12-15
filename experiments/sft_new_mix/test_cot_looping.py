# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from marin.datakit.cot_looping import CotLoopingRule
from marin.datakit.normalize import NormalizedData
from marin.datakit.sft_sources import all_sft_sources
from marin.execution.artifact import read_artifact, write_artifact

from experiments.sft_new_mix.cot_looping import (
    COT_LOOPING_FILTERS,
    LeafFilter,
    drop_cot_looping_rows,
    with_cot_looping_filter,
    without_cot_looping,
)
from experiments.sft_new_mix.sources import candidate_sft_sources_v1

USER = "<|start_header_id|>user<|end_header_id|>\n\nCount the lattice points.<|eot_id|>"
STEP = "We count the solutions of the equation by splitting it into cases on the parity of x. "


def _render(thought: str, visible: str) -> str:
    assistant = (
        f"<|start_header_id|>assistant<|end_header_id|>\n\n<|start_think|>{thought}<|end_think|>{visible}<|eot_id|>"
    )
    return USER + assistant


LOOPING = _render(
    STEP * 3
    + "So the total = 42. "
    + "".join(
        f"Wait, let me recheck case {index} because the parity split might double count the boundary. "
        f"Recomputing case {index}, the total = 42. "
        for index in range(8)
    ),
    "$\\boxed{42}$",
)
# Dense rechecking that reaches the answer only at the end: looping prose, but legitimate for math.
VERIFYING = _render(
    STEP * 3
    + "".join(
        f"Wait, let me recheck case {index} because the parity split might double count the boundary. "
        for index in range(8)
    )
    + "So the total = 42.",
    "$\\boxed{42}$",
)
CLEAN = _render(STEP * 4 + "Adding the cases, the total = 42.", "$\\boxed{42}$")
UNSCREENABLE = USER + "<|start_header_id|>assistant<|end_header_id|>\n\nNo reasoning here.<|eot_id|>"


def _output_paths(sources) -> dict[str, tuple[str, ...]]:
    return {name: tuple(step.output_path for step in source.normalize_steps) for name, source in sources.items()}


def test_filter_is_opt_in_and_keeps_existing_step_identities(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "artifacts"))
    all_sft_sources.cache_clear()
    candidate = candidate_sft_sources_v1()
    registry_paths = _output_paths(all_sft_sources())
    candidate_paths = _output_paths(candidate)

    filtered = with_cot_looping_filter(candidate)

    assert _output_paths(all_sft_sources()) == registry_paths
    assert _output_paths(candidate_sft_sources_v1()) == candidate_paths
    assert filtered.keys() == candidate.keys()
    assert {name for name in candidate if filtered[name] is not candidate[name]} == set(COT_LOOPING_FILTERS)
    for name in COT_LOOPING_FILTERS:
        steps = filtered[name].normalize_steps
        assert tuple(step.output_path for step in steps[:-1]) == candidate_paths[name]
        assert steps[-1].deps == [candidate[name].normalized]
        assert filtered[name].normalized is steps[-1]
        assert filtered[name].rough_token_count_b == pytest.approx(
            candidate[name].rough_token_count_b * COT_LOOPING_FILTERS[name].kept_token_fraction
        )


def test_filter_step_identity_depends_on_its_rule(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "artifacts"))
    all_sft_sources.cache_clear()
    source = candidate_sft_sources_v1()["nemotron_sft_v3/math_v3/train"]
    prose = without_cot_looping(source, LeafFilter(CotLoopingRule.PROSE, 1.0))
    both = without_cot_looping(source, LeafFilter(CotLoopingRule.PROSE_AND_ANSWER_RESTATED, 1.0))

    assert prose.normalized.output_path != both.normalized.output_path
    assert prose.normalize_steps[:-1] == both.normalize_steps[:-1]


def _write_normalized(directory, rows: list[dict], schema: pa.Schema) -> str:
    main = directory / "outputs" / "main"
    main.mkdir(parents=True)
    for index, shard in enumerate((rows[:2], rows[2:])):  # two input shards
        pq.write_table(pa.Table.from_pylist(shard, schema=schema), main / f"part-{index:05d}-of-00002.parquet")
    write_artifact(
        NormalizedData(main_output_dir=str(main), dup_output_dir=str(directory / "outputs" / "dups"), counters={}),
        str(directory),
    )
    return str(directory)


@pytest.mark.parametrize(
    ("rule", "kept"),
    [
        (CotLoopingRule.PROSE, ["clean", "unscreenable"]),
        (CotLoopingRule.PROSE_AND_ANSWER_RESTATED, ["clean", "unscreenable", "verifying"]),
    ],
)
def test_drop_step_removes_looping_rows_and_preserves_schema(tmp_path, rule, kept):
    schema = pa.schema([pa.field("id", pa.string(), nullable=False), pa.field("text", pa.string(), nullable=False)])
    rows = [
        {"id": "looping", "text": LOOPING},
        {"id": "clean", "text": CLEAN},
        {"id": "verifying", "text": VERIFYING},
        {"id": "unscreenable", "text": UNSCREENABLE},
    ]
    normalized_path = _write_normalized(tmp_path / "normalized", rows, schema)
    output_path = str(tmp_path / "filtered")

    with set_current_client(LocalClient()):
        result = drop_cot_looping_rows(normalized_path=normalized_path, output_path=output_path, rule=rule)

    table = pq.read_table(f"{output_path}/outputs/main")
    assert sorted(table.column("id").to_pylist()) == kept
    assert table.schema.equals(schema)
    assert len(list((tmp_path / "filtered" / "outputs" / "main").glob("*.parquet"))) == 2
    assert result.main_output_dir == f"{output_path}/outputs/main"
    assert result.dup_output_dir == read_artifact(normalized_path, NormalizedData).dup_output_dir
    assert result.counters["cot_looping/dropped"] == len(rows) - len(kept)
    assert result.counters["cot_looping/kept"] == len(kept)
    assert result.counters["cot_looping/skipped/missing_open_thought"] == 1
