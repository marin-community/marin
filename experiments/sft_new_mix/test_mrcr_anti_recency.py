# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from experiments.sft_new_mix import mrcr_anti_recency as mrcr


def test_each_cache_step_builds_from_the_pinned_download_under_its_own_identity():
    steps = mrcr.mrcr_cache_steps()
    download = mrcr.mrcr_download_step()
    assert all(step.dep_names == [download.name_with_hash] for step in steps.values())
    assert len({step.output_path for step in steps.values()}) == len(steps)


def _row(row_id: str, pillar: str, reasoning: str = "why") -> dict:
    reply = {"role": "assistant", "content": "answer", "reasoning_content": reasoning}
    return {"id": row_id, "pillar": pillar, "messages": [{"role": "user", "content": "q"}, reply]}


def _write(path, rows) -> str:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def test_slice_rows_selects_one_pillar(tmp_path):
    rows = [_row("a", "pillar2"), _row("b", "pillar3"), _row("c", "pillar2")]
    path = _write(tmp_path / "rows.jsonl", rows)
    assert [row["id"] for row in mrcr.slice_rows(path, "pillar2")] == ["a", "c"]


@pytest.mark.parametrize(
    ("row", "message"),
    [(_row("d", "pillar9"), "unknown pillar"), (_row("e", "pillar3", reasoning=""), "reasoning_content")],
)
def test_slice_rows_rejects_rows_outside_the_dataset_contract(tmp_path, row, message):
    path = _write(tmp_path / "rows.jsonl", [row])
    with pytest.raises(ValueError, match=message):
        list(mrcr.slice_rows(path, "pillar2"))
