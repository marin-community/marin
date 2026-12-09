# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from experiments.grug.moe_hero_ep.hero_recipe import HERO_MODEL_CONFIG
from experiments.sft_new_mix import mrcr_anti_recency as mrcr


def test_every_slice_and_pillar_builds_from_the_pinned_download_at_the_hero_context():
    steps = mrcr.mrcr_cache_steps()
    assert sorted(steps) == ["30k/pillar2", "30k/pillar3", "v4e/pillar2", "v4e/pillar3"]
    download = mrcr.mrcr_download_step()
    assert {step.dep_names[0] for step in steps.values()} == {download.name_with_hash}
    assert len({step.name_with_hash for step in steps.values()}) == 4
    assert mrcr.SEQ_LEN == HERO_MODEL_CONFIG.max_seq_len
    assert all(step.hash_attrs["revision"] == mrcr.MRCR_REVISION for step in steps.values())


def test_slice_rows_selects_one_pillar_and_rejects_unknown_pillars(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [{"id": "a", "pillar": "pillar2"}, {"id": "b", "pillar": "pillar3"}, {"id": "c", "pillar": "pillar2"}]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert [row["id"] for row in mrcr.slice_rows(str(path), "pillar2")] == ["a", "c"]

    path.write_text(json.dumps({"id": "d", "pillar": "pillar9"}) + "\n")
    with pytest.raises(ValueError, match="unknown pillar"):
        list(mrcr.slice_rows(str(path), "pillar2"))
