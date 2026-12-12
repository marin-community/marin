# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import random

import numpy as np
import pandas as pd

from experiments.datakit.decontam.encoder.labels import write_batches
from experiments.datakit.decontam.encoder.semantic import (
    ChunkStrategy,
    Record,
    flatten_record_chunks,
    gate_for_judging,
    item_embed_text,
    merge_judged_removals,
    record_chunks,
    record_excerpt,
    select_record_candidates,
)


def test_record_chunks_and_flatten_support_prefix_and_uniform_strategies():
    text = "".join(f"[{i:04d}]" for i in range(1000))  # 6,000 chars
    prefix = record_chunks(text, chunk_chars=1000, stride=500, max_chunks=3, strategy=ChunkStrategy.PREFIX)
    assert [offset for offset, _ in prefix] == [0, 500, 1000]
    assert all(len(chunk) == 1000 for _, chunk in prefix)

    sampled = record_chunks(
        text, chunk_chars=1000, stride=500, max_chunks=4, strategy=ChunkStrategy.UNIFORM, rng=random.Random(7)
    )
    assert len(sampled) == 4
    offsets = [offset for offset, _ in sampled]
    assert offsets == sorted(offsets) and offsets[-1] > 1000
    assert record_chunks("") == []

    flat = flatten_record_chunks(
        [Record("r0", text), Record("r1", "short")], max_chunks=2, strategy=ChunkStrategy.PREFIX
    )
    assert [(chunk.owner, chunk.start) for chunk in flat] == [(0, 0), (0, 500), (1, 0)]


def test_select_record_candidates_deduplicates_excludes_stage1_and_cuts_excerpts():
    records = [
        Record("r0", "A" * 1500 + "TARGET_PARAPHRASE" + "B" * 1500),
        Record("r1", "Short clean record."),
    ]
    # Record 0 has two chunks matching item 0 (keep higher sim 0.91 at offset 1400), item 1 (already in stage 1 -> skip),
    # and item 2 (sim 0.84 -> keep). Record 1 is below min_similarity 0.78 -> dropped.
    chunks = flatten_record_chunks(records, max_chunks=2, strategy=ChunkStrategy.PREFIX)
    assert len(chunks) == 3
    best_indices = np.array([[0, 1], [0, 2], [0, 1]], dtype=np.int64)
    best_sims = np.array([[0.82, 0.95], [0.91, 0.84], [0.65, 0.50]], dtype=np.float32)
    item_ids = np.array(["i0", "i1", "i2"], dtype=object)
    item_evals = np.array(["mmlu", "gsm8k", "careqa"], dtype=object)

    out = select_record_candidates(
        records,
        chunks,
        best_indices,
        best_sims,
        item_ids,
        item_evals,
        shard="s3://bucket/normalized/sft/x/part-0.parquet",
        min_similarity=0.78,
        top_per_record=5,
        stage1_pairs={("r0", "i1")},
    )
    assert list(out["record"]) == ["r0", "r0"]
    assert list(out["item"]) == ["i0", "i2"]
    assert list(out["eval"]) == ["mmlu", "careqa"]
    assert out.iloc[0]["sim"] > out.iloc[1]["sim"]
    assert "TARGET_PARAPHRASE" in out.iloc[0]["right"]
    assert item_embed_text("Q?", ["a", "b"]) == "Q?\nA. a\nB. b"
    assert item_embed_text("Q?", np.array([], dtype=object)) == "Q?"
    assert item_embed_text("Q?", np.array(["a", "b"], dtype=object)) == "Q?\nA. a\nB. b"
    assert record_excerpt("0123456789", 4, chunk_chars=2, context=2) == "234567"


def test_gate_for_judging_assigns_strata_and_prefers_model_hits_per_record(tmp_path):
    scored = pd.DataFrame(
        [
            # r0 has both a sim_high hit (sim=0.92, score=0.1) and a model hit (sim=0.80, score=0.75) -> keep model hit.
            {"shard": "s0", "record": "r0", "item": "i_sim", "eval": "e", "sim": 0.92, "score": 0.10, "right": "x"},
            {"shard": "s0", "record": "r0", "item": "i_mod", "eval": "e", "sim": 0.80, "score": 0.75, "right": "y"},
            # r1 passes sim_high only (paraphrase/translation missed by stage 2).
            {"shard": "s0", "record": "r1", "item": "i_para", "eval": "e", "sim": 0.88, "score": 0.05, "right": "z"},
            # r2 fails both gates -> dropped.
            {"shard": "s0", "record": "r2", "item": "i_low", "eval": "e", "sim": 0.82, "score": 0.20, "right": "w"},
        ]
    )
    gated = gate_for_judging(scored, score_gate=0.6, sim_gate=0.85)
    by_rec = gated.set_index("record")
    assert set(by_rec.index) == {"r0", "r1"}
    assert by_rec.loc["r0", "item"] == "i_mod" and by_rec.loc["r0", "stratum"] == "model"
    assert by_rec.loc["r1", "item"] == "i_para" and by_rec.loc["r1", "stratum"] == "sim_high"
    assert gated["uid"].nunique() == 2

    gated["question"] = ["Q0", "Q1"]
    gated["choices"] = [["a", "b"], []]
    gated["answer"] = ["a", ""]
    gated["passage"] = ["", "P1"]
    write_batches(gated, str(tmp_path / "judge_tasks"), batches=2)
    assert (tmp_path / "judge_tasks" / "pairs.parquet").exists()
    batch_lines = [
        json.loads(line)
        for p in sorted((tmp_path / "judge_tasks" / "batches").glob("batch_*.jsonl"))
        for line in p.read_text().splitlines()
        if line.strip()
    ]
    assert {row["uid"] for row in batch_lines} == set(gated["uid"])


def test_merge_judged_removals_requires_unanimous_copy_or_edited(tmp_path):
    pairs = pd.DataFrame(
        [
            {"uid": "u1", "shard": "s0", "record": "r1", "item": "i1", "eval": "mmlu", "stratum": "model"},
            {"uid": "u2", "shard": "s0", "record": "r2", "item": "i2", "eval": "careqa", "stratum": "sim_high"},
            {"uid": "u3", "shard": "s0", "record": "r3", "item": "i3", "eval": "mmlu", "stratum": "model"},
        ]
    )
    for judge_name, labels in (
        (
            "glm-5.3",
            [
                {"uid": "u1", "label": "EDITED", "answer": "YES", "note": "reworded"},
                {"uid": "u2", "label": "COPY", "answer": "NO", "note": "exact"},
                {"uid": "u3", "label": "VARIANT", "answer": "NA", "note": "different numbers"},
            ],
        ),
        (
            "deepseek-v4.1-flash",
            [
                {"uid": "u1", "label": "COPY", "answer": "YES", "note": "same question"},
                {"uid": "u2", "label": "GENERIC", "answer": "NA", "note": "split decision"},
                {"uid": "u3", "label": "VARIANT", "answer": "NA", "note": "different numbers"},
            ],
        ),
    ):
        judge_dir = tmp_path / judge_name
        judge_dir.mkdir()
        (judge_dir / "batch_000.jsonl").write_text("\n".join(json.dumps(row) for row in labels) + "\n")

    removals = merge_judged_removals(pairs, str(tmp_path), judges=("glm-5.3", "deepseek-v4.1-flash"))
    assert list(removals["uid"]) == ["u1"]
    assert list(removals["record"]) == ["r1"]
