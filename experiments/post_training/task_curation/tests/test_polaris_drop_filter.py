# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the POLARIS-53K structural candidate filter and audited drop integration."""

import hashlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets.polaris.drop_filter import (
    AuditedDrop,
    AuditLabel,
    is_single_valued_reference,
    load_audited_drops,
    structural_flags,
)
from experiments.post_training.task_curation.datasets.polaris.tasks import convert


def _raw_row(locator: str, problem: str, answer: str) -> RawRow:
    return RawRow(
        id=f"polaris-53k-{locator}",
        source=Source(
            dataset="POLARIS-Project/Polaris-Dataset-53K",
            revision="296f8e34132e63f4a1d70e0dcc8bddebb43f03e4",
            row=locator,
            importer_revision="test",
        ),
        data={"problem": problem, "answer": answer, "difficulty": 0.5},
    )


def test_structural_flags_detects_multipart_and_missing_figure():
    numbered = structural_flags(
        "Solve:\n(1) Find x.\n(2) Find y.",
        "840",
    )
    assert numbered.numbered_parens
    assert numbered.strong_multipart
    assert numbered.single_ref
    assert numbered.is_candidate

    numbered_dot = structural_flags(
        "Uncle Li has 12 acres.\n1. What is total yield?\n2. What is the difference?",
        "90",
    )
    assert numbered_dot.numbered_dot
    assert numbered_dot.strong_multipart
    assert numbered_dot.is_candidate

    lettered = structural_flags(
        "Let p be prime.\na) Count coprime < p.\nb) Count coprime < p^2.",
        "p(p-1)",
    )
    assert lettered.lettered_rparen
    assert lettered.strong_multipart
    assert lettered.is_candidate

    missing_fig = structural_flags(
        "As shown in the figure, the area of square ABCD is 12. Find EF.",
        "5",
    )
    assert missing_fig.any_missing_fig
    assert missing_fig.is_candidate


def test_structural_flags_excludes_inline_asy_mcq_and_latex_thin_space():
    asy_prompt = "In the diagram, AB is parallel to DC. Find x. " "[asy] draw((0,0)--(8,5)); label('$A$',(0,0)); [/asy]"
    asy_flags = structural_flags(asy_prompt, "35")
    assert not asy_flags.any_missing_fig

    amc_prompt = "Find the area of triangle ABC.\n" r"$\textbf{(A)}\ 1 \qquad \textbf{(B)}\ 2 \qquad \textbf{(C)}\ 3$"
    amc_flags = structural_flags(amc_prompt, r"\textbf{(B)}")
    assert not amc_flags.lettered_parens
    assert not amc_flags.strong_multipart

    assert is_single_valued_reference(r"6\,")
    assert is_single_valued_reference(r"90\,")
    assert is_single_valued_reference("1,200")
    assert is_single_valued_reference("(6, 9)")
    assert not is_single_valued_reference("3, 5")
    assert not is_single_valued_reference("357 and 8281")


def test_load_audited_drops_verifies_sha256_and_rejects_non_drop_labels(tmp_path: Path):
    parquet_path = tmp_path / "drops.parquet"
    table = pa.table(
        {
            "locator": ["polaris-data-53K.jsonl:15137", "polaris-data-53K.jsonl:39087"],
            "label": ["MULTI_PARTIAL_KEY", "MISSING_FIGURE"],
            "rationale": ["Keys only part (5) of 5 parts", "Square ABCD diagram is omitted"],
        }
    )
    pq.write_table(table, parquet_path)
    digest = hashlib.sha256(parquet_path.read_bytes()).hexdigest()

    loaded = load_audited_drops(str(parquet_path), expected_sha256=digest)
    assert set(loaded) == {"polaris-data-53K.jsonl:15137", "polaris-data-53K.jsonl:39087"}
    assert loaded["polaris-data-53K.jsonl:15137"].label is AuditLabel.MULTI_PARTIAL_KEY
    assert loaded["polaris-data-53K.jsonl:39087"].label is AuditLabel.MISSING_FIGURE

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_audited_drops(str(parquet_path), expected_sha256="0" * 64)

    bad_path = tmp_path / "bad_drops.parquet"
    bad_table = pa.table({"locator": ["polaris-data-53K.jsonl:1"], "label": ["SINGLE"], "rationale": ["clean"]})
    pq.write_table(bad_table, bad_path)
    with pytest.raises(ValueError, match="non-drop label"):
        load_audited_drops(str(bad_path), expected_sha256=None)


def test_convert_applies_audited_drops_and_preserves_clean_rows():
    ctx = ConversionContext(inputs={}, grader_environment=None)
    drops = {
        "polaris-data-53K.jsonl:15137": AuditedDrop(
            locator="polaris-data-53K.jsonl:15137",
            label=AuditLabel.MULTI_PARTIAL_KEY,
            rationale="5-part prompt keyed only to part (5)",
        ),
        "polaris-data-53K.jsonl:39087": AuditedDrop(
            locator="polaris-data-53K.jsonl:39087",
            label=AuditLabel.MISSING_FIGURE,
            rationale="Depends on omitted diagram of square ABCD",
        ),
    }

    multipart_res = convert(
        _raw_row("polaris-data-53K.jsonl:15137", "(1) Find a. (2) Find b.", "840"),
        ctx,
        audited_drops=drops,
    )
    assert isinstance(multipart_res, ImportRejection)
    assert multipart_res.reason == "multipart_prompt_single_reference"

    fig_res = convert(
        _raw_row("polaris-data-53K.jsonl:39087", "As shown in the figure, find EF.", "5"),
        ctx,
        audited_drops=drops,
    )
    assert isinstance(fig_res, ImportRejection)
    assert fig_res.reason == "missing_figure"

    wrong_ref_res = convert(
        _raw_row("polaris-data-53K.jsonl:4342", "Find x.", "606"),
        ctx,
        audited_drops=drops,
    )
    assert isinstance(wrong_ref_res, ImportRejection)
    assert wrong_ref_res.reason == "invalid_reference"

    clean_res = convert(
        _raw_row("polaris-data-53K.jsonl:12026", "Compute 2 + 2.", "4"),
        ctx,
        audited_drops=drops,
    )
    assert isinstance(clean_res, TaskSpec)
