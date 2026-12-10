# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for code-backed evaluation policy documentation rendering and verification."""

from pathlib import Path

import pytest
from rigging.config_discovery import find_project_root

from experiments.evaluation.policy.doc_anchors import code_link, resolve_anchor
from experiments.evaluation.policy.doc_lint import EvidenceViolationKind
from experiments.evaluation.policy.docs import (
    DEFAULT_DOCS_RELPATH,
    check_docs,
    write_docs,
)
from experiments.evaluation.policy.versions import POLICIES

_ROOT = find_project_root()
assert _ROOT is not None
ROOT: Path = _ROOT
TRIAL_POLICY = POLICIES["marin-2026-11-20-trial"]


def test_checked_in_evaluation_docs_match_code_and_anchors():
    results = check_docs(
        ROOT / DEFAULT_DOCS_RELPATH,
        policy=None,
        root=ROOT,
    )
    failures = [
        f"{result.path.relative_to(ROOT)}: stale={result.stale_blocks} "
        f"anchors={result.anchor_errors} evidence={result.evidence_errors} coverage={result.coverage_errors}"
        for result in results
        if not result.ok
    ]
    assert not failures, "\n".join(failures)


def test_stale_block_is_detected_and_refreshed_without_touching_prose(tmp_path: Path):
    doc = tmp_path / "runtime.md"
    doc.write_text(
        "# Runtime\n\nIntro prose.\n\n"
        "<!-- BEGIN GENERATED: runtime:harnesses -->\nstale content\n<!-- END GENERATED: runtime:harnesses -->\n\n"
        "Closing prose.\n",
        encoding="utf-8",
    )

    before = check_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT)
    assert len(before) == 1
    assert before[0].stale_blocks == ("runtime:harnesses",)
    assert not before[0].anchor_errors

    changed = write_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT)
    assert changed == (doc,)

    after_text = doc.read_text(encoding="utf-8")
    assert "Intro prose." in after_text
    assert "Closing prose." in after_text
    assert "<!-- END GENERATED: runtime:harnesses -->" in after_text

    after = check_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT)
    assert all(result.ok for result in after)


def test_anchor_digest_drift_fails_check_and_refreshes_only_with_update_anchors(tmp_path: Path):
    doc = tmp_path / "anchored.md"
    doc.write_text(
        "---\n"
        "code_anchors:\n"
        "  - target: marin.evaluation.task_worker:MODEL_REQUEST_RETRIES\n"
        "    sha256: '0000000000000000000000000000000000000000000000000000000000000000'\n"
        "---\n# Anchored\n",
        encoding="utf-8",
    )

    checked = check_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT)
    assert not checked[0].ok
    assert any("MODEL_REQUEST_RETRIES" in err for err in checked[0].anchor_errors)

    with pytest.raises(ValueError, match="MODEL_REQUEST_RETRIES"):
        write_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT, update_anchors=False)

    write_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT, update_anchors=True)
    refreshed = check_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT)
    assert all(result.ok for result in refreshed)


def test_unresolved_anchor_fails_even_with_update_anchors(tmp_path: Path):
    doc = tmp_path / "broken.md"
    doc.write_text(
        "---\ncode_anchors:\n"
        "  - target: marin.evaluation.task_worker:DOES_NOT_EXIST\n"
        "    sha256: pending\n---\n# Broken\n",
        encoding="utf-8",
    )

    checked = check_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT)
    assert not checked[0].ok
    assert any("DOES_NOT_EXIST" in err for err in checked[0].anchor_errors)

    with pytest.raises(ValueError, match="DOES_NOT_EXIST"):
        write_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT, update_anchors=True)


def test_release_ref_rewrites_github_permalinks_with_line_range():
    resolved = resolve_anchor("marin.rollouts.evaluation:RETRYABLE_ERRORS", ROOT)
    assert resolved.start_line is not None and resolved.end_line is not None
    link = code_link(resolved, ref="eval-policy-marin-2026-12-10")
    assert "/blob/eval-policy-marin-2026-12-10/lib/marin/src/marin/rollouts/evaluation.py#L" in link


def test_duplicate_benchmark_declaration_is_rejected(tmp_path: Path):
    benchmarks_dir = tmp_path / "benchmarks"
    benchmarks_dir.mkdir()
    (benchmarks_dir / "a.md").write_text("---\nbenchmarks:\n  - mrcr\n---\n# A\n", encoding="utf-8")
    (benchmarks_dir / "b.md").write_text("---\nbenchmarks:\n  - mrcr\n---\n# B\n", encoding="utf-8")
    (tmp_path / "policy.md").write_text(
        "<!-- BEGIN GENERATED: policy:marin-2026-11-20-trial:evaluations -->\n"
        "<!-- END GENERATED: policy:marin-2026-11-20-trial:evaluations -->\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mrcr"):
        check_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT)


def test_policy_blocks_render_cleanly_for_registered_policy(tmp_path: Path):
    doc = tmp_path / "policy.md"
    doc.write_text(
        "# Trial\n\n"
        "<!-- BEGIN GENERATED: policy:marin-2026-11-20-trial:summary -->\n"
        "<!-- END GENERATED: policy:marin-2026-11-20-trial:summary -->\n\n"
        "<!-- BEGIN GENERATED: policy:marin-2026-11-20-trial:baselines -->\n"
        "<!-- END GENERATED: policy:marin-2026-11-20-trial:baselines -->\n\n"
        "<!-- BEGIN GENERATED: policy:marin-2026-11-20-trial:evaluations -->\n"
        "<!-- END GENERATED: policy:marin-2026-11-20-trial:evaluations -->\n",
        encoding="utf-8",
    )
    write_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT)
    text = doc.read_text(encoding="utf-8")
    assert "`marin-2026-11-20-trial`" in text
    assert "`eval-policy-marin-2026-11-20-trial`" in text
    assert all(result.ok for result in check_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT))


def test_evidence_linter_rejects_unsubstantiated_caveats_and_private_body_links(tmp_path: Path):
    doc = tmp_path / "bench.md"
    doc.write_text(
        "---\n"
        "internal_evidence:\n"
        "  - kind: echo\n"
        "    url: https://echo.marina.oa.dev/wiki/123\n"
        "    note: Internal judge audit\n"
        "---\n"
        "# Bench\n\n"
        "## Known Limitations\n\n"
        "- Unsupported claim with no citation.\n"
        "- Private link [dashboard](https://evaldash.marina.oa.dev/runs/1).\n"
        "- Substantiated claim ([PR #12667](https://github.com/marin-community/marin/pull/12667)).\n",
        encoding="utf-8",
    )
    results = check_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT)
    assert len(results) == 1
    assert not results[0].ok
    kinds = [violation.kind for violation in results[0].evidence_errors]
    assert kinds == [EvidenceViolationKind.PRIVATE_LINK, EvidenceViolationKind.UNSUBSTANTIATED_CAVEAT]

    doc.write_text(
        "---\n"
        "internal_evidence:\n"
        "  - kind: evaldash\n"
        "    url: https://evaldash.marina.oa.dev/runs/1\n"
        "    note: Verified run\n"
        "---\n"
        "# Bench\n\n"
        "## Known Limitations\n\n"
        "- Substantiated claim ([PR #12667](https://github.com/marin-community/marin/pull/12667)).\n",
        encoding="utf-8",
    )
    clean = check_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT)
    assert all(result.ok for result in clean)


def test_missing_policy_docs_reported_as_coverage_errors(tmp_path: Path):
    results = check_docs(
        tmp_path,
        policy=TRIAL_POLICY,
        root=ROOT,
        require_all_baselines=True,
        require_all_benchmarks=True,
    )
    coverage = [error for result in results for error in result.coverage_errors]
    assert coverage
    assert not any(result.anchor_errors for result in results)


def test_benchmark_block_renders_pinned_sources_variants_and_code_provenance(tmp_path: Path):
    benchmarks_dir = tmp_path / "benchmarks"
    benchmarks_dir.mkdir()
    doc = benchmarks_dir / "arc-agi-2.md"
    doc.write_text(
        "---\nbenchmarks:\n  - arc-agi-2\n---\n"
        "# ARC-AGI-2\n\n"
        "<!-- BEGIN GENERATED: benchmark:arc-agi-2 -->\n"
        "<!-- END GENERATED: benchmark:arc-agi-2 -->\n",
        encoding="utf-8",
    )
    write_docs(tmp_path, policy=None, root=ROOT)
    text = doc.read_text(encoding="utf-8")
    assert "### Pinned Sources" in text
    assert "`arc-agi-2`" in text
    assert "best-of-trials" in text
    assert all(result.ok for result in check_docs(tmp_path, policy=None, root=ROOT))
