# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for code-backed evaluation policy documentation rendering, linting, and release gating."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner
from evalrecords.policy_release import PolicyRelease
from rigging.config_discovery import find_project_root

from experiments.evaluation import cli as eval_cli
from experiments.evaluation.benchmarks.long_context import (
    GRAPHWALKS_MIN_OUTPUT_TOKENS,
    GRAPHWALKS_OUTPUT_BUDGET_MULTIPLIER,
    GRAPHWALKS_REASONING_RESERVE,
)
from experiments.evaluation.policy import commands as policy_cli
from experiments.evaluation.policy.doc_lint import EvidenceViolationKind, check_evidence, lint_docs_dir
from experiments.evaluation.policy.docs import (
    DEFAULT_DOCS_RELPATH,
    MODELS_SUBDIR,
    check_docs,
    read_docs_snapshot,
    render_benchmark_block,
    render_model_block,
    render_policy_evaluations,
    write_docs,
)
from experiments.evaluation.policy.release import ReleaseCandidate
from experiments.evaluation.policy.versions import POLICIES

_ROOT = find_project_root()
assert _ROOT is not None
ROOT: Path = _ROOT
TRIAL_POLICY = POLICIES["marin-2026-11-20-trial"]


def test_checked_in_evaluation_docs_pass_evidence_lint_and_model_renderers():
    """Checked-in public docs pass evidence checks and every checked-in model card renders against live catalog."""
    docs_dir = ROOT / DEFAULT_DOCS_RELPATH
    assert lint_docs_dir(docs_dir) == []
    for path in sorted((docs_dir / MODELS_SUBDIR).glob("*.md")):
        if path.name == "index.md":
            continue
        rendered = render_model_block(path.stem, ROOT, "main")
        assert f"`{path.stem}`" in rendered
        assert check_evidence({}, rendered) == ()


def test_object_store_baseline_renders_without_leaking_private_uri():
    rendered = render_model_block("snowball", ROOT, "main")
    assert "object-store checkpoint" in rendered
    assert "s3://" not in rendered
    assert check_evidence({}, rendered) == ()


def test_stale_block_refreshes_without_touching_prose_or_frontmatter_comments(tmp_path: Path):
    doc = tmp_path / "runtime.md"
    doc.write_text(
        "---\n"
        "# Hand-written YAML comment that must survive block refreshes.\n"
        "code_anchors:\n"
        "  - marin.evaluation.task_worker:MODEL_REQUEST_RETRIES\n"
        "---\n"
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
    assert "# Hand-written YAML comment that must survive block refreshes." in after_text
    assert "Intro prose." in after_text
    assert "Closing prose." in after_text
    assert all(result.ok for result in check_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT))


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
    assert all(result.ok for result in check_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT))


def test_write_docs_is_atomic_when_another_file_has_broken_anchor(tmp_path: Path):
    good = tmp_path / "a_good.md"
    good_original = (
        "# Good\n\n" "<!-- BEGIN GENERATED: runtime:thresholds -->\nstale\n<!-- END GENERATED: runtime:thresholds -->\n"
    )
    good.write_text(good_original, encoding="utf-8")
    bad = tmp_path / "z_bad.md"
    bad.write_text(
        "---\ncode_anchors:\n"
        "  - target: marin.evaluation.task_worker:DOES_NOT_EXIST\n"
        "    sha256: pending\n---\n# Broken\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="DOES_NOT_EXIST"):
        write_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT, update_anchors=True)
    assert good.read_text(encoding="utf-8") == good_original


def test_two_successive_releases_preserve_prior_policy_page_and_record_snapshot(tmp_path: Path, monkeypatch):
    v1 = TRIAL_POLICY
    v2 = replace(TRIAL_POLICY, version="marin-2026-12-99-test", base=v1.version)
    monkeypatch.setitem(POLICIES, v2.version, v2)

    index_doc = tmp_path / "index.md"
    index_doc.write_text(
        "# Eval Policies\n\n<!-- BEGIN GENERATED: docs:policy-banner -->\n<!-- END GENERATED: docs:policy-banner -->\n",
        encoding="utf-8",
    )
    policies_dir = tmp_path / "policies"
    policies_dir.mkdir()
    v1_doc = policies_dir / f"{v1.version}.md"
    v1_doc.write_text(
        f"# {v1.version}\n\n"
        "<!-- BEGIN GENERATED: docs:policy-banner -->\n<!-- END GENERATED: docs:policy-banner -->\n\n"
        f"<!-- BEGIN GENERATED: policy:{v1.version}:summary -->\n<!-- END GENERATED: policy:{v1.version}:summary -->\n",
        encoding="utf-8",
    )
    v1_ref = f"eval-policy-{v1.version}"
    write_docs(tmp_path, policy=v1, root=ROOT, ref="main")
    assert f"tree/{v1_ref}" not in index_doc.read_text(encoding="utf-8")

    write_docs(tmp_path, policy=v1, root=ROOT, ref=v1_ref)
    assert f"tree/{v1_ref}" in index_doc.read_text(encoding="utf-8")
    v1_frozen = v1_doc.read_text(encoding="utf-8")
    assert f"Policy snapshot: `{v1.version}`" in v1_frozen
    assert f"blob/{v1_ref}/" in v1_frozen
    assert read_docs_snapshot(tmp_path) == (v1, v1_ref)

    v2_doc = policies_dir / f"{v2.version}.md"
    v2_doc.write_text(
        f"# {v2.version}\n\n"
        "<!-- BEGIN GENERATED: docs:policy-banner -->\n<!-- END GENERATED: docs:policy-banner -->\n\n"
        f"<!-- BEGIN GENERATED: policy:{v2.version}:baselines -->\n"
        f"<!-- END GENERATED: policy:{v2.version}:baselines -->\n",
        encoding="utf-8",
    )
    v2_ref = f"eval-policy-{v2.version}"
    write_docs(tmp_path, policy=v2, root=ROOT, ref=v2_ref)

    assert v1_doc.read_text(encoding="utf-8") == v1_frozen
    assert f"Policy snapshot: `{v2.version}`" in v2_doc.read_text(encoding="utf-8")
    assert read_docs_snapshot(tmp_path) == (v2, v2_ref)
    assert all(result.ok for result in check_docs(tmp_path, policy=v2, root=ROOT, ref=v2_ref))


def test_frozen_release_rejects_moving_main_links_and_write_freezes_them(tmp_path: Path):
    doc = tmp_path / "model.md"
    doc.write_text(
        "# Beam\n\n"
        "## Known Caveats\n\n"
        "- Cannot disable reasoning ([Beam.yaml]"
        "(https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/reflection/Beam-1.0-501B-A23B-NVFP4.yaml)).\n"
        "- Pinned PR ([PR #12366](https://github.com/marin-community/marin/pull/12366)).\n",
        encoding="utf-8",
    )
    frozen_ref = f"eval-policy-{TRIAL_POLICY.version}"

    before = check_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT, ref=frozen_ref)
    assert [v.kind for v in before[0].evidence_errors] == [EvidenceViolationKind.MOVING_REPO_LINK]

    write_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT, ref=frozen_ref)
    frozen_text = doc.read_text(encoding="utf-8")
    assert (
        f"/blob/{frozen_ref}/experiments/evaluation/serve/models/reflection/Beam-1.0-501B-A23B-NVFP4.yaml" in frozen_text
    )
    assert "https://github.com/marin-community/marin/pull/12366" in frozen_text
    assert all(result.ok for result in check_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT, ref=frozen_ref))


def test_evidence_linter_rejects_unsubstantiated_caveats_fragment_links_and_private_urls(tmp_path: Path):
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
        "- Self-anchor only ([section](#known-limitations)).\n"
        "- Private link [dashboard](https://evaldash.marina.oa.dev/runs/1).\n"
        "- Substantiated claim ([PR #12667](https://github.com/marin-community/marin/pull/12667)).\n",
        encoding="utf-8",
    )
    results = check_docs(tmp_path, policy=TRIAL_POLICY, root=ROOT)
    kinds = [violation.kind for violation in results[0].evidence_errors]
    assert kinds == [
        EvidenceViolationKind.PRIVATE_LINK,
        EvidenceViolationKind.UNSUBSTANTIATED_CAVEAT,
        EvidenceViolationKind.UNSUBSTANTIATED_CAVEAT,
    ]


def test_coverage_checks_require_files_and_expected_generated_blocks(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    # Stub file present, but missing the required model:<key> block.
    first_baseline = TRIAL_POLICY.baselines[0]
    (models_dir / f"{first_baseline}.md").write_text("# Stub\n", encoding="utf-8")

    benchmarks_dir = tmp_path / "benchmarks"
    benchmarks_dir.mkdir()
    first_benchmark = TRIAL_POLICY.evaluations[0].benchmark
    (benchmarks_dir / "stub.md").write_text(f"---\nbenchmarks:\n  - {first_benchmark}\n---\n# Stub\n", encoding="utf-8")

    policies_dir = tmp_path / "policies"
    policies_dir.mkdir()
    (policies_dir / f"{TRIAL_POLICY.version}.md").write_text(
        f"<!-- BEGIN GENERATED: policy:{TRIAL_POLICY.version}:summary -->\n"
        f"<!-- END GENERATED: policy:{TRIAL_POLICY.version}:summary -->\n",
        encoding="utf-8",
    )

    results = check_docs(
        tmp_path,
        policy=TRIAL_POLICY,
        root=ROOT,
        require_all_baselines=True,
        require_all_benchmarks=True,
        require_policy_doc=True,
    )
    coverage = [error for result in results for error in result.coverage_errors]
    assert any(f"{first_baseline}.md is missing generated block 'model:{first_baseline}'" in err for err in coverage)
    assert any("has no 'benchmark:*' generated block" in err for err in coverage)
    assert any(f"missing generated block 'policy:{TRIAL_POLICY.version}:baselines'" in err for err in coverage)
    assert any(f"missing generated block 'policy:{TRIAL_POLICY.version}:evaluations'" in err for err in coverage)
    assert any("missing docs index: index.md" in err for err in coverage)

    (tmp_path / "index.md").write_text("---\npolicy_snapshot:\n  policy: null\n  ref: main\n---\n# Index\n")
    stale_snapshot = check_docs(
        tmp_path,
        policy=TRIAL_POLICY,
        root=ROOT,
        ref=f"eval-policy-{TRIAL_POLICY.version}",
        require_policy_doc=True,
    )
    snapshot_errors = [error for result in stale_snapshot for error in result.coverage_errors]
    assert any("policy_snapshot" in err for err in snapshot_errors)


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


def test_benchmark_renderer_preserves_variant_trials_partitions_and_output_budget_formula():
    pdbthink = render_benchmark_block(("pdbthink",), {}, ROOT, "main")
    assert "| `pdbthink` | `chat` | `chat_generation` | - | 3 |" in pdbthink
    assert "| `pdbthink` | `chat` | `chat_generation` | - | 1 |" in pdbthink

    mmlu = render_benchmark_block(("mmlu",), {}, ROOT, "main")
    assert "cais/mmlu" in mmlu and "more)" in mmlu

    graphwalks = render_benchmark_block(("graphwalks",), {}, ROOT, "main")
    expected_budget = (
        f"out_budget={GRAPHWALKS_OUTPUT_BUDGET_MULTIPLIER}*"
        f"max({GRAPHWALKS_MIN_OUTPUT_TOKENS}, ref+{GRAPHWALKS_REASONING_RESERVE})"
    )
    assert expected_budget in graphwalks


def test_policy_evaluations_table_reports_model_specific_thinking_off_overrides(tmp_path: Path):
    thinking_off_eval = next(e for e in TRIAL_POLICY.evaluations if e.name == "humanevalplus")
    policy = replace(
        TRIAL_POLICY,
        baselines=("muse-glimmer-30b", "nvidia-nemotron-3.5-super-vl-120b-a12b-bf16"),
        evaluations=(thinking_off_eval,),
    )
    rendered = render_policy_evaluations(policy, tmp_path)
    assert "| `reasoning_strength=low` / off |" in rendered


def test_cli_docs_refuses_implicit_write_on_frozen_snapshot_and_handles_external_docs_dir(tmp_path: Path):
    docs_dir = tmp_path / "ext_docs"
    docs_dir.mkdir()
    index_doc = docs_dir / "index.md"
    index_doc.write_text(
        "# Eval Policies\n\n<!-- BEGIN GENERATED: docs:policy-banner -->\n<!-- END GENERATED: docs:policy-banner -->\n",
        encoding="utf-8",
    )
    runner = CliRunner()
    frozen = runner.invoke(
        eval_cli.cli, ["policy", "docs", "--docs-dir", str(docs_dir), "--policy", TRIAL_POLICY.version, "--write"]
    )
    assert frozen.exit_code == 0, frozen.output

    blocked = runner.invoke(eval_cli.cli, ["policy", "docs", "--docs-dir", str(docs_dir), "--write"])
    assert blocked.exit_code != 0
    assert "frozen" in blocked.output

    unfrozen = runner.invoke(eval_cli.cli, ["policy", "docs", "--docs-dir", str(docs_dir), "--draft", "--write"])
    assert unfrozen.exit_code == 0, unfrozen.output
    assert read_docs_snapshot(docs_dir) == (None, "main")


def test_policy_release_blocks_when_docs_out_of_sync_and_dry_run_only_reports(tmp_path: Path, monkeypatch):
    (tmp_path / DEFAULT_DOCS_RELPATH).mkdir(parents=True)
    fake_release = PolicyRelease(
        version=TRIAL_POLICY.version,
        commit="a" * 40,
        baselines=TRIAL_POLICY.baselines,
        evaluations={},
        runs=(),
    )
    fake_candidate = ReleaseCandidate(release=fake_release, missing=(), warnings=(), changes={})
    publish_mock = MagicMock(return_value="deadbeef")

    monkeypatch.setattr(policy_cli, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(policy_cli, "find_project_root", lambda: tmp_path)
    monkeypatch.setattr(policy_cli, "pending_release_from_tag", lambda _v, _r: None)
    monkeypatch.setattr(
        policy_cli,
        "current_checkout",
        lambda _r: policy_cli.CheckoutState(commit="a" * 40, dirty_tree=None),
    )
    monkeypatch.setattr(policy_cli, "git_output", lambda _args, _root: "")
    monkeypatch.setattr(policy_cli, "is_ancestor", lambda _a, _b, _r: True)
    monkeypatch.setattr(policy_cli, "release_candidate", lambda *_a, **_k: fake_candidate)
    monkeypatch.setattr(policy_cli, "publish", publish_mock)

    runner = CliRunner()
    dry = runner.invoke(eval_cli.cli, ["policy", "release", "--policy", TRIAL_POLICY.version, "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "docs:" in dry.output
    publish_mock.assert_not_called()

    live = runner.invoke(eval_cli.cli, ["policy", "release", "--policy", TRIAL_POLICY.version])
    assert live.exit_code != 0
    assert "out of sync" in live.output
    publish_mock.assert_not_called()
