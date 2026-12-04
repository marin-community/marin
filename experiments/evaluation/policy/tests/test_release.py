# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Policy releases pin compliant runs, freeze evaluation specs, tag before writing, and carry across patch chains."""

import hashlib
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from evalrecords.policy_release import PolicyRelease, ReleaseAdmission, ReleasedRun, release_tag
from evalrecords.records import PromptFormat, RunStatus
from evalrecords.rollout_results import score_curated_record
from rigging.filesystem.step_status import STATUS_SUCCESS

from experiments.evaluation.policy import release
from experiments.evaluation.policy.identity import current_checkout
from experiments.evaluation.policy.plan import SkipCarried, SubmitRun, plan_launch
from experiments.evaluation.policy.tests.support import (
    EVALUATIONS,
    HEAD_CHECKOUT,
    POLICY,
    QWEN_NAME,
    model_with_window,
    plan_for,
    with_run_overrides,
    write_archive,
    write_policy_record,
)

TWO = replace(
    POLICY,
    baselines=(QWEN_NAME,),
    evaluations=tuple(evaluation for evaluation in POLICY.evaluations if evaluation.name in {"aime24", "gsm8k-0shot"}),
)


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch) -> Path:
    """A git checkout with an ``origin`` bare remote, explicit git identity, and temp manifest dir."""
    origin, checkout = tmp_path / "origin.git", tmp_path / "checkout"
    _git("init", "-q", "--bare", str(origin), cwd=tmp_path)
    _git("init", "-q", str(checkout), cwd=tmp_path)
    _git("config", "user.name", "test", cwd=checkout)
    _git("config", "user.email", "test@example.com", cwd=checkout)
    (checkout / "a.txt").write_text("a\n")
    _git("add", ".", cwd=checkout)
    _git("commit", "-qm", "init", cwd=checkout)
    _git("remote", "add", "origin", str(origin), cwd=checkout)
    releases_dir = tmp_path / "releases"
    releases_dir.mkdir()
    monkeypatch.setattr(release, "release_path", lambda version: str(releases_dir / f"{version}.json"))
    return checkout


def test_release_candidate_pins_compliant_runs_freezes_specs_and_lists_missing(qwen, repo, tmp_path):
    records = str(tmp_path / "records")
    checkout = current_checkout(repo)
    planned = plan_for(qwen, {"aime24"}, records_prefix=records, policy=TWO)["aime24"]
    record = write_policy_record(planned, policy=TWO, checkout=checkout)
    write_archive(record.results_path, EVALUATIONS["aime24"], context_window=qwen.serve.max_model_len)

    candidate = release.release_candidate(TWO, repo, records_prefix=records)
    (pinned,) = candidate.release.runs
    expected_sha = hashlib.sha256((Path(records) / record.run_id / "record.json").read_bytes()).hexdigest()
    assert (pinned.evaluation, pinned.run_id, pinned.inputs_digest, pinned.record_sha256) == (
        "aime24",
        record.run_id,
        planned.inputs_digest,
        expected_sha,
    )
    assert set(candidate.release.evaluations) == {"aime24", "gsm8k-0shot"}
    assert len(candidate.missing) == 1 and "gsm8k-0shot" in candidate.missing[0]


def test_runs_outside_heads_history_require_explicit_runs_from_commit(qwen, repo, tmp_path):
    records = str(tmp_path / "records")
    _git("checkout", "-qb", "side", cwd=repo)
    (repo / "side.txt").write_text("side\n")
    _git("add", ".", cwd=repo)
    _git("commit", "-qm", "side", cwd=repo)
    side_checkout = current_checkout(repo)

    _git("checkout", "-q", "main" if _git("branch", "--list", "main", cwd=repo) else "master", cwd=repo)
    planned = plan_for(qwen, {"aime24"}, records_prefix=records, policy=TWO)["aime24"]
    record = write_policy_record(planned, policy=TWO, checkout=side_checkout)
    write_archive(record.results_path, EVALUATIONS["aime24"], context_window=qwen.serve.max_model_len)

    unnamed = release.release_candidate(TWO, repo, records_prefix=records)
    assert unnamed.release.runs == ()

    named = release.release_candidate(TWO, repo, outside_history=(side_checkout.commit,), records_prefix=records)
    (pinned,) = named.release.runs
    assert (pinned.evaluation, pinned.commit) == ("aime24", side_checkout.commit)


def test_patch_chains_carry_unchanged_runs_by_inputs_digest(qwen, tmp_path):
    records = str(tmp_path / "records")
    v1 = replace(TWO, version="marin-v1")
    v1_planned = plan_for(qwen, {"aime24", "gsm8k-0shot"}, records_prefix=records, policy=v1)
    v1_release = PolicyRelease(
        version="marin-v1",
        commit="a" * 40,
        baselines=v1.baselines,
        runs=tuple(
            ReleasedRun(
                model=QWEN_NAME,
                evaluation=name,
                run_id=f"{item.base}-{'a' * 12}-a1",
                records_prefix=records,
                inputs_digest=item.inputs_digest,
                commit="a" * 40,
                record_sha256="0" * 64,
                archive_version="1",
                scores={},
            )
            for name, item in v1_planned.items()
        ),
    )

    # Patch 1 changes gsm8k-0shot (adds a seed), carrying aime24 from marin-v1.
    seeded_gsm = with_run_overrides(EVALUATIONS["gsm8k-0shot"], seed=7)
    v1_1 = replace(
        TWO,
        version="marin-v1.1",
        base="marin-v1",
        evaluations=tuple(seeded_gsm if e.name == "gsm8k-0shot" else e for e in TWO.evaluations),
    )
    v1_1_planned = plan_for(qwen, {"aime24", "gsm8k-0shot"}, records_prefix=records, policy=v1_1)
    carried_1 = release.carried_runs(v1_1, QWEN_NAME, v1_1_planned.values(), baseline=True, base_release=v1_release)
    assert set(carried_1) == {"aime24"}
    assert carried_1["aime24"].carried_from == "marin-v1"

    # Patch 2 patches marin-v1.1 (leaves both unchanged): still carries aime24 from marin-v1 and gsm8k from marin-v1.1!
    gsm_v1_1 = ReleasedRun(
        model=QWEN_NAME,
        evaluation="gsm8k-0shot",
        run_id=f"{v1_1_planned['gsm8k-0shot'].base}-{'b' * 12}-a1",
        records_prefix=records,
        inputs_digest=v1_1_planned["gsm8k-0shot"].inputs_digest,
        commit="b" * 40,
        record_sha256="1" * 64,
        archive_version="1",
        scores={},
    )
    v1_1_release = PolicyRelease(
        version="marin-v1.1",
        commit="b" * 40,
        base="marin-v1",
        baselines=v1_1.baselines,
        runs=(carried_1["aime24"], gsm_v1_1),
    )
    v1_2 = replace(v1_1, version="marin-v1.2", base="marin-v1.1")
    v1_2_planned = plan_for(qwen, {"aime24", "gsm8k-0shot"}, records_prefix=records, policy=v1_2)
    carried_2 = release.carried_runs(v1_2, QWEN_NAME, v1_2_planned.values(), baseline=True, base_release=v1_1_release)
    assert set(carried_2) == {"aime24", "gsm8k-0shot"}
    assert carried_2["aime24"].carried_from == "marin-v1"
    assert carried_2["gsm8k-0shot"].carried_from == "marin-v1.1"


def test_publish_pushes_tag_before_manifest_and_retries_idempotently(repo):
    head = _git("rev-parse", "HEAD", cwd=repo)
    manifest = PolicyRelease(version="marin-x", commit=head, base=None, runs=())
    digest = release.publish(manifest, repo)
    assert release.tagged_commit("marin-x", repo) == head
    assert release.read_release("marin-x", repo) == manifest
    assert release.publish(manifest, repo) == digest

    # A different manifest for the same version is rejected at the tag digest check.
    other = manifest.model_copy(update={"base": "marin-w"})
    with pytest.raises(ValueError, match="digest"):
        release.publish(other, repo)

    # Simulate an interrupted publish where the tag was pushed but the manifest write failed.
    interrupted = PolicyRelease(version="marin-retry", commit=head, base=None, runs=())
    interrupted_digest = hashlib.sha256(interrupted.content()).hexdigest()
    tag = release_tag("marin-retry")
    _git("tag", "-a", tag, head, "-m", f"Eval policy marin-retry\n\nsha256 {interrupted_digest}", cwd=repo)
    _git("push", "origin", f"refs/tags/{tag}", cwd=repo)
    assert not Path(release.release_path("marin-retry")).exists()
    assert release.publish(interrupted, repo) == interrupted_digest
    assert release.read_release("marin-retry", repo) == interrupted

    # If tag push fails (broken remote), no manifest is written to object storage.
    _git("remote", "set-url", "origin", str(repo / "nonexistent.git"), cwd=repo)
    failed = PolicyRelease(version="marin-fail", commit=head, base=None, runs=())
    with pytest.raises(RuntimeError):
        release.publish(failed, repo)
    assert not Path(release.release_path("marin-fail")).exists()


def test_self_contained_release_manifest_verifies_post_release_checkpoints_directly(qwen, repo, tmp_path):
    records = str(tmp_path / "records")
    checkout = current_checkout(repo)
    baseline_planned = plan_for(qwen, {"aime24"}, records_prefix=records, policy=TWO)["aime24"]
    baseline_rec = write_policy_record(baseline_planned, policy=TWO, checkout=checkout)
    write_archive(baseline_rec.results_path, EVALUATIONS["aime24"], context_window=qwen.serve.max_model_len)
    candidate = release.release_candidate(TWO, repo, records_prefix=records)
    admission = ReleaseAdmission(releases={TWO.version: candidate.release})

    # Pinned baseline run is admitted.
    scored_baseline = score_curated_record(baseline_rec).model_copy(update={"step_status": STATUS_SUCCESS})
    assert admission.violations(scored_baseline) == ()

    # Post-release supplied checkpoint run at the exact release commit is admitted automatically.
    checkpoint = replace(qwen, name="marin-ckpt-step-1000")
    ckpt_planned = plan_for(checkpoint, {"aime24"}, records_prefix=records, policy=TWO, baseline=False)["aime24"]
    ckpt_rec = write_policy_record(ckpt_planned, policy=TWO, checkout=checkout)
    write_archive(ckpt_rec.results_path, EVALUATIONS["aime24"], context_window=checkpoint.serve.max_model_len)
    scored_ckpt = score_curated_record(ckpt_rec).model_copy(update={"step_status": STATUS_SUCCESS})
    assert admission.violations(scored_ckpt) == ()

    # Non-pinned baseline rerun, wrong commit, dirty checkout, smoke run, and undecided items are rejected.
    unpinned_baseline = scored_baseline.model_copy(
        update={"run_id": f"{baseline_planned.base}-{checkout.short_commit}-a2"}
    )
    assert admission.violations(unpinned_baseline)

    wrong_commit = scored_ckpt.model_copy(
        update={"provenance": scored_ckpt.provenance.model_copy(update={"git_sha": "f" * 40})}
    )
    assert any("release commit" in reason for reason in admission.violations(wrong_commit))

    dirty = scored_ckpt.model_copy(update={"provenance": scored_ckpt.provenance.model_copy(update={"git_dirty": True})})
    assert any("uncommitted" in reason for reason in admission.violations(dirty))

    smoke_planned = plan_for(checkpoint, {"aime24"}, records_prefix=records, policy=TWO, baseline=False, limit=20)[
        "aime24"
    ]
    smoke_rec = write_policy_record(smoke_planned, policy=TWO, checkout=checkout)
    write_archive(smoke_rec.results_path, EVALUATIONS["aime24"], context_window=checkpoint.serve.max_model_len)
    scored_smoke = score_curated_record(smoke_rec).model_copy(update={"step_status": STATUS_SUCCESS})
    assert any("smoke run" in reason for reason in admission.violations(scored_smoke))

    # Failed post-release runs report only their failure without spurious missing-archive noise.
    failed_rec = ckpt_rec.model_copy(update={"status": RunStatus.INFRA_FAILED, "error": "oom"})
    failed_reasons = admission.violations(failed_rec)
    assert any("infra_failed" in reason for reason in failed_reasons)
    assert not any("run descriptor" in reason or "coverage" in reason for reason in failed_reasons)


def test_release_manifest_admits_agent_completion_clamped_window_and_dirty_named_models(qwen, repo, tmp_path):
    records = str(tmp_path / "records")
    checkout = current_checkout(repo)
    mixed = replace(
        POLICY,
        baselines=(QWEN_NAME,),
        evaluations=tuple(
            evaluation for evaluation in POLICY.evaluations if evaluation.name in {"boolq", "swebench-verified"}
        ),
    )
    candidate = release.release_candidate(mixed, repo, records_prefix=records)
    admission = ReleaseAdmission(releases={mixed.version: candidate.release})

    # Agent benchmark on a post-release checkpoint whose config.max_model_len was clamped below source_config.
    clamped = replace(model_with_window(qwen, 65_536), name="marin-dirty-ckpt")
    agent_planned = plan_for(clamped, {"swebench-verified"}, records_prefix=records, policy=mixed, baseline=False)[
        "swebench-verified"
    ]
    agent_rec = write_policy_record(agent_planned, policy=mixed, checkout=checkout)
    unclamped_source = agent_rec.model.source_config.model_copy(
        update={"serve": agent_rec.model.source_config.serve.model_copy(update={"max_model_len": 262_144})}
    )
    agent_rec = agent_rec.model_copy(
        update={"model": agent_rec.model.model_copy(update={"source_config": unclamped_source})}
    )
    write_archive(agent_rec.results_path, EVALUATIONS["swebench-verified"], context_window=65_536)
    scored_agent = score_curated_record(agent_rec).model_copy(update={"step_status": STATUS_SUCCESS})
    assert admission.violations(scored_agent) == ()

    # Completion model (apply_chat_template=False) uses its own PolicyFormatSpec entry.
    base_model = replace(qwen, name="marin-base-ckpt", apply_chat_template=False)
    comp_planned = plan_for(base_model, {"boolq"}, records_prefix=records, policy=mixed, baseline=False)["boolq"]
    comp_rec = write_policy_record(comp_planned, policy=mixed, checkout=checkout)
    write_archive(
        comp_rec.results_path,
        EVALUATIONS["boolq"],
        context_window=base_model.serve.max_model_len,
        prompt_format=PromptFormat.COMPLETION,
    )
    scored_comp = score_curated_record(comp_rec).model_copy(update={"step_status": STATUS_SUCCESS})
    assert admission.violations(scored_comp) == ()


def test_publish_handles_stale_local_tags_and_conflicting_manifests(repo):
    head = _git("rev-parse", "HEAD", cwd=repo)
    manifest = PolicyRelease(version="marin-stale", commit=head, base=None, runs=())
    digest = hashlib.sha256(manifest.content()).hexdigest()
    tag = release_tag("marin-stale")

    # Push the real tag to origin, then replace the local tag with a stale digest; publish trusts origin.
    _git("tag", "-a", tag, head, "-m", f"Eval policy marin-stale\n\nsha256 {digest}", cwd=repo)
    _git("push", "origin", f"refs/tags/{tag}", cwd=repo)
    _git("tag", "-fa", tag, head, "-m", "Eval policy marin-stale\n\nsha256 stale", cwd=repo)
    assert release.publish(manifest, repo) == digest

    # Conflicting object-store manifest is rejected even when the tag matches.
    Path(release.release_path("marin-stale")).write_text('{"version":"marin-stale","commit":"' + head + '"}')
    with pytest.raises(ValueError, match="another manifest"):
        release.publish(manifest, repo)

    # Local-only tag with a wrong digest (when origin has no tag) fails without pushing.
    bad_local = PolicyRelease(version="marin-local-bad", commit=head, base=None, runs=())
    bad_tag = release_tag("marin-local-bad")
    _git("tag", "-a", bad_tag, head, "-m", "Eval policy marin-local-bad\n\nsha256 wrong", cwd=repo)
    with pytest.raises(ValueError, match="delete it first"):
        release.publish(bad_local, repo)
    assert release.tagged_commit("marin-local-bad", repo) is None


def test_plan_launch_skips_carried_runs_and_only_submits_changed_evaluations(qwen, tmp_path):
    records = str(tmp_path / "records")
    v1 = replace(TWO, version="marin-v1")
    v1_planned = plan_for(qwen, {"aime24", "gsm8k-0shot"}, records_prefix=records, policy=v1)
    v1_release = PolicyRelease(
        version="marin-v1",
        commit="a" * 40,
        baselines=v1.baselines,
        runs=tuple(
            ReleasedRun(
                model=QWEN_NAME,
                evaluation=name,
                run_id=f"{item.base}-{'a' * 12}-a1",
                records_prefix=records,
                inputs_digest=item.inputs_digest,
                commit="a" * 40,
                record_sha256="0" * 64,
                archive_version="1",
                scores={},
            )
            for name, item in v1_planned.items()
        ),
    )
    seeded_gsm = with_run_overrides(EVALUATIONS["gsm8k-0shot"], seed=7)
    patch_policy = replace(
        TWO,
        version="marin-v1.1",
        base="marin-v1",
        evaluations=tuple(seeded_gsm if e.name == "gsm8k-0shot" else e for e in TWO.evaluations),
    )
    launch_plan = plan_launch(
        patch_policy,
        qwen,
        baseline=True,
        checkout=HEAD_CHECKOUT,
        base_release=v1_release,
        records_prefix=records,
    )
    assert isinstance(launch_plan.decisions["aime24"], SkipCarried)
    assert launch_plan.decisions["aime24"].run.carried_from == "marin-v1"
    assert launch_plan.decisions["gsm8k-0shot"] == SubmitRun(attempt=1)
    assert [e.identity.eval_ref.name for batch in launch_plan.batches for e in batch.evaluations] == ["gsm8k-0shot"]
