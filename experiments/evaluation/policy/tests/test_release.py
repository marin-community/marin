# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from evalrecords.policy_release import (
    PolicyRelease,
    RecordOrigin,
    ReleaseAdmission,
    ReleasedRun,
    load_releases,
    release_tag,
    release_violations,
)
from evalrecords.records import EvaluationSelection, PromptFormat, RunStatus
from evalrecords.rollout_results import score_curated_record
from rigging.filesystem.step_status import STATUS_SUCCESS

from experiments.evaluation.policy import release
from experiments.evaluation.policy.identity import current_checkout
from experiments.evaluation.policy.plan import SkipCarried, SubmitRun, plan_launch
from experiments.evaluation.policy.schema import ComplianceThresholds
from experiments.evaluation.policy.tests.support import (
    EVALUATIONS,
    HEAD_CHECKOUT,
    OLD_CHECKOUT,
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
            )
            for name, item in v1_planned.items()
        ),
    )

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

    gsm_v1_1 = ReleasedRun(
        model=QWEN_NAME,
        evaluation="gsm8k-0shot",
        run_id=f"{v1_1_planned['gsm8k-0shot'].base}-{'b' * 12}-a1",
        records_prefix=records,
        inputs_digest=v1_1_planned["gsm8k-0shot"].inputs_digest,
        commit="b" * 40,
        record_sha256="1" * 64,
        archive_version="1",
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

    other = manifest.model_copy(update={"base": "marin-w"})
    with pytest.raises(ValueError, match="digest"):
        release.publish(other, repo)

    # Interrupted publish where the tag committed to manifest bytes before object-store write failed:
    # retrying replays the tag's exact bytes even if a rebuilt candidate differs.
    interrupted = PolicyRelease(version="marin-retry", commit=head, base=None, runs=())
    interrupted_content = interrupted.content()
    interrupted_digest = hashlib.sha256(interrupted_content).hexdigest()
    tag = release_tag("marin-retry")
    message = release._format_tag_message(
        "marin-retry", release.release_path("marin-retry"), interrupted_digest, interrupted_content
    )
    _git("tag", "-a", tag, head, "-m", message, cwd=repo)
    _git("push", "origin", f"refs/tags/{tag}", cwd=repo)
    assert not Path(release.release_path("marin-retry")).exists()
    with pytest.raises(ValueError, match="missing"):
        release.read_release("marin-retry", repo)
    pending = release.pending_release_from_tag("marin-retry", repo)
    assert pending == (interrupted, interrupted_digest)
    drifted_candidate = interrupted.model_copy(update={"base": "drifted"})
    assert release.publish(drifted_candidate, repo) == interrupted_digest
    assert release.read_release("marin-retry", repo) == interrupted
    assert release.pending_release_from_tag("marin-retry", repo) is None

    # Tampering with a published manifest is caught by read_release's tag-digest check.
    Path(release.release_path("marin-retry")).write_text(drifted_candidate.model_dump_json())
    with pytest.raises(ValueError, match="sha256"):
        release.read_release("marin-retry", repo)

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

    scored_baseline = score_curated_record(baseline_rec).model_copy(update={"step_status": STATUS_SUCCESS})
    assert admission.violations(scored_baseline) == ()

    checkpoint = replace(qwen, name="marin-ckpt-step-1000")
    ckpt_planned = plan_for(checkpoint, {"aime24"}, records_prefix=records, policy=TWO, baseline=False)["aime24"]
    ckpt_rec = write_policy_record(ckpt_planned, policy=TWO, checkout=checkout)
    write_archive(ckpt_rec.results_path, EVALUATIONS["aime24"], context_window=checkpoint.serve.max_model_len)
    scored_ckpt = score_curated_record(ckpt_rec).model_copy(update={"step_status": STATUS_SUCCESS})
    assert admission.violations(scored_ckpt) == ()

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

    _git("tag", "-a", tag, head, "-m", f"Eval policy marin-stale\n\nsha256 {digest}", cwd=repo)
    _git("push", "origin", f"refs/tags/{tag}", cwd=repo)
    _git("tag", "-fa", tag, head, "-m", "Eval policy marin-stale\n\nsha256 stale", cwd=repo)
    assert release.publish(manifest, repo) == digest

    # Conflicting object-store manifest is rejected even when the tag matches.
    Path(release.release_path("marin-stale")).write_text('{"version":"marin-stale","commit":"' + head + '"}')
    with pytest.raises(ValueError, match="another manifest"):
        release.publish(manifest, repo)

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


def test_release_admission_verifies_pin_origins_and_release_violations_handles_carried_and_foreign(qwen, repo, tmp_path):
    records = str(tmp_path / "records")
    checkout = current_checkout(repo)
    planned = plan_for(qwen, {"aime24"}, records_prefix=records, policy=TWO)["aime24"]
    record = write_policy_record(planned, policy=TWO, checkout=checkout)
    write_archive(record.results_path, EVALUATIONS["aime24"], context_window=qwen.serve.max_model_len)
    scored = score_curated_record(record).model_copy(update={"step_status": STATUS_SUCCESS})

    # Unreleased policy runs are not rejected as violations; they simply are not in verified_cohorts yet.
    empty_admission = ReleaseAdmission()
    assert empty_admission.violations(scored) == ()
    assert empty_admission.cohort_record(scored, TWO.version) == scored
    legacy = scored.model_copy(update={"run_id": "20261201-000000-qwen-aime24-abcd", "version": "adhoc"})
    assert empty_admission.violations(legacy) == ()
    assert empty_admission.cohort_record(legacy, "adhoc") == legacy

    candidate = release.release_candidate(TWO, repo, records_prefix=records)
    pinned = candidate.release.runs[0]
    pinned_release = candidate.release.model_copy(update={"runs": (pinned,)})
    matching_origin = RecordOrigin(records_prefix=records, record_sha256=pinned.record_sha256)
    admission = ReleaseAdmission(releases={TWO.version: pinned_release}, origins={scored.run_id: matching_origin})
    view = admission.cohort_record(scored, TWO.version)
    assert view is scored
    assert admission.violations(scored) == ()

    # A pin does not admit a record from a different prefix or with altered bytes.
    wrong_hash = ReleaseAdmission(
        releases={TWO.version: pinned_release},
        origins={scored.run_id: RecordOrigin(records_prefix=records, record_sha256="f" * 64)},
    )
    assert wrong_hash.pinned_runs(TWO.version) == {}
    assert wrong_hash.cohort_record(scored, TWO.version) is None

    # Explicit release_violations admits carried pins (from a base version) and rejects foreign versions.
    patch_release = pinned_release.model_copy(
        update={
            "version": "marin-patch",
            "base": TWO.version,
            "runs": (pinned.model_copy(update={"carried_from": TWO.version}),),
        }
    )
    assert release_violations(scored, patch_release, origin=matching_origin) == ()
    patch_admission = ReleaseAdmission(releases={"marin-patch": patch_release}, origins={scored.run_id: matching_origin})
    carried_view = patch_admission.cohort_record(scored, "marin-patch")
    assert carried_view is not None
    assert carried_view.version == "marin-patch"
    assert carried_view.metrics == scored.metrics
    foreign = scored.model_copy(update={"run_id": "other-run", "version": "unrelated"})
    assert any("release gives" in reason for reason in release_violations(foreign, patch_release))

    # Post-release verification rejects archive-vs-serving window mismatches and missing run descriptors.
    assert scored.evaluation.curated is not None
    unpinned_checkpoint = scored.model_copy(
        update={
            "run_id": "policy-unpinned-checkpoint-run",
            "results_path": f"{records}/policy-unpinned-checkpoint-run/results",
            "model": scored.model.model_copy(update={"name": "marin-ckpt"}),
        }
    )
    assert release_violations(unpinned_checkpoint, pinned_release, require_archive_window=True) == ()
    mismatched_archive = unpinned_checkpoint.model_copy(
        update={
            "evaluation": unpinned_checkpoint.evaluation.model_copy(
                update={
                    "curated": unpinned_checkpoint.evaluation.curated.model_copy(
                        update={"archive_context_window": 32_768}
                    )
                }
            )
        }
    )
    assert any("archive window" in reason for reason in admission.violations(mismatched_archive))
    missing_descriptor = unpinned_checkpoint.model_copy(
        update={
            "evaluation": unpinned_checkpoint.evaluation.model_copy(
                update={
                    "curated": unpinned_checkpoint.evaluation.curated.model_copy(update={"archive_context_window": None})
                }
            )
        }
    )
    assert any(
        "run descriptor" in reason
        for reason in release_violations(missing_descriptor, pinned_release, require_archive_window=True)
    )
    assert replace(empty_admission, releases={TWO.version: pinned_release}).pinned_runs(TWO.version) == {
        pinned.run_id: pinned
    }

    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir()
    (manifests_dir / f"{TWO.version}.json").write_bytes(pinned_release.content())
    assert load_releases(str(manifests_dir)) == {TWO.version: pinned_release}
    (manifests_dir / "stray.json").write_bytes(pinned_release.content())
    with pytest.raises(ValueError, match="does not match release version"):
        load_releases(str(manifests_dir))


def test_plan_launch_at_released_commit_does_not_skip_pre_release_checkpoint_run(qwen, tmp_path):
    records = str(tmp_path / "records")
    checkpoint = replace(qwen, name="marin-ckpt-step-100")
    planned = plan_for(checkpoint, {"aime24"}, records_prefix=records, policy=TWO, baseline=False)["aime24"]
    pre_release = write_policy_record(planned, policy=TWO, checkout=OLD_CHECKOUT)
    write_archive(pre_release.results_path, EVALUATIONS["aime24"], context_window=checkpoint.serve.max_model_len)

    # Before release, the earlier commit's compliant run is skipped; at a release tag, a checkpoint must rerun.
    unreleased_plan = plan_launch(
        TWO, checkpoint, baseline=False, checkout=HEAD_CHECKOUT, evaluations={"aime24"}, records_prefix=records
    )
    assert unreleased_plan.batches == ()
    released_plan = plan_launch(
        TWO,
        checkpoint,
        baseline=False,
        checkout=HEAD_CHECKOUT,
        evaluations={"aime24"},
        released_commit=HEAD_CHECKOUT.commit,
        records_prefix=records,
    )
    assert released_plan.decisions["aime24"] == SubmitRun(attempt=1)
    assert len(released_plan.batches) == 1


def test_evaluation_code_changes_reports_absent_commit_without_crashing(repo):
    head = _git("rev-parse", "HEAD", cwd=repo)
    output = release.evaluation_code_changes("f" * 40, head, repo)
    assert "not in this clone" in output


def test_release_admission_rejects_zero_trial_archive_and_admits_model_capped_require_benchmark(qwen, repo, tmp_path):
    records = str(tmp_path / "records")
    checkout = current_checkout(repo)
    genome = with_run_overrides(EvaluationSelection(benchmark="genomeqa"), max_tokens=65_536)
    policy = replace(TWO, evaluations=(genome,))
    candidate = release.release_candidate(policy, repo, records_prefix=records)
    admission = ReleaseAdmission(releases={policy.version: candidate.release})

    supplied = replace(
        model_with_window(qwen, 65_536),
        name="qwen-8k-gen",
        generation=replace(qwen.generation, max_gen_toks=8_192),
    )
    planned = plan_for(supplied, {"genomeqa"}, records_prefix=records, policy=policy, baseline=False)["genomeqa"]
    valid_rec = write_policy_record(planned, policy=policy, checkout=checkout, attempt=1)
    write_archive(valid_rec.results_path, genome, context_window=65_536, items=2)
    scored_valid = score_curated_record(valid_rec).model_copy(update={"step_status": STATUS_SUCCESS})
    assert admission.violations(scored_valid) == ()

    empty_rec = write_policy_record(planned, policy=policy, checkout=checkout, attempt=2)
    write_archive(empty_rec.results_path, genome, context_window=65_536, items=0, excluded=5)
    scored_empty = score_curated_record(empty_rec).model_copy(update={"step_status": STATUS_SUCCESS})
    assert any("admitted no trials" in reason for reason in admission.violations(scored_empty))


def test_release_enforces_infra_limits_and_tighter_patch_does_not_carry_partial_run(qwen, repo, tmp_path):
    records = str(tmp_path / "records")
    checkout = current_checkout(repo)
    mixed = replace(
        POLICY,
        version="marin-v1",
        baselines=(QWEN_NAME,),
        evaluations=tuple(e for e in POLICY.evaluations if e.name in {"math500", "ds-1000-local"}),
        thresholds=ComplianceThresholds(
            min_scored_fraction=0.70,
            max_chat_infra_failure_fraction=0.25,
            max_agent_infra_failure_fraction=0.0,
        ),
    )
    planned = plan_for(qwen, {"math500", "ds-1000-local"}, records_prefix=records, policy=mixed)
    chat_baseline = write_policy_record(planned["math500"], policy=mixed, checkout=checkout)
    write_archive(
        chat_baseline.results_path,
        EVALUATIONS["math500"],
        context_window=qwen.serve.max_model_len,
        items=4,
        outcomes=("graded", "graded", "graded", "infra_error"),
    )
    agent_baseline = write_policy_record(planned["ds-1000-local"], policy=mixed, checkout=checkout)
    write_archive(
        agent_baseline.results_path,
        EVALUATIONS["ds-1000-local"],
        context_window=qwen.serve.max_model_len,
        items=4,
    )
    v1_release = release.release_candidate(mixed, repo, records_prefix=records).release
    assert v1_release.max_chat_infra_failure_fraction == 0.25
    assert v1_release.max_agent_infra_failure_fraction == 0.0

    # Frozen manifest admits a supplied chat run with 1/4 infra_error and rejects an agent run with 1/4 infra_error.
    supplied = replace(qwen, name="qwen-supplied")
    supplied_planned = plan_for(
        supplied, {"math500", "ds-1000-local"}, records_prefix=records, policy=mixed, baseline=False
    )
    for name, expected_valid in (("math500", True), ("ds-1000-local", False)):
        rec = write_policy_record(supplied_planned[name], policy=mixed, checkout=checkout)
        write_archive(
            rec.results_path,
            EVALUATIONS[name],
            context_window=supplied.serve.max_model_len,
            items=4,
            outcomes=("graded", "graded", "graded", "infra_error"),
        )
        scored = score_curated_record(rec).model_copy(update={"step_status": STATUS_SUCCESS})
        violations = release_violations(scored, v1_release, require_archive_window=True)
        assert (violations == ()) is expected_valid

    # Carrying a partial run into a patch with the same cap preserves its partial-coverage warning.
    release.publish(v1_release, repo)
    v1_same_cap = replace(mixed, version="marin-v1.0.1", base="marin-v1")
    carried_candidate = release.release_candidate(v1_same_cap, repo, records_prefix=records)
    assert any("math500" in warning and "partial coverage" in warning for warning in carried_candidate.warnings)

    # Tightening chat tolerance to 0.0 in a patch drops the partial math500 run while keeping clean ds-1000-local.
    v1_1 = replace(mixed, version="marin-v1.1", base="marin-v1", thresholds=ComplianceThresholds())
    v1_1_planned = plan_for(qwen, {"math500", "ds-1000-local"}, records_prefix=records, policy=v1_1)
    carried = release.carried_runs(v1_1, QWEN_NAME, v1_1_planned.values(), baseline=True, base_release=v1_release)
    assert set(carried) == {"ds-1000-local"}


def test_zero_cap_release_manifest_preserves_legacy_bytes_and_digest():
    legacy_json = (
        "{\n"
        '  "version": "marin-v0",\n'
        '  "commit": "' + ("a" * 40) + '",\n'
        '  "base": null,\n'
        '  "baselines": [],\n'
        '  "evaluations": {},\n'
        '  "runs": []\n'
        "}"
    ).encode()
    manifest = PolicyRelease.model_validate_json(legacy_json)
    assert manifest.max_chat_infra_failure_fraction == 0.0
    assert manifest.max_agent_infra_failure_fraction == 0.0
    assert manifest.content() == legacy_json
    assert hashlib.sha256(manifest.content()).hexdigest() == hashlib.sha256(legacy_json).hexdigest()
