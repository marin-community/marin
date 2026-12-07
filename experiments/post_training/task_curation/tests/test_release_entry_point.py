# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the atlas-release entry point (DESIGN.md §1, M2c)."""

import json
import os
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.auth import default as default_credentials
from google.oauth2.credentials import Credentials
from marin.execution import lazy
from rigging.filesystem.step_status import read_step_status
from rigging.secrets import forwarded_secrets

from experiments.post_training.task_curation.release_stages import __main__ as entry_point
from experiments.post_training.task_curation.release_stages import graph as release_graph_module
from experiments.post_training.task_curation.release_stages import preflight as preflight_module
from experiments.post_training.task_curation.release_stages import preflight_slices
from experiments.post_training.task_curation.release_stages.atlas_drift import DriftReport
from experiments.post_training.task_curation.release_stages.build_route_deferrals import build_route_deferral_decisions
from experiments.post_training.task_curation.release_stages.graph import write_plan
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.release_stages.plan_derivation import DerivedRelease
from experiments.post_training.task_curation.tests.release_graph_fixtures import fixture_plan
from experiments.post_training.task_curation.tests.test_release_graph_registry import _write_dep

EXPECTED_NODE_COUNT = 36


@pytest.fixture(autouse=True)
def fixture_admission(monkeypatch):
    monkeypatch.setattr(
        entry_point, "build_gate", lambda *args, **kwargs: DriftReport(checks=(), admitted_source_ids=())
    )
    monkeypatch.setattr(entry_point, "all_sources", lambda: {})
    monkeypatch.setattr(entry_point, "pending_rows", lambda: [])
    monkeypatch.setattr(entry_point, "metadata_rows", lambda: [])
    # No standing build-route ruling in this world: the modes under test here
    # model drift mechanics, not the current deferral ruling's data.
    monkeypatch.setattr(entry_point, "build_route_deferral_decisions", lambda: {})


@pytest.fixture
def plan_document(tmp_path: Path) -> Path:
    """A fixture plan document sealed under a throwaway local release root."""
    plan = fixture_plan(release_root=str(tmp_path / "release"), slice_output_root=str(tmp_path / "slice"))
    write_plan(plan, plan.release_root)
    return Path(write_plan(plan, plan.release_root)["uri"])


def _argv(plan_document: Path, mode: str, *extra: str) -> list[str]:
    return ["--version", "testrelease", "--plan", str(plan_document), mode, *extra]


def test_plan_mode_lists_the_whole_graph_io_free(tmp_path, plan_document, capsys):
    release_root = Path(plan_document).parent
    before = sorted(p.name for p in release_root.iterdir())
    exit_code = entry_point.main(_argv(plan_document, "plan"))
    output = capsys.readouterr().out
    assert exit_code == 0
    assert output.count("NODE ") == EXPECTED_NODE_COUNT
    assert "atlas-release-testrelease-exposure_probe" in output
    assert "PLAN testrelease" in output and "nothing executed" in output
    after = sorted(p.name for p in release_root.iterdir())
    assert after == before


def test_plan_mode_refuses_a_version_mismatch(plan_document, capsys):
    exit_code = entry_point.main(["--version", "other", "--plan", str(plan_document), "plan"])
    assert exit_code == 2
    assert "binds release" in capsys.readouterr().err


def test_preflight_mode_reports_blocked_stages_without_sealing(plan_document, capsys):
    exit_code = entry_point.main(_argv(plan_document, "preflight", "--stage", "catalog_load"))
    output = capsys.readouterr().out
    assert exit_code == 0
    assert "BLOCKED catalog_load:" in output
    assert "blocked until their upstream stages run" in output
    assert not (Path(plan_document).parent / "preflight").exists()


def test_preflight_mode_runs_a_slice_and_seals_a_fresh_receipt(tmp_path, plan_document, monkeypatch, capsys):
    checked: list[str] = []
    monkeypatch.setattr(preflight_module, "type_check_module", lambda module, repo: checked.append(module) or "ok")

    def fake_runner(node, plan, selection):
        return lambda: {"fake": True, "node": node}

    monkeypatch.setattr(preflight_slices, "slice_runner", fake_runner)
    monkeypatch.setattr(preflight_slices, "slice_inputs", lambda node, plan, selection: {"node": node})
    exit_code = entry_point.main(_argv(plan_document, "preflight", "--stage", "census_inputs"))
    output = capsys.readouterr().out
    assert exit_code == 0
    assert "OK census_inputs:" in output
    assert checked == ["experiments/post_training/task_curation/release_stages/graph.py"]
    receipt = preflight_module.read_receipt(
        str(tmp_path / "release"),
        "census_inputs",
        entry_point.repo_head(entry_point.REPO_ROOT),
        preflight_module.input_digests({"node": "census_inputs"}),
    )
    assert receipt is not None and receipt.ok and receipt.slice_evidence["node"] == "census_inputs"
    # A second preflight serves the fresh receipt without re-running the slice.
    exit_code = entry_point.main(_argv(plan_document, "preflight", "--stage", "census_inputs"))
    assert exit_code == 0
    assert capsys.readouterr().out.count("OK census_inputs:") == 1


def test_preflight_mode_reports_a_failed_slice_and_exits_nonzero(tmp_path, plan_document, monkeypatch, capsys):
    monkeypatch.setattr(preflight_module, "type_check_module", lambda module, repo: "ok")
    monkeypatch.setattr(
        preflight_slices,
        "slice_runner",
        lambda node, plan, selection: (_ for _ in ()).throw(ValueError("slice exploded")),
    )
    exit_code = entry_point.main(_argv(plan_document, "preflight", "--stage", "census_inputs"))
    output = capsys.readouterr().out
    assert exit_code == 1
    assert "FAIL census_inputs:" in output and "slice exploded" in output


def test_preflight_mode_refuses_unknown_nodes(plan_document, capsys):
    exit_code = entry_point.main(_argv(plan_document, "preflight", "--stage", "not_a_node"))
    assert exit_code == 2
    assert "unknown graph nodes" in capsys.readouterr().err


def test_run_mode_builds_the_terminal_for_an_unrestricted_run(tmp_path, plan_document, monkeypatch, capsys):
    """A plain run builds the terminal stage, not just the plan document."""
    captured = {}

    def fake_run(*handles, **kwargs):
        captured["handles"] = list(handles)
        return []

    monkeypatch.setattr(entry_point, "assert_submission_allowed", lambda *a, **k: None)
    monkeypatch.setattr(entry_point, "run_handles", fake_run)
    exit_code = entry_point.main(_argv(plan_document, "run"))
    assert exit_code == 0
    handles = captured["handles"]
    assert handles[0].name.endswith("-plan")
    # The terminal handle is the exposure probe: the graph's last stage. The
    # entry point constructs its own graph, so compare identity by node key.
    built = release_graph_module.release_graph(entry_point.load_plan(plan_document))
    assert handles[-2].name == built.terminal.name
    assert handles[-2].version == built.terminal.version
    # The fixture plan opts into the grader-drift leaf: it runs beside the
    # terminal, outside the terminal's edges, the way the main-source sync does.
    assert handles[-1].name.endswith("main_grader_drift")


def test_run_mode_gates_on_the_submission_guard(tmp_path, plan_document, monkeypatch, capsys):
    def refuse(*args, **kwargs):
        raise ValueError("checkout HEAD is not landed on atlas-env-audit")

    monkeypatch.setattr(entry_point, "assert_submission_allowed", refuse)
    exit_code = entry_point.main(_argv(plan_document, "run"))
    assert exit_code == 2
    assert "not landed" in capsys.readouterr().err


def test_regional_run_finishes_the_data_audit_before_workstation_publication(plan_document, monkeypatch, capsys):
    captured = []
    monkeypatch.setenv("ATLAS_RELEASE_SOURCE_REVISION", "a" * 40)
    monkeypatch.setattr(entry_point, "assert_submission_allowed", lambda *a, **k: None)
    monkeypatch.setattr(entry_point, "run_handles", lambda *handles, **kwargs: captured.extend(handles))

    assert entry_point.main(_argv(plan_document, "run")) == 0
    built = release_graph_module.release_graph(entry_point.load_plan(plan_document))
    assert captured[1].name == built.stages["strict_audit_before"].name
    assert all(handle.name != built.terminal.name for handle in captured)
    assert "REGIONAL_DATA_READY testrelease" in capsys.readouterr().out


def test_run_mode_is_the_idempotent_verb(tmp_path, plan_document, monkeypatch, capsys):
    """Run is the one verb: it re-runs failed steps (force_run_failed=True).

    Regression: the run/resume split forced the caller to choose a verb per
    attempt, and attempt 0's ``run`` refused a previously failed step (the R40
    bug class). The collapse makes run itself idempotent.
    """
    captured = {}

    def fake_run(*handles, **kwargs):
        captured["force_run_failed"] = kwargs["force_run_failed"]
        return []

    monkeypatch.setattr(entry_point, "assert_submission_allowed", lambda *a, **k: None)
    monkeypatch.setattr(entry_point, "run_handles", fake_run)
    exit_code = entry_point.main(_argv(plan_document, "run"))
    assert exit_code == 0
    assert captured["force_run_failed"] is True
    assert "RUN testrelease" in capsys.readouterr().out


def test_resubmission_is_the_same_submit_command(tmp_path, plan_document, monkeypatch):
    """There is no run/resume choice: the submitter is the one submission command."""
    captured = {}

    def fake_submit(args):
        captured["cluster"] = args.cluster
        return 0

    monkeypatch.setattr(entry_point, "_submit_root", fake_submit)
    exit_code = entry_point.main(_argv(plan_document, "submit", "--cluster", "cw-us-east-02a"))
    assert exit_code == 0
    assert captured == {"cluster": "cw-us-east-02a"}


def test_root_job_submission_carries_no_execution_deadline(tmp_path, plan_document, monkeypatch):
    """The root launcher leaves the execution timeout unset; Iris enforces no deadline.

    Ruling (2026-12-04): no artificial timeouts on jobs. The .1815 v11 root
    died of "Execution timeout exceeded" at exactly 24h with its embed child at
    82.2% (832,718 of 1,012,630 texts done) — the launcher's own
    _ROOT_JOB_TIMEOUT_HOURS was the only bound on the whole graph. The root now
    carries no execution deadline at all: retries and preemption caps bound the
    job's failure behavior, not a wall-clock kill.
    """
    plan = entry_point.load_plan(plan_document)
    landing_log = tmp_path / "landings.jsonl"
    landing_log.write_text(json.dumps({"sha": plan.source_revision}) + "\n")
    monkeypatch.setenv("ATLAS_PUSH_LOG", str(landing_log))
    captured = {}

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *unused):
            return False

        def submit(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(job_id="fixture/job")

    class FakeEndpoint:
        url = "https://fixture.invalid"
        credentials = None

        def __enter__(self):
            return self

        def __exit__(self, *unused):
            return False

    receipt = ArtifactRef(uri="https://fixture.invalid/receipt.json", sha256="0" * 64)
    monkeypatch.setattr(
        entry_point,
        "build_gate",
        lambda *args, **kwargs: DriftReport(checks=(), admitted_source_ids=(), build_receipt=receipt),
    )
    monkeypatch.setattr(entry_point, "_bundle_revision", lambda plan, path: plan.source_revision)
    monkeypatch.setattr(entry_point, "connect_controller", lambda cluster_name: FakeEndpoint())
    monkeypatch.setattr(entry_point, "IrisClient", SimpleNamespace(remote=lambda *a, **k: FakeClient()))
    monkeypatch.setattr(entry_point, "_submit_environment", lambda: {"PATH": "/bin"})
    monkeypatch.setattr(entry_point, "_submit_secrets", lambda: {})
    monkeypatch.setattr(entry_point, "assert_submission_allowed", lambda *a: None)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout=plan.source_revision, stderr=""),
    )
    monkeypatch.setattr(entry_point, "_plan_argument", lambda plan_path: "https://fixture.invalid/plan.json")
    monkeypatch.setattr(entry_point.tempfile, "mkdtemp", lambda prefix: str(tmp_path / "bundle"))
    (tmp_path / "bundle").mkdir(exist_ok=True)

    submission = SimpleNamespace(
        version=plan.release_id,
        plan=str(plan_document),
        cluster="cw-us-east-02a",
        stage=[],
        job_name="fixture-root",
    )
    assert entry_point._submit_root(submission) == 0
    assert "timeout" not in captured


def test_submit_consistency_check_accepts_a_plan_carrying_the_ruled_deferrals(tmp_path, monkeypatch, capsys):
    """The submit path compares the plan against the same merged demotions the derive path seals.

    Regression: mode_submit compared the measured gate demotions alone, so a
    plan sealed with the ruled build-route deferrals was refused at submission
    with "Admission drift decisions changed" although derive and run accepted
    it. The check runs early in _submit_root; a later, distinctive refusal
    proves the drift equality passed.
    """
    plan = fixture_plan(release_root=str(tmp_path / "release"), slice_output_root=str(tmp_path / "slice"))
    plan = plan.model_copy(update={"drift_demotions": build_route_deferral_decisions()})
    plan_document = Path(write_plan(plan, plan.release_root)["uri"])
    # The autouse fixture neutralizes the standing ruling for the mode tests;
    # this test exercises it, so restore the real one (the later setattr wins).
    # With it, the measured gate returns no demotions of its own — the
    # deferrals are ruled data, not measured drift — so the merge is the only
    # source of the equality under test.
    monkeypatch.setattr(entry_point, "build_route_deferral_decisions", build_route_deferral_decisions)

    def past_the_drift_check(plan, plan_path):
        raise ValueError("MARKER: drift equality passed")

    monkeypatch.setattr(entry_point, "_bundle_revision", past_the_drift_check)
    exit_code = entry_point.main(_argv(plan_document, "submit", "--cluster", "cw-us-east-02a"))
    assert exit_code == 2
    assert "MARKER: drift equality passed" in capsys.readouterr().err


def test_submit_environment_carries_the_hf_login(monkeypatch, tmp_path):
    """The private registry archive needs the submitter's HF token in the root job."""
    monkeypatch.setattr(entry_point.Path, "home", staticmethod(lambda: tmp_path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(entry_point, "get_token", lambda: "hf-login")
    assert entry_point._submit_environment()["HF_TOKEN"] == "hf-login"
    monkeypatch.setattr(entry_point, "get_token", lambda: None)
    with pytest.raises(ValueError, match="Hugging Face login"):
        entry_point._submit_environment()


@pytest.mark.parametrize("credential_source", ["explicit", "gcloud", "configured_gcloud"])
def test_submitted_adc_authenticates_root_and_stage_children(tmp_path, monkeypatch, credential_source):
    """The private difficulty manifest must use ADC in both root and stage jobs."""
    monkeypatch.setattr(entry_point.Path, "home", staticmethod(lambda: tmp_path))
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.delenv("CLOUDSDK_CONFIG", raising=False)
    monkeypatch.delenv("MARIN_IAP_CREDENTIAL_JSON", raising=False)
    if credential_source == "explicit":
        adc = tmp_path / "explicit-adc.json"
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(adc))
    else:
        sdk = tmp_path / ("custom-gcloud" if credential_source == "configured_gcloud" else ".config/gcloud")
        if credential_source == "configured_gcloud":
            monkeypatch.setenv("CLOUDSDK_CONFIG", str(sdk))
        adc = sdk / "application_default_credentials.json"
    adc.parent.mkdir(parents=True, exist_ok=True)
    adc.write_text(
        json.dumps(
            {
                "type": "authorized_user",
                "client_id": "fixture-client",
                "client_secret": "fixture-secret",
                "refresh_token": "fixture-refresh",
            }
        )
    )
    submitted = entry_point._submit_secrets()
    mounted = tmp_path / "mounted-secrets"
    mounted.mkdir()
    for name, value in submitted.items():
        (mounted / name).write_text(value)
    adc.unlink()  # The submitter's filesystem is absent in-region.
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(mounted))
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path / "no-cloud-sdk"))
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    release_graph_module.materialize_job_credentials()
    root_credentials, _ = default_credentials()
    assert isinstance(root_credentials, Credentials)
    assert root_credentials.refresh_token == "fixture-refresh"
    assert forwarded_secrets()[release_graph_module.ADC_SECRET_NAME] == submitted[release_graph_module.ADC_SECRET_NAME]
    child_env = release_graph_module._stage_child_env()
    assert child_env["GOOGLE_APPLICATION_CREDENTIALS"] == str(mounted / release_graph_module.ADC_SECRET_NAME)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", child_env["GOOGLE_APPLICATION_CREDENTIALS"])
    child_credentials, _ = default_credentials()
    assert isinstance(child_credentials, Credentials)
    assert child_credentials.refresh_token == "fixture-refresh"


def test_submit_mode_submits_the_run_job(tmp_path, plan_document, monkeypatch):
    captured = {}

    def fake_submit(args):
        captured["submitted"] = True
        return 0

    monkeypatch.setattr(entry_point, "_submit_root", fake_submit)
    exit_code = entry_point.main(_argv(plan_document, "submit", "--cluster", "cw-us-east-02a"))
    assert exit_code == 0
    assert captured == {"submitted": True}


def test_root_command_runs_the_one_idempotent_verb():
    """The root job's entrypoint runs the one verb with no attempt mapping.

    Regression: the entrypoint mapped attempt 0 to `run` for BOTH modes, so a
    resume submission refused at the first previously-failed step. The collapse
    removed the mapping entirely: run is idempotent.
    """
    plan = fixture_plan()
    script = entry_point._root_command(plan, "p/r40.json", plan.source_revision)[-1]
    assert ' "$VERB"' not in script
    assert "ATTEMPT=" not in script
    assert script.rstrip().endswith(" run")


def test_selected_submission_enters_only_the_requested_graph_stage(plan_document, monkeypatch):
    plan = entry_point.load_plan(plan_document)
    bundle_revision = "f" * 40
    script = entry_point._root_command(plan, str(plan_document), bundle_revision, ("snapshot_publication",))[-1]
    arguments = shlex.split(script.split(" exec ", 1)[1])[4:]
    captured = []
    attested = []
    monkeypatch.setattr(entry_point, "_attest_revision", lambda args, plan: attested.append(args.source_revision))
    monkeypatch.setattr(entry_point, "assert_submission_allowed", lambda *args: None)
    monkeypatch.setattr(entry_point, "run_handles", lambda *handles, **kwargs: captured.extend(handles))

    assert entry_point.main(arguments) == 0
    assert len(captured) == 2
    assert captured[-1].name.endswith("-snapshot_publication")
    assert attested == [bundle_revision] and bundle_revision != plan.source_revision


def test_interrupted_graph_resumes_and_skips_sealed_nodes(tmp_path, monkeypatch):
    """The auto-resume semantics: a retry runs resume at the same version.

    The iris-level retry reruns the root entrypoint with the resume verb; the
    sealed steps skip by fingerprint and only the failed or unstarted nodes re-run.
    A deterministic failure stays bounded: without force_run_failed the run
    refuses instead of silently re-running.
    """
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path))

    def _mark(name: str) -> None:
        with (tmp_path / f"{name}.calls").open("a", encoding="utf-8") as handle:
            handle.write("x\n")

    def _count(name: str) -> int:
        path = tmp_path / f"{name}.calls"
        return len(path.read_text().splitlines()) if path.exists() else 0

    def sealed() -> dict:
        _mark("sealed")
        return {"n": 1}

    root = lazy.apply("atlas-resume-fixture-sealed", sealed, version="2026.11.25.1")

    def interrupted(sealed) -> dict:
        _mark("node")
        raise ValueError("the node died mid-run")

    broken = lazy.apply("atlas-resume-fixture-node", interrupted, version="2026.11.25.1", sealed=root)
    with pytest.raises(RuntimeError, match="step\\(s\\) failed"):
        lazy.run(broken, force_run_failed=False)
    assert (_count("sealed"), _count("node")) == (1, 1)
    assert read_step_status(broken.path(str(tmp_path))) == "FAILED"

    def fixed(sealed) -> dict:
        _mark("node")
        return {"n": 2}

    resumed = lazy.apply("atlas-resume-fixture-node", fixed, version="2026.11.25.1", sealed=root)
    lazy.run(resumed, force_run_failed=True)
    assert (_count("sealed"), _count("node")) == (1, 2)


def test_status_mode_reports_missing_state(tmp_path, plan_document, capsys):
    exit_code = entry_point.main(_argv(plan_document, "status", "--json"))
    output = capsys.readouterr().out
    assert exit_code == 0
    document = json.loads(output)
    assert document["release_id"] == "testrelease"
    nodes = {row["node"]: row for row in document["nodes"]}
    assert len(nodes) == EXPECTED_NODE_COUNT - 1
    assert nodes["main_source_sync"]["preflight"] == "missing"
    assert nodes["census"]["preflight"] == "missing"
    assert nodes["census"]["artifact"] in ("absent", "unknown-prefix")


def test_ensure_preflight_refuses_a_blocked_node(plan_document, capsys):
    plan = entry_point._plan_document(type("Args", (), {"version": "testrelease", "plan": str(plan_document)})())
    with pytest.raises(ValueError, match="blocked"):
        preflight_slices.ensure_preflight("catalog_load", plan)


def test_ensure_preflight_serves_a_fresh_receipt_without_rerunning(tmp_path, plan_document, monkeypatch):
    plan = fixture_plan(release_root=str(tmp_path / "release"), slice_output_root=str(tmp_path / "slice"))
    selection = preflight_slices.SliceSelection()
    digests = preflight_module.input_digests(preflight_slices.slice_inputs("census", plan, selection))
    receipt = preflight_module.PreflightReceipt(
        stage="census",
        mode="preflight",
        repo_sha=entry_point.repo_head(entry_point.REPO_ROOT),
        input_digests=digests,
        ok=True,
        checked_at="2026-11-24T00:00:00+00:00",
    )
    preflight_module.write_receipt(str(tmp_path / "release"), receipt)

    def _no_slice(*args, **kwargs):
        raise AssertionError("a fresh receipt must be served without re-running the slice")

    monkeypatch.setattr(preflight_module, "run_preflight", _no_slice)
    out = preflight_slices.ensure_preflight("census", plan)
    assert out.ok and out.input_digests == digests


def test_changed_upstream_preflight_appends_evidence_and_reuses_each_context(tmp_path, monkeypatch):
    plan = fixture_plan(release_root=str(tmp_path / "release"))
    root = Path(plan.release_root)
    legacy = root / "preflight" / "snapshot_publication" / "preflight-receipt.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text('{"historical": true}\n')
    original = legacy.read_bytes()
    upstream = {"contract_census": "a" * 64}
    revision = ["b" * 40]
    monkeypatch.setattr(preflight_slices, "repo_head", lambda *args: revision[0])
    monkeypatch.setattr(preflight_slices, "_upstream_witness", lambda *args: (dict(upstream), {}))
    first = preflight_slices.ensure_preflight("snapshot_publication", plan)
    upstream["contract_census"] = "c" * 64
    second = preflight_slices.ensure_preflight("snapshot_publication", plan)
    assert second.input_digests != first.input_digests
    assert preflight_slices.ensure_preflight("snapshot_publication", plan) == second
    upstream["contract_census"] = "a" * 64
    assert preflight_slices.ensure_preflight("snapshot_publication", plan) == first
    revision[0] = "d" * 40
    third = preflight_slices.ensure_preflight("snapshot_publication", plan)
    assert third.repo_sha == revision[0] and third != first
    assert legacy.read_bytes() == original
    assert preflight_module.read_receipt(str(root), first.stage, first.repo_sha, first.input_digests) == first


def test_upstream_witness_hashes_records_and_detects_a_changed_receipt(tmp_path, monkeypatch):
    prefix = str(tmp_path / "artifacts")
    monkeypatch.setenv("MARIN_PREFIX", prefix)
    plan = fixture_plan(release_root=str(tmp_path / "release"))
    built = preflight_slices.release_graph(plan)
    snapshot = built.stages["snapshot_publication"]
    for dep in snapshot.deps:
        _write_dep(dep, prefix, "fixture", plan.release_id, {"uri": str(tmp_path / "receipt.json"), "sha256": "a" * 64})
    first, _ = preflight_slices._upstream_witness("snapshot_publication", plan)
    assert set(first.values()) != {"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"}
    changed = built.stages["contract_census"]
    _write_dep(changed, prefix, "fixture", plan.release_id, {"uri": str(tmp_path / "new.json"), "sha256": "b" * 64})
    second, _ = preflight_slices._upstream_witness("snapshot_publication", plan)
    assert first[changed.name] != second[changed.name]
    assert {key: value for key, value in first.items() if key != changed.name} == {
        key: value for key, value in second.items() if key != changed.name
    }


def test_preflight_checks_current_upstreams_instead_of_prior_state_when_available(
    tmp_path, plan_document, monkeypatch, capsys
):
    prefix = str(tmp_path / "artifacts")
    monkeypatch.setenv("MARIN_PREFIX", prefix)
    plan = entry_point.load_plan(plan_document)
    built = preflight_slices.release_graph(plan)
    for dep in built.stages["snapshot_publication"].deps:
        _write_dep(dep, prefix, "fixture", plan.release_id, {"uri": str(tmp_path / "receipt.json"), "sha256": "a" * 64})

    def no_prior_witness(*args, **kwargs):
        raise AssertionError("Current upstreams are ready; check them without executing the stage")

    monkeypatch.setattr(preflight_slices, "run_prior_witness", no_prior_witness)
    assert entry_point.main(_argv(plan_document, "preflight", "--stage", "snapshot_publication")) == 0
    assert "OK snapshot_publication:" in capsys.readouterr().out
    digests, _ = preflight_slices._upstream_witness("snapshot_publication", plan)
    receipt = preflight_module.read_receipt(
        plan.release_root, "snapshot_publication", entry_point.repo_head(entry_point.REPO_ROOT), digests
    )
    assert receipt is not None and receipt.ok and receipt.mode == "upstream"


def test_slice_inputs_are_digest_stable(plan_document):
    plan = entry_point._plan_document(type("Args", (), {"version": "testrelease", "plan": str(plan_document)})())
    selection = preflight_slices.SliceSelection()
    first = preflight_slices.slice_inputs("census", plan, selection)
    second = preflight_slices.slice_inputs("census", plan, selection)
    assert first == second
    assert preflight_module.input_digests(first) == preflight_module.input_digests(second)
    assert first["only"] == "Marin:fixture"


def test_admission_preflight_uses_the_backend_in_the_graph_proof(tmp_path, monkeypatch):
    plan = fixture_plan(release_root=str(tmp_path / "release"))
    backend = {"uri": str(tmp_path / "backend.json"), "sha256": "b" * 64}
    envelope = {
        "kind": release_graph_module.GRAPH_RECEIPT_KIND,
        "node": "identity_backend_compose",
        "receipt": {"uri": str(tmp_path / "receipt.json"), "sha256": "c" * 64},
        "proof": {"documents": {"backend_map": backend}},
        "documents": {"backend_map": {"uri": "foreign.json", "sha256": "f" * 64}},
    }
    path = Path(plan.release_root) / "graph" / "identity_backend_compose.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(envelope))
    selection = preflight_slices.SliceSelection()
    assert preflight_slices.slice_inputs("admission_check", plan, selection)["backend"] == backend
    reviewed = []

    def review(inputs, *, dry_run):
        assert dry_run is True
        reviewed.append(inputs.backend.model_dump(mode="json"))
        return {"review_source_count": 1, "previously_available": 1, "blocked": {}}

    monkeypatch.setattr(preflight_slices.admission_check_stage, "run_admission_check", review)
    result = preflight_slices.slice_runner("admission_check", plan, selection)()
    assert reviewed == [backend]
    assert result["blocked"] == {}
    del envelope["proof"]
    path.write_text(json.dumps(envelope))
    with pytest.raises(KeyError, match="proof"):
        preflight_slices.slice_inputs("admission_check", plan, selection)


def test_admission_preflight_reads_the_release_declarations_once_the_step_has_run(tmp_path, monkeypatch):
    """A fresh release's slice reviews the release's own sealed declarations.

    The .1230 root failed here: the slice kept the plan's prior_declarations
    pin (the prior release's 222-row served state) as its declarations document
    while the plan expected 258, so the in-job preflight refused the count the
    run-mode stage would never see. Once the declarations step has run, the
    slice must review exactly the document that step sealed.
    """
    prefix = str(tmp_path / "artifacts")
    monkeypatch.setenv("MARIN_PREFIX", prefix)
    plan = fixture_plan(release_root=str(tmp_path / "release"))
    built = preflight_slices.release_graph(plan)
    prior = plan.pins.prior_declarations.model_dump(mode="json")
    # Before the step runs, the slice keeps the pre-submit fallback: the plan's
    # re-bound served export.
    assert preflight_slices._slice_declarations_ref(plan).model_dump(mode="json") == prior
    sealed = {"uri": str(tmp_path / "declarations.json"), "sha256": "e" * 64}
    _write_dep(built.stages["declarations"], prefix, "declarations", plan.release_id, sealed)
    # After the step runs, the slice reviews the release's own sealed document.
    assert preflight_slices._slice_declarations_ref(plan).model_dump(mode="json") == sealed


def test_package_slice_follows_the_graph_namespace_with_an_existing_legacy_package(tmp_path, monkeypatch):
    plan = fixture_plan(package_output_root=str(tmp_path / "packages"))
    legacy = Path(plan.package_output_root) / "preview-package"
    legacy.mkdir(parents=True)
    census = {"uri": "s3://fixture/census.json", "sha256": "a" * 64}
    monkeypatch.setattr(preflight_slices, "_graph_receipt_receipt", lambda *args: census)
    captured = []

    def preview(inputs, **kwargs):
        captured.append(inputs)
        assert not (Path(inputs.output_root) / "preview-package").exists()
        return {"packaged": None, "census_sources": 1, "counted_sources": 1}

    monkeypatch.setattr(preflight_slices.package_preview_stage, "run_package_preview", preview)
    selection = preflight_slices.SliceSelection()
    configured = preflight_slices.slice_inputs("package_preview", plan, selection)
    preflight_slices.slice_runner("package_preview", plan, selection)()
    prefix = str(tmp_path / "artifacts")
    built = release_graph_module.release_graph(plan)
    _write_dep(built.stages["census"], prefix, "census", plan.release_id, census)
    handle = built.stages["package_preview"]
    context = lazy.StepContext.for_run(output_path=handle.path(prefix), prefix=prefix, deps=handle.deps)
    actual = handle.build_config(context)["output_root"]
    assert captured[0].output_root == configured["package_output_root"] == actual
    assert actual != plan.package_output_root
    assert legacy.is_dir()


def test_module_path_resolves_the_stage_module():
    assert preflight_slices.module_path("census").endswith("release_stages/census.py")
    assert preflight_slices.module_path("release_check_postpublish").endswith("release_stages/release_check.py")


# ---------------------------------------------------------------------------
# The release mode: derive from the reviewed config, dry-run or seal+submit.


def _release_config(tmp_path: Path, release_id: str = "testrelease") -> Path:
    """A fixture release config; the derivation's ports are injected in the tests."""
    config = {
        "kind": "atlas-release-config",
        "release_id": release_id,
        "cluster": "cw-us-east-02a",
        "freeze_source_revision": "a" * 40,
        "prior_release": {
            "release_id": "priorrelease",
            "declarations": {"uri": "s3://bucket/prior/declarations.json", "sha256": "c" * 64},
            "identity": {"uri": "s3://bucket/prior/identity.json", "sha256": "c" * 64},
            "backend": {"uri": "s3://bucket/prior/backend.json", "sha256": "c" * 64},
            "composed_release": {"uri": "s3://bucket/prior/release.json", "sha256": "c" * 64},
            "composed_coverage": {"uri": "s3://bucket/prior/coverage.json", "sha256": "c" * 64},
            "oracle_inventory": {"uri": "s3://bucket/prior/oracle-inventory.json", "sha256": "c" * 64},
            "source_counts": {"uri": "s3://bucket/prior/source-counts.json", "sha256": "c" * 64},
        },
        "production_version": 41,
        "preview_base_version": 30,
        # the prior snapshot id the re-cut detection compares the catalog's served
        # snapshot against (the fixture plan's prior snapshot id)
        "prior_snapshot_id": "assembly-prior-v1",
    }
    path = tmp_path / "release-config.json"
    path.write_text(json.dumps(config))
    return path


def _derived_fixture(tmp_path: Path):
    """A fixture DerivedRelease over the shared fixture plan."""
    plan = fixture_plan(release_root=str(tmp_path / "release"), slice_output_root=str(tmp_path / "slice"))
    receipt = {
        "release_id": plan.release_id,
        "artifact_version": plan.artifact_version,
        "measured": {
            "declared_source_count": plan.expected_source_count,
            "prior_source_count": plan.expected_prior_sources,
            "targets": list(plan.targets),
            "expected_population_tasks": plan.expected_population_tasks,
            "expected_panels": plan.expected_panels,
            "expected_contract_tasks": plan.expected_contract_tasks,
            "population_task_counts": {"Marin:fixture": plan.expected_population_tasks},
            "population_evidence_kinds": {"Marin:fixture": "population"},
        },
    }
    return DerivedRelease(plan_document=plan.model_dump(mode="json"), receipt=receipt)


def _release_argv(config: Path, *extra: str) -> list[str]:
    return ["release", "--release", "testrelease", "--config", str(config), *extra]


def test_release_mode_dry_run_derives_and_prints_the_graph(tmp_path, monkeypatch, capsys):
    """The dry run derives from state, prints the graph, writes nothing."""
    derived = _derived_fixture(tmp_path)
    monkeypatch.setattr(entry_point, "derive_release_plan", lambda *args, **kwargs: derived)
    preflight_calls = {}
    monkeypatch.setattr(
        entry_point,
        "_run_preflight",
        lambda plan, **kwargs: preflight_calls.update({"release_id": plan.release_id}) or 0,
    )
    exit_code = entry_point.main(_release_argv(_release_config(tmp_path), "--dry-run"))
    output = capsys.readouterr().out
    assert exit_code == 0
    assert f"DERIVED testrelease at freeze {'a' * 12}" in output
    assert output.count("NODE ") == EXPECTED_NODE_COUNT
    assert "RELEASE testrelease: plan derived from state" in output
    assert preflight_calls == {"release_id": "testrelease"}
    assert not (tmp_path / "release" / "release-plan.json").exists()


def test_release_mode_seals_and_submits_the_derived_plan(tmp_path, monkeypatch, capsys):
    """Without --dry-run the derivation seals write-once and composes the submitter."""
    derived = _derived_fixture(tmp_path)
    monkeypatch.setattr(entry_point, "derive_release_plan", lambda *args, **kwargs: derived)
    sealed_uri = str(tmp_path / "release" / "release-plan.json")
    monkeypatch.setattr(entry_point, "seal_derivation", lambda release_root, d: {"uri": sealed_uri, "sha256": "b" * 64})
    captured = {}

    def fake_submit(args):
        captured["args"] = args
        return 0

    monkeypatch.setattr(entry_point, "_submit_root", fake_submit)
    exit_code = entry_point.main(_release_argv(_release_config(tmp_path)))
    output = capsys.readouterr().out
    assert exit_code == 0
    assert f"SEALED {sealed_uri}" in output
    assert captured["args"].version == "testrelease"
    assert captured["args"].plan == sealed_uri
    assert captured["args"].cluster == "cw-us-east-02a"


def test_release_mode_refuses_a_release_mismatch(tmp_path, capsys):
    exit_code = entry_point.main(
        ["release", "--release", "other", "--config", str(_release_config(tmp_path)), "--dry-run"]
    )
    assert exit_code == 2
    assert "binds release" in capsys.readouterr().err


def test_release_mode_refuses_a_cluster_mismatch(tmp_path, monkeypatch, capsys):
    derived = _derived_fixture(tmp_path)
    monkeypatch.setattr(entry_point, "derive_release_plan", lambda *args, **kwargs: derived)
    exit_code = entry_point.main(_release_argv(_release_config(tmp_path), "--cluster", "cw-us-west-01b", "--dry-run"))
    assert exit_code == 2
    assert "pins cluster" in capsys.readouterr().err


def test_preflight_mode_runs_the_prior_witness(tmp_path, plan_document, monkeypatch, capsys):
    """A blocked stage's prior witness runs its check path and seals its own receipt.

    The witness receipt never satisfies the run-mode gate: it proves the code
    path ran against the prior release's sealed state, not that upstreams exist.
    """
    monkeypatch.setattr(preflight_module, "type_check_module", lambda module, repo: "ok")
    monkeypatch.setattr(
        preflight_slices, "WITNESS_RUNNERS", {"snapshot_publication": lambda plan, selection: {"witness": True}}
    )
    exit_code = entry_point.main(_argv(plan_document, "preflight", "--stage", "snapshot_publication"))
    output = capsys.readouterr().out
    assert exit_code == 0
    assert "WITNESS-OK snapshot_publication:" in output
    plan = entry_point.load_plan(plan_document)
    digests = preflight_module.input_digests(preflight_slices.witness_inputs("snapshot_publication", plan))
    receipt = preflight_module.read_receipt(
        str(tmp_path / "release"),
        "snapshot_publication",
        entry_point.repo_head(entry_point.REPO_ROOT),
        digests,
        preflight_slices.WITNESS_RECEIPT_NAME,
    )
    assert receipt is not None and receipt.ok and receipt.mode == "prior-witness"
    assert receipt.slice_evidence == {"witness": True}
    # A second preflight serves the fresh witness without re-running it.
    exit_code = entry_point.main(_argv(plan_document, "preflight", "--stage", "snapshot_publication"))
    assert exit_code == 0
    assert capsys.readouterr().out.count("WITNESS-OK snapshot_publication:") == 1
    # The run-mode gate still refuses the stage: the witness is not a run receipt.
    plan = entry_point.load_plan(plan_document)
    with pytest.raises(ValueError, match="slice is blocked"):
        preflight_slices.ensure_preflight("snapshot_publication", plan)
    # The run-gate receipt document was never written.
    assert (
        preflight_module.read_receipt(
            str(tmp_path / "release"),
            "snapshot_publication",
            receipt.repo_sha,
            digests,
        )
        is None
    )


def test_preflight_mode_reports_a_failed_witness_and_exits_nonzero(tmp_path, plan_document, monkeypatch, capsys):
    monkeypatch.setattr(preflight_module, "type_check_module", lambda module, repo: "ok")

    def failing_witness(plan, selection):
        raise ValueError("prior drift found")

    monkeypatch.setattr(preflight_slices, "WITNESS_RUNNERS", {"snapshot_publication": failing_witness})
    exit_code = entry_point.main(_argv(plan_document, "preflight", "--stage", "snapshot_publication"))
    output = capsys.readouterr().out
    assert exit_code == 1
    assert "FAIL snapshot_publication:" in output and "prior drift found" in output


def test_bare_stage_selection_runs_that_stage(plan_document, monkeypatch, capsys):
    """`atlas-release census --plan … --version …` IS the run dispatch for one stage."""
    seen: dict = {}

    def fake_run(args):
        seen["stage"] = args.stage
        seen["mode"] = args.mode
        return 0

    monkeypatch.setattr(entry_point, "mode_run", fake_run)
    exit_code = entry_point.main(_argv(plan_document, "census"))
    assert exit_code == 0
    assert seen == {"stage": ["census"], "mode": "run"}


def test_bare_all_selection_runs_the_whole_release(plan_document, monkeypatch):
    seen: dict = {}

    def fake_run(args):
        seen["stage"] = args.stage
        return 0

    monkeypatch.setattr(entry_point, "mode_run", fake_run)
    exit_code = entry_point.main(_argv(plan_document, "all"))
    assert exit_code == 0
    assert seen == {"stage": None}


def test_selection_refuses_unknown_stage_names(plan_document, monkeypatch, capsys):
    """An unknown selection is refused (the guard fires first on an unlanded tip)."""
    monkeypatch.setattr(entry_point, "assert_submission_allowed", lambda root: None)
    exit_code = entry_point.main(_argv(plan_document, "not-a-stage"))
    assert exit_code == 2
    assert "unknown graph nodes" in capsys.readouterr().err


def test_bare_selection_with_no_mode_or_stage_refuses(plan_document):
    """No mode and no selection is a usage error, not a whole-release run."""
    with pytest.raises(SystemExit) as raised:
        entry_point.main(["--version", "testrelease", "--plan", str(plan_document)])
    assert raised.value.code == 2


def test_watchdog_feed_flag_repoints_the_stage_default(plan_document, tmp_path):
    feed = tmp_path / "feed.jsonl"
    exit_code = entry_point.main(_argv(plan_document, "plan", "--watchdog-feed", str(feed)))
    assert exit_code == 0
    assert os.environ["ATLAS_WATCHDOG_FEED"] == str(feed)
    assert entry_point.alerts_module.WATCHDOG_FEED == feed
    del os.environ["ATLAS_WATCHDOG_FEED"]


def test_landing_log_flag_points_the_guard_default(plan_document, tmp_path):
    log = tmp_path / "landings.jsonl"
    log.write_text("")
    exit_code = entry_point.main(_argv(plan_document, "plan", "--landing-log", str(log)))
    assert exit_code == 0
    assert entry_point.guard.landing_log_path() == log
    del os.environ["ATLAS_PUSH_LOG"]


def test_plan_argument_preserves_storage_uris():
    """The sealed derived plan travels by storage URI, and --plan must carry it to
    load_plan verbatim: pathlib collapses an embedded s3:// to s3:/ (a mid-path
    double slash), which made the first URI-carried submission open the sealed plan
    as a local file and refuse."""
    args = entry_point.build_parser().parse_args(
        [
            "--version",
            "atlas-2026.11.27",
            "--plan",
            "s3://marin-us-east-02a/marin/rl-data/atlas/preview-release/atlas-2026.11.27-2026.11.27.0505/release-plan.json",
            "run",
        ]
    )
    assert args.plan == (
        "s3://marin-us-east-02a/marin/rl-data/atlas/preview-release/atlas-2026.11.27-2026.11.27.0505/release-plan.json"
    )
    assert isinstance(args.plan, str)
    # the collapse this regression guards against
    assert str(Path("s3://bucket/plan.json")) == "s3:/bucket/plan.json"


def test_bundled_landing_log_attests_a_bundle_this_machine_never_landed(tmp_path):
    """The atlas-push landing log is per-machine: a bundle revision another checkout landed
    never appears in it, so the submitter composes the bundle's log with its own
    git-verified attestation entry — and leaves a log that already records the
    revision byte-for-byte unchanged."""
    bundle_revision = "4575c6990764595891d0ea1cb513f9268152170b"
    log = tmp_path / "landings.jsonl"
    log.write_text('{"at": "2026-11-27T00:00:00+00:00", "sha": "' + "b" * 64 + '", "who": "other"}\n')

    bundled = entry_point._bundled_landing_log(log, bundle_revision).decode()
    entries = [json.loads(line) for line in bundled.splitlines()]
    assert len(entries) == 2
    assert entries[0]["sha"] == "b" * 64
    assert entries[1]["sha"] == bundle_revision
    assert entries[1]["who"] == "atlas-release submit"

    # a log that already records the bundle revision travels unchanged
    log.write_text(bundled)
    assert entry_point._bundled_landing_log(log, bundle_revision).decode() == bundled
