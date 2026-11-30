# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import os
import signal
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Never

import httpx
import pytest
from iris.cluster.types import JobName
from shellbox.backends.iris.machine import IrisMachineFactory

from taskforge import driver, wiring
from taskforge.driver import (
    CORRUPT,
    NEEDS_MIGRATION,
    SUPERSEDED,
    cli,
    eligible,
    exit_code,
    inputs,
    proposal_bucket,
    proposal_key,
)
from taskforge.effects.issues import CorruptState, Superseded, UnsupportedFormat
from taskforge.llm import transport
from taskforge.lowering import SANDBOX_SCHEDULING_TIMEOUT
from taskforge.policy import DEFAULT_POLICY
from taskforge.proposal import Environment, TaskProposal, Verification


@pytest.mark.parametrize("verification", list(Verification))
def test_proposal_verification_policy_filters_before_execution(
    proposal: TaskProposal, verification: Verification
) -> None:
    proposal = replace(
        proposal, header=replace(proposal.header, environment=Environment.SHELLSIM, verification=verification)
    )
    policy = DEFAULT_POLICY
    allowed = verification.value in {"code", "decision_model", "answer_in_box"}
    assert eligible(proposal, policy) is allowed
    assert eligible(proposal, policy.overlaid({"proposals.verifications": [verification.value]}))


def test_manifest_selects_ranks_and_path_list_preserves_output_identity(tmp_path: Path) -> None:
    paths = tuple(f"s3://bucket/run/d02.swe.repair/slot-{slot}.proposal.json" for slot in (15, 8, 24))
    sample = tmp_path / "sample.json"
    sample.write_text(
        json.dumps(
            {
                "format": "acceptance-measure-sample-v1",
                "sample": [
                    {"rank": rank, "proposal": path, "capability": "d02.swe.repair", "slot": slot}
                    for rank, path, slot in zip((0, 1, 2), paths, (15, 8, 24), strict=True)
                ],
            }
        )
    )
    assert inputs(str(sample), (0, 2)) == (paths[0], paths[2])
    assert str(proposal_key(paths[0])) == "d02.swe.repair/15"
    manifest = tmp_path / "proposals.txt"
    manifest.write_text("\n".join(paths) + "\n")
    assert inputs(str(manifest)) == paths
    with pytest.raises(ValueError, match="missing"):
        inputs(str(sample), (3,))
    manifest.write_text(f"{paths[0]}\n{paths[0]}\n")
    with pytest.raises(ValueError, match="duplicate output"):
        inputs(str(manifest))
    assert (
        3998
        == proposal_bucket("s3://old/cap/slot-8.proposal.json", 4096)
        == proposal_bucket("s3://new/prefix/cap/slot-8.proposal.json", 4096)
    )


def test_empty_prefix_fails_instead_of_reporting_a_successful_empty_run(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No proposal"):
        inputs(str(tmp_path))


async def test_iris_runtime_on_linux_never_constructs_local_backend_or_probes_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(*_args: object, **_kwargs: object) -> Never:
        raise AssertionError("Runtime initialization must not probe a sandbox or transport")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("IRIS_CONTROLLER_URL", raising=False)
    monkeypatch.setattr(wiring, "get_job_info", lambda: SimpleNamespace(controller_address="http://controller"))
    monkeypatch.setattr(subprocess, "Popen", unexpected)
    monkeypatch.setattr(httpx.AsyncClient, "send", unexpected)
    policy = DEFAULT_POLICY
    source = transport.endpoint_source("http://fake/v1", None, "fake", "glm-5.3", policy.settings.provider.pool)
    async with wiring.runtime(policy, source, "fake") as (_, resources):
        assert set(resources.factories) == {"gvisor", "shellsim"}
        factory = resources.factories["gvisor"]
        assert isinstance(factory, IrisMachineFactory)
        assert factory.controller_url == "http://controller"
        assert factory.cluster is None
        assert factory.scheduling_timeout == SANDBOX_SCHEDULING_TIMEOUT


@pytest.mark.parametrize("pool", ["high", "bulk"])
def test_relay_reresolves_by_job_and_model_without_exposing_token(monkeypatch: pytest.MonkeyPatch, pool: str) -> None:
    class Resolver:
        def __init__(self) -> None:
            self.url = "http://first:8000"
            self.models: list[str] = []

        def resolve(self, name: str) -> SimpleNamespace:
            self.models.append(name)
            return SimpleNamespace(endpoints=(SimpleNamespace(url=self.url),))

    resolver = Resolver()
    jobs: list[str] = []

    def for_job(job: JobName) -> Resolver:
        jobs.append(str(job))
        return resolver

    monkeypatch.setattr(transport, "iris_ctx", lambda: SimpleNamespace(client=SimpleNamespace(resolver_for_job=for_job)))
    source = transport.endpoint_source(None, "/user/relay", "secret-token", "glm-5.3", pool)
    endpoint = source.current()
    assert endpoint.base_url == "http://first:8000/v1"
    assert endpoint.pool.value == pool
    resolver.url = "http://replacement:8000/v1/"
    assert source.current().base_url == "http://replacement:8000/v1"
    assert jobs == ["/user/relay", "/user/relay"]
    assert resolver.models == ["glm-5.3", "glm-5.3"]
    assert (
        transport.endpoint_source("http://fixed/v1", None, "secret-token", "glm-5.3", pool).current().pool.value == pool
    )
    assert "secret-token" not in repr(source)
    assert (
        transport.endpoint_source("http://fixed/v1", None, "secret-token", "glm-5.3", pool).current().base_url
        == "http://fixed/v1"
    )
    with pytest.raises(ValueError, match="exactly one"):
        transport.endpoint_source("http://fixed/v1", "/user/relay", "secret-token", "glm-5.3", pool)
    with pytest.raises(ValueError, match="exactly one"):
        transport.endpoint_source(None, None, "secret-token", "glm-5.3", pool)


def test_driver_cli_gateway_flags_and_exit_codes() -> None:
    parser = cli()
    parsed = parser.parse_args(
        [
            "one",
            "--proposals",
            "p.json",
            "--output",
            "out",
            "--policy",
            "pol.json",
            "--glm-base-url",
            "http://host/v1",
            "--controller-url",
            "http://ctrl",
        ]
    )
    assert parsed.glm_base_url == "http://host/v1" and parsed.controller_url == "http://ctrl"
    for bad in (
        ["one", "--proposals", "p", "--output", "o", "--policy", "pol", "--glm-base-url", "http://host"],
        ["one", "--proposals", "p", "--output", "o", "--policy", "pol", "--glm-base-url", "/v1"],
        ["one", "--proposals", "p", "--output", "o", "--policy", "pol", "--glm-base-url", "ftp://host/v1"],
        ["one", "--proposals", "p", "--output", "o", "--policy", "pol", "--glm-base-url", "http:///v1"],
        ["one", "--proposals", "p", "--output", "o", "--policy", "pol", "--glm-relay-job", "   "],
        [
            "one",
            "--proposals",
            "p",
            "--output",
            "o",
            "--policy",
            "pol",
            "--glm-base-url",
            "http://h/v1",
            "--work-dir",
            "w",
        ],
        ["one", "--proposals", "p", "--output", "o", "--policy", "pol", "--glm-base-url", "http://h/v1", "--probe"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad)
    assert exit_code(Superseded("other")) == SUPERSEDED
    assert exit_code(UnsupportedFormat("old")) == NEEDS_MIGRATION
    assert exit_code(CorruptState("bad")) == CORRUPT
    assert exit_code(ExceptionGroup("mixed", [Superseded("a"), RuntimeError("b")])) is None


def test_sigterm_and_parent_lifeline_exit_143_immediately() -> None:
    sigterm_child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, time; from taskforge.driver import exit_on_sigterm; exit_on_sigterm(); "
            "print('ready', flush=True); time.sleep(30)",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert sigterm_child.stdout is not None and sigterm_child.stdout.readline().strip() == "ready"
    sigterm_child.send_signal(signal.SIGTERM)
    assert sigterm_child.wait(timeout=5) == 143

    read_fd, write_fd = os.pipe()
    lifeline_child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            f"import time; from taskforge.driver import die_with_parent; die_with_parent({read_fd}); "
            "print('ready', flush=True); time.sleep(30)",
        ],
        stdout=subprocess.PIPE,
        pass_fds=(read_fd,),
        text=True,
    )
    os.close(read_fd)
    try:
        assert lifeline_child.stdout is not None and lifeline_child.stdout.readline().strip() == "ready"
        os.close(write_fd)
        assert lifeline_child.wait(timeout=5) == 143
    finally:
        if lifeline_child.poll() is None:
            lifeline_child.kill()
            lifeline_child.wait(timeout=5)
    assert driver.OUTCOMES[SUPERSEDED][0] == "superseded"
