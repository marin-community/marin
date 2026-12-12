import asyncio
import json
import logging
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.agents.installed.mini_swe_agent import MiniSweAgent


@pytest.mark.asyncio
@pytest.mark.parametrize("credential_source", ["protected", "huggingface", "jwt", "pem"])
@pytest.mark.parametrize("secret_length", [32, 20000])
async def test_failed_install_preserves_error_tail_without_credentials(
    tmp_path, caplog, credential_source, secret_length
):
    payload = "Q" * secret_length
    match credential_source:
        case "protected":
            secret = "synthetic-protected-credential-" + payload
        case "huggingface":
            secret = "hf_" + payload
        case "jwt":
            secret = "eyJ" + payload + "." + payload + "." + payload
        case "pem":
            secret = "-----BEGIN PRIVATE KEY-----\n" + payload + "\n-----END PRIVATE KEY-----"
    protected = frozenset({secret}) if credential_source == "protected" else frozenset()
    agent = MiniSweAgent(logs_dir=tmp_path, protected_values=protected)
    # The credential crosses the final 2000-character cut. Long credentials
    # also cross the wider pre-redaction window.
    stderr = (
        "package installation preamble\n" * 1000
        + secret
        + "\n"
        + "y" * 1940
        + "\nterminal dependency failure"
    )
    environment = SimpleNamespace(
        exec=AsyncMock(
            return_value=SimpleNamespace(return_code=2, stdout="", stderr=stderr)
        )
    )
    with (
        caplog.at_level(logging.DEBUG),
        pytest.raises(NonZeroAgentExitCodeError) as caught,
    ):
        await agent.exec_as_agent(
            environment, command="false", env={"RUN_MODE": "synthetic-runtime-value"}
        )
    evidence = json.loads(
        next((tmp_path / "command-failures").glob("*.json")).read_text()
    )
    assert evidence["stderr"].endswith("terminal dependency failure")
    assert evidence["stderr"].startswith("package installation preamble")
    assert "terminal dependency failure" in str(caught.value)
    assert "Q" * 16 not in str(caught.value)
    assert secret not in json.dumps(evidence)
    # The "pem" case is a plain PKCS#8 block (``BEGIN PRIVATE KEY`` with no
    # algorithm name, as GCP service-account keys use). Its payload must be
    # gone from the evidence, not just shifted by JSON newline escaping.
    assert "Q" * 16 not in json.dumps(evidence)
    logged = repr([vars(record) for record in caplog.records])
    assert "RUN_MODE" in logged
    assert "synthetic-runtime-value" not in logged
    assert "Q" * 16 not in logged
    output_record = next(record for record in caplog.records if hasattr(record, "stderr"))
    assert output_record.stderr.endswith("terminal dependency failure")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "begin_header",
    ["-----BEGIN CERTIFICATE-----", "-----BEGIN PGP SIGNED MESSAGE-----"],
)
async def test_failure_tail_survives_non_private_key_begin_header(
    tmp_path, begin_header
):
    """A quoted non-key BEGIN header must not blank the whole error tail.

    Only a still-open private-key block may suppress the window; certificates
    and PGP headers are ordinary log text, and a later error line after them
    has to survive in both the evidence file and the raised error.
    """
    agent = MiniSweAgent(logs_dir=tmp_path)
    stderr = (
        f'pip expected "{begin_header}"\n'
        + "x" * 20000
        + "\nterminal dependency failure"
    )
    environment = SimpleNamespace(
        exec=AsyncMock(
            return_value=SimpleNamespace(return_code=2, stdout="", stderr=stderr)
        )
    )
    with pytest.raises(NonZeroAgentExitCodeError) as caught:
        await agent.exec_as_agent(environment, command="false")
    evidence = json.loads(
        next((tmp_path / "command-failures").glob("*.json")).read_text()
    )
    assert evidence["stderr"].endswith("terminal dependency failure")
    assert "terminal dependency failure" in str(caught.value)
    assert 'expected "' in evidence["stderr"]


@pytest.mark.asyncio
async def test_successful_command_logs_redacted_final_output(tmp_path, caplog):
    secret = "hf_" + "Q" * 32
    output = "preamble\n" * 1000 + secret + "\n" + "y" * 1940 + "\ncommand complete"
    agent = MiniSweAgent(logs_dir=tmp_path)
    environment = SimpleNamespace(
        exec=AsyncMock(
            return_value=SimpleNamespace(return_code=0, stdout=output, stderr=output)
        )
    )
    with caplog.at_level(logging.DEBUG):
        await agent.exec_as_agent(environment, command="true")
    output_record = next(record for record in caplog.records if hasattr(record, "stdout"))
    assert output_record.stdout.endswith("command complete")
    assert output_record.stderr.endswith("command complete")
    assert "Q" * 16 not in repr(vars(output_record))


@pytest.mark.asyncio
async def test_failure_evidence_keeps_paths_and_urls_visible(tmp_path):
    """The entropy heuristic must not eat long paths and URLs from failures."""
    agent = MiniSweAgent(logs_dir=tmp_path)
    stderr = (
        'File "/usr/local/lib/python3.12/site-packages/pip/_internal/'
        'resolution/resolvelib/resolver.py", line 92\n'
        "Downloading https://files.pythonhosted.org/packages/py3/"
        "anywidget-0.9.18-py3-none-any.whl (4.1 MB)"
    )
    environment = SimpleNamespace(
        exec=AsyncMock(
            return_value=SimpleNamespace(return_code=2, stdout="", stderr=stderr)
        )
    )
    with pytest.raises(NonZeroAgentExitCodeError) as caught:
        await agent.exec_as_agent(environment, command="false")
    evidence = json.loads(
        next((tmp_path / "command-failures").glob("*.json")).read_text()
    )
    assert "site-packages/pip/_internal/resolution/resolvelib/resolver.py" in evidence[
        "stderr"
    ]
    assert (
        "https://files.pythonhosted.org/packages/py3/anywidget-0.9.18-py3-none-any.whl"
        in evidence["stderr"]
    )
    assert "resolver.py" in str(caught.value)
    assert "anywidget-0.9.18-py3-none-any.whl" in str(caught.value)


@pytest.mark.asyncio
async def test_failure_evidence_records_agent_relative_path(tmp_path):
    logs_dir = tmp_path / "trial-1" / "agent"
    agent = MiniSweAgent(logs_dir=logs_dir)
    environment = SimpleNamespace(
        exec=AsyncMock(
            return_value=SimpleNamespace(
                return_code=2, stdout="", stderr="dependency failed"
            )
        )
    )
    with pytest.raises(NonZeroAgentExitCodeError) as caught:
        await agent.exec_as_agent(environment, command="false")
    (evidence_path,) = (logs_dir / "command-failures").glob("*.json")
    message = str(caught.value)
    assert evidence_path.relative_to(logs_dir).as_posix() in message.split()
    assert str(logs_dir) not in message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure_mode", "cause_type"),
    [
        ("local-open", PermissionError),
        ("upload-runtime-error", RuntimeError),
    ],
)
async def test_evidence_write_failure_keeps_the_command_exit_as_primary_error(
    tmp_path, monkeypatch, failure_mode, cause_type
):
    """OSError and cloud-upload errors alike stay chained beneath the exit error."""
    agent = MiniSweAgent(logs_dir=tmp_path)
    environment = SimpleNamespace(
        exec=AsyncMock(
            return_value=SimpleNamespace(
                return_code=2, stdout="", stderr="dependency failed"
            )
        )
    )
    if failure_mode == "local-open":

        def cannot_write(*args, **kwargs):
            raise PermissionError("read-only evidence directory")

        monkeypatch.setattr(type(tmp_path), "open", cannot_write)
    else:

        async def failing_write(*args, **kwargs):
            raise RuntimeError("upload helper failed: provider 503")

        monkeypatch.setattr("harbor.agents.installed.base.write_required", failing_write)
    with pytest.raises(NonZeroAgentExitCodeError) as caught:
        await agent.exec_as_agent(environment, command="false")
    assert isinstance(caught.value.__cause__, cause_type)
    assert caught.value.result.return_code == 2
    assert "dependency failed" in str(caught.value)


@pytest.mark.asyncio
async def test_command_failure_serialization_keeps_the_event_loop_responsive(
    tmp_path, monkeypatch
):
    agent = MiniSweAgent(logs_dir=tmp_path)
    environment = SimpleNamespace(
        exec=AsyncMock(
            return_value=SimpleNamespace(
                return_code=2, stdout="", stderr="dependency failed"
            )
        )
    )
    entered = threading.Event()
    release = threading.Event()
    original = json.dumps

    def slow_serialize(*args, **kwargs):
        entered.set()
        if not release.wait(5):
            raise TimeoutError("test serialization was not released")
        return original(*args, **kwargs)

    monkeypatch.setattr("harbor.agents.installed.base.json.dumps", slow_serialize)
    task = asyncio.create_task(agent.exec_as_agent(environment, command="false"))
    try:
        async with asyncio.timeout(3):
            while not entered.is_set():
                await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(NonZeroAgentExitCodeError):
        await task
    assert len(list((tmp_path / "command-failures").glob("*.json"))) == 1
