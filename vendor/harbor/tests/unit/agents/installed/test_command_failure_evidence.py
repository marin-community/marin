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
@pytest.mark.parametrize("credential_source", ["protected", "huggingface"])
async def test_failed_install_preserves_error_tail_without_credentials(
    tmp_path, caplog, credential_source
):
    secret = (
        "synthetic-protected-credential"
        if credential_source == "protected"
        else "hf_" + "Q" * 32
    )
    protected = frozenset({secret}) if credential_source == "protected" else frozenset()
    agent = MiniSweAgent(logs_dir=tmp_path, protected_values=protected)
    stderr = (
        "package installation preamble\n" * 100
        + secret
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
    assert secret not in str(caught.value)
    assert secret not in json.dumps(evidence)
    logged = repr([vars(record) for record in caplog.records])
    assert "RUN_MODE" in logged
    assert "synthetic-runtime-value" not in logged
    assert secret not in logged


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
    """The reported path must survive the multi-step post-step move."""
    agent = MiniSweAgent(logs_dir=tmp_path / "trial-1" / "agent")
    environment = SimpleNamespace(
        exec=AsyncMock(
            return_value=SimpleNamespace(
                return_code=2, stdout="", stderr="dependency failed"
            )
        )
    )
    with pytest.raises(NonZeroAgentExitCodeError) as caught:
        await agent.exec_as_agent(environment, command="false")
    message = str(caught.value)
    assert "Full redacted output: command-failures/" in message
    # The pre-move absolute path must not appear in the exception.
    assert str(tmp_path / "trial-1" / "agent") not in message


@pytest.mark.asyncio
async def test_evidence_write_failure_keeps_the_command_exit_as_primary_error(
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

    def cannot_write(*args, **kwargs):
        raise PermissionError("read-only evidence directory")

    monkeypatch.setattr(type(tmp_path), "open", cannot_write)
    with pytest.raises(NonZeroAgentExitCodeError) as caught:
        await agent.exec_as_agent(environment, command="false")
    assert isinstance(caught.value.__cause__, PermissionError)
    assert caught.value.result.return_code == 2
    assert "dependency failed" in str(caught.value)
    assert "Evidence publication failed" in str(caught.value)


@pytest.mark.asyncio
async def test_evidence_upload_runtime_error_keeps_the_command_exit_primary(
    tmp_path, monkeypatch
):
    """Cloud-upload RuntimeErrors and provider errors stay secondary too."""
    agent = MiniSweAgent(logs_dir=tmp_path)
    environment = SimpleNamespace(
        exec=AsyncMock(
            return_value=SimpleNamespace(
                return_code=2, stdout="", stderr="dependency failed"
            )
        )
    )

    async def failing_write(*args, **kwargs):
        raise RuntimeError("upload helper failed: provider 503")

    monkeypatch.setattr(
        "harbor.agents.installed.base.write_required", failing_write
    )
    with pytest.raises(NonZeroAgentExitCodeError) as caught:
        await agent.exec_as_agent(environment, command="false")
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert "provider 503" in str(caught.value.__cause__)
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
