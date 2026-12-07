# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The protection probe's identity checks carry the contract's paths literally.

A ``su`` child shell inherits only the exported environment, so probe checks
that reference bare shell variables inside their ``su -c`` strings expand to
nothing — the grader's controller-read check then fails on every task (the
2026-12-01 SWE-Lego run-4 backend-oracle refusal, probe exit 15 across all
12 sampled tasks). The script interpolates the contract's paths directly into
the command strings; these tests exercise the generated script through ``su``
and ``id`` shims that record what they were asked and behave per the fixture.
"""

import os
import stat
import subprocess

from taskcompendium.harbor.shared_source import (
    PROTECTION_PROBE_MARKER,
    protection_probe_script,
)
from taskcompendium.integrity import SharedDependencyState, SharedIntegrityContract

AGENT_UID, GRADER_UID = 10001, 10002


def _contract(tmp_path) -> SharedIntegrityContract:
    return SharedIntegrityContract(
        dependency_state=SharedDependencyState.AGENT_MUTABLE,
        workspace=str(tmp_path / "testbed"),
        protected_root=str(tmp_path / "protected"),
        reference_directory=str(tmp_path / "protected" / "reference"),
        runner_directory=str(tmp_path / "protected" / "runner"),
        interpreter=str(tmp_path / "protected" / "python" / "bin" / "python"),
        harness=str(tmp_path / "protected" / "control.py"),
        pytest_config=str(tmp_path / "protected" / "pytest.ini"),
        report_directory=str(tmp_path / "logs" / "verifier"),
        reference_sha256="a" * 64,
        harness_sha256="b" * 64,
    )


_SHIM_SU = """\
#!/usr/bin/env python3
import os
import sys

argv = sys.argv[1:]
user = argv[2] if len(argv) > 3 else ""
command = argv[-1] if "-c" in argv else ""
log = os.environ["PROBE_SHIM_LOG"]
with open(log, "a") as stream:
    stream.write(f"user={user} command={command}\\n")
if user == "taskcompendium-agent":
    # The protected root refuses the agent every time; the test path permits it.
    sys.exit(0 if "tests/probe-write" in command else 1)
if user == "taskcompendium-grade":
    path = command.split("cat", 1)[-1].split(">/dev/null")[0].strip().strip('"')
    sys.exit(0 if os.access(path, os.R_OK) else 1)
sys.exit(1)
"""

_SHIM_ID = """\
#!/usr/bin/env python3
import sys

names = {{"taskcompendium-agent": "{agent}", "taskcompendium-grade": "{grader}"}}
print(names.get(sys.argv[-1].strip('"') if sys.argv[1:] else "", ""))
"""


def _write_shims(directory, contract) -> None:
    su = directory / "su"
    su.write_text(_SHIM_SU)
    su.chmod(su.stat().st_mode | stat.S_IXUSR)
    identifier = directory / "id"
    identifier.write_text(_SHIM_ID.format(agent=contract.agent_uid, grader=contract.grader_uid))
    identifier.chmod(identifier.stat().st_mode | stat.S_IXUSR)


def test_the_probe_passes_with_paths_carried_in_the_command_strings(tmp_path):
    """The generated script grades the fixture's real state: the identities exist
    with the declared uids, the protected root refuses the agent, the grader
    reads the pinned controller, and the test-path write mode is recorded."""
    contract = _contract(tmp_path)
    protected = tmp_path / "protected"
    protected.mkdir()
    (protected / "contract.json").write_text("{}")
    workspace = tmp_path / "testbed"
    (workspace / "tests").mkdir(parents=True)

    shim = tmp_path / "shim"
    shim.mkdir()
    _write_shims(shim, contract)
    environment = dict(os.environ, PATH=f"{shim}:{os.environ['PATH']}", PROBE_SHIM_LOG=str(tmp_path / "shim.log"))

    result = subprocess.run(
        ["bash", "-c", protection_probe_script(contract)],
        capture_output=True,
        text=True,
        env=environment,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert PROTECTION_PROBE_MARKER in result.stdout
    assert "test-path-write-permitted" in result.stdout


def test_the_probe_reads_a_refusing_fixture_as_typed_failures(tmp_path):
    """A fixture whose grader cannot read the controller produces the probe's
    typed grader refusal (exit 15), not a vacuous pass."""
    contract = _contract(tmp_path)
    workspace = tmp_path / "testbed"
    (workspace / "tests").mkdir(parents=True)
    # No protected root at all: the agent checks refuse, then the grader read fails.

    shim = tmp_path / "shim"
    shim.mkdir()
    _write_shims(shim, contract)
    environment = dict(os.environ, PATH=f"{shim}:{os.environ['PATH']}", PROBE_SHIM_LOG=str(tmp_path / "shim.log"))

    result = subprocess.run(
        ["bash", "-c", protection_probe_script(contract)],
        capture_output=True,
        text=True,
        env=environment,
        timeout=60,
    )
    assert result.returncode == 15


def test_the_su_commands_carry_the_contract_paths_literally(tmp_path):
    """Every ``su -c`` string names the contract's real paths: no bare shell
    variable may survive inside them (a su child cannot see unexported
    variables)."""
    contract = _contract(tmp_path)
    script = protection_probe_script(contract)
    assert f"cat {contract.protected_root}/contract.json" in script
    assert f"touch {contract.workspace}/tests/probe-write" in script
    assert "$protected" not in script
    assert "$workspace" not in script
