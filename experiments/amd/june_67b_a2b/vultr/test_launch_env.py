# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the Vultr MI355X Slurm launch wrapper."""

import os
import stat
import subprocess
from pathlib import Path

LAUNCH_ENV = Path(__file__).with_name("launch_env.sh")
# launch_env.sh runs one setup srun without --output when sourced; the fake srun lets it succeed.
FAKE_SRUN_SETUP = '#!/bin/bash\ncase "$*" in *--output=*) ;; *) exit 0 ;; esac\n'


def _write_executable(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _base_env(tmp_path: Path, *, num_nodes: int = 2, restart_count: int = 0) -> dict[str, str]:
    work = tmp_path / "work"
    (work / "secrets").mkdir(parents=True)
    (work / "secrets" / "wandb_api_key").write_text("test-key\n")
    (tmp_path / "local").mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    # GNU timeout may be absent on macOS.
    _write_executable(
        bin_dir / "timeout",
        """#!/bin/bash
limit=$1; shift
"$@" &
pid=$!
(sleep "$limit"; kill "$pid") >/dev/null 2>&1 &
wait "$pid"
""",
    )
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bin_dir}:{env['PATH']}",
            "WORK": str(work),
            "USER": env.get("USER", "tester"),
            "SLURM_JOB_ID": "99999",
            "SLURM_JOB_NUM_NODES": str(num_nodes),
            "SLURM_RESTART_COUNT": str(restart_count),
            "LOCAL_LOGS": str(tmp_path / "local"),
            "WANDB_LOCAL": str(tmp_path / "wandb-local"),
            "POLL_INTERVAL": "1",
            "STOP_GRACE": "2",
            "STEP_CREATION_TIMEOUT": "1",
            "STUCK_TIMEOUT": "2",
            "STARTUP_TIMEOUT": "10",
            "HANG_TIMEOUT": "10",
        }
    )
    return env


def _run(tmp_path: Path, env: dict[str, str], body: str) -> subprocess.CompletedProcess:
    script = f'source "{LAUNCH_ENV}"\n{body}'
    return subprocess.run(["bash", "-c", script], env=env, cwd=tmp_path, capture_output=True, text=True)


def test_rank_logs_reads_local_and_synced_logs_for_arbitrary_node_counts(tmp_path):
    env = _base_env(tmp_path, num_nodes=12, restart_count=3)
    _write_executable(tmp_path / "bin" / "srun", "#!/bin/bash\nexit 0\n")
    (tmp_path / "local" / "train-0.log").write_text('{"event": "log", "step": 5}\n')
    synced = tmp_path / "logs" / "99999.r3" / "node-b"
    synced.mkdir(parents=True)
    (synced / "train-11.log").write_text('{"event": "log", "step": 42}\n')

    result = _run(tmp_path, env, 'echo "STEP=$(last_logged_step $(rank_logs train))"')
    assert result.returncode == 0, result.stderr
    assert "STEP=42" in result.stdout


def test_srun_with_hang_recovery_returns_126_on_wedged_step_creation(tmp_path):
    env = _base_env(tmp_path, num_nodes=2)
    _write_executable(
        tmp_path / "bin" / "srun",
        FAKE_SRUN_SETUP
        + """echo "srun: Job step creation temporarily disabled, retrying (Requested nodes are busy)" >&2
exec sleep 30
""",
    )
    result = _run(tmp_path, env, "srun_with_hang_recovery run echo should-not-run")
    assert result.returncode == 126


def test_srun_with_hang_recovery_returns_126_when_srun_exits_on_step_creation(tmp_path):
    env = _base_env(tmp_path, num_nodes=2)
    _write_executable(
        tmp_path / "bin" / "srun",
        FAKE_SRUN_SETUP
        + """echo "srun: error: Unable to create step for job 99999: Requested nodes are busy" >&2
exit 1
""",
    )
    result = _run(tmp_path, env, "srun_with_hang_recovery run echo should-not-run")
    assert result.returncode == 126


def test_srun_with_hang_recovery_ignores_step_creation_retry_once_tasks_start(tmp_path):
    env = _base_env(tmp_path, num_nodes=2)
    env["STEP_CREATION_TIMEOUT"] = "2"
    _write_executable(
        tmp_path / "bin" / "srun",
        FAKE_SRUN_SETUP
        + """for arg in "$@"; do
  case $arg in --output=*) log=${arg#--output=}; log=${log//%t/0} ;; esac
done
echo "srun: Job step creation temporarily disabled, retrying (Requested nodes are busy)" >&2
: > "$log"
sleep 4
echo '{"event": "log", "step": 1}' >> "$log"
exit 0
""",
    )
    result = _run(tmp_path, env, "srun_with_hang_recovery run echo train")
    assert result.returncode == 0


def test_requeue_slurm_job_returns_126_when_scontrol_refuses(tmp_path):
    env = _base_env(tmp_path)
    _write_executable(tmp_path / "bin" / "srun", "#!/bin/bash\nexit 0\n")
    _write_executable(tmp_path / "bin" / "scontrol", "#!/bin/bash\nexit 1\n")
    result = _run(tmp_path, env, "requeue_slurm_job")
    assert result.returncode == 126


def test_sourcing_requeues_when_the_setup_step_hangs(tmp_path):
    env = _base_env(tmp_path)
    env["STEP_CREATION_TIMEOUT"] = "2"
    _write_executable(tmp_path / "bin" / "srun", "#!/bin/bash\nexec sleep 30\n")
    _write_executable(tmp_path / "bin" / "scontrol", '#!/bin/bash\necho "scontrol $*"\n')
    result = _run(tmp_path, env, "echo sourced")
    assert result.returncode == 0
    assert "scontrol requeue 99999" in result.stdout
    assert "sourced" not in result.stdout
