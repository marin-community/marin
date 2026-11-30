# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the Vultr MI355X Slurm launch wrapper."""

import os
import stat
import subprocess
from pathlib import Path

LAUNCH_ENV = Path(__file__).with_name("launch_env.sh")


def _write_executable(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _base_env(tmp_path: Path, *, num_nodes: int = 2, restart_count: int = 0) -> dict[str, str]:
    work = tmp_path / "work"
    (work / "secrets").mkdir(parents=True)
    (work / "secrets" / "wandb_api_key").write_text("test-key\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    # Stub timeout when testing on macOS where GNU timeout may be absent.
    _write_executable(
        bin_dir / "timeout",
        '#!/bin/bash\nshift\nexec "$@"\n',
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


def test_rank_logs_and_rotation_support_arbitrary_node_counts(tmp_path):
    env = _base_env(tmp_path, num_nodes=12, restart_count=3)
    bin_dir = tmp_path / "bin"
    _write_executable(bin_dir / "srun", "#!/bin/bash\nexit 0\n")

    prefix = tmp_path / "train"
    (tmp_path / "train-0.log").write_text('{"event": "log", "step": 5}\n')
    (tmp_path / "train-11.log").write_text('{"event": "log", "step": 42}\n')

    script = f"""
set -euo pipefail
source "{LAUNCH_ENV}"
step=$(last_logged_step $(rank_logs "{prefix}"))
echo "STEP=$step"
rotate_rank_logs "{prefix}" "attempt0"
"""
    result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True)
    assert "STEP=42" in result.stdout
    assert (tmp_path / "train-0.r3.attempt0.log").exists()
    assert (tmp_path / "train-11.r3.attempt0.log").exists()


def test_srun_with_hang_recovery_returns_126_on_wedged_step_creation(tmp_path):
    env = _base_env(tmp_path, num_nodes=2)
    bin_dir = tmp_path / "bin"
    _write_executable(
        bin_dir / "srun",
        """#!/bin/bash
echo "srun: Job step creation temporarily disabled, retrying (Requested nodes are busy)" >&2
exec sleep 30
""",
    )
    prefix = tmp_path / "run"
    script = f"""
source "{LAUNCH_ENV}"
srun_with_hang_recovery "{prefix}" echo should-not-run
"""
    result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode == 126


def test_srun_with_hang_recovery_returns_126_when_srun_exits_on_step_creation(tmp_path):
    env = _base_env(tmp_path, num_nodes=2)
    _write_executable(
        tmp_path / "bin" / "srun",
        """#!/bin/bash
echo "srun: error: Unable to create step for job 99999: Requested nodes are busy" >&2
exit 1
""",
    )
    script = f"""
source "{LAUNCH_ENV}"
srun_with_hang_recovery "{tmp_path / "run"}" echo should-not-run
"""
    result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode == 126


def test_srun_with_hang_recovery_ignores_step_creation_retry_once_tasks_start(tmp_path):
    env = _base_env(tmp_path, num_nodes=2)
    env["STEP_CREATION_TIMEOUT"] = "2"
    _write_executable(
        tmp_path / "bin" / "srun",
        """#!/bin/bash
for arg in "$@"; do
  case $arg in --output=*) log=${arg#--output=}; log=${log//%t/0} ;; esac
done
echo "srun: Job step creation temporarily disabled, retrying (Requested nodes are busy)" >&2
: > "$log"
sleep 4
echo '{"event": "log", "step": 1}' >> "$log"
exit 0
""",
    )
    script = f"""
source "{LAUNCH_ENV}"
srun_with_hang_recovery "{tmp_path / "run"}" echo train
"""
    result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode == 0


def test_requeue_slurm_job_returns_126_when_scontrol_refuses(tmp_path):
    env = _base_env(tmp_path)
    _write_executable(tmp_path / "bin" / "scontrol", "#!/bin/bash\nexit 1\n")
    script = f"""
source "{LAUNCH_ENV}"
requeue_slurm_job
"""
    result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode == 126
