# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a captured ``/work/Main.lean`` workspace file by kernel replay via ``lean_grade.py``.

Runs in a separate clean grader machine where ``/tests/config.json`` holds the frozen statement contract,
``/tests/lean_grade.py`` holds the shared kernel-replay grader (including frozen-declaration prefix checks),
and ``/work/Main.lean`` is the file captured from the solver's workspace. Supports both multi-uid containers
and single-uid bubblewrap (USERNS) sandboxes.
"""

import errno
import json
import os
import secrets
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lean_grade

SUBMISSION = Path("/work/Main.lean")


def _configure_single_uid_if_needed(uid: int) -> None:
    """Detect single-uid userns (bubblewrap) where chown/setpriv to another uid returns EINVAL."""
    probe = lean_grade.WORK / ".uid-probe"
    probe.mkdir(mode=0o700, exist_ok=True)
    try:
        os.chown(probe, uid, uid)
    except OSError as error:
        if error.errno not in (errno.EINVAL, errno.EPERM):
            raise
        # Running inside an isolated single-uid bwrap grader sandbox; keep all kernel and prefix checks
        # intact while avoiding uid-switch syscalls that single-uid user namespaces reject.
        lean_grade.os.chown = lambda *_args, **_kwargs: None  # type: ignore[assignment]
        lean_grade.as_user = lambda _uid: []  # type: ignore[assignment]
        lean_grade.stop_candidate = lambda _uid: None  # type: ignore[assignment]
        lean_grade.apply_candidate_limits = lambda: None  # type: ignore[assignment]
    finally:
        probe.rmdir()


def grade_workspace_file(
    contract: lean_grade.Contract, submission: Path, steps: lean_grade.GraderSteps
) -> tuple[float, dict]:
    """Grade ``submission`` directly through ``lean_grade.grade`` without markdown code-block extraction."""
    if not submission.is_file():
        return 0.0, {"status": "missing_submission"}
    raw = submission.read_bytes()
    if len(raw) > lean_grade.MAX_PROOF:
        return 0.0, {"status": "proof_too_large", "bytes": len(raw)}
    block = raw.decode("utf-8", "replace").strip()
    if not block:
        return 0.0, {"status": "empty_submission"}
    original_graded_block = lean_grade.graded_block
    lean_grade.graded_block = lambda _reply: block  # type: ignore[assignment]
    try:
        return lean_grade.grade(contract, raw, steps)
    finally:
        lean_grade.graded_block = original_graded_block  # type: ignore[assignment]


def main() -> None:
    start = time.monotonic()
    contract = lean_grade.Contract.from_config(json.loads(lean_grade.CONFIG.read_text()))
    try:
        lean = (lean_grade.LEAN_ROOT / "lean-bin").read_text().strip()
        lean_path = (lean_grade.LEAN_ROOT / "lean-path").read_text().strip()
    except OSError as error:
        raise lean_grade.GraderFailure(f"the Lean toolchain is not installed: {error}") from error
    for tool in (Path(lean), lean_grade.VERIFY_BIN, lean_grade.EXPORT_BIN, lean_grade.SETPRIV, lean_grade.RM):
        if not os.access(tool, os.X_OK):
            raise lean_grade.GraderFailure(f"missing grader tool {tool}")
    lean_grade.WORK.mkdir(mode=0o755, exist_ok=True)
    uid = lean_grade.CANDIDATE_UIDS[secrets.randbelow(len(lean_grade.CANDIDATE_UIDS))]
    _configure_single_uid_if_needed(uid)
    lean_grade.close_grader_files()
    lean_grade.close_shared_directories()
    steps = lean_grade.GraderSteps(start, lean, lean_path, uid)
    lean_grade.check_candidate_uid(steps)
    reward, details = grade_workspace_file(contract, SUBMISSION, steps)
    if steps.remaining() <= 0:
        raise lean_grade.GraderFailure(
            f"the {lean_grade.DEADLINE_SECONDS:g} s grading deadline passed before the verdict"
        )
    print(json.dumps({**details, "seconds": steps.timings}, ensure_ascii=False, default=str), file=sys.stderr)
    print(reward)


if __name__ == "__main__":
    main()
