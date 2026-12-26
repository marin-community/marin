# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a SmolDataEnvs answer file with the release's own deterministic grader.

The task's setup stages the row's data files; the agent writes one value to
``/workdir/answer.txt``. This wrapper feeds that value to the pinned ``grader.py`` the release ships
and records its ``correctness`` as the reward, so the released exact/numeric/list/symbolic ladder
decides every attempt.
"""

import json
import subprocess
import sys
from pathlib import Path

ANSWER_PATH = Path("/workdir/answer.txt")
REWARD_PATH = Path("/logs/verifier/reward.txt")
GRADER_PATH = Path("/tests/grader.py")


def correctness(stdout: str) -> float:
    for line in reversed(stdout.strip().splitlines()):
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        if isinstance(payload, dict) and "correctness" in payload:
            return 1.0 if float(payload["correctness"]) >= 1.0 else 0.0
        break
    return 0.0


def main(answer_path: Path = ANSWER_PATH, reward_path: Path = REWARD_PATH, grader_path: Path = GRADER_PATH) -> int:
    reward_path.parent.mkdir(parents=True, exist_ok=True)
    answer = answer_path.read_text(encoding="utf-8", errors="replace").strip() if answer_path.is_file() else ""
    reward = 0.0
    if answer:
        result = subprocess.run(
            [sys.executable, str(grader_path), "--json"],
            input=answer,
            text=True,
            capture_output=True,
            check=False,
        )
        reward = correctness(result.stdout)
        sys.stderr.write(result.stderr[-4000:])
    reward_path.write_text(f"{reward}\n", encoding="utf-8")
    print(f"reward {reward}")
    return 0


if __name__ == "__main__":
    arguments = [Path(value) for value in sys.argv[1:]]
    sys.exit(main(*arguments))
