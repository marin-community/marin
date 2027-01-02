# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a Procedural Pile reply with the release's own ``reasoning_core.score_answer`` scorer."""

import json
import sys
from pathlib import Path

sys.path.insert(0, "/tests")

import reasoning_core


def main() -> None:
    config = json.loads(Path("/tests/config.json").read_text())
    answer = Path("/app/answer.txt").read_text()
    reward = reasoning_core.score_answer(answer, config["entry"])
    print(float(reward))


if __name__ == "__main__":
    main()
