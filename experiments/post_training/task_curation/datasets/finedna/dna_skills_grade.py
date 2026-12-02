# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run Carbon-X's pinned strict verifier against the private reference supplied in the release."""

import json
import re
from pathlib import Path
from typing import Any

from carbon_verify import verify


def score(reply: str, reference: dict[str, Any]) -> float:
    return verify(re.sub(r"</?dna>", "", reply, flags=re.IGNORECASE), reference)


if __name__ == "__main__":
    reference = json.loads(Path("/tests/config.json").read_text())
    print(score(Path("/app/answer.txt").read_text(), reference["gold_answer_json"]))
