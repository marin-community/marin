# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Translate host completion status before invoking the unchanged source verifier."""

import json
import os
import runpy
from pathlib import Path


if __name__ == "__main__":
    answer = Path(os.environ.get("PDBTHINK_ANSWER", "/app/answer.txt"))
    stop_reason = os.environ.get("TASKCOMPENDIUM_STOP_REASON")
    answer.with_name("answer_status.json").write_text(
        json.dumps({"truncated": stop_reason == "length", "provider_refusal": stop_reason == "content_filter"})
    )
    runpy.run_path(str(Path(__file__).with_name("verify.py")), run_name="__main__")
