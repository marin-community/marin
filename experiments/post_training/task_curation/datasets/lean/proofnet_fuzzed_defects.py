# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The tasks of the ``#155`` ProofNet-Verified fuzzed release whose frozen statement Lean rejects.

Every task of the pinned release was converted into the grader's contract and its
reference compiled with the toolchain ``lean.Dockerfile`` pins (Lean 4.34.1, Mathlib
``d13f23b7``) by ``experiments/atlas_repair_lean_155/cohort_audit.py``: 67 of 69
validate. The two below do not, and their faults are in the frozen statements
themselves, so no import, header or toolchain change can repair them: they are
``source_defect`` rows, and the declaration drops them.

Rerun the audit, and rerecord this file, when the release revision or the toolchain
moves; a key that is no longer published fails the import instead of being ignored.
"""

import json
from pathlib import Path

DEFECTS_FILE = Path(__file__).resolve().parent / "proofnet_fuzzed_defects.json"
"""Where the compile check recorded its verdicts, beside the source declaration."""

DOCUMENT = json.loads(DEFECTS_FILE.read_text())

RELEASE = DOCUMENT["checked"]["release"]
REVISION = DOCUMENT["checked"]["revision"]

DEFECTS: dict[str, str] = {entry["key"]: entry["reason"] for entry in DOCUMENT["defects"]}
"""Each defective task id, with the fault that keeps its frozen statement from compiling."""

DETAILS: dict[str, str] = {entry["key"]: entry["detail"] for entry in DOCUMENT["defects"]}
"""The compiler's own diagnostic per defective task, for the record rather than for the admission."""
