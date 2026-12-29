# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pinned Atlas source intent and verified legacy #155 NoGrader contracts."""

import json
from pathlib import Path

# The artifact projects method tags from the immutable Atlas catalog response. Legacy #155
# entries absent from that response carry their audited typed NoGrader evidence separately.
_SOURCE_INTENT = json.loads(Path(__file__).with_name("atlas_sft_intent.json").read_text())
ATLAS_SOURCE_REVISION: int = _SOURCE_INTENT["revision"]
SFT_ONLY_SOURCES = frozenset(
    source
    for row in _SOURCE_INTENT["atlas_sources"]
    if row["type"] == "SFT"
    and "SFT-viable" in row["method_tags"]
    and "RL" not in row["method_tags"]
    and row["grader"] is None
    for source in row["ids"]
) | frozenset(
    row["source"]
    for row in _SOURCE_INTENT["legacy_sources"]
    if row["typed_no_grader"] > 0 and row["other_or_missing"] == 0 and row["archived_grades"] == 0
)
