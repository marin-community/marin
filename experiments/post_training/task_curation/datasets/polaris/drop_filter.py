# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read POLARIS exclusions from the recipe's staged, digest-verified audit input.

The artifact was produced by Iris job /benfeuer/polaris-classify-full-20261207-v3:
GLM-5.3-Flash classified structural candidates from the contracts-v7 population,
with four-pass draining and GLM-5.3 fallback. The sealed classification record is
all_candidates_classified_v1.parquet beside the drop artifact below. The release
and prior control-audit exclusions are recorded at
https://github.com/marin-community/marin/issues/12792#issuecomment-7416484022.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from types import MappingProxyType

import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import source_defect
from taskcompendium.pipeline.models import ImportRejection

AUDIT_INPUT = "audited_drops"
AUDIT_FILENAME = "drop_locators_v1.parquet"
AUDITED_DROPS_URI = "s3://marin-us-east-02a/marin/users/benfeuer/atlas-repair/polaris-audit/drop_locators_v1.parquet"
AUDITED_DROPS_SHA256 = "b22a0befb5fcb9e49fa656f45836f8ea6a319ffdc19c618c2f1904a67d1ef98f"
MULTIPART_REASON = "multipart_prompt_single_reference"
LOCATOR_COLUMN = "locator"
LABEL_COLUMN = "label"
RATIONALE_COLUMN = "rationale"


class AuditLabel(StrEnum):
    MULTI_PARTIAL_KEY = "MULTI_PARTIAL_KEY"
    MISSING_FIGURE = "MISSING_FIGURE"


@dataclass(frozen=True)
class AuditedDrop:
    label: AuditLabel
    rationale: str


@lru_cache(maxsize=1)
def audited_drops(path: StoragePath) -> Mapping[str, AuditedDrop]:
    """Read an immutable audit map, caching the most recently used staged path."""
    with path.open("rb") as stream:
        rows = pq.read_table(stream, columns=[LOCATOR_COLUMN, LABEL_COLUMN, RATIONALE_COLUMN]).to_pylist()
    drops = {}
    for row in rows:
        locator = row[LOCATOR_COLUMN]
        if not isinstance(locator, str) or not locator.strip() or locator in drops:
            raise ValueError(f"Invalid or duplicate POLARIS audit locator: {locator!r}")
        drops[locator] = AuditedDrop(AuditLabel(row[LABEL_COLUMN]), row[RATIONALE_COLUMN] or "")
    return MappingProxyType(drops)


def audited_rejection(locator: str, path: StoragePath) -> ImportRejection | None:
    """Return the audited source defect for this locator, or None for a retained row."""
    drop = audited_drops(path).get(locator)
    if drop is None:
        return None
    reason = MULTIPART_REASON if drop.label is AuditLabel.MULTI_PARTIAL_KEY else "missing_figure"
    return source_defect(reason, drop.rationale or f"Audited POLARIS source defect ({drop.label.value})")
