# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""User-ruled carries of Available admissions; filtration checks never write this registry."""

import json
from functools import cache
from pathlib import Path

from finestore.rl.curation import CarriedAdmission


@cache
def carried_admissions() -> dict[str, CarriedAdmission]:
    document = json.loads(Path(__file__).with_suffix(".json").read_text())
    admissions = {source_id: CarriedAdmission.model_validate(row) for source_id, row in document.items()}
    if any(source_id != admission.source_id for source_id, admission in admissions.items()):
        raise ValueError("Carried admission registry contains a mismatched source")
    return admissions
