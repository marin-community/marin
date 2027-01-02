# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""DeepCoder-Preview-Dataset: competitive-programming problems with hidden tests.

The pinned repository carries four configs in the LiveCodeBench/APPS ``tests`` layout: the 408
Codeforces test problems, the 599 train and 279 test LiveCodeBench v5 problems (with starter code),
the 16,252 PrimeIntellect SYNTHETIC-1 train problems and the 7,436 TACO Verified train problems.
Every problem is graded by the vendored LiveCodeBench scorer over its own hidden test cases.
Sampled PrimeIntellect and TACO references scored 0 on that scorer, so the source declares no
golden control and sizes negative-only with controls_missing recorded.
"""

import json
from collections.abc import Mapping
from typing import Any

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.code import python_reply
from taskcompendium.models import TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.skyrl import code as skyrl_code
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

REPO = "agentica-org/DeepCoder-Preview-Dataset"
REVISION = "177913a7bd43791646ef6a43645caa3c871ab3db"
SOURCE_ID = source_identifier(SourceOrigin.AGENTICA_ORG, "DeepCoder-Preview-Dataset", None, None)
VERSION = "2027.01.01.1"
README_SHA256 = "ba39b59eb6def895157660d1ecd773142212e39ccd0eb6a2bd4b1a4a4f34999e"
RESOLVED_AT = "2027-01-01T15:00:00+00:00"
CARD_URL = huggingface_dataset_url(REPO, REVISION)
FILES = (
    "codeforces/test-*.parquet",
    "lcbv5/train-*.parquet",
    "lcbv5/test-*.parquet",
    "primeintellect/train-*.parquet",
    "taco/train-*.parquet",
)

RUBRIC = """
Check the public problem against every hidden test case. Multiple valid outputs and permissive source
comparisons must not be replaced by exact text matching.

Identify missing public context separately from implementation difficulty.
"""

NOTES = (
    "24,974 competitive-programming problems across four configs: Codeforces test (408), LiveCodeBench v5 "
    "train/test (599 + 279), PrimeIntellect SYNTHETIC-1 train (16,252) and TACO Verified train (7,436). "
    "Each row's tests are normalized to the LiveCodeBench case layout and graded by the vendored "
    "LiveCodeBench scorer. PrimeIntellect and TACO carry candidate Python solutions in "
    "grader_config.reference_reply, but sampled references scored 0 on the LiveCodeBench scorer, so "
    "the source declares no golden control and sizes negative-only (controls_missing). The pinned "
    "card declares MIT."
)


def license_receipt() -> LicenseReceipt:
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["mit"],
                quoted_lines=["license: mit"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _config_of(row: RawRow) -> str:
    """Name the source config by its distinctive columns (Atlas rows carry no file path)."""
    if "starter_code" in row.data:
        return "lcbv5"
    if "solutions" in row.data:
        tests = str(row.data.get("tests") or "")
        return "primeintellect" if '"type"' in tests else "taco"
    return "codeforces"


def _with_row_defaults(cases: Any, metadata: Mapping[str, Any]) -> Any:
    """Fill the row-level defaults the LiveCodeBench normalizer needs: testtype and func_name.

    Codeforces cases omit ``testtype`` and LiveCodeBench v5 functional cases name their function
    only in the row's ``metadata.func_name``; every other layout is passed to the normalizer as is.
    """
    if not isinstance(cases, list):
        return cases
    fn_name = metadata.get("func_name")
    out: list[Any] = []
    for case in cases:
        if not isinstance(case, Mapping):
            return cases
        item = dict(case)
        item.setdefault("testtype", case.get("type", "stdin"))
        if str(item["testtype"]) in ("functional", "call_based") and not item.get("fn_name"):
            item["fn_name"] = fn_name
        out.append(item)
    return out


def convert_deepcoder(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    problem = row.data.get("problem")
    if not isinstance(problem, str) or not problem.strip():
        return source_defect("missing_prompt", "problem is required")
    metadata = row.data.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        metadata = {}
    raw_tests = row.data.get("tests")
    if isinstance(raw_tests, str):
        try:
            parsed = json.loads(raw_tests)
        except json.JSONDecodeError as error:
            return source_defect("invalid_test_contract", f"tests is not valid test-case JSON: {error}")
    else:
        parsed = raw_tests
    if not isinstance(parsed, (list, Mapping)) or not parsed:
        return source_defect("invalid_test_contract", "tests is not a recognized test-case layout")
    cases = _with_row_defaults(parsed, metadata)
    solutions = row.data.get("solutions") or []
    reference = (
        next((reply for reply in map(python_reply, solutions) if reply is not None), None)
        if isinstance(solutions, list)
        else None
    )
    starter = row.data.get("starter_code")
    prompt = problem + (f"\n\nStarter code:\n{starter}" if isinstance(starter, str) and starter.strip() else "")
    return skyrl_code._lcb_task(
        row,
        context,
        (TextMessage(role="user", content=prompt),),
        cases,
        reference,
        {"config": _config_of(row), "metadata": dict(metadata)},
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.AGENTICA_ORG,
                upstream_dataset="DeepCoder-Preview-Dataset",
                upstream_name="agentica-org/DeepCoder-Preview-Dataset",
                subset=None,
                build_path="TaskSpec conversion of the pinned competitive-programming configs",
                family="competitive-programming",
                tags=("rlvr", "single-turn", "code", "competitive-programming", "license:mit", "gym/lcb"),
                notes=NOTES,
                upstream_url=CARD_URL,
                license_receipt=license_receipt(),
            ),
            config=CurationRecipe(
                name="deepcoder-preview",
                source=HfSource(REPO, REVISION, FILES, SourceFormat.PARQUET),
                convert=convert_deepcoder,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                grader=GRADER_PACKAGES,
            ),
            pipeline=process_rows,
        )
    ]
