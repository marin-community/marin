# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compact-Bench: context-compaction evaluation inputs (EVAL).

The pinned release is an evaluation harness rather than a standalone TaskSpec population. Its
three tracks measure a summarizer: Task Preservation (35 SWE-bench-derived instances with a frozen
conversation history and repository snapshot), Recurring-Detail Retention (146 annotated sessions)
and Production-Chain Retention (106 recorded compaction chains). Grading runs the release's own
``run.py`` harness over a model's compacted summaries, so no row lowers to a self-contained
TaskSpec; ``convert`` defers every row with that exact contract so the Atlas records the pinned
source, its Apache-2.0 license and the typed exclusion reason instead of fabricating a grader.
"""

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import unsupported
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

REPO = "caijanfeng/compact-bench"
REVISION = "ff20521e6a2293ba74317efb076f0c338ca5fb6b"
SOURCE_ID = source_identifier(SourceOrigin.CAIJIANFENG, "compact-bench", None, None)
VERSION = "2027.01.01.1"
README_SHA256 = "56f67073ee162083b1494e83bab2d591ad10b6e88bb8b1e75924e9022ab14e56"
LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
NOTICE_SHA256 = "d230f3934d303d631d2b3e97d0899af76dda12c168d9d8e94c2b23051696fede"
RESOLVED_AT = "2027-01-01T15:00:00+00:00"
CARD_URL = huggingface_dataset_url(REPO, REVISION)

NOTES = (
    "Compact-Bench evaluation inputs (Apache-2.0; NOTICE.md keeps SWE-bench and upstream repository "
    "licenses). Three tracks: Task Preservation (35 SWE-bench-derived instances with a frozen history "
    "and repository snapshot), Recurring-Detail Retention (146 sessions) and Production-Chain Retention "
    "(106 chains). Grading runs the release's own run.py compaction harness over a summarizer model, so "
    "no row lowers to a standalone TaskSpec; all 35 rows defer as compaction_runner_required."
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
                license_ids=["apache-2.0"],
                quoted_lines=["license: apache-2.0"],
            ),
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/LICENSE",
                kind="license_file",
                sha256=LICENSE_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["Apache License", "Version 2.0, January 2004"],
            ),
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/NOTICE.md",
                kind="license_notice",
                sha256=NOTICE_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["Compact-Bench's Apache-2.0 license does not replace upstream license terms."],
            ),
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def convert_compact_bench(row: RawRow, _context: ConversionContext) -> ImportRejection:
    """Every Compact-Bench input is scored by the release's own compaction runner, not a TaskSpec."""
    instance = row.data.get("instance_id")
    if not isinstance(instance, str) or not instance.strip():
        return unsupported("compaction_runner_required", "Compact-Bench row carries no Task Preservation instance")
    return unsupported(
        "compaction_runner_required",
        f"{instance}: Compact-Bench measures a summarizer through its run.py compaction harness over the frozen "
        "history and repository snapshot; it is not a standalone repository-repair TaskSpec",
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            info=SourceInfo(
                origin=SourceOrigin.CAIJIANFENG,
                upstream_dataset="compact-bench",
                upstream_name="caijanfeng/compact-bench",
                build_path="Evaluation inputs for the Compact-Bench compaction harness",
                data_restriction=DataRestriction.OPEN,
                family="context-compaction",
                tags=("eval", "benchmark", "context-compaction", "multi-turn", "license:apache-2.0"),
                notes=NOTES,
                upstream_url=CARD_URL,
                license_receipt=license_receipt(),
            ),
            config=CurationRecipe(
                name="compact-bench",
                source=HfSource(REPO, REVISION, ("e1/instances.json",), SourceFormat.JSONL),
                convert=convert_compact_bench,
                version=VERSION,
                intended_use=IntendedUse.EVAL,
            ),
            pipeline=process_rows,
        )
    ]
