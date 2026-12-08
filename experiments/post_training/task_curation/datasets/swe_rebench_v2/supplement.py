# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The frozen 100-PR SWE-rebench supplement pilot from #12757."""

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.swe_rebench_v2.checkout import (
    ArchivedPackage,
    lower_repaired_package,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, UrlSource, process_rows
from experiments.post_training.task_curation.source import (
    EXCLUDED_TAG,
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    TaskFormat,
)

DATASET = "nebius/SWE-rebench-V2-PRs"
REVISION = "fbf0ecf50f268d5344149e2f0097db6bede83737"
# Frozen panel builder and selection records:
# https://github.com/marin-community/marin-logbooks/tree/a111fb28ff7d6deca986cd2226995592dadb154f/logbooks/12757-swe-rebench-v2-prs/run-files/atlas-sample/inventory-final
PANEL = UrlSource(
    url=(
        "s3://marin-rno2a/marin/rl-data/atlas/swe-rebench-v2-prs/issue-12757/"
        "inventory-v1/inventory/e3922fd10f92f6600cba/panel.parquet"
    ),
    sha256="b00d161b4a1da7f1a36ec6c4c0df8f157d8a84cd69e94ebc2575cd0f55ebf06b",
    filename="panel.parquet",
    format=SourceFormat.PARQUET,
)


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec:
    wrapper = ArchivedPackage.model_validate_json(row.data["task_spec"])
    source = wrapper.source
    if wrapper.id != row.data["task_id"] or (source.dataset, source.revision) != (DATASET, REVISION):
        raise ValueError(f"Unexpected SWE-rebench supplement task or revision at {row.source.row}")
    return lower_repaired_package(row, wrapper).task


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            config=CurationRecipe(
                name="swe-rebench-v2-prs-pilot-100",
                version="2026.12.08.1",
                source=PANEL,
                convert=convert,
                intended_use=IntendedUse.TRAIN,
            ),
            info=SourceInfo(
                origin=SourceOrigin.SWE_REBENCH,
                data_restriction=DataRestriction.OPEN,
                upstream_dataset=DATASET,
                upstream_name=DATASET,
                variant="pilot-100",
                upstream_url=f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}",
                family="swe-repo",
                build_path="PR supplement pilot",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                notes=(
                    "Frozen 100-PR panel from #12757. Selection used the original environments. "
                    "Admission requires fresh unchanged-checkout and reference-fix controls "
                    "on the base-only checkouts (#13065)."
                ),
            ),
        )
    ]
