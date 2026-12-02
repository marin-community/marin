# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from taskcompendium.convert.answers import source_defect
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets.finedna import mcq
from experiments.post_training.task_curation.datasets.finedna.tasks import source_binding

# Each FineDNA locator contains the complete 400-base input of this public evaluation row.
RELEASE = "e918c3649ffc614684d10e46e1eb5ba41170e7f9"
SHARD = "rl/mix/train-00000-of-00001.parquet"
EVAL_REVISION = "e655e415fa30681dddbaf4acc182bcbd8ac41943"
BINARY_EVAL_ROWS = {
    f"{SHARD}:3865": 487,
    f"{SHARD}:19384": 168,
    f"{SHARD}:36119": 438,
    f"{SHARD}:50465": 149,
    f"{SHARD}:54806": 135,
}


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    if row.source.revision != RELEASE:
        raise ValueError("Review GenomeQA holdouts for the new FineDNA revision")
    if row.source.row in BINARY_EVAL_ROWS:
        evaluation = f"HuggingFaceBio/genomeqa@{EVAL_REVISION}/binary/train:{BINARY_EVAL_ROWS[row.source.row]}"
        return source_defect("held_out_sequence", f"Contains the full input sequence of {evaluation}")
    return mcq.convert(row, context)


INGEST_CONVERTER = source_binding("genomeqa", convert, mcq.golden)
