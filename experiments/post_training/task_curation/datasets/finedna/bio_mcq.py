# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

from taskcompendium.convert.answers import source_defect
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets.finedna import mcq
from experiments.post_training.task_curation.datasets.finedna.tasks import source_binding

REVIEW_REVISION = "e918c3649ffc614684d10e46e1eb5ba41170e7f9"

# Prompt-level exclusions for the pinned intake (#12601). Apply the ruling to every copy of a conversation.
EXCLUDED_PROMPTS = frozenset(
    {
        "c9ea5820bec0a2ec99673d4429249179ca7a2a149fae70dc2186160ee042eb60",
        "d69ccb5408d7e22d73d0db94098eee6b9d9e8cbd317d2d11981adcb12b257f7e",
        "1a809d508513cbe28cb372c115d8df0690de71f633115c5760a93b9498d1e75a",
        "460174341d66f66eea817d6bd0df0aee5e7a56d1a3fe17f3af394a1ffbda701d",
        "4966cabae0ff1d4545cd8566d8aecabe2c912fc90e00997d7de0ea223a150da3",
        "6053922c0d7910ce65b0969097fe01a0974435ba28d766194663e8d8963f73d9",
        "60e4d5dffd56c8fbec71ae396caef7552044aba8677f091898150d4f50d71b82",
        "81c304ec61e85e835fa2eb630eace2b5cc81e800c325ed5879afb00ab68b5972",
        "a7dd2c6445a7ac3cf4073568771e94bec0ceea911758a339270e06cc0a0f3589",
        "bbb3e31d85dff4a50ccec54c5881dbe3f60013c3d3bb14c279809313e21cd7a0",
        "c919ff40fd38cb31dabc0efa23f0544d704b955006b1cf23f126e2e24b0f2a4d",
        "1935bc4fb658f1c9c41fcf9c30189e1d99815cb0dc53f7fc8f8e91b5c49210d7",
        "29ab53b7779c6ff4f1ed1c282810692ecc4521147e555275904703dc476dbd10",
        "636f1181782ec101acb8e4a9e9ffce01c4bc31ec89f099365db4db6619947eba",
        "65b1ef68f86f8b62427aeaa9fe13c3c5950437084964ceb655dff4c3524833c1",
    }
)


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    if row.source.revision != REVIEW_REVISION:
        raise ValueError("Review Bio MCQ exclusions for the new FineDNA revision")
    conversation = json.dumps(row.data["prompt"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(conversation.encode()).hexdigest() in EXCLUDED_PROMPTS:
        return source_defect("reviewed_content_exclusion", "FineDNA bio_mcq row excluded in Atlas intake #12601")
    return mcq.convert(row, context)


INGEST_CONVERTER = source_binding("bio_mcq", convert, mcq.golden)
