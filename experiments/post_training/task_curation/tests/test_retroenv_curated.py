# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

from taskcompendium.models import ArtifactKind, FileReward, GraderMachine, ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.retroenv_curated import convert, sources


def _row(**overrides) -> RawRow:
    data = {
        "constraints": {"excluded_stock": ["CC"], "forbidden_classes": []},
        "max_depth": 4,
        "stock_id": "paroutes-archive-leaves",
        "split": "train",
        "target_smiles": "CCCCNc1c(NC(=O)CCOC)c(Cl)nc2ccccc12",
        "task_id": "retro_3ca0d39ddbebac04",
        **overrides,
    }
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def test_conversion_builds_the_route_prompt_and_verifier_contract():
    task = convert(_row(), ConversionContext({}, None))
    assert isinstance(task, TaskSpec)
    assert task.output_paths == ("/workspace/route.json",)
    prompt = task.context.events[0].content
    assert "retro_3ca0d39ddbebac04" in prompt
    assert "CCCCNc1c(NC(=O)CCOC)c(Cl)nc2ccccc12" in prompt
    assert "/workspace/route.json" in prompt
    assert task.labels == {"retro_task_id": "retro_3ca0d39ddbebac04", "stock_id": "paroutes-archive-leaves"}
    verifier = {item.path: resource_bytes(item) for item in task.resources.verifier}
    assert set(verifier) == {"grade.py", "meta.json"}
    meta = json.loads(verifier["meta.json"])
    assert meta["max_depth"] == 4
    assert meta["constraints"]["excluded_stock"] == ["CC"]
    assert isinstance(task.grader, ScriptGrader)
    assert isinstance(task.grader.placement, GraderMachine)
    assert isinstance(task.grader.reward, FileReward)
    assert [(a.source, a.target, a.kind) for a in task.grader.placement.artifacts] == [
        ("/workspace/route.json", "/workspace/route.json", ArtifactKind.FILE)
    ]


def test_non_train_and_unknown_stock_rows_are_rejected():
    split_rejected = convert(_row(split="validation"), ConversionContext({}, None))
    assert isinstance(split_rejected, ImportRejection) and split_rejected.reason == "non_train_split"
    stock_rejected = convert(_row(stock_id="other-stock"), ConversionContext({}, None))
    assert isinstance(stock_rejected, ImportRejection) and stock_rejected.reason == "unsupported_stock"
    class_rejected = convert(
        _row(constraints={"excluded_stock": [], "forbidden_classes": ["Suzuki coupling"]}), ConversionContext({}, None)
    )
    assert isinstance(class_rejected, ImportRejection) and class_rejected.reason == "unsupported_forbidden_classes"


def test_declared_source_carries_the_card_license_receipt():
    source = sources()[0]
    assert source.info.license_receipt is not None
    assert source.info.license_receipt.dataset_id == "LiteFold/RetroEnv-Curated"
    source.require_license()
