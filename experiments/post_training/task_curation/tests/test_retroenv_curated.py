# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import importlib
import json

import pytest
from taskcompendium.models import ArtifactKind, FileReward, GraderMachine, ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.retroenv_curated import convert, sources

TARGET = "CC(=O)Nc1ccccc1"
AMIDE_TEMPLATE = (
    "[C:2]-[C;H0;D3;+0:1](=[O;D1;H0:3])-[NH;D2;+0:4]-[c:5]" ">>Cl-[C;H0;D3;+0:1](-[C:2])=[O;D1;H0:3].[NH2;D1;+0:4]-[c:5]"
)
NITRO_TEMPLATE = "[NH2;D1;+0:1]-[c:2]>>O=[N+;H0;D3:1](-[O-])-[c:2]"


def _valid_steps() -> list[dict[str, object]]:
    return [
        {"product": TARGET, "reactants": ["CC(=O)Cl", "Nc1ccccc1"]},
        {"product": "Nc1ccccc1", "reactants": ["O=[N+]([O-])c1ccccc1"]},
    ]


def _stock_smiles() -> list[str]:
    return ["CC(=O)Cl", "O=[N+]([O-])c1ccccc1"]


def _reaction_rows() -> list[dict[str, str]]:
    return [
        {"template": AMIDE_TEMPLATE, "reaction_class": "amide coupling"},
        {"template": NITRO_TEMPLATE, "reaction_class": "nitro reduction"},
    ]


def _meta(**overrides: object) -> dict[str, object]:
    return {
        "target_smiles": TARGET,
        "max_depth": 4,
        "constraints": {"excluded_stock": [], "forbidden_classes": []},
        **overrides,
    }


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
    assert meta["stock_path"] == "/opt/retroenv/stock.smi"
    assert meta["templates_path"] == "/opt/retroenv/templates.json"
    assert meta["reactions_path"] == "/opt/retroenv/reactions.jsonl.gz"
    assert meta["route_path"] == "/workspace/route.json"
    assert meta["reward_path"] == "/logs/verifier/reward.txt"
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


def test_forbidden_class_rows_are_retained_with_their_constraints():
    constraints = {"excluded_stock": [], "forbidden_classes": ["Suzuki coupling"]}
    task = convert(_row(constraints=constraints), ConversionContext({}, None))
    assert isinstance(task, TaskSpec)
    verifier = {item.path: resource_bytes(item) for item in task.resources.verifier}
    meta = json.loads(verifier["meta.json"])
    assert meta["constraints"] == constraints


def test_declared_source_carries_the_card_license_receipt():
    source = sources()[0]
    assert source.info.license_receipt is not None
    assert source.info.license_receipt.dataset_id == "LiteFold/RetroEnv-Curated"
    source.require_license()


@pytest.fixture(scope="module")
def grader():
    pytest.importorskip("rdkit")
    return importlib.import_module("experiments.post_training.task_curation.datasets.retroenv_curated_grade")


def _grade(
    tmp_path,
    monkeypatch,
    grader,
    *,
    route_text: str | None,
    meta: dict[str, object] | None = None,
    stock_smiles: list[str] | None = None,
) -> str:
    route = tmp_path / "route.json"
    if route_text is not None:
        route.write_text(route_text, encoding="utf-8")
    stock_path = tmp_path / "stock.smi"
    stock_path.write_text(
        "\n".join(stock_smiles if stock_smiles is not None else _stock_smiles()) + "\n", encoding="utf-8"
    )
    templates_path = tmp_path / "templates.json"
    templates_path.write_text(json.dumps({AMIDE_TEMPLATE: 10, NITRO_TEMPLATE: 5}), encoding="utf-8")
    reactions_path = tmp_path / "reactions.jsonl.gz"
    with gzip.open(reactions_path, "wt", encoding="utf-8") as handle:
        for row in _reaction_rows():
            handle.write(json.dumps(row) + "\n")
    reward = tmp_path / "reward.txt"
    meta_payload = dict(meta if meta is not None else _meta())
    meta_payload.update(
        {
            "stock_path": str(stock_path),
            "templates_path": str(templates_path),
            "reactions_path": str(reactions_path),
            "route_path": str(route),
            "reward_path": str(reward),
        }
    )
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(json.dumps(meta_payload), encoding="utf-8")
    monkeypatch.setattr(grader, "META_PATH", meta_path)
    grader.main()
    return reward.read_text(encoding="utf-8").strip()


def test_template_grounded_multistep_route_scores_one(tmp_path, monkeypatch, grader):
    assert _grade(tmp_path, monkeypatch, grader, route_text=json.dumps({"steps": _valid_steps()})) == "1.0"


def test_hallucinated_step_with_stocked_leaves_scores_zero(tmp_path, monkeypatch, grader):
    steps = [
        {"product": TARGET, "reactants": ["CC(=O)O", "Nc1ccccc1"]},
        {"product": "Nc1ccccc1", "reactants": ["O=[N+]([O-])c1ccccc1"]},
    ]
    assert (
        _grade(
            tmp_path,
            monkeypatch,
            grader,
            route_text=json.dumps({"steps": steps}),
            stock_smiles=["CC(=O)O", "O=[N+]([O-])c1ccccc1"],
        )
        == "0.0"
    )


@pytest.mark.parametrize(
    ("stock_smiles", "constraints"),
    [
        (["CC(=O)Cl"], {"excluded_stock": [], "forbidden_classes": []}),
        (_stock_smiles(), {"excluded_stock": ["O=[N+]([O-])c1ccccc1"], "forbidden_classes": []}),
    ],
    ids=["unstocked-leaf", "excluded-stock-leaf"],
)
def test_ungrounded_leaf_scores_zero(tmp_path, monkeypatch, grader, stock_smiles, constraints):
    assert (
        _grade(
            tmp_path,
            monkeypatch,
            grader,
            route_text=json.dumps({"steps": _valid_steps()}),
            meta=_meta(constraints=constraints),
            stock_smiles=stock_smiles,
        )
        == "0.0"
    )


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"target_smiles": "NC(=O)c1ccccc1"}, "0.0"),
        ({"constraints": {"excluded_stock": [], "forbidden_classes": ["amide coupling"]}}, "0.0"),
        ({"constraints": {"excluded_stock": [], "forbidden_classes": ["Boc protection"]}}, "1.0"),
    ],
    ids=["wrong-target", "forbidden-class", "allowed-class"],
)
def test_target_and_reaction_class_constraints_are_enforced(tmp_path, monkeypatch, grader, overrides, expected):
    assert (
        _grade(
            tmp_path,
            monkeypatch,
            grader,
            route_text=json.dumps({"steps": _valid_steps()}),
            meta=_meta(**overrides),
        )
        == expected
    )


@pytest.mark.parametrize(
    "route_text",
    [
        None,
        "",
        "not json",
        "{}",
        '{"steps": []}',
        '{"steps": [{"product": "CC(=O)Nc1ccccc1", "reactants": []}]}',
        '{"steps": [{"product": "not-a-smiles", "reactants": ["CC(=O)Cl"]}]}',
        '{"steps": [{"product": "CC(=O)Nc1ccccc1", "reactants": ["CC(=O)Nc1ccccc1"]}]}',
    ],
    ids=[
        "missing-file",
        "empty",
        "invalid-json",
        "missing-steps",
        "empty-steps",
        "empty-reactants",
        "invalid-smiles",
        "self-consuming-step",
    ],
)
def test_empty_or_malformed_submissions_score_zero(tmp_path, monkeypatch, grader, route_text):
    assert _grade(tmp_path, monkeypatch, grader, route_text=route_text) == "0.0"
