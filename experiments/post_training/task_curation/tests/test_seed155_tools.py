# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
import sys
from collections import Counter

import pytest
from finestore.rl.licenses import LicenseCheckRule, check_license
from taskcompendium.convert.answers import ImportRejection
from taskcompendium.grading import grade_answer
from taskcompendium.grading_result import Outcome
from taskcompendium.models import ConversationTrace, GraderMachine, GradingAttempt, Source, TextMessage, VerifyitGrader
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow

from experiments.post_training.task_curation.datasets import seed155_tools
from experiments.post_training.task_curation.pipeline import CurationRecipe
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.sources import all_sources


def test_tools_sources_bind_pinned_full_releases_and_license_receipts():
    declared = all_sources()
    sources = seed155_tools.sources()
    assert len(sources) == 6
    assert len({source.info.id for source in sources}) == len(sources)
    rules = Counter()
    for source in sources:
        assert declared[source.info.id].config == source.config
        assert declared[source.info.id].info.license_receipt == source.info.license_receipt
        cohort = source.config
        dataset = source.dataset
        assert dataset is not None
        if isinstance(cohort, PrebuiltCohort):
            assert cohort.repo.startswith("open-athena/seed155-")
            assert re.fullmatch(r"[0-9a-f]{40}", cohort.revision)
            assert cohort.expected_rows > 0
        else:
            assert isinstance(cohort, CurationRecipe)
            assert dataset.name == source.config.dataset.name
            assert re.fullmatch(r"[0-9a-f]{40}", dataset.revision or "")
        receipt = source.info.license_receipt
        assert receipt is not None
        assert (receipt.dataset_id, receipt.revision) == (dataset.name, dataset.revision)
        assert receipt.evidence[0].url.endswith(f"/{dataset.revision}/README.md")
        rules[check_license(receipt).rule_id] += 1
    assert rules == Counter({LicenseCheckRule.PERMISSIVE: 6})


def test_zinc_recipe_prompt_formula_matches_the_reference_heavy_atom_parser():
    assert seed155_tools.heavy_atom_formula("CCO") == "C2O"
    assert seed155_tools.heavy_atom_formula("[13CH3]C(=O)[O-]") == "C2O2"
    assert seed155_tools.heavy_atom_formula("ClCBr") == "CBrCl"
    assert seed155_tools.heavy_atom_formula("c1ccccc1") == "C6"
    assert seed155_tools.heavy_atom_formula("[NH4+]") == "N"
    assert seed155_tools.heavy_atom_formula("[Na+].[Cl-]") == "ClNa"
    assert seed155_tools.heavy_atom_formula("[2H]C([2H])([2H])O") == "CO"
    assert seed155_tools.heavy_atom_formula("[se]1cccc1") == "C4Se"
    assert seed155_tools.heavy_atom_formula("C%10CCCCC%10") == "C6"
    assert seed155_tools.heavy_atom_formula("!!!") is None


def test_zinc_recipe_converts_a_molecule_to_its_composition_prompt_and_grader():
    raw = type("Row", (), {"id": "sagawa-zinc-canonicalized-test"})()
    raw.source = Source(
        dataset=seed155_tools.ZINC,
        revision=seed155_tools.ZINC_PIN,
        row="data/train-00000-of-00003-1dd8e62fc2556455.parquet:0",
        importer_revision=seed155_tools.RELEASE_VERSION,
    )
    raw.data = {"smiles": "CCO"}
    task = seed155_tools.convert_zinc(raw, None)
    assert not isinstance(task, ImportRejection)
    assert task.id == raw.id
    assert task.context.events[0].content.endswith("C2O")
    assert task.grader.mode == "smiles"
    assert task.grader.parameters == {"heavy_atom_formula": "C2O", "require_canonical": True}
    # The verifier imports RDKit, so it grades in the image that carries it, not in process.
    placement = task.grader.placement
    assert isinstance(placement, GraderMachine)
    assert placement.environment.docker_build == task.environment_requirements.docker_build


@pytest.mark.parametrize(
    "missing_rdkit,status,reward",
    [(False, Outcome.GRADED, 1.0), (True, Outcome.INFRA_ERROR, None)],
    ids=["rdkit-installed", "rdkit-missing"],
)
def test_zinc_archive_grades_in_process_or_returns_infra_error(monkeypatch, missing_rdkit, status, reward):
    row = RawRow(
        id="sagawa-zinc-canonicalized-test",
        source=Source(
            dataset=seed155_tools.ZINC,
            revision=seed155_tools.ZINC_PIN,
            row="0",
            importer_revision=seed155_tools.RELEASE_VERSION,
        ),
        data={"smiles": "CCO"},
    )
    task = seed155_tools.convert_zinc(row, ConversionContext({}, None))
    assert not isinstance(task, ImportRejection)
    assert isinstance(task.grader, VerifyitGrader)
    # Archived rollout tasks carry the same SMILES spec with no grader placement.
    task = task.model_copy(update={"grader": task.grader.model_copy(update={"placement": None})})
    attempt = GradingAttempt(
        conversation=ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content="CCO")))
    )
    if missing_rdkit:
        monkeypatch.setitem(sys.modules, "rdkit.Chem", None)
    result = grade_answer(task, attempt)
    assert (result.status, result.reward) == (status, reward)
