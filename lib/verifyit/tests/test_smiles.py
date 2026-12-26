# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the verifyit smiles grading mode."""

import pytest
from verifyit.candidate import candidate_spec, grade_candidate
from verifyit.grade import InvalidTask, Status
from verifyit.modes.grade_smiles import _candidate_tokens, _parse_formula


def test_parse_formula_counts_elements():
    assert dict(_parse_formula("C15ClN3O3")) == {"C": 15, "Cl": 1, "N": 3, "O": 3}
    assert dict(_parse_formula("C6H12O6".replace("H12", ""))) == {"C": 6, "O": 6}


@pytest.mark.parametrize("formula", ["C2H6O", "H2O", "X2", "C0", "C-1"])
def test_parse_formula_rejects_non_heavy_or_impossible_atoms(formula):
    with pytest.raises(InvalidTask):
        _parse_formula(formula)


def test_candidate_tokens_prefers_fenced_block_over_trailing_prose():
    reply = (
        "Valid RDKit canonical SMILES:\n\n"
        "```smiles\n"
        "CCOCC(=O)Nc1ccc(Cl)cc1C(=O)NCCN(C)C\n"
        "```\n\n"
        "Verification: 15 carbons, 1 chlorine, 3 nitrogens, 3 oxygens."
    )
    tokens = _candidate_tokens(reply)
    assert tokens[0] == "CCOCC(=O)Nc1ccc(Cl)cc1C(=O)NCCN(C)C"


@pytest.mark.parametrize("candidate", ["C", "O", "N"])
def test_smiles_mode_grades_single_atom_answers_when_rdkit_available(candidate):
    try:
        import rdkit  # noqa: F401, PLC0415
    except ImportError:
        pytest.skip("rdkit is not installed")
    spec = candidate_spec("smiles", {"heavy_atom_formula": candidate, "require_canonical": True})
    assert grade_candidate(spec, candidate, {}).reward == 1.0


def test_smiles_mode_validates_and_grades_when_rdkit_available():
    spec = candidate_spec("smiles", {"heavy_atom_formula": "C2O", "require_canonical": True})
    try:
        import rdkit  # noqa: F401, PLC0415
    except ImportError:
        verdict = grade_candidate(spec, "CCO", {})
        assert verdict.status is Status.INFRA_ERROR
        return
    assert grade_candidate(spec, "CCO", {}).reward == 1.0
    assert grade_candidate(spec, "OCC", {}).reward == 0.0  # non-canonical
    assert grade_candidate(spec, "CCC", {}).reward == 0.0  # wrong composition
    assert grade_candidate(spec, "not-a-smiles!!!", {}).reward == 0.0
    with pytest.raises(InvalidTask):
        candidate_spec("smiles", {"heavy_atom_formula": "???"})
    with pytest.raises(InvalidTask):
        candidate_spec("smiles", {"heavy_atom_formula": "H2O"})


def test_single_atom_answers_are_candidates_after_longer_tokens():
    assert "C" in _candidate_tokens("C")
    assert "O" in _candidate_tokens("```smiles\nO\n```")
    assert "N" in _candidate_tokens("FINAL ANSWER: N")

    # A stray single element letter never shadows an answer written out in full.
    tokens = _candidate_tokens("I used RDKit to build CCO")
    assert tokens.index("CCO") < tokens.index("I")
