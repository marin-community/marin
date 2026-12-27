# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode smiles: validate a candidate SMILES string with RDKit against a target composition or reference."""

import importlib
import re
from collections import Counter
from pathlib import Path

from verifyit.grade import GradingInfraError, InvalidTask, Reward, empty_output_policy, read_output, scored
from verifyit.spec import SmilesSpec

# Every element a heavy-atom formula may name: hydrogen is implicit and never a heavy atom, and a
# symbol outside the periodic table cannot be matched by any molecule.
HEAVY_ATOM_SYMBOLS = frozenset(
    "He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm "
    "Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No "
    "Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split()
)
FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")
FENCED_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
FINAL_ANSWER_LINE = re.compile(r"(?:FINAL ANSWER|ANSWER)\s*[:\uff1a]\s*(.+)", re.IGNORECASE)
BACKTICK_TOKEN = re.compile(r"`([^`\s]+)`")
SMILES_TOKEN = re.compile(r"[A-Za-z0-9@+\-\[\]\(\)=#$:/\\%.]{2,}")
SINGLE_ATOM_TOKEN = re.compile(r"(?<![A-Za-z0-9@+\-\[\]\(\)=#$:/\\%.])(?:[A-Z][a-z]?|[bcnops])(?![A-Za-z0-9])")


def _parse_formula(formula: str) -> Counter[str]:
    cleaned = formula.strip()
    if not cleaned:
        raise InvalidTask("smiles heavy_atom_formula must be non-empty")
    counts: Counter[str] = Counter()
    position = 0
    for match in FORMULA_TOKEN.finditer(cleaned):
        if match.start() != position:
            raise InvalidTask(f"invalid heavy_atom_formula: {formula!r}")
        symbol, count_text = match.groups()
        count = int(count_text) if count_text else 1
        if symbol not in HEAVY_ATOM_SYMBOLS:
            raise InvalidTask(f"heavy_atom_formula names a non-heavy element: {symbol} in {formula!r}")
        if count < 1:
            raise InvalidTask(f"heavy_atom_formula needs positive atom counts: {formula!r}")
        counts[symbol] += count
        position = match.end()
    if position != len(cleaned) or not counts:
        raise InvalidTask(f"invalid heavy_atom_formula: {formula!r}")
    return counts


def _rdkit_chem():
    try:
        chem = importlib.import_module("rdkit.Chem")
        rdlogger = importlib.import_module("rdkit.RDLogger")
        rdlogger.DisableLog("rdApp.*")
        return chem
    except ImportError as error:
        raise GradingInfraError("rdkit is required to grade SMILES tasks") from error


def _candidate_tokens(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    candidates: list[str] = []
    # Check fenced code blocks first so prose explanations after a SMILES block do not shadow it.
    for block in FENCED_BLOCK.findall(stripped):
        for line in block.strip().splitlines():
            if line.strip():
                candidates.append(line.strip())
    declared = FINAL_ANSWER_LINE.findall(stripped)
    if declared:
        candidates.append(declared[-1].strip().strip("*_` "))
    for match in reversed(BACKTICK_TOKEN.findall(stripped)):
        candidates.append(match.strip())
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if lines:
        candidates.append(lines[-1].strip("*_` "))
    tokens: list[str] = []
    seen: set[str] = set()
    for block in candidates:
        for token in SMILES_TOKEN.findall(block):
            cleaned = token.strip(".,;:!?\"'")
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                tokens.append(cleaned)
    # A one-atom molecule such as ``C`` or ``O`` is a whole candidate, not a token of a longer run,
    # so single element symbols come last and never shadow an answer written out in full.
    for block in candidates:
        for token in SINGLE_ATOM_TOKEN.findall(block):
            if token not in seen:
                seen.add(token)
                tokens.append(token)
    return tokens


def validate_smiles(spec: SmilesSpec) -> None:
    empty_output_policy(spec)
    if spec.heavy_atom_formula is None and spec.expected is None:
        raise InvalidTask("smiles mode requires heavy_atom_formula or expected")
    if spec.heavy_atom_formula is not None:
        _parse_formula(spec.heavy_atom_formula)
    if spec.expected is not None and not spec.expected.strip():
        raise InvalidTask("smiles expected must be non-empty")


def grade_smiles_candidate(spec: SmilesSpec, text: str) -> Reward:
    chem = _rdkit_chem()
    target_counts = _parse_formula(spec.heavy_atom_formula) if spec.heavy_atom_formula is not None else None
    expected_canonical: str | None = None
    if spec.expected is not None:
        expected_mol = chem.MolFromSmiles(spec.expected.strip())
        if expected_mol is None:
            raise InvalidTask(f"invalid expected SMILES: {spec.expected!r}")
        expected_canonical = chem.MolToSmiles(expected_mol, canonical=True)

    tokens = _candidate_tokens(text)
    if not tokens:
        return scored(0.0, reason="no_smiles_candidate")

    mol = None
    picked = tokens[0]
    for token in tokens:
        parsed = chem.MolFromSmiles(token)
        if parsed is not None:
            mol = parsed
            picked = token
            break
    if mol is None:
        return scored(0.0, reason="invalid_smiles", extracted=picked)

    canonical = chem.MolToSmiles(mol, canonical=True)
    if expected_canonical is not None:
        ok = canonical == expected_canonical
        return scored(
            1.0 if ok else 0.0,
            reason="matched_expected" if ok else "expected_mismatch",
            extracted=picked,
            canonical=canonical,
        )

    assert target_counts is not None
    actual_counts = Counter(atom.GetSymbol() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)
    if actual_counts != target_counts:
        return scored(
            0.0,
            reason="composition_mismatch",
            extracted=picked,
            canonical=canonical,
            got_composition="".join(f"{el}{'' if n == 1 else n}" for el, n in sorted(actual_counts.items())),
            expected_composition=spec.heavy_atom_formula,
        )
    if spec.require_canonical and picked != canonical:
        return scored(0.0, reason="not_canonical", extracted=picked, canonical=canonical)
    return scored(1.0, reason="valid", extracted=picked, canonical=canonical)


def grade(spec: SmilesSpec, tests_dir: Path, workspace: Path) -> Reward:
    del tests_dir
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    return grade_smiles_candidate(spec, text)
