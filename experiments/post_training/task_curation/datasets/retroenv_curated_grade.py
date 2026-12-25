# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate a proposed retrosynthesis route against the target, templates, depth budget and frozen stock."""

import gzip
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdChemReactions

META_PATH = Path("/tests/meta.json")


@dataclass(frozen=True)
class GraderConstraints:
    excluded_stock: tuple[str, ...]
    forbidden_classes: tuple[str, ...]


@dataclass(frozen=True)
class GraderMetadata:
    target_smiles: str
    max_depth: int
    constraints: GraderConstraints
    stock_path: Path
    templates_path: Path
    reactions_path: Path
    route_path: Path
    reward_path: Path


def _string_tuple(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"grader metadata carries invalid {field}")
    return tuple(value)


def _load_metadata(path: Path) -> GraderMetadata:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("grader metadata must be an object")
    raw_constraints = raw.get("constraints") or {}
    if not isinstance(raw_constraints, Mapping):
        raise ValueError("grader metadata carries invalid constraints")
    return GraderMetadata(
        target_smiles=str(raw["target_smiles"]),
        max_depth=int(raw["max_depth"]),
        constraints=GraderConstraints(
            _string_tuple(raw_constraints.get("excluded_stock") or [], "excluded_stock"),
            _string_tuple(raw_constraints.get("forbidden_classes") or [], "forbidden_classes"),
        ),
        stock_path=Path(str(raw["stock_path"])),
        templates_path=Path(str(raw["templates_path"])),
        reactions_path=Path(str(raw["reactions_path"])),
        route_path=Path(str(raw["route_path"])),
        reward_path=Path(str(raw["reward_path"])),
    )


def _canonical(smiles: str) -> str | None:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    molecule = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(molecule, canonical=True) if molecule is not None else None


def _stock(path: Path) -> set[str]:
    molecules: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        canonical = _canonical(line.split()[0])
        if canonical is not None:
            molecules.add(canonical)
    return molecules


def _compile_templates(
    templates: Mapping[str, object],
) -> tuple[tuple[str, rdChemReactions.ChemicalReaction], ...]:
    compiled: list[tuple[str, rdChemReactions.ChemicalReaction]] = []
    for smarts in templates:
        reaction = AllChem.ReactionFromSmarts(smarts)
        if reaction is None:
            raise ValueError(f"invalid reaction template: {smarts}")
        compiled.append((smarts, reaction))
    return tuple(compiled)


def _template_classes(path: Path, template_keys: Sequence[str]) -> dict[str, frozenset[str]]:
    known = set(template_keys)
    classes: dict[str, set[str]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            template = row.get("template")
            if template in known:
                classes.setdefault(template, set()).add(str(row["reaction_class"]))
    return {template: frozenset(values) for template, values in classes.items()}


def _route_steps(value: object) -> dict[str, list[str]]:
    """Return a mapping from each canonical product SMILES to its canonical reactant SMILES list."""
    if isinstance(value, dict):
        if "steps" not in value:
            raise ValueError("route object must carry steps")
        steps = value["steps"]
    else:
        steps = value
    if not isinstance(steps, list) or not steps:
        raise ValueError("route must hold a nonempty step list")
    produced: dict[str, list[str]] = {}
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("route step is not an object")
        raw_product = step.get("product")
        raw_reactants = step.get("reactants")
        if not isinstance(raw_product, str) or not isinstance(raw_reactants, list) or not raw_reactants:
            raise ValueError("route step must name a product and nonempty reactants")
        if not all(isinstance(item, str) for item in raw_reactants):
            raise ValueError("route step reactants must be SMILES strings")
        product = _canonical(raw_product)
        reactants = [_canonical(item) for item in raw_reactants]
        if product is None or any(item is None for item in reactants):
            raise ValueError("route step carries invalid SMILES")
        canonical_reactants = [item for item in reactants if item is not None]
        if product in canonical_reactants:
            raise ValueError("route step consumes its own product")
        if product in produced:
            raise ValueError("route produces a molecule more than once")
        produced[product] = canonical_reactants
    return produced


def _template_matches(reaction: rdChemReactions.ChemicalReaction, product: Chem.Mol, reactants: list[str]) -> bool:
    try:
        outcomes = reaction.RunReactants((product,))
    except ValueError:
        # RDKit raises ValueError when a template substitution produces an invalid intermediate.
        return False
    expected = sorted(reactants)
    for outcome in outcomes:
        canonical: list[str] = []
        valid = True
        for molecule in outcome:
            try:
                Chem.SanitizeMol(molecule)
                canonical.append(Chem.MolToSmiles(molecule, canonical=True))
            except ValueError:
                valid = False
                break
        if valid and sorted(canonical) == expected:
            return True
    return False


def _step_allowed(
    product: str,
    reactants: list[str],
    templates: tuple[tuple[str, rdChemReactions.ChemicalReaction], ...],
    forbidden_templates: frozenset[str],
) -> bool:
    molecule = Chem.MolFromSmiles(product)
    if molecule is None:
        return False
    for smarts, reaction in templates:
        if smarts in forbidden_templates:
            continue
        if _template_matches(reaction, molecule, reactants):
            return True
    return False


def _valid_route(
    target: str,
    max_depth: int,
    produced: dict[str, list[str]],
    stock: set[str],
    excluded_stock: set[str],
    templates: tuple[tuple[str, rdChemReactions.ChemicalReaction], ...],
    forbidden_templates: frozenset[str],
) -> bool:
    if not all(
        _step_allowed(product, reactants, templates, forbidden_templates) for product, reactants in produced.items()
    ):
        return False

    def check(molecule: str, depth: int, visiting: set[str]) -> bool:
        if depth > max_depth or molecule in visiting:
            return False
        if molecule not in produced:
            return molecule in stock and molecule not in excluded_stock
        visiting = visiting | {molecule}
        return all(check(reactant, depth + 1, visiting) for reactant in produced[molecule])

    return target in produced and check(target, 0, set())


def grade_submission(
    route_text: str,
    *,
    meta: GraderMetadata,
    stock: set[str],
    templates: Mapping[str, object],
    template_classes: Mapping[str, Sequence[str]] | None = None,
) -> bool:
    """Score one submitted route JSON against a retro task's target, templates, constraints and stock."""
    try:
        produced = _route_steps(json.loads(route_text))
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False
    target = _canonical(meta.target_smiles)
    if target is None:
        raise ValueError("grader metadata carries an invalid target_smiles")
    excluded_stock = {
        canonical for item in meta.constraints.excluded_stock if (canonical := _canonical(item)) is not None
    }
    forbidden_classes = set(meta.constraints.forbidden_classes)
    forbidden_templates: set[str] = set()
    if forbidden_classes:
        for smarts in templates:
            classes = template_classes.get(smarts) if template_classes is not None else None
            if classes is None or forbidden_classes.intersection(classes):
                forbidden_templates.add(smarts)
    return _valid_route(
        target,
        meta.max_depth,
        produced,
        stock,
        excluded_stock,
        _compile_templates(templates),
        frozenset(forbidden_templates),
    )


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    meta = _load_metadata(META_PATH)
    meta.reward_path.parent.mkdir(parents=True, exist_ok=True)
    if not meta.route_path.is_file():
        meta.reward_path.write_text("0.0\n", encoding="utf-8")
        return
    templates = json.loads(meta.templates_path.read_text(encoding="utf-8"))
    template_classes = (
        _template_classes(meta.reactions_path, tuple(templates)) if meta.constraints.forbidden_classes else None
    )
    valid = grade_submission(
        meta.route_path.read_text(encoding="utf-8"),
        meta=meta,
        stock=_stock(meta.stock_path),
        templates=templates,
        template_classes=template_classes,
    )
    if not valid:
        print("RetroEnv route rejected", file=sys.stderr)
    meta.reward_path.write_text("1.0\n" if valid else "0.0\n", encoding="utf-8")


if __name__ == "__main__":
    main()
