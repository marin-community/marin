# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate a proposed retrosynthesis route against the target, depth budget and frozen stock."""

import json
import sys
from pathlib import Path

from rdkit import Chem

REWARD_PATH = Path("/logs/verifier/reward.txt")
STOCK_PATH = Path("/opt/retroenv/stock.smi")
ROUTE_PATH = Path("/workspace/route.json")


def _canonical(smiles: str) -> str | None:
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


def _route_steps(value: object) -> dict[str, list[str]]:
    steps = value["steps"] if isinstance(value, dict) and "steps" in value else value
    if not isinstance(steps, list) or not steps:
        raise ValueError("route must hold a nonempty step list")
    produced: dict[str, list[str]] = {}
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("route step is not an object")
        product = _canonical(str(step["product"]))
        reactants = [_canonical(str(item)) for item in step["reactants"]]
        if product is None or not reactants or any(item is None for item in reactants):
            raise ValueError("route step carries invalid SMILES")
        if product in reactants:
            raise ValueError("route step consumes its own product")
        if product in produced:
            raise ValueError("route produces a molecule more than once")
        produced[product] = reactants
    return produced


def _valid_route(
    target: str,
    max_depth: int,
    produced: dict[str, list[str]],
    stock: set[str],
    excluded_stock: set[str],
) -> bool:
    def check(molecule: str, depth: int, visiting: set[str]) -> bool:
        if depth > max_depth or molecule in visiting:
            return False
        if molecule not in produced:
            return molecule in stock and molecule not in excluded_stock
        visiting = visiting | {molecule}
        return all(check(reactant, depth + 1, visiting) for reactant in produced[molecule])

    return len(produced) <= max_depth and target in produced and check(target, 0, set())


def main() -> None:
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not ROUTE_PATH.is_file():
        REWARD_PATH.write_text("0.0\n", encoding="utf-8")
        return
    meta = json.loads(Path("/tests/meta.json").read_text(encoding="utf-8"))
    constraints = meta.get("constraints") or {}
    excluded_stock = {
        canonical for item in constraints.get("excluded_stock") or [] if (canonical := _canonical(str(item))) is not None
    }
    target = _canonical(str(meta["target_smiles"]))
    stock = _stock(STOCK_PATH)
    max_depth = int(meta["max_depth"])
    try:
        produced = _route_steps(json.loads(ROUTE_PATH.read_text(encoding="utf-8")))
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"RetroEnv route rejected: {error}", file=sys.stderr)
        valid = False
    else:
        valid = target is not None and _valid_route(target, max_depth, produced, stock, excluded_stock)
    REWARD_PATH.write_text("1.0\n" if valid else "0.0\n", encoding="utf-8")


if __name__ == "__main__":
    main()
