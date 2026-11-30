# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The per-row evidence carry for improve executions (DESIGN section 4.3).

Re-used per-row evidence — an oracle/NoP control receipt, a QC observation — carries only
for a row whose task contract is identical on both pins: the carry joins the parent's
controlled row to the current execution's row by ``task_identity`` (the contract digest
excluding id/source/tags/labels, stable across the two conversions' derived ids) and binds
both pins' stored-byte row digests. The improved rows' identities move, so nothing carries
for them — they re-measure (the motivating case's fresh controls); a parent-controlled row
that left the population carries nothing either. A staged parent receipt that does not
resolve against the staged parent rows, or a contract two parent rows share, fails closed.
"""

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict
from taskcompendium.identity import canonical_sha256, task_identity
from taskcompendium.models import TaskSpec


class CarriedControl(BaseModel):
    """One carried admission-time control, bound by contract identity across the pins."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_identity: str
    """The contract digest both pins' rows share (id/source/tags/labels excluded)."""
    parent_row_id: str
    parent_row_digest: str
    """The parent pin's stored-byte row digest."""
    current_row_digest: str
    """The current pin's stored-byte row digest; byte-identical for an unchanged row."""
    checks: tuple[dict, ...]
    """The carried control checks, verbatim from the parent's outcomes."""


class ControlCarry(BaseModel):
    """The per-row control carry for one improve execution (DESIGN section 4.3)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    carried: tuple[CarriedControl, ...]
    not_carried: tuple[str, ...]
    """The parent-controlled rows nothing carries for: their contracts moved (they
    re-measure through the claimed-row scope) or the rows left the population."""
    parent_row_ids: tuple[str, ...]
    """Every parent-controlled row the staged receipt names, carried or not."""


def contract_rows(rows: Mapping[str, Mapping]) -> dict[str, Mapping]:
    """The rows keyed by contract identity; two rows sharing a contract refuse.

    The carry joins on the contract a row's document carries, so the current side keys by
    ``task_identity`` — stable across the two pins' different derived row ids.
    """
    by_contract: dict[str, Mapping] = {}
    owners: dict[str, str] = {}
    for identity, document in rows.items():
        contract = task_identity(TaskSpec.model_validate(document))
        previous = by_contract.get(contract)
        if previous is not None:
            raise ValueError(
                f"CONTROL_CARRY_AMBIGUOUS: {contract} is the contract identity of both "
                f"{owners[contract]} and {identity}"
            )
        by_contract[contract] = document
        owners[contract] = identity
    return by_contract


def control_carry(
    parent_outcomes: list[dict],
    parent_rows: Mapping[str, Mapping],
    current_by_contract: Mapping[str, Mapping],
) -> ControlCarry:
    """Bind the parent's per-row controls to the unchanged rows by contract identity.

    A parent outcome resolves through the staged parent rows (by the parent's own row id)
    to its contract identity, then to the current execution's row. A controlled row the
    staged parent rows lack refuses; a controlled row whose contract the candidate does not
    carry — its contract moved, or the row left the population — carries nothing.
    """
    carried: list[CarriedControl] = []
    not_carried: list[str] = []
    parent_row_ids: list[str] = []
    seen_contracts: dict[str, str] = {}
    for outcome in parent_outcomes:
        parent_id = outcome["task_id"]
        parent_row_ids.append(parent_id)
        document = parent_rows.get(parent_id)
        if document is None:
            raise ValueError(
                f"CONTROL_CARRY_UNRESOLVED: the parent's controlled row {parent_id} is absent "
                "from the staged parent rows"
            )
        contract = task_identity(TaskSpec.model_validate(document))
        previous = seen_contracts.get(contract)
        if previous is not None and previous != parent_id:
            raise ValueError(
                f"CONTROL_CARRY_AMBIGUOUS: {contract} is the contract identity of both " f"{previous} and {parent_id}"
            )
        seen_contracts[contract] = parent_id
        current = current_by_contract.get(contract)
        if current is None:
            not_carried.append(parent_id)
            continue
        carried.append(
            CarriedControl(
                task_identity=contract,
                parent_row_id=parent_id,
                parent_row_digest=canonical_sha256(document),
                current_row_digest=canonical_sha256(current),
                checks=tuple(outcome.get("checks") or ()),
            )
        )
    return ControlCarry(
        carried=tuple(carried),
        not_carried=tuple(sorted(not_carried)),
        parent_row_ids=tuple(parent_row_ids),
    )
