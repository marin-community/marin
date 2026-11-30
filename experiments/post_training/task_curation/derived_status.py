# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The derived-status rule: status computed from (declaration, projection), never stored.

The projection derives only from the landed, pin-matched registry documents — the
qualification records the landing commits per source. The derivation only demotes: an
Available declaration whose projection fails ``guard_available`` reads Pending with the
guard's typed claims. It never promotes: a Pending row reaches Available exclusively
through a maintained workflow's landing transition.
"""

from typing import Any

from infra.marina.apps.rl_data_catalog.server.admission_projection import guard_available


class ProjectionUnavailableError(RuntimeError):
    """A registry document exists but cannot be read or parsed; refuse unresolved."""


def derive_projection(document: dict[str, Any], declared_pin: str) -> dict[str, Any] | None:
    """The admission projection derived from one source's checked-in registry document.

    The document's ``admission`` roles carry the landed receipts: the actor census gives
    ``example_count`` (when its dataset revision matches the declared pin), and the
    filtration role gives the filtration state. ``None`` means no pin-matched census —
    the caller's guard demotes the row to Pending.
    """
    admission = document.get("admission")
    if not isinstance(admission, dict):
        return None
    actor = admission.get("actor")
    if not isinstance(actor, dict):
        return None
    actor_input = actor.get("input") or {}
    if actor_input.get("dataset_revision") != declared_pin:
        return None
    measured = actor_input.get("measured_tasks")
    if measured is not None and (not isinstance(measured, int) or isinstance(measured, bool) or measured < 0):
        raise ProjectionUnavailableError(
            f"the registry census for {declared_pin[:12]} carries a corrupt measured_tasks value"
        )
    projection: dict[str, Any] = {
        "example_count": measured,
        "state": None,
    }
    filtration = admission.get("filtration")
    if isinstance(filtration, dict) and filtration.get("input", {}).get("dataset_revision") == declared_pin:
        summary = filtration.get("summary") or {}
        state = summary.get("state") or filtration.get("state")
        if isinstance(state, str):
            projection["state"] = state
    return projection


def apply_derived_status(declarations: dict[str, Any], documents_by_source: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Apply the derived-status rule to a declarations map, demote-only.

    An Available declaration whose derived projection fails ``guard_available`` reads
    Pending with the guard's typed claims; a missing pin-matched projection demotes too.
    A registry document that exists but cannot be parsed raises
    ``ProjectionUnavailableError`` — the consumers refuse unresolved rather than
    fabricating a status. Pending and Excluded declarations pass through unchanged: the
    rule never promotes.
    """
    guarded: dict[str, Any] = {}
    for source_id, declaration in declarations.items():
        if declaration.get("status") != "Available":
            guarded[source_id] = declaration
            continue
        document = documents_by_source.get(source_id)
        if document is None:
            # No locally checkable registry document: the snapshot cannot verify the
            # projection offline, so the row passes through with its stored status. The
            # demotion belongs to the DB boundary or the reconciliation — fabricating one
            # here would break the in-flight workflows whose evidence lives remotely.
            guarded[source_id] = declaration
            continue
        if not isinstance(document, dict):
            raise ProjectionUnavailableError(f"the registry document for {source_id} is unreadable")
        try:
            projection = derive_projection(document, declaration.get("dataset_revision") or "")
        except (KeyError, TypeError, ValueError) as error:
            raise ProjectionUnavailableError(
                f"the registry projection for {source_id} is unreadable: {error}"
            ) from error
        guarded[source_id] = guard_available(declaration, projection or {})
    return guarded
