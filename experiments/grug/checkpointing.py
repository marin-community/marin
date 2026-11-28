# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import logging
from collections.abc import Callable, Sequence
from typing import ClassVar, Protocol, TypeVar, cast

import jax
from levanter.checkpoint import (
    discover_checkpoint_candidates,
    is_checkpoint_pending_deletion,
    latest_checkpoint_path,
    load_checkpoint,
)
from levanter.checkpoint_manifest import read_manifest
from levanter.utils.jax_utils import barrier_sync_named

logger = logging.getLogger(__name__)

StateT = TypeVar("StateT")
RESTORE_COMPLETE_BARRIER = "grug_checkpoint_restore_complete"
# Older grug runs saved {"train_state": state}, so their leaves carry this prefix.
LEGACY_STATE_KEY = "train_state"
# Field name of the optional fp32 pinned-host master in a grug train state's checkpoint layout.
MASTER_PARAMS_KEY = "master_params"
# The barrier runs one clock, started by the first rank to arrive, so this bounds the spread
# between arrivals rather than the length of a restore. A gang whose object-store caches are only
# partly warm spreads widest, since re-reading a checkpoint is an order of magnitude faster than
# reading it cold, and killing a stalled gang is what leaves a fleet in that state. Expiring
# aborts the attempt for the scheduler to retry, rather than holding every rank behind one that
# never arrives.
RESTORE_BARRIER_TIMEOUT = 40 * 60


class _GrugState(Protocol):
    __dataclass_fields__: ClassVar[dict[str, dataclasses.Field[object]]]

    @property
    def step(self) -> jax.Array: ...

    @property
    def params(self) -> object: ...

    @property
    def ema_params(self) -> object | None: ...


GrugStateT = TypeVar("GrugStateT", bound=_GrugState)


def _checkpoint_candidates(checkpoint_search_paths: Sequence[str]) -> list[str]:
    first, *rest = checkpoint_search_paths
    candidates = discover_checkpoint_candidates(first, *rest)
    ordered_candidates = [candidate.path for candidate in reversed(candidates)]

    # Explicit checkpoint paths can refer to older layouts without metadata.
    for search_path in checkpoint_search_paths:
        if search_path not in ordered_candidates and not is_checkpoint_pending_deletion(search_path):
            ordered_candidates.append(search_path)
    return ordered_candidates


def restore_grug_state_from_checkpoint(
    state: StateT,
    *,
    checkpoint_search_paths: Sequence[str],
    load_checkpoint_setting: bool | None,
    mesh: jax.sharding.Mesh | None,
    allow_partial: bool,
    template_for_candidate: Callable[[str], StateT] | None = None,
    _load_fn: Callable[..., StateT] = load_checkpoint,
) -> StateT:
    """Restore the newest loadable checkpoint under the search paths, else return ``state``.

    See `restore_grug_state_and_source`, which also returns the checkpoint it loaded.
    """
    restored, _ = restore_grug_state_and_source(
        state,
        checkpoint_search_paths=checkpoint_search_paths,
        load_checkpoint_setting=load_checkpoint_setting,
        mesh=mesh,
        allow_partial=allow_partial,
        template_for_candidate=template_for_candidate,
        _load_fn=_load_fn,
    )
    return restored


def restore_grug_state_and_source(
    state: StateT,
    *,
    checkpoint_search_paths: Sequence[str],
    load_checkpoint_setting: bool | None,
    mesh: jax.sharding.Mesh | None,
    allow_partial: bool,
    template_for_candidate: Callable[[str], StateT] | None = None,
    _load_fn: Callable[..., StateT] = load_checkpoint,
) -> tuple[StateT, str | None]:
    """Restore the newest loadable checkpoint under the search paths, and name the checkpoint it loaded.

    Returns ``(state, None)`` when no checkpoint loads and the setting allows starting fresh.

    ``template_for_candidate`` maps a candidate path to the exemplar it is read with. An exemplar
    is the pytree whose leaves name what restore loads. Pass the hook when the state layout
    differs between checkpoint generations, so each candidate is read with an exemplar matching
    its layout; ``None`` reads every candidate with ``state``. Raising ``FileNotFoundError`` from
    the hook skips to the next-older candidate; any other exception aborts the restore, so a hook
    can refuse a checkpoint outright rather than quietly fall past it.
    """
    if not checkpoint_search_paths:
        if load_checkpoint_setting:
            raise FileNotFoundError("load_checkpoint=True but no checkpoint search paths are configured.")
        return state, None

    if load_checkpoint_setting is False:
        return state, None

    candidates = _checkpoint_candidates(checkpoint_search_paths)
    # A bare search root is always a candidate, so this is what separates "nothing has been
    # written yet" from "checkpoints exist here".
    written = [candidate for candidate in candidates if candidate not in checkpoint_search_paths]
    last_error: FileNotFoundError | None = None

    for candidate in candidates:
        try:
            loaded = load_grug_checkpoint(
                state=state if template_for_candidate is None else template_for_candidate(candidate),
                candidate=candidate,
                mesh=mesh,
                allow_partial=allow_partial,
                _load_fn=_load_fn,
            )
            barrier_sync_named(RESTORE_COMPLETE_BARRIER, timeout=RESTORE_BARRIER_TIMEOUT)
            if candidate not in checkpoint_search_paths:
                logger.info("Loaded checkpoint from %s while searching %s", candidate, checkpoint_search_paths)
            return loaded, candidate
        except FileNotFoundError as exc:
            last_error = exc
            logger.warning(
                "Checkpoint candidate %s could not be loaded (%s). Trying an older checkpoint.", candidate, exc
            )

    search_path_summary = ", ".join(checkpoint_search_paths)
    if load_checkpoint_setting is True:
        attempted = ", ".join(candidates)
        if last_error is None:
            raise FileNotFoundError(f"Could not find checkpoint under any of: {search_path_summary}")
        raise FileNotFoundError(
            f"Could not load a checkpoint from search paths {search_path_summary}. Attempted: {attempted}"
        ) from last_error

    if written:
        # An optional resume that finds checkpoints and reads none of them is a failed resume, not
        # a first launch. Restarting at step 0 would overwrite them and still report a plausible MFU.
        raise FileNotFoundError(
            f"{len(written)} checkpoint(s) exist under {search_path_summary} but none could be loaded: "
            f"{', '.join(written)}"
        ) from last_error

    logger.info("No checkpoint under %s. Starting from scratch.", checkpoint_search_paths)
    return state, None


def init_weights_only_from_checkpoint(
    state: GrugStateT,
    checkpoint_path: str,
    *,
    mesh: jax.sharding.Mesh | None,
    allow_partial: bool,
    additional_weight_fields: Sequence[str] = (),
) -> GrugStateT:
    """Initialize a fresh Grug state from external weights."""
    if int(state.step) != 0:
        return state

    concrete_checkpoint_path = latest_checkpoint_path(checkpoint_path)
    weight_fields = ("params", *additional_weight_fields)
    exemplar = {field_name: getattr(state, field_name) for field_name in weight_fields}
    logger.info("Initializing model weights from %s", concrete_checkpoint_path)
    loaded = cast(
        dict[str, object],
        load_checkpoint(
            exemplar,
            concrete_checkpoint_path,
            axis_mapping=None,
            mesh=mesh,
            allow_partial=allow_partial,
        ),
    )
    updates = {field_name: loaded[field_name] for field_name in weight_fields}
    if state.ema_params is not None:
        updates["ema_params"] = loaded["params"]
    return cast(GrugStateT, dataclasses.replace(state, **updates))


def checkpoint_stores_master(candidate: str) -> bool:
    """Read master-parameter presence from a manifest; refuse manifest-less checkpoints."""
    manifest = read_manifest(candidate)
    if manifest is None:
        raise FileNotFoundError(f"{candidate} has no manifest.json, so its layout cannot be read")
    markers = (MASTER_PARAMS_KEY, f"{LEGACY_STATE_KEY}/{MASTER_PARAMS_KEY}")
    return any(path == marker or path.startswith(marker + "/") for path in manifest.array_paths for marker in markers)


def load_grug_checkpoint(
    *,
    state: StateT,
    candidate: str,
    mesh: jax.sharding.Mesh | None,
    allow_partial: bool,
    _load_fn: Callable[..., StateT] = load_checkpoint,
) -> StateT:
    """Load only the exemplar's leaves from one concrete Grug checkpoint, including legacy wrapping."""
    try:
        return _load_fn(
            state,
            candidate,
            axis_mapping=None,
            mesh=mesh,
            allow_partial=allow_partial,
        )
    except FileNotFoundError:
        wrapped = _load_fn(
            {LEGACY_STATE_KEY: state},
            candidate,
            axis_mapping=None,
            mesh=mesh,
            allow_partial=allow_partial,
        )
        logger.info("Loaded legacy wrapped grug checkpoint format from %s", candidate)
        return wrapped[LEGACY_STATE_KEY]  # type: ignore[index]
