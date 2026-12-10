"""Decode vLLM expert routes onto exact generated token positions."""

import base64
import binascii
import io
from collections.abc import Sequence
import numpy as np


def routes_cover_loss(routes: Sequence[np.ndarray | None] | None, masks: Sequence[Sequence[int]]) -> bool:
    """Whether every row with loss has a complete response-aligned capture."""
    if routes is None:
        return not any(any(mask) for mask in masks)
    if len(routes) != len(masks):
        return False
    return all(
        not any(mask)
        or (
            row is not None
            and row.ndim == 3
            and row.shape[0] == len(mask)
            and row.shape[1] > 0
            and row.shape[2] > 0
            and np.issubdtype(row.dtype, np.integer)
            and bool(np.all(row >= 0))
        )
        for row, mask in zip(routes, masks, strict=True)
    )


def encode_routed_experts(rows: np.ndarray) -> str:
    buffer = io.BytesIO()
    np.save(buffer, rows, allow_pickle=False)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def decode_response_routed_experts(routes: str, response_length: int) -> np.ndarray:
    """Decode a stream chunk's routes, which contain prediction rows only."""
    return _compact_response_routes(decode_routed_experts(routes, response_length))


def decode_routed_experts(routes: str, expected_rows: int) -> np.ndarray:
    """Decode the complete vLLM route array, including prompt rows."""
    try:
        payload = base64.b64decode(routes, validate=True)
        if not payload.startswith(b"\x93NUMPY"):
            raise ValueError("missing NumPy array header")
        rows = np.load(io.BytesIO(payload), allow_pickle=False)
    except (binascii.Error, EOFError, ValueError, OSError) as error:
        raise ValueError("routed_experts must be a base64-encoded NumPy array") from error
    if rows.ndim != 3:
        raise ValueError("routed_experts must have [token, layer, expert] shape")
    if rows.shape[0] != expected_rows:
        raise ValueError(f"routed_experts has {rows.shape[0]} token rows; expected {expected_rows}")
    if (
        rows.ndim != 3
        or rows.shape[1] == 0
        or rows.shape[2] == 0
        or not np.issubdtype(rows.dtype, np.integer)
        or np.any(rows < 0)
        or np.any(rows > np.iinfo(np.uint32).max)
    ):
        raise ValueError("routed_experts must have [token, layer, expert] nonnegative integer shape")
    return rows


def normalize_routed_experts(routes: str, prompt_ids: list[int], response_ids: list[int]) -> np.ndarray:
    """Return the routes at positions that predicted each response token.

    vLLM's encoded array starts at the first prompt token and ends at the
    penultimate generated token. The last prompt token predicts the first
    response token, and each later response token is predicted by its predecessor.
    """
    if not prompt_ids:
        raise ValueError("routed_experts requires at least one prompt token")
    expected = len(prompt_ids) + len(response_ids) - 1
    rows = decode_routed_experts(routes, expected)
    return _compact_response_routes(rows[len(prompt_ids) - 1 :])


def _compact_response_routes(rows: np.ndarray) -> np.ndarray:
    dtype = np.uint8 if not rows.size or rows.max() <= 255 else np.min_scalar_type(int(rows.max()))
    # A view would retain the full prompt capture for every model turn.
    return rows.astype(dtype, copy=True)
