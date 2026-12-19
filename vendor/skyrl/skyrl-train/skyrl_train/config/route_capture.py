"""Resolve whether generation is configured to record routed experts."""

from collections.abc import Mapping
from typing import Any

_ROUTE_CAPTURE_KEY = "enable_return_routed_experts"


def route_capture_requested(generator: Mapping[str, Any]) -> bool:
    """Return whether either generator or engine configuration requests routes."""
    engine = generator.get("engine_init_kwargs") or {}
    return bool(generator.get(_ROUTE_CAPTURE_KEY) or engine.get(_ROUTE_CAPTURE_KEY))
