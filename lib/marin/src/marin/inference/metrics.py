# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read vLLM Prometheus gauges from an engine's ``/metrics`` text.

Both the rollout router (which needs the fleet's outstanding requests) and the broker worker (which gates
on its own KV cache) parse the same exposition format, so the label set and numeric grammar live here.
"""

import re

_METRIC_VALUE = r"([\d.eE+\-]+)"


def gauge_values(metrics: str, name: str) -> list[float]:
    """Every sample of one gauge, across its label sets; empty when the gauge is absent."""
    pattern = re.escape(name) + r"(?:\{[^}]*\})?\s+" + _METRIC_VALUE
    return [float(value) for value in re.findall(rf"^{pattern}\s*$", metrics, re.M)]


def gauge_sum(metrics: str, name: str) -> float | None:
    """Sum a gauge over its label sets, or None when it is absent."""
    values = gauge_values(metrics, name)
    return sum(values) if values else None


def gauge_max(metrics: str, name: str) -> float | None:
    """Largest sample of a gauge across its label sets, or None when it is absent."""
    values = gauge_values(metrics, name)
    return max(values) if values else None
