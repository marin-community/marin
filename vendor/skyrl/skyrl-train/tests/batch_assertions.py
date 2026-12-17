import pytest


def assert_metric_parity(actual: dict, expected: dict, *, required: set[str]):
    execution_prefixes = ("timing/", "perf/", "async/performance/", "system/")
    dispatch_timers = {"async/dispatch_wait_generation_seconds", "async/dispatch_wait_window_seconds"}
    actual_keys = {key for key in actual if not key.startswith(execution_prefixes)}
    expected_keys = {key for key in expected if not key.startswith(execution_prefixes)}
    assert actual_keys == expected_keys
    for key in required:
        assert actual[key] == expected[key], (key, actual[key], expected[key])
    for key in actual_keys - required - dispatch_timers:
        if key.startswith("environment/timing/"):
            continue
        assert actual[key] == pytest.approx(expected[key], rel=1e-6, abs=1e-7, nan_ok=True), key
