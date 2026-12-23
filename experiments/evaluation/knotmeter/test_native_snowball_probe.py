# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.evaluation.knotmeter.native_snowball_probe import main


@pytest.mark.parametrize(
    "workload, weights",
    [("https://store.invalid/workload?key=canary", "model"), ("receipt.json", "https://canary@store.invalid/model")],
)
def test_probe_rejects_credentials_before_device_setup(workload, weights, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--workload", workload, "--weights", weights])
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "credential-free" in error
    assert "canary" not in error
