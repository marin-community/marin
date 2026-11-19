# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node lna: nonsi with tl-d's schedule. The head s(t)^2 and the late matrix-angle anneal reach nonsi's AdamH head,
its frozen MuonH spheres, its radial spheres and its radial kda_beta; the group routing (which spheres learn a
radius and which are frozen) and the radius state are nonsi's at every step; power 1 is nonsi bit for bit."""

import pytest

_NONSI = dict(radial_muonh="nonsi")


def test_nonsi_tld_validation():
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    cfg = _optimizer(**_NONSI, head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_start=8)
    assert cfg.anneal_on and cfg.radial_muonh == "nonsi" and cfg.radial_muonh_cap == 0.0
    assert not _optimizer(**_NONSI, head_anneal_power=1.0, matrix_anneal_power=1.0, matrix_anneal_start=8).anneal_on


@pytest.mark.timeout(1800)
def test_nonsi_tld_updates():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_tld_anneal as t; "
        "t.check_tld_updates({'radial_muonh': 'nonsi'}, 'nonsi-tld', "
        "('adamh', 'muonh', 'muonh_radial', 'kda_beta_radial'))",
        device_count=2,
    )
