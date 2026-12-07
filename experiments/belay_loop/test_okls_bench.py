# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""okls_bench's cell list: '+'-separated (r14010: an unquoted ';' ended the arm's shell command after one cell)."""

import pytest

from experiments.belay_loop.okls_bench import cell_extras, split_cells


def test_split_cells():
    assert split_cells("muon+okls+okls:okls_impl=kernel,okls_mm=bf16x3") == [
        "muon", "okls", "okls:okls_impl=kernel,okls_mm=bf16x3"]
    with pytest.raises(ValueError):
        split_cells("muon;okls")


def test_cell_extras():
    name, extra = cell_extras("okls:okls_impl=kernel,okls_refresh_every=2")
    assert name == "okls:okls_impl=kernel,okls_refresh_every=2"
    assert "matrix_direction=okls" in extra and extra[-2:] == ("okls_impl=kernel", "okls_refresh_every=2")
    assert "radial_pin=family" in extra and "adam_align=muonc" in extra
    assert "matrix_direction=okls" not in cell_extras("muon")[1]


def test_ablated_cell_name():
    from experiments.belay_loop.okls_bench import split_cells

    assert split_cells("okls:okls_impl=kernel!root,warm+muon") == ["okls:okls_impl=kernel!root,warm", "muon"]
    assert cell_extras("okls:okls_impl=kernel!root".partition("!")[0])[1][-1] == "okls_impl=kernel"
