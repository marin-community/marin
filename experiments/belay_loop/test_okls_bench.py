# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""okls_bench's cell list: '+'-separated (r14010: an unquoted ';' ended the arm's shell command after one cell)."""

import pytest

from experiments.belay_loop.okls_bench import cell_extras, cycle_median_ms, split_cells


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


def test_ablation_env_reaches_a_lazily_built_kernel():
    """r14083: the env was set only around ``config.optimizer.build``, but the sphere step is built inside the
    schedule at trace time, so every ablated cell compiled the unablated program. The env now spans the whole cell."""
    import os

    import jax
    import jax.numpy as jnp

    from experiments.belay_loop.okls_bench import ablation_env
    from experiments.grug.fast_track.okls import scale_with_okls

    params = {"w": jnp.ones((6, 4), jnp.float32)}

    def program():  # built and traced lazily, as the optimizer's schedule does
        tx = scale_with_okls(beta1=0.9, beta2=0.95, eps=1e-9, norm="sphere", impl="kernel")
        return str(jax.make_jaxpr(lambda g, s: tx.update(g, s, params))(params, tx.init(params)))

    before = os.environ.get("OKLS_KERNEL_ABLATE")
    base = program()
    with ablation_env("root,dir"):
        ablated = program()
    assert os.environ.get("OKLS_KERNEL_ABLATE") == before
    assert ablated != base and len(ablated) < len(base)


def test_same_program_ablations():
    from experiments.belay_loop.okls_bench import same_program_ablations

    res = [{"cell": "okls", "hlo_sha": "a"}, {"cell": "okls!root", "hlo_sha": "a"}, {"cell": "okls!dir", "hlo_sha": "b"},
           {"cell": "muon!root", "hlo_sha": "a"}]
    assert same_program_ablations(res) == ["okls!root"]


def test_op_kind():
    from experiments.belay_loop.okls_bench import op_kind

    assert op_kind("gemm_fusion_dot_general_3135") == "gemm_fusion_dot_general"
    assert op_kind("loop_select_fusion_1") == "loop_select_fusion"
    assert op_kind("ncclDevKernel_AllGather_RING(ncclDevKernelArgsStorage<4096ul>)") == "ncclDevKernel_AllGather_RING"
    assert op_kind("nvjet_sm100_hss_192x128_64x6_2x1_2cta_v_bz_NNT") == "nvjet_sm100_hss_192x128_64x6_2x1_2cta_v_bz_NNT"


def test_cycle_median_ignores_stray_slow_calls():
    # roots every 3rd update: 2 cheap calls (34 ms) and 1 refresh (48 ms) per cycle, plus two host stalls
    times = [0.034, 0.034, 0.048] * 10
    times[4], times[17] = 0.400, 0.300
    assert cycle_median_ms(times, 3) == pytest.approx((34 + 34 + 48) / 3, abs=1e-6)
    assert cycle_median_ms([0.031] * 9 + [0.5], 1) == pytest.approx(31.0)
    with pytest.raises(ValueError):
        cycle_median_ms([0.03], 2)
