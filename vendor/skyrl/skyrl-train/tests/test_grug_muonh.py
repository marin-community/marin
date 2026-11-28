"""Hero EP numerical and expert-parallel regressions, using CPU tensors."""

import copy
import io
import math
import re
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from skyrl_train.distributed.megatron.grug_muonh import (
    GrugUpdateGroup,
    MegatronGrugMuonH,
    grug_relative_updates,
    megatron_grug_expert_bank,
    megatron_grug_parameter_banks,
    megatron_grug_route,
    megatron_grug_update_group,
)

from skyrl_train.trainer_memory_profile import preserve_training_state, warm_state_profile

FIXTURE = Path(__file__).with_name("fixtures") / "grug_muonh_hero_ep" / "golden.npz"
# Relative-update groups of the fixture parameters, keyed by name without the layer prefix or expert
# index. Adam-routed parameters have none.
FIXTURE_UPDATE_GROUPS = {
    "embedding.word_embeddings.weight": None,
    "output_layer.weight": "output_proj",
    "self_attention.linear_qkv.weight": "attention",
    "input_layernorm.down_proj.weight": "gated_norm_projections",
    "mlp.experts.linear_fc1.weight": "expert_banks",
    "mlp.experts.linear_fc2.weight": "expert_banks",
    "mlp.shared_experts.experts.0.linear_fc1.weight": "shared_dense_mlp",
    "mlp.shared_experts.experts.0.linear_fc2.weight": "shared_dense_mlp",
    "self_attention.attn_gate.weight": None,
    "self_attention.sconv_k.weight": None,
    "input_layernorm.norm.weight": None,
    "mlp.router.weight": None,
    "mlp.router.bias": None,
}


def optimizers(
    parameters,
    routes,
    *,
    offload_momentum=True,
    expert_parallel_group=None,
    normalization="all_experts",
    update_groups=None,
):
    groups = [
        {"params": [parameter], "optimizer": megatron_grug_route(name, parameter)}
        for name, parameter in parameters.items()
        if routes[name] != "adam"
    ]
    banks = {}
    if normalization == "all_experts":
        for name, parameter in parameters.items():
            # The multiprocess case exercises the alternate grouped-GEMM names.
            if expert_parallel_group is not None:
                name = name.replace(".mlp.experts.", ".mlp.experts.experts.")
            if (bank := megatron_grug_expert_bank(name)) is not None:
                banks[parameter] = bank
    muon = MegatronGrugMuonH(
        groups,
        lr=0.03,
        betas=(0.9, 0.95),
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        eps=1e-8,
        muon_eps=1e-8,
        qkv_split_shapes=(4, 2, 2),
        offload_momentum=offload_momentum,
        parameter_banks=banks,
        expert_parallel_group=expert_parallel_group,
        update_groups=update_groups,
    )
    adam = torch.optim.Adam(
        [parameter for name, parameter in parameters.items() if routes[name] == "adam"],
        lr=0.004,
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    return muon, adam


def oracle_update_error(offload_momentum, normalization, *, expert_parallel_group=None, expert_rank=None):
    fixture_path = FIXTURE if normalization == "all_experts" else FIXTURE.with_name("golden_per_expert.npz")
    with np.load(fixture_path, allow_pickle=False) as fixture:
        names = fixture["metadata_names"].tolist()
        routes = dict(zip(names, fixture["metadata_routes"].tolist(), strict=True))
        if expert_rank is not None:
            owned = (0,) if expert_rank == 0 else (1, 2)
            names = [name for name in names if ".mlp.experts." not in name or int(name.rsplit("weight", 1)[1]) in owned]
        parameters = {name: torch.nn.Parameter(torch.tensor(fixture[f"initial__{name}"])) for name in names}
        for name, parameter in parameters.items():
            actual_route = megatron_grug_route(name, parameter)
            assert (
                "adam" if actual_route == "adam" else "adamh" if actual_route == "grug_adamh" else "muonh"
            ) == routes[name]
        muon, adam = optimizers(
            parameters,
            routes,
            offload_momentum=offload_momentum,
            normalization=normalization,
            expert_parallel_group=expert_parallel_group,
        )
        # Megatron replaces the original parameters with FP32 masters after
        # constructing the optimizer. Bank identity must survive that replacement.
        replacements = {p: torch.nn.Parameter(p.detach().clone()) for p in parameters.values()}
        for optimizer in (muon, adam):
            for group in optimizer.param_groups:
                group["params"] = [replacements[p] for p in group["params"]]
        parameters = {name: replacements[p] for name, p in parameters.items()}
        errors = []
        for number in range(1, 4):
            previous = {name: parameter.detach().clone() for name, parameter in parameters.items()}
            for name, parameter in parameters.items():
                parameter.grad = torch.tensor(fixture[f"gradient_{number}__{name}"])
            muon.step()
            adam.step()
            for name, parameter in parameters.items():
                route = routes[name]
                expected = torch.tensor(fixture[f"parameter_{number}__{name}"])
                expected_previous = torch.tensor(
                    fixture[f"{'initial' if number == 1 else f'parameter_{number - 1}'}__{name}"]
                )
                actual_delta = parameter.detach() - previous[name]
                expected_delta = expected - expected_previous
                relative_error = torch.linalg.vector_norm(actual_delta - expected_delta) / torch.linalg.vector_norm(
                    expected_delta
                )
                # Separate updates from weights so a small learning rate cannot
                # hide a wrong route, norm sphere or matrix split.
                errors.append((relative_error.item(), name, number))
                if route == "muonh":
                    torch.testing.assert_close(parameter, expected, rtol=3e-3, atol=1.5e-3)
                    state = muon.state[parameter]
                    torch.testing.assert_close(
                        state["momentum_buffer"],
                        torch.tensor(fixture[f"momentum_{number}__{name}"]),
                        rtol=2e-6,
                        atol=5e-7,
                    )
                else:
                    torch.testing.assert_close(parameter, expected, rtol=2e-6, atol=5e-7)
                    state = (adam if route == "adam" else muon).state[parameter]
                    torch.testing.assert_close(
                        state["exp_avg"], torch.tensor(fixture[f"{route}_mu_{number}__{name}"]), rtol=2e-6, atol=5e-7
                    )
                    torch.testing.assert_close(
                        state["exp_avg_sq"], torch.tensor(fixture[f"{route}_nu_{number}__{name}"]), rtol=2e-6, atol=5e-7
                    )
                    assert int(state["step"].item()) == number == int(fixture[f"{route}_step_{number}"])
            if number == 1:
                saved = io.BytesIO()
                torch.save(
                    {
                        "parameters": {name: p.detach() for name, p in parameters.items()},
                        "muon": muon.state_dict(),
                        "adam": adam.state_dict(),
                    },
                    saved,
                )
                saved.seek(0)
                restored = torch.load(saved, weights_only=True)
                parameters = {name: torch.nn.Parameter(value) for name, value in restored["parameters"].items()}
                muon, adam = optimizers(
                    parameters,
                    routes,
                    offload_momentum=offload_momentum,
                    normalization=normalization,
                    expert_parallel_group=expert_parallel_group,
                )
                muon.initialize_state()
                muon.load_state_dict(restored["muon"])
                adam.load_state_dict(restored["adam"])

                def sizing_step(tokens):
                    for name, parameter in parameters.items():
                        parameter.grad = torch.tensor(fixture[f"gradient_2__{name}"]) * tokens
                    muon.step()
                    adam.step()

                def measure(tokens, run, warm):
                    run()
                    return {"tokens": tokens, "warm": warm}

                # Sizing must restore moments and FP32 masters so the next real
                # update still matches the independent JAX step-2 oracle.
                with preserve_training_state(
                    [muon, adam], optimizer_parameters=list(parameters.values()), cuda_devices=[]
                ):
                    reports = warm_state_profile([5, 7], step=sizing_step, measure=measure)
                assert reports == [
                    {"tokens": 5, "warm": False},
                    {"tokens": 5, "warm": True},
                    {"tokens": 7, "warm": True},
                ]

        return max(errors)


@pytest.mark.parametrize("normalization", ["all_experts", "per_expert"])
@pytest.mark.parametrize("offload_momentum", [False, True])
def test_hero_ep_routes_updates_moments_and_restart_match_pinned_jax(offload_momentum, normalization):
    error, name, step = oracle_update_error(offload_momentum, normalization)
    assert error < 1e-3, (name, step, error)


def expert_bank_worker(rank, root):
    dist.init_process_group("gloo", init_method=f"file://{root}/rendezvous", rank=rank, world_size=2)
    try:
        error = oracle_update_error(True, "all_experts", expert_parallel_group=dist.group.WORLD, expert_rank=rank)
        torch.save(error, Path(root) / f"rank-{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_hero_expert_parallel_bank_matches_jax_with_unequal_local_banks(tmp_path):
    mp.spawn(expert_bank_worker, args=(str(tmp_path),), nprocs=2, join=True)
    for rank in range(2):
        error, name, step = torch.load(tmp_path / f"rank-{rank}.pt", weights_only=True)
        assert error < 1e-3, (rank, name, step, error)


def test_whole_bank_rejects_unrecognized_routed_expert_names():
    with pytest.raises(ValueError):
        megatron_grug_expert_bank("decoder.layers.0.mlp.experts.local_experts.0.linear_fc2.weight")


def expert_chunk(scale, generator):
    chunk = torch.nn.Module()
    chunk.decoder = torch.nn.Module()
    chunk.decoder.layers = torch.nn.ModuleList([torch.nn.Module()])
    chunk.decoder.layers[0].mlp = torch.nn.Module()
    chunk.decoder.layers[0].mlp.experts = torch.nn.Module()
    projection = chunk.decoder.layers[0].mlp.experts.linear_fc2 = torch.nn.Module()
    for expert in range(2):
        weight = torch.nn.Parameter(scale * torch.randn(4, 3, generator=generator))
        projection.register_parameter(f"weight{expert}", weight)
    return chunk


def muonh_optimizer(parameters, *, lr=0.03, route="grug_muonh", **options):
    return MegatronGrugMuonH(
        [{"params": parameters, "optimizer": route}],
        lr=lr,
        betas=(0.9, 0.95),
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        eps=1e-8,
        muon_eps=1e-8,
        qkv_split_shapes=(4, 2, 2),
        **options,
    )


def chunk_optimizer(chunks):
    return muonh_optimizer(
        [parameter for chunk in chunks for parameter in chunk.parameters()],
        parameter_banks=megatron_grug_parameter_banks(chunks),
    )


def test_virtual_chunks_with_repeated_local_names_keep_separate_expert_banks():
    generator = torch.Generator().manual_seed(19)
    # Different scales put the two chunks' banks on different spheres; a merged bank would mix their norms.
    chunks = [expert_chunk(scale, generator) for scale in (1.0, 7.0)]
    independent = copy.deepcopy(chunks)
    for chunk, copied in zip(chunks, independent, strict=True):
        for parameter, copied_parameter in zip(chunk.parameters(), copied.parameters(), strict=True):
            parameter.grad = torch.randn(parameter.shape, generator=generator)
            copied_parameter.grad = parameter.grad.clone()

    chunk_optimizer(chunks).step()
    for chunk in independent:
        chunk_optimizer([chunk]).step()

    for chunk, copied in zip(chunks, independent, strict=True):
        for parameter, copied_parameter in zip(chunk.parameters(), copied.parameters(), strict=True):
            torch.testing.assert_close(parameter, copied_parameter, atol=0, rtol=0)


def update_sums(before, after, groups):
    """Sum ||W_{t+1} - W_t||_F^2 and ||W_t||_F^2 per update group in float64."""
    sums = {}
    for name, value in before.items():
        update, weight = sums.get(groups[name], (0.0, 0.0))
        sums[groups[name]] = (
            update + (after[name].double() - value.double()).square().sum().item(),
            weight + value.double().square().sum().item(),
        )
    return sums


def ratios(sums):
    return {update_group: math.sqrt(update / weight) for update_group, (update, weight) in sums.items()}


@pytest.mark.parametrize("normalization", ["all_experts", "per_expert"])
def test_logged_relative_updates_match_measured_change_without_changing_the_step(normalization):
    fixture_path = FIXTURE if normalization == "all_experts" else FIXTURE.with_name("golden_per_expert.npz")
    with np.load(fixture_path, allow_pickle=False) as fixture:
        names = fixture["metadata_names"].tolist()
        routes = dict(zip(names, fixture["metadata_routes"].tolist(), strict=True))
        initial = {name: torch.tensor(fixture[f"initial__{name}"]) for name in names}
        gradients = [
            {name: torch.tensor(fixture[f"gradient_{number}__{name}"]) for name in names} for number in (1, 2, 3)
        ]
    groups = {name: megatron_grug_update_group(name, value) for name, value in initial.items()}
    for name, update_group in groups.items():
        fixture_key = re.sub(r"^decoder\.layers\.\d+\.|(?<=weight)\d+$", "", name)
        assert update_group == FIXTURE_UPDATE_GROUPS[fixture_key], name
    groups = {name: update_group for name, update_group in groups.items() if update_group is not None}

    tracked = {name: torch.nn.Parameter(value.clone()) for name, value in initial.items()}
    untracked = {name: torch.nn.Parameter(value.clone()) for name, value in initial.items()}
    muon, adam = optimizers(
        tracked,
        routes,
        normalization=normalization,
        update_groups={tracked[name]: update_group for name, update_group in groups.items()},
    )
    plain_muon, plain_adam = optimizers(untracked, routes, normalization=normalization)
    # Megatron swaps in FP32 masters after constructing the optimizer; MuonH labels must survive it.
    replacements = {p: torch.nn.Parameter(p.detach().clone()) for p in tracked.values()}
    for optimizer in (muon, adam):
        for group in optimizer.param_groups:
            group["params"] = [replacements[p] for p in group["params"]]
    tracked = {name: replacements[p] for name, p in tracked.items()}
    # A parameter without a gradient is not updated and stays out of both sums.
    del gradients[-1]["decoder.layers.1.input_layernorm.down_proj.weight"]

    for step_gradients in gradients:
        before = {name: tracked[name].detach().clone() for name in groups if name in step_gradients}
        for parameters in (tracked, untracked):
            for name, parameter in parameters.items():
                parameter.grad = step_gradients[name].clone() if name in step_gradients else None
        for optimizer in (muon, adam, plain_muon, plain_adam):
            optimizer.step()

        reported = grug_relative_updates([(muon.update_norms, None)], torch.device("cpu"))
        measured = ratios(update_sums(before, {name: p.detach() for name, p in tracked.items()}, groups))
        assert reported == pytest.approx(measured, rel=1e-5)
        for name in names:
            torch.testing.assert_close(tracked[name], untracked[name], rtol=0, atol=0)


def test_relative_update_groups_pool_megatron_parameters_by_module():
    # Grug MoE parameter names that the fixture lacks; Adam-routed ones belong to no group.
    matrix = torch.empty(4, 4)
    expected = {
        "decoder.layers.3.self_attention.linear_proj.weight": "attention",
        "decoder.layers.3.mlp.experts.experts.linear_fc2.weight7": "expert_banks",
        "decoder.layers.3.mlp.fc1_latent_proj.weight": "shared_dense_mlp",
        "decoder.layers.3.mlp.fc2_latent_proj.weight": "shared_dense_mlp",
        "decoder.layers.3.mlp.linear_fc1.weight": "shared_dense_mlp",
        "decoder.layers.3.pre_mlp_layernorm.up_proj.weight": "gated_norm_projections",
        "embed_norm.down_proj.weight": "gated_norm_projections",
        "decoder.final_layernorm.up_proj.weight": "gated_norm_projections",
        "decoder.layers.3.self_attention.sconv_attn.weight": None,
        "decoder.layers.3.sconv_mlp.weight": None,
    }
    assert {name: megatron_grug_update_group(name, matrix) for name in expected} == expected


@pytest.mark.parametrize("aligned", [False, True])
def test_muonh_relative_update_is_lr_unless_the_gradient_is_radial(aligned):
    lr = 1e-3
    generator = torch.Generator().manual_seed(23)
    parameter = torch.nn.Parameter(0.01 * torch.randn(256, 128, generator=generator))
    parameter.grad = parameter.detach().clone() if aligned else torch.randn(256, 128, generator=generator)
    optimizer = muonh_optimizer([parameter], lr=lr, update_groups={parameter: GrugUpdateGroup.ATTENTION})
    before = parameter.detach().double()

    optimizer.step()

    reported = grug_relative_updates([(optimizer.update_norms, None)], torch.device("cpu"))
    measured = torch.linalg.vector_norm(parameter.detach().double() - before) / torch.linalg.vector_norm(before)
    assert reported == pytest.approx({"attention": measured.item()}, rel=1e-5)
    if aligned:
        # Renormalizing onto the sphere cancels the part of the update along W.
        assert reported["attention"] < 0.5 * lr
    else:
        assert reported["attention"] == pytest.approx(lr, rel=1e-3)


def test_relative_update_spans_the_row_chunks_of_a_large_matrix():
    # The distance scratch holds 1024 rows of 4096 FP32 values, so 1100 rows take two chunks.
    generator = torch.Generator().manual_seed(29)
    parameter = torch.nn.Parameter(0.02 * torch.randn(1100, 4096, generator=generator))
    parameter.grad = torch.randn(1100, 4096, generator=generator)
    optimizer = muonh_optimizer(
        [parameter], lr=1e-3, route="grug_adamh", update_groups={parameter: GrugUpdateGroup.OUTPUT_PROJ}
    )
    before = parameter.detach().double()

    optimizer.step()

    reported = grug_relative_updates([(optimizer.update_norms, None)], torch.device("cpu"))
    measured = torch.linalg.vector_norm(parameter.detach().double() - before) / torch.linalg.vector_norm(before)
    assert reported == pytest.approx({"output_proj": measured.item()}, rel=1e-5)


def relative_update_worker(rank, root):
    dist.init_process_group("gloo", init_method=f"file://{root}/rendezvous", rank=rank, world_size=2)
    try:
        # Both ranks hold the same dense matrix; rank 0 owns expert 0 and rank 1 owns experts 1 and 2.
        dense_name = "decoder.layers.0.self_attention.linear_proj.weight"
        names = [dense_name] + [
            f"decoder.layers.0.mlp.experts.linear_fc2.weight{expert}" for expert in ((0,) if rank == 0 else (1, 2))
        ]
        seeds = [0] + [int(name.rsplit("weight", 1)[1]) + 1 for name in names[1:]]
        parameters = {
            name: torch.nn.Parameter((seed + 1) * torch.randn(8, 4, generator=torch.Generator().manual_seed(seed)))
            for name, seed in zip(names, seeds, strict=True)
        }
        groups = {name: megatron_grug_update_group(name, parameter) for name, parameter in parameters.items()}
        experts = {name: parameter for name, parameter in parameters.items() if groups[name] == "expert_banks"}
        dense = muonh_optimizer([parameters[dense_name]], update_groups={parameters[dense_name]: groups[dense_name]})
        expert = muonh_optimizer(
            list(experts.values()),
            parameter_banks={parameter: megatron_grug_expert_bank(name) for name, parameter in experts.items()},
            expert_parallel_group=dist.group.WORLD,
            update_groups={parameter: groups[name] for name, parameter in experts.items()},
        )
        steps = []
        for step in range(2):
            before = {name: parameter.detach().clone() for name, parameter in parameters.items()}
            for name, seed in zip(names, seeds, strict=True):
                generator = torch.Generator().manual_seed(1000 * (step + 1) + seed)
                parameters[name].grad = torch.randn(8, 4, generator=generator)
            dense.step()
            expert.step()
            # Megatron reduces dense sums over the model-parallel group, which has one rank here.
            reported = grug_relative_updates(
                [(dense.update_norms, None), (expert.update_norms, dist.group.WORLD)], torch.device("cpu")
            )
            after = {name: parameter.detach() for name, parameter in parameters.items()}
            steps.append((reported, update_sums(before, after, groups)))
        torch.save(steps, Path(root) / f"rank-{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_relative_update_sums_each_expert_once_across_expert_parallel_ranks(tmp_path):
    mp.spawn(relative_update_worker, args=(str(tmp_path),), nprocs=2, join=True)
    with torch.serialization.safe_globals([GrugUpdateGroup]):
        ranks = [torch.load(tmp_path / f"rank-{rank}.pt", weights_only=True) for rank in range(2)]
    for (reported_0, sums_0), (reported_1, sums_1) in zip(*ranks, strict=True):
        assert sums_0["attention"] == pytest.approx(sums_1["attention"], rel=1e-12)
        experts = tuple(a + b for a, b in zip(sums_0["expert_banks"], sums_1["expert_banks"], strict=True))
        expected = ratios({"attention": sums_0["attention"], "expert_banks": experts})
        # Each rank alone sees a different ratio, so only a correct reduction matches.
        for sums in (sums_0, sums_1):
            assert ratios(sums)["expert_banks"] != pytest.approx(expected["expert_banks"], rel=1e-3)
        assert reported_0 == pytest.approx(expected, rel=1e-5)
        assert reported_1 == pytest.approx(expected, rel=1e-5)
