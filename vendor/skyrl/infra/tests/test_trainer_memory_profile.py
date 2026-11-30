"""Sizing cannot consume a training update or change the next stochastic update."""

import copy
import hashlib
import json

import numpy as np
import pytest
import torch

from skyrl_train.trainer_memory_profile import (
    load_sizing_replay_templates,
    preserve_training_state, sizing_captured_replay_routes, sizing_replay_routes, warm_state_profile,
)
from skyrl_train.models.megatron_router_replay import validate_replay_geometry, dense_replay_targets


def test_sizing_routes_exercise_replay_without_missing_capture_or_duplicate_experts():
    routes = sizing_replay_routes(2, 16, 3, 8, 2)
    validate_replay_geometry(
        num_layers_captured=3, expected_moe_layers=3, topk_captured=2,
        expected_topk=2, num_experts=8, targets=routes, response_len=16, num_actions=16,
    )
    dense, mask = dense_replay_targets(routes, batch_size=2, seq_len=17, num_actions=16)
    assert mask[:, :16].all() and not mask[:, 16].any()
    assert (routes[..., 0] != routes[..., 1]).all()
    counts = torch.bincount(routes.flatten().long(), minlength=8)
    assert counts.min() == counts.max()
    torch.testing.assert_close(dense[:, :16], routes.long())


@pytest.mark.parametrize("dtype", [torch.int16, torch.uint16])
def test_captured_sizing_preserves_hot_experts_and_the_full_response_window(dtype):
    template = torch.tensor([[[0, 1], [2, 3]], [[0, 2], [2, 3]], [[0, 1], [2, 3]]], dtype=dtype)
    routes = sizing_captured_replay_routes(
        template, batch_size=1, response_tokens=5, layers=2, experts=4, topk=2,
    )
    torch.testing.assert_close(routes[0], template.long()[torch.tensor([0, 1, 2, 0, 1])].to(torch.int16))
    dense, mask = dense_replay_targets(routes, batch_size=1, seq_len=8, num_actions=5)
    assert mask.tolist() == [[False, False, True, True, True, True, True, False]]
    assert (dense[0, 2:7, 1] == torch.tensor([2, 3])).all()
    assert torch.bincount(routes[0, :, 0].flatten().long(), minlength=4).tolist() == [5, 3, 2, 0]
    with pytest.raises(ValueError, match="complete distinct top-k"):
        sizing_captured_replay_routes(
            torch.zeros((3, 2, 2), dtype=torch.int16),
            batch_size=1, response_tokens=5, layers=2, experts=4, topk=2,
        )


def test_sizing_reads_the_qualified_route_array_and_rejects_changed_content(tmp_path):
    routes = np.array([[[0, 1]], [[0, 2]]], dtype=np.uint16)
    payload = tmp_path / "routes.npz"
    np.savez_compressed(payload, routes=routes)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "verified_complete": True,
        "fixtures": [{"uri": str(payload), "sha256": hashlib.sha256(payload.read_bytes()).hexdigest()}],
    }))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    templates = load_sizing_replay_templates(str(manifest), digest)
    torch.testing.assert_close(templates[0][1], torch.from_numpy(routes))
    expanded = sizing_captured_replay_routes(
        templates[0][1], batch_size=1, response_tokens=3, layers=1, experts=4, topk=2,
    )
    torch.testing.assert_close(expanded[0, :, 0], torch.tensor([[0, 1], [0, 2], [0, 1]], dtype=torch.int16))
    payload.write_bytes(b"changed-after-qualification")
    with pytest.raises(ValueError, match="replay-template SHA256 mismatch"):
        load_sizing_replay_templates(str(manifest), digest)


@pytest.mark.parametrize("fails", [None, "warmup", "measured"])
def test_sizing_restores_next_optimizer_update_and_rng(fails):
    torch.manual_seed(18)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
    initial_model = copy.deepcopy(model.state_dict())
    rng = torch.random.get_rng_state()

    def step(tokens):
        optimizer.zero_grad()
        model(torch.randn(tokens, 3)).square().mean().backward()
        optimizer.step()
        scheduler.step()

    def measure(tokens, run, warm):
        # Adam's moment slots must already exist before the measured forward/backward.
        if warm:
            assert optimizer.state and all(state["step"].item() >= 1 for state in optimizer.state.values())
        run()
        if fails == ("measured" if warm else "warmup"):
            raise RuntimeError("profile failed")
        return {"valid_tokens": tokens, "warm_optimizer": warm}

    try:
        with preserve_training_state([model, optimizer, scheduler], optimizer_parameters=list(model.parameters()), cuda_devices=[]):
            reports = warm_state_profile([5, 9], step=step, measure=measure)
            assert reports == [
                {"valid_tokens": 5, "warm_optimizer": False},
                {"valid_tokens": 5, "warm_optimizer": True},
                {"valid_tokens": 9, "warm_optimizer": True},
            ]
    except RuntimeError as error:
        assert fails and str(error) == "profile failed"
    step(7)
    actual = copy.deepcopy(model.state_dict())

    control = torch.nn.Linear(3, 2)
    control.load_state_dict(initial_model)
    control_optimizer = torch.optim.Adam(control.parameters(), lr=0.01)
    torch.random.set_rng_state(rng)
    control(torch.randn(7, 3)).square().mean().backward()
    control_optimizer.step()
    for key, value in control.state_dict().items():
        torch.testing.assert_close(actual[key], value, rtol=0, atol=0)
    assert scheduler.last_epoch == 1


def test_profile_restores_master_shards_omitted_from_optimizer_state_dict():
    model = torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16)
    master = torch.nn.Parameter(model.weight.detach().float() + 1e-5)
    optimizer = torch.optim.Adam([master], lr=0.01)
    original_master = master.detach().clone()
    original_weight = model.weight.detach().clone()
    with preserve_training_state([model, optimizer], optimizer_parameters=[master], cuda_devices=[]):
        master.square().sum().backward()
        optimizer.step()
        with torch.no_grad():
            model.weight.copy_(master)
    torch.testing.assert_close(master, original_master, rtol=0, atol=0)
    torch.testing.assert_close(model.weight, original_weight, rtol=0, atol=0)
    assert not optimizer.state
