# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Round-trip verification must catch moments lost behind unchanged weights."""

import copy

import pytest
import torch

from experiments.post_training.long_loop.optimizer_reshard_state import compare_checkpoint_state


def test_checkpoint_comparison_rejects_reset_moments_with_identical_weights(tmp_path):
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    model(torch.ones(2, 3)).square().mean().backward()
    optimizer.step()
    path = tmp_path / "checkpoint.pt"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)
    reference = torch.load(path, mmap=True, weights_only=True)
    compare_checkpoint_state({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, reference)
    next(iter(optimizer.state.values()))["exp_avg"].zero_()
    with pytest.raises(ValueError, match=r"optimizer.*exp_avg"):
        compare_checkpoint_state({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, reference)


def test_roundtrip_next_update_checks_scheduler_and_master_values(tmp_path):
    torch.manual_seed(71)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)

    def update():
        optimizer.zero_grad()
        model(torch.ones(2, 3)).square().mean().backward()
        optimizer.step()
        scheduler.step()

    update()
    base = copy.deepcopy(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}
    )
    update()
    path = tmp_path / "reference-next.pt"
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, path
    )
    model.load_state_dict(base["model"])
    optimizer.load_state_dict(base["optimizer"])
    scheduler.load_state_dict(base["scheduler"])
    update()
    expected = torch.load(path, mmap=True, weights_only=True)
    compare_checkpoint_state(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, expected
    )
    scheduler.step()
    with pytest.raises(ValueError):
        compare_checkpoint_state(
            {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
            expected,
        )
