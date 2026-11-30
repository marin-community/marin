# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Round-trip verification must catch moments lost behind unchanged weights."""

import copy
import subprocess
import sys
import textwrap

import pytest
import torch

from experiments.post_training.long_loop.optimizer_reshard_state import checkpoint_state_report, compare_checkpoint_state


def test_checkpoint_report_retains_model_and_moment_differences():
    reference = {
        "models": {"weight": torch.tensor([0.0009765625], dtype=torch.bfloat16)},
        "optimizer": {"exp_avg": torch.tensor([0.25])},
        "rng": {"cpu": torch.tensor([17], dtype=torch.uint8)},
    }
    observed = copy.deepcopy(reference)
    observed["models"]["weight"] += 0.00000762939453125
    observed["optimizer"]["exp_avg"].zero_()
    result = checkpoint_state_report(observed, reference)
    assert not result.exact
    assert [difference.component for difference in result.differences] == ["models", "optimizer"]
    assert "max_abs=7.62939453125e-06" in result.differences[0].error
    assert "exp_avg" in result.differences[1].error
    assert result.tensors == 1  # The RNG component still completed its exact comparison.


def test_native_probe_cli_does_not_import_host_launch_dependencies():
    pytest.importorskip("hydra", reason="The native CLI requires the SkyRL CPU environment")
    subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
            import importlib.abc
            import runpy
            import sys

            class NativeRuntimeImports(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname in {
                        "draccus",
                        "experiments.post_training.long_loop.mochi_layout",
                        "experiments.post_training.long_loop.round_runner",
                    }:
                        raise ModuleNotFoundError("Not part of the native runtime: " + fullname)

            sys.meta_path.insert(0, NativeRuntimeImports())
            sys.argv = ["optimizer-reshard", "--help"]
            runpy.run_module("experiments.post_training.long_loop.optimizer_reshard_probe", run_name="__main__")
        """
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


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
