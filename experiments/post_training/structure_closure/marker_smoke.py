# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the marker arm through the maintained campaign artifact path."""

import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import click
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep, materialized_config
from marin.rl.cli import rl_build_options
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.long_loop.launch_validation import validate_launch
from experiments.post_training.long_loop.round_runner import adopted_round_rl
from experiments.post_training.structure_closure.configuration import closure_round


@click.command()
@click.option("--pool-uri", required=True)
@click.option("--pool-sha256", required=True)
@click.option("--validation-output", type=click.Path(path_type=Path), required=True)
@rl_build_options
def main(pool_uri: str, pool_sha256: str, validation_output: Path) -> ArtifactStep:
    """Run two full-batch plumbing updates; this does not select the final marker penalty."""
    configure_coreweave_s3()
    version = resolve_version("mochi-structure-closure-marker-smoke", None)
    spec = closure_round(version, pool_uri, marker_penalty=0.10)
    recipe = spec.rl.recipe
    # A zero-holdout training fixture exercises the optimizer without repeating
    # the full scientific evaluation. Penalty 0.10 is provisional for this smoke.
    recipe["trainer"]["callbacks"] = [{"type": "checkpoint", "save_steps": 1, "save_on_train_end": True}]
    recipe["trainer"].update(eval_interval=-1, eval_before_train=False)
    recipe["environment"]["task_sessions"] = {
        "local": {},
        "task_spec": recipe["environment"]["task_sessions"]["task_spec"],
    }
    recipe["generator"]["trajectory_retention"]["phases"] = ["train", "eval"]
    recipe["trajectory_runner"]["max_concurrent_tasks"] = 64
    execution = {
        **spec.rl.execution,
        "priority": "interactive",
        "role_topology": None,
        "coordinator_name": "mochi-structure-closure-marker-smoke-20261203-v2",
        "required_env_vars": ["MARIN_PREFIX", "MARIN_TEMP_PREFIX", "HF_TOKEN", "WANDB_API_KEY"],
        "coordinator_secret_sources": [
            pair
            for pair in spec.rl.execution["coordinator_secret_sources"]
            if pair[0] in {"CW_KEY_ID", "CW_KEY_SECRET", "HF_TOKEN", "WANDB_API_KEY"}
        ],
    }
    spec = replace(
        spec,
        name="mochi-structure-closure-marker-smoke",
        slug="mochi-structure-closure-marker-smoke",
        storage=replace(spec.storage, temporary_prefix="s3://marin-us-east-08a/tmp/ttl=3d"),
        rl=replace(
            spec.rl,
            recipe=recipe,
            execution=execution,
            pools={"uri": pool_uri, "manifest_sha256": pool_sha256},
            export_hf=False,
        ),
    )
    os.environ.update(MARIN_PREFIX=spec.storage.output_prefix, MARIN_TEMP_PREFIX=spec.storage.temporary_prefix)
    training = adopted_round_rl(spec)
    rendered = materialized_config(training, spec.storage.output_prefix)
    validation_output.mkdir(parents=True, exist_ok=True)
    receipt = validate_launch(rendered.launch_config_yaml, validation_output / "native-controls")
    (validation_output / "plan.json").write_text(
        json.dumps({"round": asdict(spec), "native_validation": receipt}, indent=2, default=str) + "\n"
    )
    return training


if __name__ == "__main__":
    main()
