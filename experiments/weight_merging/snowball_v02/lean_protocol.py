# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay the Lean evaluation harness from marin-community/marin-logbooks issue 152."""

import argparse
import importlib
import json
import logging
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import yaml
from iris.rpc.proto_display import priority_band_value
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.provenance import Provenance

PROTOCOL_REVISION = "04b4b3951d46d456e0d53ce276b7954e9266efc4"
CHECKPOINTS = "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226"
RECORDS = "s3://marin-rno2a/marin/experiments/snowball-v02-merge-20261226/lean-evals"
TOKENIZER = "open-athena/Marin-Snowball-67B-A2B-v0.2"
TOKENIZER_REVISION = "b6bec6aa5681a117ac511ed92538df652684c877"
PROTOCOL_ROOT = Path("experiments/lean_snowball")
# This runner reads Snowball exports from a different checkout and depends on their on-disk marker.
EXPORT_INCOMPLETE_MARKER = ".merge-incomplete"
MODES = {
    "compiler": (
        "model-arm3-both-7p26-hf-262k.yaml",
        "evals-compiler-v3.yaml",
        ("minif2f-compiler-avg8", "proofnet-verified-compiler-avg8"),
    ),
    "one-reply": ("model-arm3-both-7p26.yaml", "evals-one-reply.yaml", ("minif2f-avg8",)),
}


def checkpoint(variant: str) -> str:
    if variant == "control":
        model_path = prefix_join(CHECKPOINTS, "inputs/v02")
    else:
        model_path = prefix_join(CHECKPOINTS, variant)
    audit_name = f"{variant}.json"
    while (
        not StoragePath(prefix_join(CHECKPOINTS, f"provenance/{audit_name}")).exists()
        or StoragePath(prefix_join(model_path, EXPORT_INCOMPLETE_MARKER)).exists()
    ):
        time.sleep(30)
    return model_path


def run(variant: str, mode: str, resume_families: tuple[str, ...] = ()) -> None:
    commit = Provenance.capture().base_commit
    if len(commit) < 10 or not PROTOCOL_REVISION.startswith(commit):
        raise ValueError("Lean evaluation requires the pinned harness checkout")
    launcher = importlib.import_module("experiments.lean_snowball.launch_evals")
    model_file, evaluation_file, eval_names = MODES[mode]
    if unknown := set(resume_families) - set(eval_names):
        raise ValueError(f"Families do not belong to {mode}: {sorted(unknown)}")
    model = yaml.safe_load((PROTOCOL_ROOT / model_file).read_text())
    model.pop("revision", None)
    model.update(
        name=f"sv02m-{variant}-{mode}",
        identity=f"sv02m-{variant}",
        location=checkpoint(variant),
        tokenizer=TOKENIZER,
        tokenizer_revision=TOKENIZER_REVISION,
    )
    settings = yaml.safe_load((PROTOCOL_ROOT / evaluation_file).read_text())
    # Two concurrent compiler suites share one H100x8 replica, whose proxy allows 64 requests.
    for name in eval_names:
        settings["evaluations"][name]["run"]["concurrency"] = 24 if mode == "compiler" else 8
    if mode == "one-reply":
        settings["evaluations"]["minif2f-avg8"]["run"]["task_machine"] = {
            "backend": "daytona",
            "image_build": "declarative",
            "cpus": 4,
            "memory_mb": 8192,
            "storage_mb": 10240,
        }
    with tempfile.TemporaryDirectory(prefix="snowball-lean-config-") as directory:
        model_config = Path(directory) / "model.yaml"
        eval_config = Path(directory) / "evaluations.yaml"
        model_config.write_text(yaml.safe_dump(model))
        eval_config.write_text(yaml.safe_dump(settings))
        spec = launcher.build_spec(
            model_config=model_config,
            evaluation_config=eval_config,
            eval_names=eval_names,
            run_id=f"sv02m-{variant}-{mode}" if mode == "compiler" else f"sv02m-{variant}-{mode}-daytona10",
            records_prefix=RECORDS,
            instances=1,
        )
        if resume_families:
            spec = replace(spec, priority_band=priority_band_value("interactive"))
        batch = launcher.prepare_evaluation_batch(spec)
    manifest = {
        "protocol_revision": PROTOCOL_REVISION,
        "grader_backend": "local" if mode == "compiler" else "daytona-pinned-10gib",
        "records_prefix": batch.records_prefix,
        "runs": {
            name: evaluation.identity.run_id for name, evaluation in zip(eval_names, batch.evaluations, strict=True)
        },
    }
    manifest_path = StoragePath(prefix_join(RECORDS, f"launch/{variant}-{mode}.json"))
    if resume_families:
        previous = json.loads(manifest_path.read_text())
        identity_fields = ("protocol_revision", "records_prefix", "runs")
        if any(previous[field] != manifest[field] for field in identity_fields):
            raise ValueError(f"Resume would change the recorded run identity for {variant} {mode}")
        batch = replace(
            batch,
            evaluations=tuple(
                evaluation
                for name, evaluation in zip(eval_names, batch.evaluations, strict=True)
                if name in resume_families
            ),
        )
    else:
        manifest_path.write_text(json.dumps(manifest))
    launcher.run_evaluation_group(batch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant")
    parser.add_argument("mode", choices=tuple(MODES))
    parser.add_argument("--resume-families", nargs="+", default=())
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    run(args.variant, args.mode, tuple(args.resume_families))


if __name__ == "__main__":
    main()
