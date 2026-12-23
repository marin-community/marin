# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze the supplied synthetic Weka mixed profile into token-input completions."""

import argparse
import asyncio
import gzip
import hashlib
import json
import logging
import shlex
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

import yaml
from agentx_cli import app
from aiperf.common import random_generator
from aiperf.common.environment import Environment
from aiperf.common.messages.command_messages import ProfileConfigureCommand
from aiperf.common.scenario import get_scenario
from aiperf.config import BenchmarkRun
from aiperf.config.flags.resolver import resolve_config
from aiperf.dataset import mmap_cache
from aiperf.dataset.dataset_manager import DatasetManager
from transformers import AutoTokenizer

from experiments.evaluation.serve.mochi_agentx.inputs import COHORT_SHA256, CONTEXT_WINDOW, MODEL_CATALOG

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _PreparationModel:
    name: str
    tokenizer: str
    tokenizer_revision: str


class _PreparationManager(DatasetManager):
    """Run the harness's dataset step without the profile's message bus."""

    @classmethod
    def get_service_type(cls):
        return DatasetManager.get_service_type()

    async def publish(self, _message) -> None:
        pass


async def _native_cache(profile: Path, working: Path, model: _PreparationModel) -> Path:
    arguments = shlex.split(
        "profile --scenario agentx --unsafe-override --url http://127.0.0.1:38197 "
        "--custom-dataset-type weka_trace --concurrency 48 --benchmark-duration 1200 "
        "--trajectory-start-min-ratio 0 --trajectory-start-max-ratio 0 --random-seed 42 --ui none"
    )
    arguments.extend(
        [
            "--model",
            model.name,
            "--tokenizer",
            model.tokenizer,
            "--tokenizer-revision",
            model.tokenizer_revision,
            "--max-context-length",
            str(CONTEXT_WINDOW),
        ]
    )
    arguments.extend(["--input-file", str(profile), "--artifact-dir", str(working)])
    _, bound, _ = app.parse_args(arguments)
    config = resolve_config(bound.arguments["cli_config"], None)
    random_generator.reset()
    random_generator.init(config.random_seed)
    run = BenchmarkRun(
        benchmark_id=uuid.uuid4().hex,
        cfg=config.benchmark,
        artifact_dir=working,
        random_seed=config.random_seed,
        variables=dict(config.variables),
    )
    defaults = dict(get_scenario("agentx").environment_defaults)
    defaults["DATASET"] = defaults.get("DATASET", {}) | {"WEKA_TOOL_SHAPED_MESSAGES": True}
    with Environment.defaults(defaults):
        key = mmap_cache.compute_cache_key_from_run(run)
        if key is None:
            raise RuntimeError("AgentX did not assign a conversation cache key")
        cache = mmap_cache.lookup(key, compressed=False)
        if cache is None:
            manager = _PreparationManager(run=run)
            await manager._do_profile_configure(ProfileConfigureCommand(service_id="mochi-preparation"))
            cache = mmap_cache.lookup(key, compressed=False)
        if cache is None:
            raise RuntimeError("AgentX did not publish its conversation cache")
        return cache.entry_dir


def _freeze(cache: Path, output: Path, model: _PreparationModel) -> None:
    index_bytes = (cache / "index.dat").read_bytes()
    index = json.loads(index_bytes)
    payload = (cache / "dataset.dat").read_bytes()
    if index["format"] != "conversation" or index["total_size"] != len(payload):
        raise ValueError("Expected the AgentX conversation mmap format")

    tokenizer = AutoTokenizer.from_pretrained(model.tokenizer, revision=model.tokenizer_revision)
    sessions = []
    for name in index["conversation_ids"]:
        entry = index["offsets"][name]
        offset = entry["offset"]
        conversation = json.loads(payload[offset : offset + entry["size"]])
        if not conversation["is_root"] or conversation["branches"]:
            raise ValueError(f"Unexpected branch graph in {name}")
        messages = []
        turns = []
        for turn in conversation["turns"]:
            if turn["reset_context"]:
                messages.clear()
            messages.extend(turn["raw_messages"])
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=True,
                custom_instructions=f"Replay session {name}.",
                return_dict=False,
            )
            count = turn["max_tokens"]
            if count <= 0 or len(prompt) + count > CONTEXT_WINDOW:
                raise ValueError(f"{name} turn {len(turns)} exceeds the cohort context budget")
            turns.append({"ids": prompt, "output_tokens": count, "delay_ms": turn["delay"] or 0})
        sessions.append({"id": name, "turns": turns})

    native_digest = hashlib.sha256(index_bytes + payload).hexdigest()
    data = json.dumps({"native_sha256": native_digest, "sessions": sessions}, separators=(",", ":")).encode()
    digest = hashlib.sha256(data).hexdigest()
    if digest != COHORT_SHA256:
        raise ValueError(f"Prepared cohort digest {digest} differs from {COHORT_SHA256}")
    output.write_bytes(gzip.compress(data, compresslevel=5, mtime=0))
    logger.info("Wrote %s with SHA256 %s", output, digest)


def main() -> None:
    """Prepare a local compressed cohort from an extracted Weka profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="Path to synthetic/mixed from the AgentX bundle")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    catalog = yaml.safe_load(MODEL_CATALOG.read_text())
    model = _PreparationModel(catalog["name"], catalog["tokenizer"], catalog["tokenizer_revision"])

    with tempfile.TemporaryDirectory(prefix="mochi-agentx-") as working:
        cache = asyncio.run(_native_cache(args.profile.resolve(), Path(working), model))
        _freeze(cache, args.output, model)


if __name__ == "__main__":
    main()
