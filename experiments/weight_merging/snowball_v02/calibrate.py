# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Aggregate prompt-prefill expert counts and record the calibration inputs."""

import base64
import csv
import hashlib
import io
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from string import ascii_uppercase

import httpx
import numpy as np
from huggingface_hub import hf_hub_download
from iris.rpc import job_pb2
from levanter.model_cache import DEFAULT_COMPLETE_MARKER
from marin.evaluation.hardware import default_platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.external_dependencies import VLLM_GPU_RELEASE
from marin.inference.iris import remote_inference
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.importers.genomeqa import EVAL_REPO, EVAL_REVISION, read_genomeqa
from taskcompendium.pipeline.sources import raw_input_sha256

from experiments.evaluation.benchmarks.reasoning import GPQA_REVISION
from experiments.evaluation.benchmarks.supergpqa import SAMPLE_MAX_UUID_SHA256, SUPERGPQA_FILE, SUPERGPQA_REVISION
from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from experiments.post_training.task_curation.datasets.finedna.genomeqa_overlap import (
    FINEDNA_REPO,
    MIX_SHA256,
    RELEASE,
    SHARD,
    TASK_GROUP,
    holdouts,
    training_rows,
)
from experiments.weight_merging.snowball_v02.merge import (
    CLUSTER,
    EXPERTS,
    LAYERS,
    PROMPTS_PER_DOMAIN,
    ROUTING,
    V02,
    wait_for_artifact,
)

GPQA_REPO = "Idavidrein/gpqa"
GPQA_FILE = "gpqa_diamond.csv"
SCIENCE_REPO = "m-a-p/SuperGPQA"
TOP_K = 4
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Prompt:
    item: str
    source_row: int
    sha256: str
    messages: list[dict[str, str]]


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def normalized(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def genome_prompts() -> tuple[list[Prompt], dict]:
    evaluations = {}
    for split in ("binary", "mcq"):
        path = hf_hub_download(
            EVAL_REPO, f"{split}/train-00000-of-00001.parquet", repo_type="dataset", revision=EVAL_REVISION
        )
        evaluations[split] = list(read_genomeqa(StoragePath(path), None))
    if sum(map(len, evaluations.values())) != 5200:
        raise ValueError("Expected both complete scored GenomeQA input shards")
    mix_path = hf_hub_download(FINEDNA_REPO, SHARD, repo_type="dataset", revision=RELEASE)
    if file_sha256(StoragePath(mix_path)) != MIX_SHA256:
        raise ValueError("Unexpected FineDNA calibration source checksum")
    rows = [(i, row) for i, row in enumerate(training_rows(mix_path)) if row["task_group"] == TASK_GROUP]
    overlapping = holdouts((row for _, row in rows), evaluations)
    stems = {normalized(item["question"]) for items in evaluations.values() for item in items}
    eligible = {}
    for index, row in rows:
        messages = row["prompt"]
        sha = raw_input_sha256({"prompt": messages})
        text = normalized(messages[-1]["content"])
        if sha in overlapping or any(stem in text for stem in stems):
            continue
        eligible.setdefault(sha, Prompt(f"{SHARD}:{index}", index, sha, messages))
    selected = [eligible[sha] for sha in sorted(eligible)[:PROMPTS_PER_DOMAIN]]
    return selected, {
        "repo": FINEDNA_REPO,
        "revision": RELEASE,
        "path": SHARD,
        "excluded_eval_repo": EVAL_REPO,
        "excluded_eval_revision": EVAL_REVISION,
        "filter": "Exclude scored question stems and complete scored input sequences in either orientation",
    }


def trigrams(text: str) -> set[tuple[str, ...]]:
    words = text.split()
    return set(zip(words, words[1:], words[2:], strict=False))


def science_prompts() -> tuple[list[Prompt], dict]:
    gpqa = hf_hub_download(GPQA_REPO, GPQA_FILE, repo_type="dataset", revision=GPQA_REVISION)
    with open(gpqa, encoding="utf-8-sig", newline="") as stream:
        diamond = [normalized(row["Question"]) for row in csv.DictReader(stream)]
    if len(diamond) != 198 or any(not stem for stem in diamond):
        raise ValueError("Expected all 198 scored GPQA-Diamond questions for overlap checks")
    fingerprints = [(stem, trigrams(stem)) for stem in diamond]
    supergpqa = hf_hub_download(SCIENCE_REPO, SUPERGPQA_FILE, repo_type="dataset", revision=SUPERGPQA_REVISION)
    eligible = {}
    with open(supergpqa, encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            if row["discipline"] not in ("Science", "Medicine") or digest(row["uuid"]) <= SAMPLE_MAX_UUID_SHA256:
                continue
            stem = normalized(row["question"])
            grams = trigrams(stem)
            if any(
                stem in scored or scored in stem or len(grams & scored_grams) / max(len(grams | scored_grams), 1) >= 0.65
                for scored, scored_grams in fingerprints
            ):
                continue
            choices = "\n".join(
                f"{letter}. {answer}" for letter, answer in zip(ascii_uppercase, row["options"], strict=False)
            )
            messages = [{"role": "user", "content": f"{row['question']}\n\n{choices}\n\nSelect the correct option."}]
            sha = raw_input_sha256({"prompt": messages})
            eligible.setdefault(stem, Prompt(row["uuid"], index, sha, messages))
    selected = sorted(eligible.values(), key=lambda prompt: digest(prompt.item))[:PROMPTS_PER_DOMAIN]
    return selected, {
        "repo": SCIENCE_REPO,
        "revision": SUPERGPQA_REVISION,
        "path": SUPERGPQA_FILE,
        "excluded_eval_repo": GPQA_REPO,
        "excluded_eval_revision": GPQA_REVISION,
        "filter": "Science and Medicine, excluding official SuperGPQA-2500 and overlapping GPQA-Diamond stems",
    }


def prompt_route_counts(client: httpx.Client, endpoint, prompt: Prompt) -> tuple[np.ndarray, int]:
    response = client.post(
        endpoint.url("chat/completions"),
        headers={"Authorization": f"Bearer {endpoint.api_key}"} if endpoint.api_key else {},
        json={
            "model": endpoint.model,
            "messages": prompt.messages,
            "max_tokens": 1,
            "temperature": 0,
            "routed_experts_prompt_start": 0,
        },
    )
    response.raise_for_status()
    data = response.json()
    encoded = data["choices"][0]["routed_experts"]
    if not encoded:
        raise ValueError(f"vLLM returned no routes for calibration item {prompt.item}")
    routes = np.load(io.BytesIO(base64.b64decode(encoded)), allow_pickle=False)
    tokens = data["usage"]["prompt_tokens"]
    if routes.shape != (tokens, LAYERS, TOP_K) or routes.min() < 0 or routes.max() >= EXPERTS:
        raise ValueError(f"Invalid captured routes for {prompt.item}: {routes.shape}, prompt length {tokens}")
    counts = np.stack([np.bincount(routes[:, layer, :].ravel(), minlength=EXPERTS) for layer in range(LAYERS)])
    return counts, tokens


def capture_routes(pools: dict[str, list[Prompt]], sources: dict, output: str, name: str) -> None:
    wait_for_artifact(prefix_join(V02.path, DEFAULT_COMPLETE_MARKER))
    config = load_model_config(Path(__file__).with_name("serve.yaml"))
    model = replace(
        config,
        name=name,
        location=V02.path,
        revision=None,
        tokenizer=config.location,
        tokenizer_revision=config.revision,
        serve=replace(config.serve, vllm_extra_args=(*config.serve.vllm_extra_args, "--enable-return-routed-experts")),
    )
    accelerator = replace(MARIN_EVAL_HARDWARE.select(model, default_platform(model), None), target_cluster=CLUSTER)
    inference = inference_config_for_model(
        model, accelerator, env_vars={}, priority=job_pb2.PRIORITY_BAND_BATCH, api_model=model.name
    )
    counts = {}
    inputs = {}
    with remote_inference(inference) as session, httpx.Client(timeout=300) as client, ThreadPoolExecutor(16) as executor:
        endpoint = session.model.endpoint
        for domain, prompts in pools.items():
            captures = list(executor.map(lambda prompt: prompt_route_counts(client, endpoint, prompt), prompts))
            counts[domain] = np.sum([count for count, _ in captures], axis=0).tolist()
            inputs[domain] = [
                {
                    "id": prompt.item,
                    "source_row": prompt.source_row,
                    "prompt_sha256": prompt.sha256,
                    "tokens": tokens,
                }
                for prompt, (_, tokens) in zip(prompts, captures, strict=True)
            ]
            logger.info("Captured %d %s prompt routes", len(prompts), domain)
    StoragePath(output).write_text(
        json.dumps(
            {
                "anchor_revision": V02.revision,
                "vllm_source_commit": VLLM_GPU_RELEASE.source_commit,
                "prompt_counts": {domain: len(prompts) for domain, prompts in pools.items()},
                "counts": counts,
                "inputs": inputs,
                "sources": sources,
            },
            indent=2,
        ),
    )
    logger.info("Saved calibration counts and item manifest to %s", output)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    configure_coreweave_s3()
    pools = {}
    sources = {}
    for domain, select in (("genomeqa", genome_prompts), ("science", science_prompts)):
        prompts, source = select()
        if len(prompts) != PROMPTS_PER_DOMAIN:
            raise ValueError(f"Only {len(prompts)} disjoint prompts available for {domain}")
        pools[domain] = prompts
        sources[domain] = source
        logger.info("Selected %d disjoint prompts for %s", len(prompts), domain)
    capture_routes(pools, sources, ROUTING, "sv02m-calibration")


if __name__ == "__main__":
    main()
