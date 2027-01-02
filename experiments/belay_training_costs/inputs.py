# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Belay's public inputs to the stage-cost estimates: the page's Gate 4 data and the W&B runs behind it."""

import json
import urllib.request
from pathlib import Path

from experiments.belay_training_costs.stage_costs import Gpu, LocalMixer, Recipe, Run, Rung, Scaling

REPO_ROOT = Path(__file__).resolve().parents[2]
SCALING_PATH = REPO_ROOT / "infra/marina/apps/belay/web/scaling.json"
# The stored fields of the public W&B runs behind scaling.json, updated by ``refresh_runs``.
RUNS_PATH = Path(__file__).with_name("wandb_runs.json")

WANDB_GRAPHQL_URL = "https://api.wandb.ai/graphql"
WANDB_TIMEOUT = 30.0
WANDB_ENTITY = "marin-community"
WANDB_PROJECT = "marin_moe"
WANDB_RUN_QUERY = (
    "query Run($entity: String!, $project: String!, $name: String!) "
    "{ project(name: $project, entityName: $entity) { run(name: $name) { config summaryMetrics } } }"
)
MODEL_FIELDS = (
    "vocab_size",
    "hidden_dim",
    "num_layers",
    "num_heads",
    "head_dim",
    "global_every",
    "sliding_window",
    "max_seq_len",
    "local_mixer",
    "mla",
    "mla_num_heads",
    "mla_kv_latent_dim",
    "global_kv_heads",
    "local_kv_heads",
    "num_experts",
    "num_experts_per_token",
    "latent_dim",
    "intermediate_dim",
    "moe_ungated_relu2",
)
SUMMARY_FIELDS = {
    "forward_flops_per_token": "throughput/flops_per_token_analytic",
    "parameter_count": "parameter_count",
    "total_tokens": "throughput/total_tokens",
}

# The run with each ladder's hero dimensions, which scaling.json does not name: stages S7 and S4-ft of the
# page's MFU ladder (mfu.json, beside scaling.json). S4-ft is the Aug hero in Belay's code with the 16K
# vocabulary, MXFP8 and ungated ReLU² experts at equal parameters, so one counter prices both ladders.
HERO_RUNS = {"s7n": "mfl-mp-qall", "aughero": "mfl-ov-nb"}

# NVIDIA's GB200 NVL72 figures for 72 GPUs: 13.4 TB of HBM3e at 576 TB/s
# (https://www.nvidia.com/en-us/data-center/gb200-nvl72/).
GB200_HBM_BYTES = 13.4e12 / 72
GB200_HBM_BANDWIDTH = 576e12 / 72


def run_from_record(name: str, record: dict) -> Run:
    """Normalize one stored W&B record."""
    model = record["model"]
    num_heads = model["num_heads"]
    expert_matrices = 2 if model["moe_ungated_relu2"] else 3
    return Run(
        name=name,
        vocab_size=model["vocab_size"],
        hidden_dim=model["hidden_dim"],
        num_layers=model["num_layers"],
        global_every=model["global_every"],
        sliding_window=model["sliding_window"],
        max_seq_len=model["max_seq_len"],
        local_mixer=LocalMixer(model["local_mixer"]),
        num_heads=num_heads,
        attention_heads=model["mla_num_heads"] or num_heads,
        head_dim=model["head_dim"],
        # Every layer stores the wider of the two KV projections; a layer with fewer logical heads reads a prefix.
        stored_kv_heads=max(model["global_kv_heads"], model["local_kv_heads"]),
        mla_latent_dim=model["mla_kv_latent_dim"] if model["mla"] else None,
        num_experts=model["num_experts"],
        experts_per_token=model["num_experts_per_token"],
        expert_params=expert_matrices * model["latent_dim"] * model["intermediate_dim"],
        logged_forward_flops=record["forward_flops_per_token"],
        parameter_count=record["parameter_count"],
        total_tokens=record["total_tokens"],
    )


def load_runs() -> dict[str, Run]:
    records = json.loads(RUNS_PATH.read_text())["runs"]
    return {name: run_from_record(name, record) for name, record in records.items()}


def load_scaling(runs: dict[str, Run]) -> Scaling:
    """Gate 4's inputs from the page's ``scaling.json``, with each recipe's rungs and hero run taken from ``runs``."""
    raw = json.loads(SCALING_PATH.read_text())
    recipes = tuple(
        Recipe(
            id=recipe["id"],
            name=recipe["name"],
            mfu=recipe["mfu"],
            loss_scale=recipe["A"],
            loss_exponent=recipe["alpha"],
            ratio_intercept=recipe["ratio_icpt"],
            ratio_slope=recipe["ratio_slope"],
            hero_run=runs[HERO_RUNS[recipe["ladder"]]],
            rungs=tuple(Rung(point["rung"], runs[point["run"]], point["C"], point["bpb"]) for point in recipe["points"]),
        )
        for recipe in raw["recipes"]
    )
    return Scaling(
        floor=raw["floor"],
        gb200_hours=raw["gb200_hours"],
        gpu=Gpu(peak_flops=raw["peak_flops"], hbm_bytes=GB200_HBM_BYTES, hbm_bandwidth=GB200_HBM_BANDWIDTH),
        reference=raw["xlate"]["reference"],
        recipes=recipes,
    )


def wandb_record(response: dict) -> dict:
    """The fields this module keeps from W&B's GraphQL answer for one run."""
    run = response["data"]["project"]["run"]
    model = json.loads(run["config"])["model"]["value"]
    summary = json.loads(run["summaryMetrics"])
    record = {"model": {field: model[field] for field in MODEL_FIELDS}}
    record.update({name: summary[key] for name, key in SUMMARY_FIELDS.items()})
    return record


def fetch_wandb_record(name: str) -> dict:
    variables = {"entity": WANDB_ENTITY, "project": WANDB_PROJECT, "name": name}
    request = urllib.request.Request(
        WANDB_GRAPHQL_URL,
        data=json.dumps({"query": WANDB_RUN_QUERY, "variables": variables}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=WANDB_TIMEOUT) as response:
        answer = json.load(response)
    if answer.get("errors"):
        raise ValueError(f"W&B GraphQL errors for {name}: {answer['errors']}")
    if answer["data"]["project"]["run"] is None:
        raise ValueError(f"No W&B run {name} in {WANDB_ENTITY}/{WANDB_PROJECT}")
    return wandb_record(answer)


def refresh_runs() -> None:
    """Fetch every rung run of ``scaling.json`` and each ladder's hero run from W&B into the stored records."""
    recipes = json.loads(SCALING_PATH.read_text())["recipes"]
    names = [point["run"] for recipe in recipes for point in recipe["points"]]
    names += [HERO_RUNS[recipe["ladder"]] for recipe in recipes]
    stored = json.loads(RUNS_PATH.read_text())
    # Records of runs the page has dropped stay: the tests pin Belay's counter and parameter tree to them.
    stored["runs"].update({name: fetch_wandb_record(name) for name in names})
    RUNS_PATH.write_text(json.dumps(stored, indent=1) + "\n")
