# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nibbling causal-structure-lab: recover a hidden causal graph with a budgeted instrument.

The agent samples the hidden system with the ``lab_*`` tools of an MCP server in its own machine, analyzes
the samples in Bash and writes the graph's edges. The server passes each call to a setuid program that keeps
the budget and the ledger in root's files.
"""

import ast
import base64
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import FunctionDefinition, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.harbor_cohorts import lower_directory
from experiments.post_training.task_curation.datasets.nibbling.packages import (
    BUILD_PATH,
    REPO,
    REVISION,
    UPSTREAM_DATASET,
    package_config,
    package_rows,
    unpack,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

VERSION = "1"
FILES = ("causal-structure-lab/*/*.tar.gz",)
MCP_SERVER = "task-tools"
TOOL_REGISTRY = "environment/task_tools.py"
INSTANCE_VARIABLE = "CSL_INSTANCE_B64"
"""The verifier variable that holds the hidden system."""
HELD_OUT_SHARE = 64
"""One in this many graph shapes is held out."""


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def graph_shape(nodes: int, directed: list[tuple[int, int]], confounded: list[tuple[int, int]]) -> str:
    """A fingerprint of the graph that ignores variable names, by Weisfeiler-Lehman color refinement."""
    both_ways = confounded + [(b, a) for a, b in confounded]
    colors = [""] * nodes
    for _ in range(nodes + 1):
        colors = [
            _digest(
                [
                    colors[node],
                    sorted(colors[a] for a, b in directed if b == node),
                    sorted(colors[b] for a, b in directed if a == node),
                    sorted(colors[b] for a, b in both_ways if a == node),
                ]
            )
            for node in range(nodes)
        ]
    return _digest(sorted(colors))


def is_held_out(row: dict[str, Any], _context: ConversionContext) -> bool:
    """Whether the task's graph shape is held out.

    Many tasks pose one graph under other names and numbers. The packages' ``graph_group`` marks that, but
    2,393 of the 7,677 tasks lack it, and most of those share a graph with a task that has it.
    """
    encoded = package_config(row)["verifier"]["env"][INSTANCE_VARIABLE]
    instance = json.loads(base64.b64decode(encoded))
    index = {name: position for position, name in enumerate(instance["names"])}
    directed = [(index[a], index[b]) for a, b in instance["named_edges"]]
    confounded = [(index[a], index[b]) for a, b in instance["named_confounded"] or ()]
    return int(graph_shape(len(index), directed, confounded), 16) % HELD_OUT_SHARE == 0


def is_training(row: dict[str, Any], context: ConversionContext) -> bool:
    return not is_held_out(row, context)


def registry_tools(registry: str) -> tuple[FunctionDefinition, ...]:
    """The tools that a package's registry module lists in its literal ``TOOLS``."""
    (tools,) = [
        ast.literal_eval(node.value)
        for node in ast.parse(registry).body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "TOOLS"
    ]
    return tuple(
        FunctionDefinition(name=tool["name"], description=tool["description"], parameters=tool["inputSchema"])
        for tool in tools
    )


def convert_package(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    with TemporaryDirectory(prefix="nibbling-causal-") as root:
        package = unpack(row.data, Path(root))
        tools = registry_tools((package / TOOL_REGISTRY).read_text(encoding="utf-8"))
        return lower_directory(package, row, stdio_tools={MCP_SERVER: tools})


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.BASE_LABS,
                upstream_dataset=UPSTREAM_DATASET,
                upstream_name="Nibbling causal-structure-lab",
                subset="causal-structure-lab",
                variant=variant,
                build_path=BUILD_PATH,
                family="causal-discovery",
                task_format=TaskFormat.HARBOR,
                tags=("agentic", "harbor", "tool-use", "license:apache-2.0"),
                notes=(
                    "Recover a causal graph from budgeted samples and interventions, from Base Labs' Nibbling "
                    "training set. Whole graph shapes are held out. The dataset card does not name its own 113 "
                    "held-out tasks, so this split differs from theirs. Thousands of tasks share one prompt and "
                    "differ only in the hidden system, so a selection that lists the held-out source as held out or "
                    "excluded also drops most training tasks: it compares prompts."
                ),
            ),
            config=CurationRecipe(
                name=name,
                version=VERSION,
                source=HfSource(REPO, REVISION, FILES, SourceFormat.GENERATED, select=select, read=package_rows),
                convert=convert_package,
                intended_use=intended_use,
            ),
            pipeline=process_rows,
        )
        for name, variant, intended_use, select in (
            ("nibbling-causal-structure-lab", None, IntendedUse.TRAIN, is_training),
            ("nibbling-causal-structure-lab-heldout", "heldout", IntendedUse.EVAL, is_held_out),
        )
    ]
