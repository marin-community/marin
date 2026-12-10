# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark-owned protocol builders for the canonical evaluation catalog."""

from collections import defaultdict
from functools import cache, partial
from types import ModuleType

from experiments.evaluation.benchmark import EvaluationBenchmark, ProtocolVariant
from experiments.evaluation.benchmarks import (
    agentic,
    arc_agi,
    biomedical,
    chembench,
    code,
    commonsense,
    econevals,
    facts_grounding,
    facts_parametric,
    financebench,
    frontierscience,
    genomeqa,
    gsm8k,
    hinted,
    imobench,
    instruction_following,
    jee,
    lambada,
    lean,
    lexam,
    livecodebench,
    livecodebench_pro,
    long_context,
    longbench,
    math,
    mmlu,
    mmlu_redux,
    multichallenge,
    multiple_choice,
    nupa,
    pdbthink,
    physics_verified,
    question_answering,
    reasoning,
    simpleqa,
    supergpqa,
    swebench_science,
    truthfulqa,
)
from experiments.evaluation.preparation import EvaluationCorpusRecipe
from experiments.post_training.task_curation.source import RlDataSource


def _build_protocol(
    builders: dict[ProtocolVariant, EvaluationBenchmark],
    variant: ProtocolVariant,
) -> tuple[RlDataSource[EvaluationCorpusRecipe], ...]:
    return builders[variant].build(variant)


BENCHMARK_MODULES: tuple[ModuleType, ...] = (
    multiple_choice,
    question_answering,
    gsm8k,
    hinted,
    lambada,
    mmlu,
    mmlu_redux,
    lexam,
    code,
    livecodebench,
    livecodebench_pro,
    lean,
    commonsense,
    biomedical,
    chembench,
    instruction_following,
    jee,
    math,
    imobench,
    reasoning,
    financebench,
    facts_grounding,
    facts_parametric,
    frontierscience,
    genomeqa,
    simpleqa,
    multichallenge,
    econevals,
    long_context,
    longbench,
    nupa,
    agentic,
    supergpqa,
    pdbthink,
    swebench_science,
    physics_verified,
    arc_agi,
    truthfulqa,
)


@cache
def benchmark_modules() -> dict[str, tuple[ModuleType, ...]]:
    """Map each canonical benchmark name to the benchmark module(s) that declare its variants."""
    owners: dict[str, list[ModuleType]] = defaultdict(list)
    for family in BENCHMARK_MODULES:
        for declaration in family.benchmarks():
            if family not in owners[declaration.name]:
                owners[declaration.name].append(family)
    return {name: tuple(modules) for name, modules in owners.items()}


@cache
def evaluation_benchmarks() -> dict[str, EvaluationBenchmark]:
    declarations = [benchmark for family in BENCHMARK_MODULES for benchmark in family.benchmarks()]
    grouped = defaultdict(dict)
    for declaration in declarations:
        for variant in declaration.variants:
            if variant in grouped[declaration.name]:
                raise ValueError(f"Duplicate protocol builder: {declaration.name}/{variant.protocol}")
            grouped[declaration.name][variant] = declaration
    return {
        name: EvaluationBenchmark(name, tuple(builders), partial(_build_protocol, builders))
        for name, builders in grouped.items()
    }
