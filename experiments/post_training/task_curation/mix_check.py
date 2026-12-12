# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check a training task selection: what it contains, what training draws from it, and how it changed.

    uv run python -m experiments.post_training.task_curation.mix_check report SELECTION --out DIR \\
        --policy experiments/post_training/task_curation/mix_policies/combined-105-115.yaml
    uv run python -m experiments.post_training.task_curation.mix_check compare OLD NEW --out DIR

SELECTION is a ``task-selection/<name>/<version>/`` directory or its ``train.parquet``. Policies are
described in ``mix_simulation``; ``mix_policies/`` holds the checked-in ones.
"""

import logging
from pathlib import Path

import click

from experiments.post_training.task_curation.mix_report import (
    REPORT_FILENAME,
    build_report,
    compare_facts,
    load_facts,
    markdown_table,
    write_comparison,
    write_report,
)
from experiments.post_training.task_curation.mix_simulation import (
    load_policy,
    policy_overview,
    simulate,
    write_simulation,
)

logger = logging.getLogger(__name__)
SIMULATIONS_DIRECTORY = "simulations"


def require_empty(output: Path) -> None:
    """Refuse an output directory that already holds files, so a report never mixes with an earlier one."""
    if output.exists() and any(output.iterdir()):
        raise click.UsageError(f"--out {output} is not empty")


@click.group()
def cli() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


@cli.command()
@click.argument("selection")
@click.option("--out", "output", type=click.Path(path_type=Path), required=True)
@click.option("--difficulty-labels", help="Parquet of labelled pass rates (prompt, n_passed, n_attempts).")
@click.option("--drops", help="Parquet drop list with task_digest and reason columns.")
@click.option("--summary", help="The selection's summary JSON; defaults to summary.json beside train.parquet.")
@click.option("--policy", "policies", multiple=True, type=click.Path(exists=True, path_type=Path))
def report(
    selection: str,
    output: Path,
    difficulty_labels: str | None,
    drops: str | None,
    summary: str | None,
    policies: tuple[Path, ...],
) -> None:
    """Describe SELECTION and simulate each sampling policy over it."""
    require_empty(output)
    result = build_report(selection, difficulty_labels=difficulty_labels, drops=drops, summary=summary)
    write_report(selection, result, output)
    logger.info("Wrote %s", output / REPORT_FILENAME)
    for check in result.checks:
        logger.warning("Summary mismatch for %s: summary %s, read %s", check.key, check.summary, check.read)
    simulations = {}
    for path in policies:
        policy = load_policy(path)
        simulation = simulate(result.facts, policy)
        write_simulation(result.facts, simulation, output / SIMULATIONS_DIRECTORY / policy.name)
        simulations[policy.name] = simulation
        logger.info("Simulated %s over %d steps", policy.name, len(simulation.draws))
    if simulations:
        overview = policy_overview(result.facts, simulations)
        overview.to_csv(output / SIMULATIONS_DIRECTORY / "overview.csv", index=False)
        (output / SIMULATIONS_DIRECTORY / "overview.md").write_text(markdown_table(overview) + "\n")


@cli.command()
@click.argument("old")
@click.argument("new")
@click.option("--out", "output", type=click.Path(path_type=Path), required=True)
def compare(old: str, new: str, output: Path) -> None:
    """Show what changed per bucket from OLD to NEW, each a selection or an earlier report directory."""
    require_empty(output)
    tables = compare_facts(load_facts(old), load_facts(new))
    write_comparison(old, new, tables, output)
    logger.info("Wrote %s", output / REPORT_FILENAME)


if __name__ == "__main__":
    cli()
