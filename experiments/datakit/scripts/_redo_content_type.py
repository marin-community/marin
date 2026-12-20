# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Produce content-type leaves for one source from an explicit normalize and embedding.

Scratch driver: runs the content-type step that lives only on the
``mark/content-type-step`` branch, against artifact paths given on the command
line, so a source whose redacted repository changed its data can be re-typed
without merging that branch.

::

    python -m experiments.datakit.scripts._redo_content_type --source <name> \
        --normalized <path> --embedding <dir>
"""

import argparse
import logging

from marin.execution.step_runner import StepRunner
from marin.execution.step_spec import StepSpec
from rigging.log_setup import configure_logging

from experiments.datakit.cluster.quality.fast_transformer.content_type import content_type_step
from experiments.datakit.hero_data import DOMAIN_MLP_V1

logger = logging.getLogger(__name__)


def _existing(name: str, path: str) -> StepSpec:
    """A step standing in for an artifact that already exists.

    The runner schedules dependencies, so an input it should only read needs a
    no-op body rather than none at all.
    """

    def _already_built(_output_path: str) -> None:
        return None

    return StepSpec(name=name, override_output_path=path, hash_attrs={"path": path}, fn=_already_built)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--normalized", required=True)
    parser.add_argument("--embedding", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    configure_logging(logging.INFO)
    step = content_type_step(
        name=f"datakit/content-type/{args.source}",
        normalized=_existing(f"inputs/normalized/{args.source}", args.normalized),
        embedding=_existing(f"inputs/harrier/{args.source}", args.embedding),
        classifier=DOMAIN_MLP_V1,
    )
    if args.dry_run:
        for built in step.deps:
            print(f"dep\t{built.name}\t{built.output_path}")
        print(f"content-type\t{step.name}\t{step.output_path}")
        return
    StepRunner().run([step], max_concurrent=1)
    print(f"content-type\t{step.name}\t{step.output_path}")


if __name__ == "__main__":
    main()
