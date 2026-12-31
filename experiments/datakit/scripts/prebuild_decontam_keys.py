# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the shared SFT decontamination inputs once, before a registration wave runs.

Every registration reads two shared steps: the prepared eval items and the keys counted
over the PT reference corpus. A wave that leaves the keys to itself has every job contend
for the same step lock, and one killed coordinator is then enough to leave that lock held
while the whole wave waits. Building the two steps in one job first gives every
registration a finished artifact to reuse.
"""

import argparse
import json

from marin.datakit.decon import decon_keys_step
from marin.execution.step_runner import StepRunner

from experiments.datakit.decontam.config import (
    REFERENCE_SEED,
    REFERENCE_SHARDS_PER_SOURCE,
)
from experiments.datakit.decontam.items import prepared_items_step
from experiments.datakit.reference_pipeline import DEFAULT_SCALE, require_prebuilt_inputs, select_sources


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items-only", action="store_true", help="Report the prepared items without building the keys")
    args = parser.parse_args(argv)
    items = prepared_items_step()
    require_prebuilt_inputs([items])
    keys = decon_keys_step(
        name="datakit/decontam/_keys",
        items=items,
        sources=select_sources(None),
        shards_per_source=REFERENCE_SHARDS_PER_SOURCE,
        seed=REFERENCE_SEED,
        worker_resources=DEFAULT_SCALE.pool.worker,
        max_workers=DEFAULT_SCALE.pool.n_workers,
    )
    print(json.dumps({"items": items.output_path, "keys": keys.output_path}), flush=True)
    if args.items_only:
        return 0
    StepRunner().run([keys], max_concurrent=1)
    print(json.dumps({"built": keys.output_path}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
