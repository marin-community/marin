# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the 23 Paloma and Uncheatable Eval validation caches the snowball trainers read, tokenized with the Marin
tokenizer, and link each one as ``<validation-root>/<name>`` for ``name`` in ``VALIDATION_SETS``.

Paloma is downloaded from Hugging Face (``allenai/paloma``, a click-through gate: ``HF_TOKEN`` must belong to an
account that accepted it) at the revision Marin's Paloma caches use; Uncheatable Eval from its GitHub repository at
a pinned commit. Downloads and caches go under ``MARIN_PREFIX`` and are skipped when already built::

    MARIN_PREFIX=/lustre/<project>/marin-data HF_TOKEN=... \\
        python -m experiments.amd.june_67b_a2b.build_validation --validation-root /lustre/<project>/validation
"""

import argparse
import logging
import os

from marin.execution.lazy import run
from marin.experiment.data import hf_download
from rigging.log_setup import configure_logging

from experiments.amd.june_67b_a2b.snowball_data import VALIDATION_SETS
from experiments.datasets.paloma import paloma_datasets
from experiments.datasets.uncheatable import uncheatable_datasets
from experiments.marin_tokenizer import marin_tokenizer

PALOMA_REVISION = "65cd6fc"
VERSION = "2026.12.16"
TOKENIZER_TAG = "marin"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validation-root", required=True, help="Directory to link the 23 caches into.")
    args = parser.parse_args()
    configure_logging(logging.INFO)

    paloma_raw = hf_download(
        "raw/paloma",
        hf_id="allenai/paloma",
        revision=PALOMA_REVISION,
        urls_glob=["*/val/*"],
        version=VERSION,
    )
    run(paloma_raw)
    handles = {
        **{
            f"paloma/{subset}": handle
            for subset, handle in paloma_datasets(
                tokenizer=marin_tokenizer, tag=TOKENIZER_TAG, raw_prefix=paloma_raw.path(), version=VERSION
            ).items()
        },
        **{
            f"uncheatable_eval/{subset}": handle
            for subset, handle in uncheatable_datasets(tokenizer=marin_tokenizer, tag=TOKENIZER_TAG).items()
        },
    }
    if sorted(handles) != sorted(VALIDATION_SETS):
        raise ValueError(f"validation handles {sorted(handles)} differ from VALIDATION_SETS")
    caches = run(*handles.values())
    for name, cache in zip(handles, caches, strict=True):
        link = os.path.join(args.validation_root, name)
        os.makedirs(os.path.dirname(link), exist_ok=True)
        if os.path.islink(link):
            os.remove(link)
        os.symlink(cache.cache_dir, link)
        logging.getLogger(__name__).info("%s -> %s", link, cache.cache_dir)


if __name__ == "__main__":
    main()
