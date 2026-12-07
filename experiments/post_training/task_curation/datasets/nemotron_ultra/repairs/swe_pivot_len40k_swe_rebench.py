# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The mopd swe_pivot_len40k SweSplit.SWE_REBENCH repair binding: the semantic tool-action judge grades its rows."""

from experiments.post_training.task_curation.datasets.nemotron_ultra.components import MOPD_SWE_REPO, SweSplit
from experiments.post_training.task_curation.datasets.nemotron_ultra.repairs.binding import swe_repair

INGEST_CONVERTER = swe_repair("swe_pivot_len40k", SweSplit.SWE_REBENCH, MOPD_SWE_REPO.convert, MOPD_SWE_REPO.controls)
