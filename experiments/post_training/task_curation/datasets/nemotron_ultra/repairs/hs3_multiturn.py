# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The mopd hs3_multiturn repair binding: the GenRM absolute judge grades its rows."""

from experiments.post_training.task_curation.datasets.nemotron_ultra.components import HS3_MULTITURN
from experiments.post_training.task_curation.datasets.nemotron_ultra.repairs.binding import preference_repair

INGEST_CONVERTER = preference_repair("hs3_multiturn", HS3_MULTITURN.convert, HS3_MULTITURN.controls)
