# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The mopd hs3_en repair binding: the GenRM absolute judge grades its rows."""

from experiments.post_training.task_curation.datasets.nemotron_ultra.components import HS3_EN
from experiments.post_training.task_curation.datasets.nemotron_ultra.repairs.binding import preference_repair

INGEST_CONVERTER = preference_repair("hs3_en", HS3_EN.convert, HS3_EN.controls)
