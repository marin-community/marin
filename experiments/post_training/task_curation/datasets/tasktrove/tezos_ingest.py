# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Stack Exchange Tezos judged intake binding for the maintained ingest flow."""

from experiments.post_training.task_curation.datasets.tasktrove.judged_ingest import judged_ingest_binding

INGEST_CONVERTER = judged_ingest_binding("tasktrove-tezos")
