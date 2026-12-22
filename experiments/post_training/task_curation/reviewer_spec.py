# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The judge tiers a curation source may bind, independent of the endpoint that serves them.

A tier names one maintained judge deployment. Its request contract lives in ``judges``, so
every source that grades with a tier shares one specification instead of restating sampling
and parsing settings per source. The context window and checkpoint revision belong to the
deployment: qualification checks the endpoint's model identity and actual prompt-token usage
against them before admitting a source.
"""

from enum import StrEnum


class JudgeTier(StrEnum):
    """A named judge deployment shared by curation sources.

    ``MEDIUM`` is the only registered tier: it is the one the ported declarations grade with.
    The branch also carried ``LIGHT`` (gpt-oss through an OpenAI harmony encoding) and
    ``HEAVY`` (a GLM relay job); neither has a registered contract here, so neither is a
    name any source can bind.
    """

    MEDIUM = "medium"
