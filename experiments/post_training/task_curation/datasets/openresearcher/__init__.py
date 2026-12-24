# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The OpenResearcher offline BM25 environment.

``environment`` pins the actor image and retrieval state, ``retrieval`` reads the corpus, ``tool`` is
the guest request entry point, ``search_server`` answers batched measurement probes, ``index``
builds and verifies a Lucene index over a pinned corpus, and ``runtime``/``image_context`` are the
actor image's build recipe.
"""
