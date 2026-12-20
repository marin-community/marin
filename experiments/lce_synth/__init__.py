# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Procedural long-context instruction generators (component C of the LCE mix).

Five task families, all mechanically verifiable and rendered from a deterministic
spec: multi-turn instance recall, state tracking, cross-document aggregation,
long-document QA with short answers, and latent-structure queries. See
``docs/`` in this package and ``research/generator-design.md`` in the lane
directory for the design and the contamination argument.
"""
