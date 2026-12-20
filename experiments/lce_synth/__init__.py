# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Procedural long-context instruction generators (component C of the LCE mix).

Five task families, all mechanically verifiable and rendered from a deterministic
spec: multi-turn instance recall, state tracking, cross-document aggregation,
long-document QA with short answers, and latent-structure queries. See this
package's README for usage and the ``research/`` notes on the lane's logbook
branch for the design and the contamination argument.
"""
