# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Procedural long-context instruction generators for the LCE training mix.

Five task families, all mechanically verifiable and rendered from a deterministic
spec: multi-turn instance recall, state tracking, cross-document aggregation,
long-document QA with short answers, and latent-structure queries. See the
package README for usage, the guarantees each sample carries, and the
decontamination procedure.
"""
