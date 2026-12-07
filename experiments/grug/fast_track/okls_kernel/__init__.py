# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""okls_kernel: a fast JAX Online KL-Shampoo (OKLS) direction for GPUs. Self-contained: imports only JAX and optax.

- ``cans``: batched inverse square roots (a coupled Newton-Schulz iteration with CANS-style minimax schedules; eigh for references).
- ``core``: one OKLS update of a (B, m, n) batch of same-shape matrices.
- ``transform``: an optax transform over a pytree of matrix leaves, batched by shape and spread over the devices.
See README.md.
"""

from .cans import CANS_SCHEDULES, cans_inv_sqrt, exact_inv_sqrt, lambda_max_bound
from .core import MM_MODES, Factors, okls_update, relative_ridge
from .transform import NORMS, ROOTS, BucketState, OKLSKernelState, okls_directions, plan

__all__ = ["CANS_SCHEDULES", "MM_MODES", "NORMS", "ROOTS", "BucketState", "Factors", "OKLSKernelState", "cans_inv_sqrt",
           "exact_inv_sqrt", "lambda_max_bound", "okls_directions", "okls_update", "plan", "relative_ridge"]
