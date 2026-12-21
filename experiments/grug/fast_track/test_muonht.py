# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Linear algebra checks only. No model, loss, or training."""

import jax
import jax.numpy as jnp
import numpy as np
from experiments.grug.fast_track.muonht import factor, project


def test_numerics():
    rng = np.random.default_rng(23)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("expert",), axis_types=(jax.sharding.AxisType.Explicit,))
    with jax.set_mesh(mesh):
        for n, rank in [(16, 16), (256, 64), (384, 1), (512, 512)]:
            x = rng.standard_normal((n, rank))
            cov = (x @ x.T / rank).astype("float32")
            a = cov.astype(float) * n / np.trace(cov.astype(float)) + 1e-3 * np.eye(n)
            val, q = np.linalg.eigh(a)
            for full in [False, True]:
                root = np.array(factor(jnp.array(cov), full))
                expected = (q * val ** (-1 / (8 if full else 4))) @ q.T
                err = np.linalg.norm(root - expected) / np.linalg.norm(expected)
                print("factor error", n, rank, full, err)
                assert err < 0.002
                b = root @ root if full else root
                for sign in [-1, 1]:
                    # Construct a KKT solution with either sign of the multiplier.
                    w = rng.standard_normal((n, 32)).astype("float32")
                    z = w + sign * 0.004 * b @ w
                    out = np.asarray(project(jnp.array(z), jnp.array(b), jnp.array(np.sum(w**2))))
                    assert np.linalg.norm(out - w) / np.linalg.norm(w) < 2e-6
                    iso = np.asarray(project(jnp.array(z), jnp.eye(n), jnp.array(np.sum(w**2))))
                    assert np.linalg.norm(iso - z * np.linalg.norm(w) / np.linalg.norm(z)) / np.linalg.norm(w) < 1e-6
        w = rng.normal(size=(2, 4, 16, 32)).astype("float32")
        b = np.array([np.eye(16) * (i + 1) for i in range(4)], "float32")[None].repeat(2, 0)
        z = w + np.array([-0.002, 0.002], dtype="float32")[:, None, None, None] * (b @ w)
        out = np.asarray(project(jnp.array(z), jnp.array(b), jnp.array(np.sum(w * w, (1, 2, 3), keepdims=True))))
        assert np.linalg.norm(out - w) / np.linalg.norm(w) < 2e-6


if __name__ == "__main__":
    test_numerics()
