# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check displacement telemetry against orthogonal and radial moves."""

import numpy as np

from experiments.grug.fast_track.angle_log import step_geometry


def test_radial_and_tangent_components():
    before = np.array([[3.0, 0.0], [4.0, 0.0]], dtype=np.float32)
    tangent = np.array([[-4.0, 0.0], [3.0, 0.0]], dtype=np.float32)
    after = before * 1.2 + tangent * 0.3
    for a, b in ((before, after), (np.stack([before, before * 2]), np.stack([after, after * 2]))):
        row, tan, radial = [np.asarray(x).reshape(-1) for x in step_geometry([a], [b])[0]]
        scale = np.array([1.0]) if a.ndim == 2 else np.array([1.0, 2.0])
        np.testing.assert_allclose(row, scale * 2.5, rtol=1e-6)
        np.testing.assert_allclose(tan, scale * 1.5, rtol=1e-6)
        np.testing.assert_allclose(radial, scale, rtol=1e-6)
