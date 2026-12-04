# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import asdict

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.grug.moe_hero_ep.optimizer import GrugMoeMuonHConfig
from experiments.post_training.snowball_sft_optimizer import SnowballSftMuonHConfig

VOCAB, HIDDEN = 8, 4
MUONH = GrugMoeMuonHConfig(learning_rate=0.5, adam_lr=0.25, warmup=0.0, lr_schedule="constant")
CONTROLLED = SnowballSftMuonHConfig(
    **asdict(MUONH), global_gradient_clip=1.0, special_token_ids=(1, 6), special_token_multiplier=4.0
)


class _Model(eqx.Module):
    """One leaf in each MuonH parameter group: adam, adamh and muonh."""

    token_embed: jax.Array
    output_proj: jax.Array
    mixer: jax.Array

    def scale_token_updates(self, token_ids, multiplier):
        scale = jnp.ones(VOCAB).at[jnp.asarray(token_ids)].set(multiplier)
        return _Model(self.token_embed * scale[:, None], self.output_proj * scale[None, :], self.mixer)


def test_muonh_clips_the_whole_gradient_then_scales_only_special_token_updates():
    keys = jax.random.split(jax.random.key(0), 6)
    shapes = ((VOCAB, HIDDEN), (HIDDEN, VOCAB), (HIDDEN, HIDDEN))
    params = _Model(*(jax.random.normal(key, shape) for key, shape in zip(keys[:3], shapes, strict=True)))
    # Gradients far above the clip in every group, so an unclipped or per-group clip would differ.
    grads = _Model(*(10 * jax.random.normal(key, shape) for key, shape in zip(keys[3:], shapes, strict=True)))

    controlled = CONTROLLED.build(10)
    updates, _ = controlled.update(grads, controlled.init(params), params)

    clip = optax.clip_by_global_norm(CONTROLLED.global_gradient_clip)
    clipped, _ = clip.update(grads, clip.init(params))
    plain = MUONH.build(10)
    unscaled, _ = plain.update(clipped, plain.init(params), params)
    expected = unscaled.scale_token_updates(CONTROLLED.special_token_ids, CONTROLLED.special_token_multiplier)

    for name in ("token_embed", "output_proj", "mixer"):
        assert float(jnp.abs(getattr(unscaled, name)).max()) > 0
        np.testing.assert_allclose(getattr(updates, name), getattr(expected, name), rtol=1e-5)
    per_group, _ = MUONH.build(10).update(grads, plain.init(params), params)
    assert not np.allclose(updates.mixer, per_group.mixer, rtol=1e-3)
