# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import equinox as eqx
import haliax
import haliax as hax
import haliax.nn as hnn
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chex import assert_trees_all_close
from haliax.partitioning import ResourceAxis
from levanter.quantization import Fp8DotGeneralOp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

from levanter.grad_accum import microbatched_arrays
from levanter.named_grad_accum import microbatched
from levanter.metrics import Metric, ReductionType
from levanter.utils.types import LossAux
from levanter.testing.devices import use_test_devices
from levanter.testing.helpers import use_test_mesh


pytestmark = pytest.mark.tpu


class Mlp(eqx.Module):
    """
    Simple 1 hidden layer MLP implementation
    """

    w_in: hax.NamedArray
    w_out: hax.NamedArray
    In: hax.Axis = eqx.field(static=True)
    Out: hax.Axis = eqx.field(static=True)
    Mid: hax.Axis = eqx.field(static=True)

    @staticmethod
    def init(In: hax.Axis, Out: hax.Axis, Mid: hax.Axis, *, key):
        w_in = hax.random.normal(key, hax.concat_axis_specs(In, Mid)) * 0.02
        w_out = hax.random.normal(key, hax.concat_axis_specs(Mid, Out)) * 0.02
        return Mlp(w_in, w_out, In, Out, Mid)

    def __call__(self, x):
        x = hax.dot(self.w_in, x, axis=self.In)
        x = hnn.relu(x)
        x = hax.dot(self.w_out, x, axis=self.Mid)
        return x


@pytest.mark.parametrize("parallelism", [1, 2, 4])
@pytest.mark.parametrize("accum_steps", [1, 3])
def test_accumulate_gradients_sharded(parallelism, accum_steps):
    In = hax.Axis("In", 32)
    Out = hax.Axis("Out", 32)
    Mid = hax.Axis("Mid", 32)
    Batch = hax.Axis("Batch", len(jax.devices()) * parallelism * accum_steps)
    mlp = Mlp.init(In, Out, Mid, key=jax.random.PRNGKey(0))

    def loss_fn(mlp, x):
        return mlp(x).mean().scalar(), LossAux({})

    x = hax.random.normal(jax.random.PRNGKey(0), (Batch, In))

    axis_mapping = {"Batch": ResourceAxis.DATA}

    @hax.partitioning.named_jit(axis_resources=axis_mapping)
    def jit_grad_accum(mlp, x):
        grad_fn = eqx.filter_value_and_grad(loss_fn, has_aux=True)
        grad_fn = microbatched(grad_fn, Batch, parallelism, axis_mapping, axis_mapping)
        (acc_v, acc_aux), acc_g = grad_fn(
            mlp,
            x,
        )
        return acc_v, acc_g

    with use_test_mesh() as mesh:
        x = jax.device_put(x, NamedSharding(mesh, PartitionSpec(ResourceAxis.DATA, None)))

        mlp = haliax.shard(mlp, axis_mapping)
        x = haliax.shard(x, axis_mapping)
        grad_fn = eqx.filter_value_and_grad(loss_fn, has_aux=True)
        acc_v, acc_g = jit_grad_accum(mlp, x)
        (v, aux), g = grad_fn(mlp, x)

        assert_trees_all_close(acc_v, v, atol=1e-3, rtol=1e-3)

        for l1, l2 in zip(jax.tree_util.tree_leaves(acc_g), jax.tree_util.tree_leaves(g)):
            assert_trees_all_close(l1, l2, atol=1e-3, rtol=1e-3)


def test_accumulate_fp8_gradients_preserves_largest_amax_and_scale():
    microbatch_size = len(jax.devices())
    Batch = hax.Axis("Batch", 2 * microbatch_size)
    In = hax.Axis("In", 8)
    Out = hax.Axis("Out", 4)
    linear = hnn.Linear.init(
        In,
        Out,
        key=jax.random.PRNGKey(0),
        dot_general=Fp8DotGeneralOp.init(amax_history_length=4),
    )
    x = hax.named(
        jnp.concatenate(
            [
                jnp.full((microbatch_size, In.size), 32.0),
                jnp.ones((microbatch_size, In.size)),
            ]
        ),
        (Batch, In),
    )
    axis_mapping = {"Batch": ResourceAxis.DATA}

    def loss_fn(model, inputs):
        return hax.mean(model(inputs) ** 2).scalar(), LossAux({})

    @hax.partitioning.named_jit(axis_resources=axis_mapping)
    def accumulated_grads(model, inputs):
        grad_fn = eqx.filter_value_and_grad(loss_fn, has_aux=True)
        grad_fn = microbatched(grad_fn, Batch, microbatch_size, axis_mapping, axis_mapping)
        return grad_fn(model, inputs)[1]

    with use_test_mesh() as mesh:
        linear = hax.shard(linear, axis_mapping)
        x = jax.device_put(x, NamedSharding(mesh, PartitionSpec(ResourceAxis.DATA, None)))
        grads = accumulated_grads(linear, x)

    assert_trees_all_close(
        grads.dot_general.input_amax_history,
        jnp.array([32.0, 0.0, 0.0, 0.0]),
    )
    assert_trees_all_close(grads.dot_general.input_scale, linear.dot_general.input_scale)


@pytest.mark.timeout(120)
@pytest.mark.multidevice
@pytest.mark.parametrize("raw_inputs", [False, True])
def test_microbatch_explicit_batch_and_context_sharding_matches_full_batch(raw_inputs):
    with use_test_devices(4) as devices:
        mesh = Mesh(np.asarray(devices).reshape(2, 2), ("replica", "context"), axis_types=(AxisType.Explicit,) * 2)
        Batch, Pos = hax.Axis("batch", 8), hax.Axis("position", 8)
        mapping = {"batch": "replica", "position": "context"}
        with jax.set_mesh(mesh), hax.axis_mapping(mapping):
            inputs = hax.shard(hax.named(jnp.arange(64, dtype=jnp.float32).reshape(8, 8) / 64, (Batch, Pos)))
            weight = hax.shard(hax.named(jnp.arange(8, dtype=jnp.float32) / 8, Pos))

            if raw_inputs:
                inputs = inputs.array

            def objective(w, x):
                if raw_inputs:
                    x = hax.named(x, (Batch.resize(x.shape[0]), Pos))
                return hax.mean(hax.square(w * x)).scalar(), LossAux({})

            gradient = eqx.filter_value_and_grad(objective, has_aux=True)
            accumulated = microbatched(gradient, Batch, 4, mapping, mapping)
            (expected_loss, _), expected_grad = eqx.filter_jit(gradient)(weight, inputs)
            (actual_loss, _), actual_grad = eqx.filter_jit(accumulated)(weight, inputs)
            np.testing.assert_allclose(actual_loss, expected_loss, atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(actual_grad.array, expected_grad.array, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("flags", [[True, True, True, False], [True] * 4, [False] * 4])
def test_raw_microbatch_preserves_gradient_and_boolean_metric_reductions(flags):
    # Parameter dimension equals the batch dimension: only the batch argument is split.
    parameter = jnp.arange(4, dtype=jnp.float32) / 4
    values = jnp.arange(16, dtype=jnp.float32).reshape(4, 4) / 8
    flags = jnp.array(flags)
    batch = {"values": values, "flags": flags, "shared_scale": jnp.array(2.0)}

    def loss(weight, inputs):
        projected = inputs["values"] @ weight * inputs["shared_scale"]
        metrics = {
            "any": Metric.from_value(jnp.any(inputs["flags"]), ReductionType.MAX),
            "all": Metric.from_value(jnp.all(inputs["flags"]), ReductionType.MIN),
        }
        count = jnp.sum(inputs["flags"])
        loss = jnp.sum(jnp.where(inputs["flags"], projected**2, 0)) / jnp.maximum(count, 1)
        return loss, LossAux(metrics, count)

    gradient_fn = jax.value_and_grad(loss, has_aux=True)
    expected = gradient_fn(parameter, batch)
    actual = jax.jit(microbatched_arrays(lambda inputs: gradient_fn(parameter, inputs), 2))(batch)
    np.testing.assert_allclose(actual[0][0], expected[0][0], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(actual[1], expected[1], atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(actual[0][1].weight, expected[0][1].weight)
    for name in expected[0][1].metrics:
        np.testing.assert_array_equal(actual[0][1].metrics[name].value(), expected[0][1].metrics[name].value())
