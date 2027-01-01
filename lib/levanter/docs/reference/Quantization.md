# Quantization

Levanter supports experimental FP8 and INT8 training for named linear layers.
Set `trainer.quantization` in the training configuration. Choose one precision
and optionally restrict it to modules whose paths match a regular expression.

```yaml
trainer:
  quantization:
    fp8: true
    amax_history_length: 1024
```

FP8 uses delayed scaling. Each matrix multiplication tracks recent maximum
absolute values for inputs, weights and output gradients. Across microbatches
the newest history entry uses the maximum observed magnitude. INT8 uses AQT.
Native Llama currently requires unquantized training.

For a custom training loop, apply
`levanter.quantization.quantize_linear_layers` before initializing the
optimizer. Use `levanter.gradients.partition_for_grad_overwrite` to keep
scale and history state out of the optimizer. Pass the replacement state
and additive updates to `levanter.gradients.apply_updates`. The standard
Levanter trainer handles these steps.

For example, a single update on a fully trainable named model uses the
following operations. The optimizer receives only the additive gradients.

```python
import equinox as eqx

from levanter.gradients import apply_updates, partition_for_grad_overwrite
from levanter.quantization import QuantizationConfig, quantize_linear_layers

model = quantize_linear_layers(model, QuantizationConfig(fp8=True))
_, params = partition_for_grad_overwrite(eqx.filter(model, eqx.is_inexact_array))
state = optimizer.init(params)

grads = eqx.filter_grad(loss_fn)(model, batch)
replacements, additive = partition_for_grad_overwrite(grads)
updates, state = optimizer.update(additive, state, params)
model = apply_updates(model, updates, replacements)
```

See the [FP8 primer](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html)
for the numerical formats and [AQT](https://github.com/google/aqt) for INT8.
