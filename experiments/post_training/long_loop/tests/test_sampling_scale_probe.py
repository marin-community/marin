# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from skyrl_train.training_batch import TrainingInputBatch

from experiments.post_training.long_loop.sampling_scale_probe import expanded_batch


@pytest.mark.parametrize("scale, samples", [(2, 2048), (4, 8192)])
def test_retained_batch_expansion_keeps_masks_and_original_metadata(scale, samples):
    values = torch.arange(512).reshape(512, 1)
    batch = TrainingInputBatch({"sequences": values, "loss_mask": (values % 3 == 0).float()})
    batch.metadata = {"global_step": 17, "pad_size": 0, "response_length": 1}
    expanded = expanded_batch(batch, scale)
    assert expanded.batch_size == samples
    assert expanded["loss_mask"].sum() == batch["loss_mask"].sum() * (samples // 512)
    torch.testing.assert_close(expanded["sequences"][:512], batch["sequences"])
    assert batch.metadata["global_step"] == 17
    expanded.metadata["response_length"] = 2
    assert batch.metadata["response_length"] == 1
