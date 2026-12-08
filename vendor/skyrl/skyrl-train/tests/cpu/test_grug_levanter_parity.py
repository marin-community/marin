"""Compare CPU training with the checked-in Levanter oracle."""

import torch
from tests.grug_training_parity import run_grug_training_parity


def test_grug_training_matches_levanter_oracle():
    run_grug_training_parity(torch.device("cpu"))
