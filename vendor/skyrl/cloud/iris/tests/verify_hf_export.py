# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify an export in the isolated SkyRL CPU test environment."""

import sys

from skyrl_train.hf_model_io import verify_completed_hf_model_export


if __name__ == "__main__":
    verify_completed_hf_model_export(sys.argv[1])
