# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from pathlib import Path


def test_vendor_model_manifest_round_trip_without_top_level_namespace():
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "marin.testing.test_model_manifest_probe",
            str(Path(__file__).resolve().parents[2]),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert set(json.loads(result.stdout)) == {
        "config.json",
        "tokenizer.json",
        "model.safetensors",
        "model.safetensors.index.json",
    }
