# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired controls use the same explicit provider route in the actual Harbor runtime."""

import pytest

from experiments.post_training.task_curation.release_stages.reverification_physical import control_host_environment


def test_physical_arm_overrides_ambient_provider_route_with_the_sealed_one():
    endpoint = {"api_url": "https://app.daytona.io/api", "target": "us"}
    environment = control_host_environment(
        {"daytona": endpoint},
        {
            "DAYTONA_API_URL": "https://unrelated.example/api",
            "DAYTONA_TARGET": "other",
            "DAYTONA_API_KEY": "other-account",
        },
        "dedicated-rl-key",
    )
    assert environment["DAYTONA_API_URL"] == endpoint["api_url"]
    assert environment["DAYTONA_TARGET"] == endpoint["target"]
    assert environment["DAYTONA_API_KEY"] == "dedicated-rl-key"


def test_physical_arm_never_infers_an_endpoint_from_ambient_credentials():
    with pytest.raises(ValueError, match="sealed Daytona endpoint"):
        control_host_environment({}, {"DAYTONA_TARGET": "us"}, "dedicated-rl-key")

