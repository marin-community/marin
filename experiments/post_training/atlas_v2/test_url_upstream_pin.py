# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A URL-backed recipe pins its own file, not the file name its declaration reports as a dataset id."""

from experiments.post_training.atlas_v2.adapters.source_specs import convert_rl_data_source
from experiments.post_training.atlas_v2.models import UpstreamHost
from experiments.post_training.task_curation.pipeline import UrlSource
from experiments.post_training.task_curation.sources import all_sources


def test_a_url_source_pins_its_url_sha256_and_filename() -> None:
    declared = all_sources()["EconEvals:synth_sampled_dwas"]
    recipe = declared.config.recipe
    assert isinstance(recipe.source, UrlSource)

    upstream = convert_rl_data_source(declared, spec_commit_sha="HEAD").upstream

    assert upstream.host is UpstreamHost.URL
    assert upstream.repo == recipe.source.url
    assert upstream.revision == recipe.source.sha256
    assert upstream.subpath == recipe.source.filename


def test_an_huggingface_dataset_keeps_its_repository_pin() -> None:
    upstream = convert_rl_data_source(all_sources()["lm-eval:gsm8k_cot"], spec_commit_sha="HEAD").upstream

    assert upstream.host is UpstreamHost.HF
    assert upstream.repo == "openai/gsm8k"
