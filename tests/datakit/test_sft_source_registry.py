# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from marin.datakit.sft_sources import all_sft_sources

from experiments.datakit.register_sft import registered_download

NEW_SFT_SOURCES = ("nemotron-finance-reasoning", "openmed-medical-reasoning", "when2call")


@pytest.mark.parametrize("name", NEW_SFT_SOURCES)
def test_registration_resolves_download_for_new_sft_source(name: str) -> None:
    source = all_sft_sources()[name]
    processed, _ = source.chat_steps
    [download] = processed.deps
    repository = download.hash_attrs["hf_dataset_id"]
    revision = download.hash_attrs["revision"]

    assert registered_download(source, repository, revision) is download
    with pytest.raises(ValueError, match="one download"):
        registered_download(source, repository, "0" * 40)
