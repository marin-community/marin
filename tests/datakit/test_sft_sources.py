# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Datakit SFT registrations stay bound to the sources they admit."""

from marin.datakit.sft_sources import all_sft_registrations, all_sft_sources
from marin.execution.step_spec import StepSpec


def download_pins(step: StepSpec) -> set[tuple[str, str]]:
    """Every repository and revision the step graph downloads."""
    pins: set[tuple[str, str]] = set()
    pending, seen = [step], set()
    while pending:
        current = pending.pop()
        if current.output_path in seen:
            continue
        seen.add(current.output_path)
        if "hf_dataset_id" in current.hash_attrs:
            pins.add((current.hash_attrs["hf_dataset_id"], current.hash_attrs["revision"]))
        pending.extend(current.deps)
    return pins


def test_every_sft_registration_pins_the_revision_its_source_downloads():
    """An Atlas row's revision is the pin the source ingests, so a re-pinned
    source that leaves its registration behind fails before the row ships."""
    sources = all_sft_sources()
    registrations = all_sft_registrations()
    assert registrations
    for name, registration in registrations.items():
        assert download_pins(sources[name].chat_normalized) == {(registration.hf_repo, registration.revision)}, name
