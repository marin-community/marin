# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from finestore.sft import SftEvidenceReference
from marin.datakit.sft_sources import all_sft_sources
from marin.execution.step_spec import StepSpec

from experiments.datakit.register_sft import SftRegistrationRequest, registered_download, registration_step


@pytest.mark.parametrize("name", ["agenttrove", "gpt-oss-rollouts", "numinamath-1.5"])
def test_registration_resolves_download_behind_processed_chat(name):
    source = all_sft_sources()[name]
    download = source.chat_steps[0].deps[0]
    selected = registered_download(source, download.hash_attrs["hf_dataset_id"], download.hash_attrs["revision"])
    assert selected is download


def test_registration_resolves_a_url_sources_explicit_provenance_stage():
    source = all_sft_sources()["massive_function_calling"]
    assert source.provenance_pin is not None
    repository, revision = source.provenance_pin
    assert registered_download(source, repository, revision) is source.chat_steps[0]


def test_registration_keys_use_reference_sources_or_prebuilt_keys_not_target_source(monkeypatch, tmp_path):
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path))
    source = all_sft_sources()["agenttrove"]
    download = source.chat_steps[0].deps[0]
    ref = SftEvidenceReference(uri=str(tmp_path / "pin.json"), sha256="a" * 64)
    request = SftRegistrationRequest(
        registry_source="agenttrove",
        source_id="Test:agenttrove",
        variant_id="v1",
        repository=download.hash_attrs["hf_dataset_id"],
        revision=download.hash_attrs["revision"],
        tokenizer=ref,
        chat_template=ref,
    )
    pt_ref = StepSpec(name="datakit/normalize/pt_ref", fn=lambda op: None)
    step = registration_step(request, reference_sources={"pt_ref": pt_ref})
    filter_step = step.deps[0].deps[0]
    keys_step = next(dep for dep in filter_step.deps if dep.name == "datakit/decontam/_keys")
    assert pt_ref in keys_step.deps
    assert source.normalized not in keys_step.deps

    prebuilt_path = str(tmp_path / "prebuilt_keys")
    prebuilt_step = registration_step(request, keys_path=prebuilt_path)
    prebuilt_filter = prebuilt_step.deps[0].deps[0]
    prebuilt_keys = next(dep for dep in prebuilt_filter.deps if dep.name == "datakit/decontam/_keys")
    assert prebuilt_keys.fn is None and prebuilt_keys.output_path == prebuilt_path
